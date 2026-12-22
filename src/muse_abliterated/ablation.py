# SPDX-License-Identifier: Apache-2.0
"""Inference-time abliteration.

Every write into the residual stream has its component along the refusal
direction ``v`` scaled by ``1 - lam``: ``x - lam * (v . x) v``. For
Muse-Glimmer the writes are the outputs of the weightless embedding norm (and,
for image and video positions, of the perception norm) and of the two
post-norms of every decoder layer (adapters.py), so forward hooks apply it
without touching vLLM's model code or the quantized weights.

The checkpoint enables it with a top-level ``abliteration_config`` block in
config.json (``direction``: hidden_size floats, ``lambda``), written by the
``muse-abliterate`` CLI.

The hooks project the norm output in place. ``lambda`` is folded into the one
direction buffer all hooks share (``u = sqrt(lam) v``, so ``x - (u . x) u``). It
is read from device memory on every call rather than being a constant of the
traced model: a compiled-graph cache entry written for another ``lambda`` or
direction cannot go stale.
"""

from pathlib import Path

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from ._revision import source_hash
from .adapters import Adapter
from .direction import fold_lambda, unit_direction

logger = init_logger(f"vllm.{__name__}")


@triton.jit
def _ablate_kernel(
    x_ptr,
    direction_ptr,
    x_stride,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    direction = tl.load(direction_ptr + offs, mask=mask, other=0.0)
    out = x - tl.sum(x * direction) * direction
    tl.store(
        x_ptr + row * x_stride + offs, out.to(x_ptr.dtype.element_ty), mask=mask
    )


@torch.library.custom_op("muse_abliterated::ablate", mutates_args=("x",))
def _ablate_op(x: torch.Tensor, direction: torch.Tensor) -> None:
    """The in-place projection as one opaque op. Dynamo would otherwise trace the
    Triton launch into every decoder layer's graph as a higher-order op that
    carries a call-site counter (``constant_args_idx``), so no two layers compile
    to the same code and vLLM's piecewise backend cannot share one compiled
    artifact between them (53 instead of 5, several times the compile time).
    As an op every layer's graph reads the same."""
    rows = x.view(-1, x.shape[-1])
    _ablate_kernel[(rows.shape[0],)](
        rows,
        direction,
        rows.stride(0),
        N=rows.shape[1],
        BLOCK=triton.next_power_of_2(rows.shape[1]),
    )


@_ablate_op.register_fake
def _(x: torch.Tensor, direction: torch.Tensor) -> None:
    return None


def ablate_(x: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """``x -= (u . x) u`` along the last dim in fp32, in place; ``u`` is
    ``direction``, a contiguous 1-D float32 tensor on ``x``'s device. ``x`` must be
    viewable as 2-D rows with a dense last dim (a contiguous tensor, or a 2-D view
    with a row stride) that do not overlap."""
    if (
        direction.dim() != 1
        or direction.dtype != torch.float32
        or not direction.is_contiguous()
        or direction.device != x.device
    ):
        raise ValueError(
            "Abliteration direction must be a contiguous 1-D float32 tensor on the "
            f"device of x, got {direction.dtype} {tuple(direction.shape)} stride "
            f"{direction.stride()} on {direction.device} (x is on {x.device})"
        )
    if x.dim() == 0 or x.shape[-1] != direction.numel():
        raise ValueError(
            f"Abliteration needs full hidden rows ({direction.numel()}), got "
            f"{tuple(x.shape)}"
        )
    rows = x.view(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        raise ValueError("In-place abliteration needs unit-stride rows")
    # The stride comparison first: it is statically false for contiguous rows, so
    # dynamo never has to decide ``rows.shape[0] > 1`` for an unbacked row count.
    if rows.stride(0) < rows.shape[1] and rows.shape[0] > 1:
        raise ValueError(
            f"In-place abliteration needs rows that do not overlap, got row stride "
            f"{rows.stride(0)} for rows of {rows.shape[1]}"
        )
    _ablate_op(x, direction)
    return x


def _hook(owner: nn.Module):
    """Forward hook for a module whose output is added to the residual.

    The output is the hooked module's own fresh tensor and nothing else reads
    the unprojected value, so projecting it in place is safe. A module that
    stops returning a bare tensor (vLLM changed the call) is an error, not a
    skipped site: a skipped site leaves the refusal direction in the residual.
    """

    def hook(module: nn.Module, args, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"abliteration hook on {type(module).__name__} expects a tensor "
                f"output, got {type(output).__name__}; this vLLM version is not "
                "supported"
            )
        ablate_(output, owner.ablit_direction)

    return hook


def _parse(config: dict, hidden_size: int) -> torch.Tensor:
    """The shared direction buffer ``sqrt(lam) * v`` (fp32, CPU). Built on the CPU
    whatever device context the model is being constructed under: the checks read
    values back (``.item()``), which a meta tensor cannot give."""
    if not isinstance(config, dict):
        raise ValueError(f"abliteration_config must be an object, got {type(config).__name__}")
    try:
        lam, direction = config["lambda"], config["direction"]
    except KeyError as missing:
        raise ValueError(f"abliteration_config has no {missing.args[0]!r}") from None
    with torch.device("cpu"):
        return fold_lambda(unit_direction(direction, hidden_size), lam)


CACHE_KEY = "muse_abliterated"


# Part of the compile cache key. vLLM does not see forward hooks in its own cache
# key, so a graph compiled by an older version of this plugin (another kernel,
# another set of hooked writes) must not be loaded by a newer one: the key moves
# with the plugin's sources, with nothing to remember to bump.
HOOK_REVISION = source_hash(Path(__file__).parent)


def key_compile_cache(vllm_config, hf_config) -> None:
    """Give the abliterated graph its own torch.compile cache entries.

    vLLM keys compiled graphs on its config and on the model's forward, not on
    forward hooks. The hooked and the plain graph of one checkpoint would
    otherwise share an entry: switching ``MUSE_ABLITERATED`` on or off would
    load the other's graph (a crash, or a silently unprojected model). The key
    goes into ``additional_config``, which vLLM hashes, and is set before the
    model is built because the hash is read on its first forward. ``lambda``
    and the direction need no key; they live in the buffer the hooks read.
    """
    if getattr(hf_config, "abliteration_config", None) is None:
        return
    extra = vllm_config.additional_config
    if not isinstance(extra, dict):
        raise RuntimeError(
            "abliteration needs additional_config to be a dict to key the "
            f"compile cache, got {type(extra).__name__}"
        )
    vllm_config.additional_config = {**extra, CACHE_KEY: HOOK_REVISION}


def _local_layer_count(instances, text_config, vllm_config) -> int:
    """Decoder layers this process holds: all of them, or this pipeline stage's."""
    pp_size = (
        1 if vllm_config is None else vllm_config.parallel_config.pipeline_parallel_size
    )
    if pp_size == 1:
        return text_config.num_hidden_layers
    spans = {
        module.end_layer - module.start_layer
        for modules in instances.values()
        for module in modules
        if isinstance(getattr(module, "start_layer", None), int)
        and isinstance(getattr(module, "end_layer", None), int)
    }
    if len(spans) != 1:
        raise RuntimeError(
            "abliteration cannot tell which layers this pipeline stage holds; "
            "this vLLM version is not supported"
        )
    return spans.pop()


def attach_abliteration(
    model: nn.Module, hf_config, adapter: Adapter, vllm_config=None
) -> None:
    config = getattr(hf_config, "abliteration_config", None)
    if config is None:
        return
    text_config = getattr(hf_config, "text_config", hf_config)
    direction = _parse(config, text_config.hidden_size)
    device = torch.get_default_device()
    if device.type == "meta":
        # Loaders that build on meta and fill in the weights later (vLLM's weight
        # cache) would leave this non-persistent buffer to be allocated empty.
        raise RuntimeError(
            "abliteration cannot be attached while the model is built on the meta "
            "device: its direction is not in the checkpoint's weights"
        )
    model.register_buffer("ablit_direction", direction.to(device), persistent=False)

    kinds = {**adapter.writers, **adapter.optional_writers}
    instances: dict[str, list[nn.Module]] = {kind: [] for kind in kinds}
    for _, module in model.named_modules():
        # The served top-level class subclasses vLLM's, so match along the MRO.
        for cls in type(module).__mro__:
            if cls.__name__ in instances:
                instances[cls.__name__].append(module)

    # A pipeline stage may hold no decoder layer at all (VLLM_PP_LAYER_PARTITION
    # such as 0,52); what it holds is what vLLM's make_layers gave it.
    expected = _local_layer_count(instances, text_config, vllm_config)
    layers = len(instances[adapter.layer_class])
    if layers != expected:
        raise RuntimeError(
            f"abliteration found {layers} {adapter.layer_class} but this process "
            f"holds {expected} of {text_config.num_hidden_layers}; this vLLM "
            "version is not supported"
        )
    # A missing writer leaves the direction in the residual stream and the
    # output silently wrong, on every pipeline rank alike.
    sites = 0
    for kind, modules in instances.items():
        optional = kind in adapter.optional_writers
        if not modules and not (
            optional or (kind == adapter.layer_class and expected == 0)
        ):
            raise RuntimeError(
                f"{type(model).__name__} has an abliteration_config but no {kind} "
                "was found; this vLLM version is not supported"
            )
        for module in modules:
            for attr in kinds[kind]:
                target = getattr(module, attr, None)
                if target is None and optional:
                    continue  # e.g. a text-only checkpoint has no perception norm
                if target is None or type(target).__name__ == "PPMissingLayer":
                    raise RuntimeError(
                        f"abliteration cannot hook {kind}.{attr}: it is missing; "
                        "this vLLM version is not supported"
                    )
                target.register_forward_hook(_hook(model))
                sites += 1

    logger.info(
        "Abliteration on %s: lambda %.4g, %d residual writes in %d layers",
        type(model).__name__,
        float(config["lambda"]),
        sites,
        layers,
    )
