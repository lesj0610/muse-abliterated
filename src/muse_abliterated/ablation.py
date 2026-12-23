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

import functools
import inspect
from pathlib import Path

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from ._revision import source_hash
from .adapters import Adapter
from .direction import fold_lambda, unit_direction

logger = init_logger(f"vllm.{__name__}")


class STATS:
    """Residual writes projected by this process, counted where the op runs (so
    in eager, under a compiled graph, and during graph capture, but not on a
    CUDA graph replay). ``writes`` is every write, ``embedding_writes`` the
    embedding norm's (also in ``writes``). ``attach_abliteration`` reads them
    around the first forward and the first embedding of token ids to check that
    the expected number of writes was projected. The counters belong to the process, not to a model: two
    abliterated models served by one process would share them."""

    writes = 0
    embedding_writes = 0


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
def _ablate_op(
    x: torch.Tensor, direction: torch.Tensor, embedding: bool = False
) -> None:
    """The in-place projection as one opaque op. Dynamo would otherwise trace the
    Triton launch into every decoder layer's graph as a higher-order op that
    carries a call-site counter (``constant_args_idx``), so no two layers compile
    to the same code and vLLM's piecewise backend cannot share one compiled
    artifact between them (53 instead of 5, several times the compile time).
    As an op every layer's graph reads the same."""
    STATS.writes += 1
    STATS.embedding_writes += embedding
    rows = x.view(-1, x.shape[-1])
    _ablate_kernel[(rows.shape[0],)](
        rows,
        direction,
        rows.stride(0),
        N=rows.shape[1],
        BLOCK=triton.next_power_of_2(rows.shape[1]),
    )


@_ablate_op.register_fake
def _(x: torch.Tensor, direction: torch.Tensor, embedding: bool = False) -> None:
    return None


def ablate_(
    x: torch.Tensor, direction: torch.Tensor, embedding: bool = False
) -> torch.Tensor:
    """``x -= (u . x) u`` along the last dim in fp32, in place; ``u`` is
    ``direction``, a contiguous 1-D float32 tensor on ``x``'s device. ``x`` must be
    viewable as 2-D rows with a dense last dim (a contiguous tensor, or a 2-D view
    with a row stride) that do not overlap. ``embedding`` marks the embedding
    norm's write for ``STATS``."""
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
    _ablate_op(x, direction, embedding)
    return x


def _hook(owner: nn.Module, embedding: bool = False):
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
        ablate_(output, owner.ablit_direction, embedding)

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


def _use_fusion(model: nn.Module, adapter: Adapter, instances) -> bool:
    """Whether the decoder layers' ``forward`` is replaced by the fused one.

    vLLM's own fused path skips the post-norm modules, so hooks on them would
    never run. The fused path is replaced when the replacement is known to
    match vLLM's code; with any other vLLM it is switched off and the layers
    call the modules (hooks) instead. Both project the same writes.
    """
    texts = instances.get(adapter.text_model_class, [])
    layers = instances.get(adapter.layer_class, [])
    if adapter.fuse_flag is None or len(texts) != 1 or not layers:
        return False
    text = texts[0]
    flag = getattr(text, adapter.fuse_flag, None)
    if not flag:
        # No such flag: the layers always call the norms. False: they do now.
        return False
    from . import fusion

    why = fusion.supported(type(layers[0]), type(text))
    if why is None:
        fusion.install(model, layers)
        return True
    setattr(text, adapter.fuse_flag, False)
    logger.warning(
        "Abliteration is using forward hooks and vLLM's unfused decoder layers: "
        "%s. The first-forward check still counts the decoder-layer writes, "
        "but this is slower than the fused kernel; update muse-abliterated.",
        why,
    )
    return False


def _project_embeddings(embeddings, direction: torch.Tensor) -> int:
    """Project multimodal embeddings (a tensor or a sequence of them) in place;
    returns how many non-empty tensors were projected."""
    if isinstance(embeddings, torch.Tensor):
        if not embeddings.numel():
            return 0
        ablate_(embeddings, direction)
        return 1
    if isinstance(embeddings, (list, tuple)):
        return sum(_project_embeddings(item, direction) for item in embeddings)
    raise TypeError(
        "abliteration expects multimodal embeddings to be tensors, got "
        f"{type(embeddings).__name__}; this vLLM version is not supported"
    )


def _wrap_vision(module: nn.Module, owner: nn.Module, name: str) -> None:
    """Project what ``module.<name>`` returns: with no norm module to hook, the
    vision features reach the residual through the returned embeddings."""
    base = getattr(module, name, None)
    if not callable(base):
        raise RuntimeError(
            f"{type(module).__name__} has a vision tower but no {name}() to "
            "project its output; this vLLM version is not supported"
        )

    first = [True]

    @functools.wraps(base)
    def embed(*args, **kwargs):
        out = base(*args, **kwargs)
        projected = _project_embeddings(out, owner.ablit_direction)
        if projected and first[0]:
            # Proves vLLM's runner reaches the wrapper (a bypassed one never logs)
            # with features that were really projected. Not proof of an image
            # request: vLLM's startup memory profile embeds dummy multimodal
            # items, which is usually where this fires.
            first[0] = False
            logger.info(
                "Abliteration check: projected the first vision embeddings "
                "(usually the dummy items of vLLM's startup memory profile)"
            )
        return out

    setattr(module, name, embed)


def _check_token_embeddings(text_model: nn.Module, name: str) -> None:
    """Check that the first embedding of token ids is projected once, then step aside.

    vLLM's runner embeds multimodal prompts itself, before the forward, so the
    embedding norm's write is outside the window ``_guard`` counts. This counts
    it where it happens: one projected write per call. vLLM turning the norm
    into a plain function call would skip its hook and leave the refusal
    direction in every token embedding. Under dynamo (a text-only model that
    embeds inside the compiled forward) the call is traced, not counted; the
    forward guard then expects that write inside the forward (see ``_guard``).
    """
    base = getattr(text_model, name, None)
    if not callable(base):
        raise RuntimeError(
            f"{type(text_model).__name__} has no {name}() to check the embedding "
            "write with; this vLLM version is not supported"
        )
    checked = [False]

    @functools.wraps(base)
    def embed_input_ids(*args, **kwargs):
        if checked[0] or torch.compiler.is_compiling():
            return base(*args, **kwargs)
        before = STATS.embedding_writes
        out = base(*args, **kwargs)
        seen = STATS.embedding_writes - before
        if seen != 1:
            # Stays armed, like the forward guard.
            raise RuntimeError(
                f"abliteration projected {seen} embedding writes when "
                f"{type(text_model).__name__}.{name} embedded token ids, expected "
                "1: the embedding norm's output is not reached; this vLLM version "
                "is not supported"
            )
        checked[0] = True
        logger.info("Abliteration check: the first token embeddings were projected")
        return out

    setattr(text_model, name, embed_input_ids)


def _guard(model: nn.Module, layers: int) -> None:
    """Check the first forward's count of projected writes, then step aside.

    A write that is skipped (vLLM routed it around the hooked module, or around
    the replaced layer) leaves the refusal direction in the residual and the
    output silently wrong. The writes are counted where the ops run, so the
    count is the same for hooks and for the fused kernel: exactly two per layer
    this process holds. The embedding norm's write is expected inside the forward
    only when the forward embeds the token ids itself (no ``inputs_embeds``, no
    ``intermediate_tensors`` from an earlier pipeline stage): then exactly one,
    which is also the check for a model that embeds inside a compiled forward,
    where ``_check_token_embeddings`` only sees a traced call. Otherwise none;
    the runner embeds outside the forward and ``_check_token_embeddings`` counts
    that call. What is checked is the count over the whole call: a write that is
    missing and another of the same kind that runs twice would cancel, which no
    layer of vLLM's does.
    """
    expected = 2 * layers
    signature = inspect.signature(model.forward)
    if "inputs_embeds" not in signature.parameters:
        raise RuntimeError(
            f"{type(model).__name__}.forward has no inputs_embeds argument, so the "
            "embedding write of a forward cannot be told from one outside it; "
            "this vLLM version is not supported"
        )
    start = [0, 0]
    embeds_here = [False]
    handles = []

    def before(module, args, kwargs):
        given = signature.bind_partial(*args, **kwargs).arguments
        embeds_here[0] = (
            given.get("inputs_embeds") is None
            and given.get("intermediate_tensors") is None
        )
        start[:] = [STATS.writes, STATS.embedding_writes]

    def after(module, args, output):
        embedding = STATS.embedding_writes - start[1]
        seen = STATS.writes - start[0] - embedding
        # Stays armed on a failure: a forward that went on after this would be
        # unprojected.
        if seen != expected:
            raise RuntimeError(
                f"abliteration projected {seen} decoder-layer residual writes in a "
                f"forward of {type(module).__name__}, expected {expected} "
                f"({layers} layers): some write is not reached; this vLLM version "
                "is not supported"
            )
        if embedding != int(embeds_here[0]):
            raise RuntimeError(
                f"abliteration projected {embedding} embedding writes in a forward "
                f"of {type(module).__name__} that "
                f"{'embeds the token ids itself' if embeds_here[0] else 'is given its embeddings'}"
                f", expected {int(embeds_here[0])}: the embedding norm's output is "
                "not reached; this vLLM version is not supported"
            )
        for handle in handles:
            handle.remove()
        logger.info(
            "Abliteration check: %d decoder-layer residual writes projected in "
            "the first forward (%d embedding writes in it)",
            seen,
            embedding,
        )

    handles.append(model.register_forward_pre_hook(before, with_kwargs=True))
    handles.append(model.register_forward_hook(after))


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
    fused = _use_fusion(model, adapter, instances)
    # A missing writer leaves the direction in the residual stream and the
    # output silently wrong, on every pipeline rank alike.
    sites = 0
    unhooked = []  # owners of an optional writer they do not have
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
                    unhooked.append(module)  # e.g. no perception norm module
                    continue
                if target is None or type(target).__name__ == "PPMissingLayer":
                    raise RuntimeError(
                        f"abliteration cannot hook {kind}.{attr}: it is missing; "
                        "this vLLM version is not supported"
                    )
                if not (fused and kind == adapter.layer_class):
                    # The fused layer projects these inside its own forward.
                    target.register_forward_hook(
                        _hook(model, embedding=kind == adapter.text_model_class)
                    )
                sites += 1
    # The vision features of a checkpoint that has a tower: through the norm
    # module when there is one, else through what the model returns.
    for module in dict.fromkeys(unhooked):
        if getattr(module, adapter.vision_tower, None) is not None:
            _wrap_vision(module, model, adapter.vision_embed)
            sites += 1

    if adapter.embed_method:
        for text in instances.get(adapter.text_model_class, []):
            _check_token_embeddings(text, adapter.embed_method)
    _guard(model, layers)
    logger.info(
        "Abliteration on %s: lambda %.4g, %d residual writes in %d layers (%s)",
        type(model).__name__,
        float(config["lambda"]),
        sites,
        layers,
        "fused decoder kernel" if fused else "forward hooks",
    )
