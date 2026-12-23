# SPDX-License-Identifier: Apache-2.0
"""Projection inside vLLM's fused decoder layer.

Since vLLM #76086 the Muse-Glimmer decoder does not call the post-norm modules
on CUDA with bf16: each layer runs ``fused_sandwich_norm`` (post-norm, residual
add and the next pre-norm in one kernel) with the norms' weights, so a forward
hook on the module never fires. This module runs the same kernel with the
projection in it: ``p = post_norm(x)``, ``p -= (u . p) u``, ``r += p``, then the
next norm, all in registers. The projection is exactly the one the hooks apply
(``ablation.ablate_``) but costs no extra launch and no extra pass over HBM.

The layer's ``forward`` is replaced on the abliterated instances only, by a copy
of vLLM's with the fused call swapped. A copy can drift from the original, so it
is installed only for the exact source it was written against (``KNOWN``); any
other vLLM keeps vLLM's own fused path switched off and gets the hook path, which
is slower than the fused kernel; ablation.py reports which one is in use and
checks that every write is projected.
"""

import hashlib
import inspect
import io
import tokenize
import types

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .ablation import STATS, ablate_

# Fingerprints of what the replacement below copies: the decoder layer forward,
# the text model forward, ``fused_sandwich_norm`` and the Triton kernel behind it
# (the kernel is where the norm's ``1 + weight`` gain, the epsilon and the fp32
# rounding points are fixed). Add the new one after re-checking the replacement
# against the new source; tests/test_fusion.py fails until then.
KNOWN = frozenset(
    {
        "b4c8dde6bddb5700c452bb581251dc73cb8230a1885b505a4a3289fb4fee6957",
    }
)

MAX_WIDTH = 8192  # the widest row one program of the kernel holds
# Same as vLLM's kernel, so the row reductions add in the same order as there
# (the output is still not bit for bit vLLM's with a zero direction: the
# projection splits vLLM's single fma, see tests/test_fusion.py). In a CUDA
# graph on 1..64 rows 4 warps cost 0.3 to 0.4 us more per launch than 8, and
# from 256 rows up 4 is the fastest of 2..32 or tied for it (2 warps at 256
# rows) except at 1024 rows (16 warps 5 % faster).
NUM_WARPS = 4


def fingerprint(*functions) -> str:
    """Hash of the code of ``functions`` that ignores comments, blank lines and
    layout (a docstring counts), so a reformat upstream is not a change."""
    digest = hashlib.sha256()
    for function in functions:
        source = inspect.getsource(function)
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.INDENT:
                text = "<I>"
            elif token.type == tokenize.DEDENT:
                text = "<D>"
            elif token.type in (
                tokenize.NAME,
                tokenize.OP,
                tokenize.NUMBER,
                tokenize.STRING,
            ):
                text = token.string
            else:
                continue
            digest.update(text.encode())
            digest.update(b"\0")
        digest.update(b"\1")
    return digest.hexdigest()


@triton.jit
def _ablate_sandwich_norm_kernel(
    X,
    Residual,
    Post,
    Pre,
    U,
    Y,
    ResidualOut,
    x_stride,
    residual_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    # vLLM's _sandwich_norm_kernel with the projection between the post-norm
    # and the residual add; everything stays fp32 until the two stores.
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    row = tl.program_id(0).to(tl.int64)
    idx = row * WIDTH + col
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * x_stride + col, mask, other=0.0).to(tl.float32)
    post = tl.load(Post + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + POST_EPS)
    p = x * scale * post
    u = tl.load(U + col, mask, other=0.0)
    p = p - tl.sum(p * u, 0) * u
    r = tl.load(Residual + row * residual_stride + col, mask, other=0.0).to(tl.float32)
    value = p + r
    tl.store(ResidualOut + idx, value, mask)
    pre = tl.load(Pre + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + PRE_EPS)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Y + idx, value * scale * pre, mask)


@torch.library.custom_op("muse_abliterated::sandwich_norm", mutates_args=())
def _sandwich_norm_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    direction: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(pre_norm(r'), r')`` for ``r' = residual + project(post_norm(x))``.
    A pure function of its inputs (no mutation), and opaque to dynamo for the
    same reason ``muse_abliterated::ablate`` is."""
    STATS.writes += 1
    rows, width = x.shape
    y = x.new_empty((rows, width))
    out = torch.empty_like(y)
    if rows:
        _ablate_sandwich_norm_kernel[(rows,)](
            x,
            residual,
            post_weight,
            pre_weight,
            direction,
            y,
            out,
            x.stride(0),
            residual.stride(0),
            width,
            triton.next_power_of_2(width),
            post_eps,
            pre_eps,
            num_warps=NUM_WARPS,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return y, out


@_sandwich_norm_op.register_fake
def _(x, residual, post_weight, pre_weight, direction, post_eps, pre_eps):
    return torch.empty_like(x), torch.empty_like(x)


def fused_ablate_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    direction: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's ``fused_sandwich_norm`` with ``direction`` (fp32, ``sqrt(lam) v``)
    projected out of the post-norm output. Returns ``(normalized, residual)``."""
    width = x.shape[-1]
    if (
        x.dim() != 2
        or x.shape != residual.shape
        or not 0 < width <= MAX_WIDTH
        or x.stride(-1) != 1
        or residual.stride(-1) != 1
        or post_weight.shape != (width,)
        or pre_weight.shape != (width,)
        or post_weight.stride(0) != 1
        or pre_weight.stride(0) != 1
        or direction.shape != (width,)
        or direction.dtype != torch.float32
        or not direction.is_contiguous()
        or direction.device != x.device
    ):
        raise ValueError(
            "abliterated sandwich norm needs 2-D rows of at most "
            f"{MAX_WIDTH} with unit stride and an fp32 direction of the same "
            f"width, got x {tuple(x.shape)} {x.stride()} and direction "
            f"{direction.dtype} {tuple(direction.shape)}"
        )
    return _sandwich_norm_op(
        x, residual, post_weight, pre_weight, direction, post_eps, pre_eps
    )


def layer_forward(owner: torch.nn.Module):
    """The decoder layer's ``forward`` with the projection in it.

    ``owner`` is the served model; it holds the direction buffer. A statement
    for statement copy of vLLM's ``MuseGlimmerDecoderLayer.forward`` where the
    fused kernel and every post-norm call is followed by the projection.
    """

    def forward(
        self,
        positions,
        hidden_states,
        residual,
        *,
        normalized_input=None,
        next_input_norm=None,
    ):
        direction = owner.ablit_direction
        fuse = normalized_input is not None or next_input_norm is not None
        residual = hidden_states
        if normalized_input is None:
            normalized_input = self.input_layernorm(hidden_states)
        x = self.self_attn(positions=positions, hidden_states=normalized_input)
        post = self.post_attention_layernorm
        pre = self.pre_feedforward_layernorm
        if fuse:
            x, residual = fused_ablate_sandwich_norm(
                x,
                residual,
                post.weight,
                pre.weight,
                direction,
                post.variance_epsilon,
                pre.variance_epsilon,
            )
        else:
            residual = residual + ablate_(post(x), direction)
            x = pre(residual)

        x = self.mlp(x)
        post = self.post_feedforward_layernorm
        if next_input_norm is not None:
            normalized, hidden_states = fused_ablate_sandwich_norm(
                x,
                residual,
                post.weight,
                next_input_norm.weight,
                direction,
                post.variance_epsilon,
                next_input_norm.variance_epsilon,
            )
            return hidden_states, normalized
        return residual + ablate_(post(x), direction), residual

    return forward


def copied_functions(layer_cls: type, text_model_cls: type) -> tuple:
    """What the replacement copies from vLLM, as the layer reaches it: the two
    forwards, the ``fused_sandwich_norm`` the layer calls and that function's
    Triton kernel. Raises ``KeyError`` or ``AttributeError`` when the layer no
    longer calls them by those names."""
    layer = layer_cls.forward
    fused = layer.__globals__["fused_sandwich_norm"]
    kernel = fused.__globals__["_sandwich_norm_kernel"].fn
    return layer, text_model_cls.forward, fused, kernel


def supported(layer_cls: type, text_model_cls: type) -> str | None:
    """None when the replacement fits this vLLM, else why it does not."""
    if not current_platform.is_cuda():
        return "the fused kernel is only validated on CUDA"
    try:
        seen = fingerprint(*copied_functions(layer_cls, text_model_cls))
    except (OSError, TypeError, KeyError, AttributeError, tokenize.TokenError) as e:
        return f"cannot read vLLM's decoder source ({type(e).__name__}: {e})"
    if seen not in KNOWN:
        return f"vLLM's decoder differs from the one tested (fingerprint {seen[:12]})"
    return None


def install(owner: torch.nn.Module, layers: list[torch.nn.Module]) -> None:
    """Swap the ``forward`` of every decoder layer of ``owner``."""
    forward = layer_forward(owner)
    for layer in layers:
        layer.forward = types.MethodType(forward, layer)
