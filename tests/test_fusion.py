# SPDX-License-Identifier: Apache-2.0
"""The projection inside vLLM's fused decoder layer (vLLM >= #76086)."""

import dataclasses
import importlib.util
import math
import textwrap
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")
glimmer = pytest.importorskip("vllm.models.muse_glimmer.common.model")
kernels = pytest.importorskip("vllm.models.muse_glimmer.common.kernels")

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm  # noqa: E402

from muse_abliterated import ablation, fusion  # noqa: E402
from muse_abliterated.ablation import STATS, attach_abliteration  # noqa: E402
from muse_abliterated.adapters import MUSE_GLIMMER  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HIDDEN = 256
POST_EPS, PRE_EPS = 1e-8, 1e-6


def _unit(width=HIDDEN):
    v = torch.randn(width, device="cuda")
    return v / v.norm()


# --- the fingerprint -------------------------------------------------------


def _load(tmp_path, name, source):
    path = tmp_path / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.f



def test_the_installed_vllm_is_one_the_replacement_was_written_for():
    why = fusion.supported(glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel)
    assert why is None, (
        f"{why}: re-check fusion.layer_forward against vLLM's "
        "MuseGlimmerDecoderLayer.forward, then add the new fingerprint to KNOWN"
    )


def test_the_fingerprint_covers_the_kernel_and_the_call_to_it():
    layer, text, fused, kernel = fusion.copied_functions(
        glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel
    )
    assert layer is glimmer.MuseGlimmerDecoderLayer.forward
    assert text is glimmer.MuseGlimmerModel.forward
    assert fused is kernels.fused_sandwich_norm
    assert kernel is kernels._sandwich_norm_kernel.fn
    assert fusion.fingerprint(layer, text, fused, kernel) in fusion.KNOWN


def test_a_changed_kernel_is_not_replaced(monkeypatch, tmp_path):
    """The kernel fixes the norm's ``1 + weight`` gain, the epsilon and where fp32
    rounds; the layer and text model sources alone would not show a change."""
    other = _load(tmp_path, "k", "def f(x):\n    return x * 2\n")
    monkeypatch.setattr(kernels, "_sandwich_norm_kernel", SimpleNamespace(fn=other))
    why = fusion.supported(glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel)
    assert "differs from the one tested" in why


def test_a_changed_fused_call_is_not_replaced(monkeypatch, tmp_path):
    other = _load(tmp_path, "c", "def f(x):\n    return x\n")
    # Still reaches the same kernel, so only its own source is what differs.
    other.__globals__["_sandwich_norm_kernel"] = kernels._sandwich_norm_kernel
    monkeypatch.setattr(glimmer, "fused_sandwich_norm", other)
    why = fusion.supported(glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel)
    assert "differs from the one tested" in why


def test_a_layer_that_no_longer_calls_the_fused_norm_is_not_replaced(monkeypatch):
    monkeypatch.delattr(glimmer, "fused_sandwich_norm")
    why = fusion.supported(glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel)
    assert "cannot read" in why and "fused_sandwich_norm" in why


def test_fingerprint_ignores_comments_blank_lines_and_layout(tmp_path):
    a = _load(
        tmp_path,
        "a",
        """
        def f(x, y):
            # the sum
            z = x + y

            return z
        """,
    )
    b = _load(
        tmp_path,
        "b",
        """
        def f(x,
              y):
            z = x +\
                y  # same code, other layout


            return z
        """,
    )
    assert fusion.fingerprint(a) == fusion.fingerprint(b)


@pytest.mark.parametrize("body", ["z = x - y", "z = x + y + 1", "z = y + x"])
def test_fingerprint_follows_the_code(tmp_path, body):
    a = _load(tmp_path, "a", "def f(x, y):\n    z = x + y\n    return z\n")
    b = _load(tmp_path, "b", f"def f(x, y):\n    {body}\n    return z\n")
    assert fusion.fingerprint(a) != fusion.fingerprint(b)


def test_fingerprint_covers_every_function_given(tmp_path):
    f = _load(tmp_path, "a", "def f(x):\n    return x\n")
    g = _load(tmp_path, "b", "def f(x):\n    return -x\n")
    assert fusion.fingerprint(f, g) != fusion.fingerprint(f)
    assert fusion.fingerprint(f, g) != fusion.fingerprint(g, f)


def test_a_decoder_that_differs_is_not_replaced(monkeypatch):
    monkeypatch.setattr(fusion, "KNOWN", frozenset())
    why = fusion.supported(glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel)
    assert "differs from the one tested" in why


def test_unreadable_source_is_not_replaced():
    why = fusion.supported(SimpleNamespace(forward=len), SimpleNamespace(forward=len))
    assert "cannot read" in why


def test_other_platforms_are_not_replaced(monkeypatch):
    monkeypatch.setattr(
        fusion, "current_platform", SimpleNamespace(is_cuda=lambda: False)
    )
    assert "CUDA" in fusion.supported(
        glimmer.MuseGlimmerDecoderLayer, glimmer.MuseGlimmerModel
    )


# --- the kernel ------------------------------------------------------------


def _rows(rows, width, extra=0, seed=0):
    """x with a row stride wider than the row, a contiguous residual and the norm
    weights, as bf16 tensors on the GPU."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)

    x = rand(rows, width + extra)[:, :width]
    return x, rand(rows, width), rand(width) * 0.3, rand(width) * 0.3


def _equal_but_for_a_rounding(got, want, fraction=1e-3):
    """``got`` is ``want`` except for a rounding. The two kernels differ in fp32
    contraction only: vLLM's computes ``x * scale * post + r`` as one fma, ours has
    the projection between the multiply and the add. Measured on an A100 (50 seeds
    for the kernel, 40 draws of the layer's weights): in one output tensor at most
    1 element of 480 (width 96) and 3 of 33280 (width 6656) differ, and 1 of 1792
    in a decoder layer's output.

    So at most ``max(2, fraction * numel)`` elements differ, and by no more than
    one bf16 step of the row's largest magnitude. Not a step of the element: when
    the sum cancels, the other kernel's result is more than one step of its own
    size away (seen: 0.0084 of the element, against 2**-7 = 0.0078 for one step)."""
    got, want = got.float(), want.float()
    differs = got != want
    allowed = max(2, math.ceil(fraction * got.numel()))
    assert int(differs.sum()) <= allowed, (int(differs.sum()), allowed)
    scale = torch.maximum(got.abs(), want.abs()).amax(dim=-1, keepdim=True)
    step = (2.0**-7 * scale).expand_as(got)
    assert bool((got - want).abs()[differs].le(step[differs]).all())


@pytest.mark.parametrize("width", [96, 6656])
@pytest.mark.parametrize("extra", [0, 64])
def test_a_zero_direction_is_vllms_kernel_up_to_a_rounding(width, extra):
    x, r, post, pre = _rows(5, width, extra)
    expect = kernels.fused_sandwich_norm(x, r, post, pre, POST_EPS, PRE_EPS)
    got = fusion.fused_ablate_sandwich_norm(
        x, r, post, pre, torch.zeros(width, device="cuda"), POST_EPS, PRE_EPS
    )
    for a, b in zip(got, expect):
        _equal_but_for_a_rounding(a, b)
    # and no worse than vLLM's against fp32
    ref_y, ref_out, _ = _fp32_sandwich_norm(
        x, r, post, pre, torch.zeros(width, device="cuda")
    )
    for a, b, ref in ((got[0], expect[0], ref_y), (got[1], expect[1], ref_out)):
        assert (a.float() - ref).abs().mean() <= 1.01 * (b.float() - ref).abs().mean()


def _fp32_sandwich_norm(x, r, post, pre, u):
    x, r, u = x.float(), r.float(), u.float()
    p = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + POST_EPS) * (post.float() + 1)
    p = p - (p @ u)[:, None] * u
    value = r + p
    y = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + PRE_EPS)
    return y * (pre.float() + 1), value, p


@pytest.mark.parametrize("width", [96, 6656])
@pytest.mark.parametrize("lam", [1.0, 0.5, 1.5])
def test_the_projection_is_the_fp32_one_in_the_kernel(width, lam):
    torch.manual_seed(1)
    x, r, post, pre = _rows(5, width, extra=32, seed=1)
    v = _unit(width)
    u = v * lam**0.5
    y, out = fusion.fused_ablate_sandwich_norm(x, r, post, pre, u, POST_EPS, PRE_EPS)
    ref_y, ref_out, _ = _fp32_sandwich_norm(x, r, post, pre, u)

    torch.testing.assert_close(out, ref_out.bfloat16(), atol=0, rtol=1.6e-2)
    torch.testing.assert_close(y, ref_y.bfloat16(), atol=0, rtol=1.6e-2)
    # What was added to the residual has (1 - lam) of the direction left in it.
    p0 = _fp32_sandwich_norm(x, r, post, pre, torch.zeros_like(u))[2]
    added = out.float() - r.float()
    torch.testing.assert_close(
        added @ v,
        (1 - lam) * (p0 @ v),
        atol=0.02 * float(ref_out.abs().max()),
        rtol=0,
    )


def test_the_projection_changes_the_residual_by_the_direction_only():
    x, r, post, pre = _rows(4, HIDDEN)
    v = _unit()
    # A large part of the post-norm output lies along v, so what the projection
    # removes is well above the bf16 rounding of the two stores.
    x = (x.float() + 6 * HIDDEN**0.5 * v).bfloat16()
    zero = torch.zeros(HIDDEN, device="cuda")
    _, plain = fusion.fused_ablate_sandwich_norm(x, r, post, pre, zero, POST_EPS, PRE_EPS)
    _, proj = fusion.fused_ablate_sandwich_norm(x, r, post, pre, v, POST_EPS, PRE_EPS)
    delta = proj.float() - plain.float()
    along = (delta @ v)[:, None] * v
    assert (delta @ v).abs().min() > 10
    assert (delta - along).norm() < 0.05 * delta.norm()


@pytest.mark.parametrize(
    "make",
    [
        lambda x: dict(direction=torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda")),
        lambda x: dict(direction=torch.ones(2 * HIDDEN, device="cuda")[::2]),
        lambda x: dict(direction=torch.ones(HIDDEN + 1, device="cuda")),
        lambda x: dict(direction=torch.ones(HIDDEN)),
        lambda x: dict(x=x.t()),
        lambda x: dict(x=x[None]),
    ],
    ids=["bf16", "strided", "width", "cpu", "columns", "3-d"],
)
def test_an_input_the_kernel_would_misread_is_rejected(make):
    x, r, post, pre = _rows(3, HIDDEN)
    args = dict(
        x=x, residual=r, post_weight=post, pre_weight=pre,
        direction=torch.ones(HIDDEN, device="cuda"), post_eps=POST_EPS, pre_eps=PRE_EPS,
    )
    args.update(make(x))
    with pytest.raises(ValueError, match="abliterated sandwich norm needs"):
        fusion.fused_ablate_sandwich_norm(**args)


def test_a_row_wider_than_one_program_holds_is_rejected():
    width = fusion.MAX_WIDTH * 2
    x, r, post, pre = _rows(1, width)
    with pytest.raises(ValueError, match="at most"):
        fusion.fused_ablate_sandwich_norm(
            x, r, post, pre, torch.ones(width, device="cuda"), POST_EPS, PRE_EPS
        )


def test_no_rows_is_no_launch():
    x, r, post, pre = _rows(0, HIDDEN)
    before = STATS.writes
    y, out = fusion.fused_ablate_sandwich_norm(
        x, r, post, pre, torch.ones(HIDDEN, device="cuda"), POST_EPS, PRE_EPS
    )
    assert y.shape == out.shape == (0, HIDDEN)
    assert STATS.writes == before + 1


def test_the_op_traces_as_one_opaque_pure_node_and_runs_compiled():
    """No Triton launch in the graph (its call-site counter makes every layer's
    graph differ), no mutation, and the compiled result is the eager one."""
    layers = 3
    x, r, post, pre = _rows(6, HIDDEN)
    u = _unit()

    def run(x, r):
        for _ in range(layers):
            x, r = fusion.fused_ablate_sandwich_norm(
                x, r, post, pre, u, POST_EPS, PRE_EPS
            )
        return x, r

    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend=capture)(x, r)
    nodes = list(graphs[0].graph.nodes)
    assert not [n for n in nodes if "triton_kernel_wrapper" in str(n.target)]
    assert not [n for n in nodes if "constant_args_idx" in n.kwargs]
    ops = [n for n in nodes if "muse_abliterated.sandwich_norm" in str(n.target)]
    assert len(ops) == layers
    assert not [n for n in nodes if "auto_functionalized" in str(n.target)]

    torch._dynamo.reset()
    for got, want in zip(torch.compile(run, fullgraph=True)(x, r), run(x, r)):
        assert torch.equal(got, want)


# --- the replaced decoder layer --------------------------------------------


def _make(cls, *args, **kwargs):
    with set_current_vllm_config(VllmConfig()):
        return cls(*args, **kwargs)


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, positions, hidden_states):
        return self.proj(hidden_states)


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        return self.proj(x)


def _layer(seed):
    """vLLM's decoder layer class with small stand-ins for attention and MLP;
    ``forward`` is vLLM's own."""
    torch.manual_seed(seed)
    layer = glimmer.MuseGlimmerDecoderLayer.__new__(glimmer.MuseGlimmerDecoderLayer)
    nn.Module.__init__(layer)
    layer.self_attn, layer.mlp = _Attn(), _Mlp()
    for name, eps in (
        ("input_layernorm", PRE_EPS),
        ("post_attention_layernorm", POST_EPS),
        ("pre_feedforward_layernorm", PRE_EPS),
        ("post_feedforward_layernorm", POST_EPS),
    ):
        norm = _make(GemmaRMSNorm, HIDDEN, eps=eps)
        norm.weight.data.normal_(0, 0.3)
        setattr(layer, name, norm)
    return layer.cuda().bfloat16()


def _owner(direction):
    owner = nn.Module()
    owner.register_buffer("ablit_direction", direction, persistent=False)
    return owner


def _replaced(layer, direction):
    return types.MethodType(fusion.layer_forward(_owner(direction)), layer)


def _calls(layer, nxt):
    """The ways vLLM's text model calls a layer: first of a fused run, middle of
    one, last of one, and not fused at all (fp16 / ``fuse_across_layers`` off)."""
    h = torch.randn(7, HIDDEN, device="cuda", dtype=torch.bfloat16)
    normalized = layer.input_layernorm(h)
    return {
        "first": dict(next_input_norm=nxt.input_layernorm),
        "middle": dict(normalized_input=normalized, next_input_norm=nxt.input_layernorm),
        "last": dict(normalized_input=normalized),
        "unfused": dict(),
    }, h


@pytest.mark.parametrize("call", ["first", "middle", "last", "unfused"])
def test_the_replaced_layer_with_no_direction_is_vllms_layer_up_to_a_rounding(call):
    layer, nxt = _layer(0), _layer(1)
    kwargs, h = _calls(layer, nxt)
    kwargs = kwargs[call]
    zero = torch.zeros(HIDDEN, device="cuda")

    want = glimmer.MuseGlimmerDecoderLayer.forward(layer, None, h, None, **kwargs)
    got = _replaced(layer, zero)(None, h, None, **kwargs)

    assert len(got) == len(want) == 2
    for a, b in zip(got, want):
        if call == "unfused":
            # The norms are called as modules: nothing is fused, nothing differs.
            assert torch.equal(a, b)
            continue
        # The other three each run the fused post-attention norm (``last`` only
        # skips the one that prepares the next layer's input), so they differ by
        # the rounding of the fma. These layers' weights are fixed, so most runs
        # see no difference at all; over 40 draws of the weights the relative L2
        # was at most 8.6e-5 (first, middle) and 4.9e-7 (last). 1e-3 is a bound
        # with room, not a measurement.
        _equal_but_for_a_rounding(a, b)
        assert (a.float() - b.float()).norm() <= 1e-3 * b.float().norm()


@pytest.mark.parametrize("call", ["first", "middle", "last", "unfused"])
def test_the_replaced_layer_projects_what_it_writes(call):
    layer, nxt = _layer(0), _layer(1)
    kwargs, h = _calls(layer, nxt)
    kwargs = kwargs[call]
    v = _unit()
    zero = torch.zeros(HIDDEN, device="cuda")
    before = STATS.writes

    plain = _replaced(layer, zero)(None, h, None, **kwargs)
    mid = STATS.writes
    got = _replaced(layer, v)(None, h, None, **kwargs)

    assert STATS.writes - mid == mid - before == 2
    # The residual stream moved. (Where it moved to is the text model's test.)
    assert (got[0].float() - plain[0].float()).abs().max() > 0.01


def test_install_replaces_the_given_layers_only():
    a, b = _layer(0), _layer(1)
    fusion.install(_owner(_unit()), [a])
    assert "forward" in a.__dict__ and "forward" not in b.__dict__


# --- a whole text model ----------------------------------------------------


class MuseGlimmerForCausalLM(nn.Module):
    """The served top level (the adapter matches classes by name): vLLM's real
    text model and decoder layers under it, ``vision`` for a vision tower."""

    def __init__(self, model, vision=None, embed_multimodal=None):
        super().__init__()
        self.model = model
        self.vision_encoder = vision
        if embed_multimodal is not None:
            self.embed_multimodal = embed_multimodal

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        # vLLM's signature (MuseGlimmerForCausalLM.forward).
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)


@pytest.fixture
def one_rank(monkeypatch):
    rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(glimmer, "get_pp_group", lambda: rank)
    return rank


def _said(monkeypatch):
    """The abliteration log lines at info level, formatted."""
    said = []
    monkeypatch.setattr(
        ablation.logger, "info", lambda msg, *a, **k: said.append(msg % a)
    )
    return said


def _model(layers=3, fuse=True, **kwargs):
    torch.manual_seed(0)
    model = glimmer.MuseGlimmerModel.__new__(glimmer.MuseGlimmerModel)
    nn.Module.__init__(model)
    model.embed_tokens = nn.Embedding(64, HIDDEN)
    model.embed_norm = _make(RMSNorm, HIDDEN, eps=PRE_EPS, has_weight=False)
    model.fuse_across_layers = fuse
    model.start_layer, model.end_layer = 0, layers
    model.layers = nn.ModuleList(_layer(10 + i) for i in range(layers))
    model.norm = _make(RMSNorm, HIDDEN, eps=PRE_EPS)
    return MuseGlimmerForCausalLM(model.cuda().bfloat16(), **kwargs)


def _hf_config(layers, direction, lam=1.0):
    text = SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=layers)
    block = {"lambda": lam, "direction": direction.tolist()}
    return SimpleNamespace(abliteration_config=block, text_config=text)


def _attach(top, direction, layers, **kwargs):
    with torch.device("cuda"):
        attach_abliteration(top, _hf_config(layers, direction, **kwargs), MUSE_GLIMMER)


def _reference(top, ids, u, skip=()):
    """The same network in fp32 with ``p -= (u . p) u`` after every norm that
    writes the residual stream, but the sites in ``skip``. Sites are numbered in
    the order they run: the embedding norm, then two per layer."""
    site = iter(range(10**6))

    def project(p):
        k = next(site)
        return p if k in skip else p - (p @ u)[:, None] * u

    def gemma(x, norm):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon) * (
            1 + norm.weight.float()
        )

    model = top.model
    h = model.embed_tokens(ids).float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + PRE_EPS)
    h = project(h)
    for layer in model.layers:
        x = layer.self_attn(None, gemma(h, layer.input_layernorm).bfloat16()).float()
        r = h + project(gemma(x, layer.post_attention_layernorm))
        x = layer.mlp(gemma(r, layer.pre_feedforward_layernorm).bfloat16()).float()
        h = r + project(gemma(x, layer.post_feedforward_layernorm))
    return model.norm(h.bfloat16()).float()


def _error(a, b):
    return float((a.detach() - b.detach()).norm() / b.detach().norm())


def _check_every_write_is_projected(top, v, layers):
    ids = torch.randint(0, 64, (9,), device="cuda")
    u = v  # lambda 1
    before = STATS.writes
    out = top(ids, torch.arange(9, device="cuda")).float()
    assert STATS.writes - before == 2 * layers + 1

    got = _error(out, _reference(top, ids, u))
    missed = [
        _error(out, _reference(top, ids, u, skip={k})) for k in range(2 * layers + 1)
    ]
    # Leaving out any one of the writes would be a far bigger error than the
    # bf16 rounding of the kernels.
    assert got < 0.5 * min(missed), (got, missed)
    assert got < 0.05


def test_the_fused_text_model_projects_every_write(one_rank):
    layers = 3
    top = _model(layers)
    v = _unit()
    _attach(top, v, layers)

    assert all("forward" in layer.__dict__ for layer in top.model.layers)
    assert top.model.fuse_across_layers is True
    assert not any(
        layer.post_attention_layernorm._forward_hooks for layer in top.model.layers
    )
    _check_every_write_is_projected(top, v, layers)


def test_the_hooked_text_model_projects_every_write(one_rank, monkeypatch):
    """A vLLM whose decoder differs: fusion off, norms hooked, same result."""
    layers = 3
    monkeypatch.setattr(fusion, "KNOWN", frozenset())
    warnings = []
    monkeypatch.setattr(
        ablation.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a)
    )
    top = _model(layers)
    v = _unit()
    _attach(top, v, layers)

    assert top.model.fuse_across_layers is False
    assert not any("forward" in layer.__dict__ for layer in top.model.layers)
    assert all(
        layer.post_attention_layernorm._forward_hooks for layer in top.model.layers
    )
    assert len(warnings) == 1 and "forward hooks" in warnings[0]
    assert "differs from the one tested" in warnings[0]
    _check_every_write_is_projected(top, v, layers)


def test_fusion_off_in_vllm_needs_no_replacement(one_rank):
    layers = 2
    top = _model(layers, fuse=False)
    v = _unit()
    _attach(top, v, layers)

    assert not any("forward" in layer.__dict__ for layer in top.model.layers)
    _check_every_write_is_projected(top, v, layers)


def test_a_write_that_is_not_reached_fails_the_first_forward(one_rank):
    layers = 3
    top = _model(layers)
    _attach(top, _unit(), layers)
    del top.model.layers[1].forward  # vLLM's own fused call: unprojected writes
    ids = torch.randint(0, 64, (4,), device="cuda")
    positions = torch.arange(4, device="cuda")

    for _ in range(2):  # and it stays armed: no forward goes on unchecked
        with pytest.raises(
            RuntimeError,
            match=r"projected 4 decoder-layer residual writes .* expected 6 \(3 layers\)",
        ):
            top(ids, positions)


def test_an_extra_layer_write_is_not_hidden_by_the_embedding_path(one_rank):
    """The count is of decoder-layer writes alone, exactly two per layer. With the
    embedding write in the same total, a layer write that ran twice would pass
    wherever the caller passes embeddings (one write fewer)."""
    layers = 2
    top = _model(layers)
    v = _unit()
    _attach(top, v, layers)
    def write_again(module, args, out):
        ablation.ablate_(out[0], top.ablit_direction)  # returns None: output kept

    top.model.layers[1].register_forward_hook(write_again)
    embeds = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=r"projected 5 decoder-layer .* expected 4"):
        top(None, torch.arange(4, device="cuda"), inputs_embeds=embeds)


def test_the_guard_reports_the_embedding_writes_it_left_out(one_rank, monkeypatch):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    said = _said(monkeypatch)
    top(torch.randint(0, 64, (4,), device="cuda"), torch.arange(4, device="cuda"))
    assert any("4 decoder-layer residual writes" in m and "1 embedding writes" in m
               for m in said)


def test_an_embedding_norm_that_is_not_projected_fails_the_first_embedding(one_rank):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    top.model.embed_norm._forward_hooks.clear()  # vLLM called the norm's math itself
    ids = torch.randint(0, 64, (4,), device="cuda")
    for _ in range(2):  # stays armed
        with pytest.raises(RuntimeError, match="projected 0 embedding writes"):
            top.model.embed_input_ids(ids)


def test_the_first_token_embeddings_are_confirmed_once(one_rank, monkeypatch):
    top = _model(2)
    _attach(top, _unit(), 2)
    said = _said(monkeypatch)
    ids = torch.randint(0, 64, (4,), device="cuda")
    before = STATS.embedding_writes
    top.model.embed_input_ids(ids)
    top.model.embed_input_ids(ids)
    assert STATS.embedding_writes == before + 2
    assert len([m for m in said if "first token embeddings" in m]) == 1


def test_an_embedding_that_is_not_checked_when_compiling(one_rank):
    """Under dynamo the call is traced, not run: nothing to count, and the check
    must not mistake that for a missing write (the forward guard covers it)."""
    top = _model(2)
    _attach(top, _unit(), 2)
    top.model.embed_norm._forward_hooks.clear()
    ids = torch.randint(0, 64, (4,), device="cuda")
    torch._dynamo.reset()
    out = torch.compile(top.model.embed_input_ids, backend="eager")(ids)
    assert out.shape == (4, HIDDEN)


def test_the_forward_guard_covers_the_embedding_a_traced_call_is_not_counted_for(
    one_rank, monkeypatch
):
    """A text-only model embeds inside the compiled forward, where the embedding
    check passes the call. If its norm is not projected, the first forward that
    embeds the token ids itself fails, and the check stays armed."""
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    top.model.embed_norm._forward_hooks.clear()  # the write is not reached
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    ids = torch.randint(0, 64, (4,), device="cuda")
    positions = torch.arange(4, device="cuda")
    for _ in range(2):
        with pytest.raises(
            RuntimeError,
            match=r"projected 0 embedding writes in a forward of "
            r"MuseGlimmerForCausalLM that embeds the token ids itself, expected 1",
        ):
            top(ids, positions)
    assert top._forward_hooks and top._forward_pre_hooks


def test_the_forward_guard_counts_the_embedding_a_traced_call_is_not_counted_for(
    one_rank, monkeypatch
):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    said = _said(monkeypatch)
    before = STATS.embedding_writes
    top(torch.randint(0, 64, (4,), device="cuda"), torch.arange(4, device="cuda"))
    assert STATS.embedding_writes == before + 1
    assert any("4 decoder-layer residual writes" in m and "(1 embedding writes" in m
               for m in said)
    assert not top._forward_hooks and not top._forward_pre_hooks


def _embeds_again(top):
    """A forward that also embeds something: a pre-hook on the text model that
    runs the (projected) embedding norm."""
    def embed(module, args):
        top.model.embed_norm(torch.zeros(4, HIDDEN, device="cuda", dtype=torch.bfloat16))

    top.model.register_forward_pre_hook(embed)


def test_an_embedding_write_in_a_forward_that_is_given_embeddings_fails(one_rank):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    _embeds_again(top)
    embeds = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for _ in range(2):  # stays armed
        with pytest.raises(
            RuntimeError,
            match=r"projected 1 embedding writes in a forward of "
            r"MuseGlimmerForCausalLM that is given its embeddings, expected 0",
        ):
            top(None, torch.arange(4, device="cuda"), inputs_embeds=embeds)


def test_an_embedding_write_in_a_later_pipeline_stage_fails(monkeypatch):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    _embeds_again(top)
    rank = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr(glimmer, "get_pp_group", lambda: rank)
    hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    stream = {"hidden_states": hidden, "residual": hidden.clone()}
    with pytest.raises(RuntimeError, match=r"that is given its embeddings, expected 0"):
        top(None, torch.arange(4, device="cuda"), intermediate_tensors=stream)


def test_a_later_pipeline_stage_passes_the_guard_with_no_embedding_write(monkeypatch):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    rank = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr(glimmer, "get_pp_group", lambda: rank)
    said = _said(monkeypatch)
    hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    stream = {"hidden_states": hidden, "residual": hidden.clone()}
    top(None, torch.arange(4, device="cuda"), intermediate_tensors=stream)
    assert any("(0 embedding writes" in m for m in said)
    assert not top._forward_hooks and not top._forward_pre_hooks


def test_a_text_model_without_the_embedding_method_is_an_error(one_rank):
    top = _model(2)
    adapter = dataclasses.replace(MUSE_GLIMMER, embed_method="no_such_method")
    with torch.device("cuda"), pytest.raises(RuntimeError, match="no_such_method"):
        attach_abliteration(top, _hf_config(2, _unit()), adapter)


def test_the_check_steps_aside_after_the_first_good_forward(one_rank):
    top = _model(2)
    _attach(top, _unit(), 2)
    assert top._forward_hooks and top._forward_pre_hooks
    top(torch.randint(0, 64, (4,), device="cuda"), torch.arange(4, device="cuda"))
    assert not top._forward_hooks and not top._forward_pre_hooks


def test_embeddings_given_by_the_caller_skip_only_the_embedding_write(one_rank):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    embeds = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    before = STATS.writes
    top(None, torch.arange(4, device="cuda"), inputs_embeds=embeds)
    assert STATS.writes - before == 2 * layers


def test_a_later_stage_has_no_embedding_write(monkeypatch):
    layers = 2
    top = _model(layers)
    _attach(top, _unit(), layers)
    # Not the first rank: the stage gets the residual stream from the one before.
    rank = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr(glimmer, "get_pp_group", lambda: rank)
    hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    before = STATS.writes
    top.model(
        None,
        torch.arange(4, device="cuda"),
        {"hidden_states": hidden, "residual": hidden.clone()},
    )
    assert STATS.writes - before == 2 * layers


# --- the vision features ---------------------------------------------------


def _vision_top(**kwargs):
    features = [
        torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16) for n in (3, 0, 5)
    ]

    def embed_multimodal(**_):
        return [f.clone() for f in features]

    top = _model(2, embed_multimodal=embed_multimodal, **kwargs)
    return top, features


def test_vision_features_are_projected_when_there_is_no_norm_to_hook(one_rank):
    top, features = _vision_top(vision=nn.Identity())
    v = _unit()
    _attach(top, v, 2)

    out = top.embed_multimodal()
    assert [o.shape for o in out] == [f.shape for f in features]
    for got, raw in zip(out, features):
        if raw.numel():
            ref = raw.float() - (raw.float() @ v)[:, None] * v
            torch.testing.assert_close(got, ref.bfloat16(), atol=0, rtol=1.6e-2)


def test_the_first_image_input_is_confirmed_once(one_rank, monkeypatch):
    top, _ = _vision_top(vision=nn.Identity())
    _attach(top, _unit(), 2)
    said = _said(monkeypatch)
    top.embed_multimodal()
    top.embed_multimodal()
    assert len([m for m in said if "projected the first vision embeddings" in m]) == 1


def test_empty_vision_embeddings_do_not_use_up_the_confirmation(one_rank, monkeypatch):
    """vLLM's profile can hand back nothing; only projected features prove the
    wrapper is reached with something to project."""
    calls = iter([[torch.empty(0, HIDDEN, device="cuda", dtype=torch.bfloat16)], None])

    def embed_multimodal(**_):
        features = next(calls)
        return features or [torch.randn(2, HIDDEN, device="cuda", dtype=torch.bfloat16)]

    top = _model(2, vision=nn.Identity(), embed_multimodal=embed_multimodal)
    _attach(top, _unit(), 2)
    said = _said(monkeypatch)
    before = STATS.writes
    top.embed_multimodal()
    assert STATS.writes == before and not [m for m in said if "vision" in m]
    top.embed_multimodal()
    assert STATS.writes == before + 1
    assert len([m for m in said if "projected the first vision embeddings" in m]) == 1


def test_a_vision_tower_with_a_norm_module_is_not_projected_twice(one_rank):
    top, features = _vision_top(vision=nn.Identity())
    top.perception_emb_norm = nn.Identity()
    _attach(top, _unit(), 2)
    assert top.perception_emb_norm._forward_hooks
    for got, raw in zip(top.embed_multimodal(), features):
        assert torch.equal(got, raw)


def test_a_text_only_checkpoint_has_no_vision_to_project(one_rank):
    top, features = _vision_top(vision=None)
    _attach(top, _unit(), 2)
    for got, raw in zip(top.embed_multimodal(), features):
        assert torch.equal(got, raw)


def test_a_vision_tower_with_nowhere_to_project_is_an_error(one_rank):
    top = _model(2, vision=nn.Identity())  # no embed_multimodal
    with pytest.raises(RuntimeError, match="embed_multimodal"):
        _attach(top, _unit(), 2)


def test_multimodal_embeddings_that_are_not_tensors_are_an_error(one_rank):
    top = _model(2, vision=nn.Identity(), embed_multimodal=lambda **_: "features")
    _attach(top, _unit(), 2)
    with pytest.raises(TypeError, match="expects multimodal embeddings"):
        top.embed_multimodal()
