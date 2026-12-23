# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")

from muse_abliterated.ablation import (  # noqa: E402
    CACHE_KEY,
    HOOK_REVISION,
    _parse,
    ablate_,
    attach_abliteration,
    key_compile_cache,
)
from muse_abliterated._revision import source_hash  # noqa: E402
from muse_abliterated.adapters import MUSE_GLIMMER  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HIDDEN = 96


def _reference(x: torch.Tensor, v: torch.Tensor, lam: float) -> torch.Tensor:
    xf = x.float()
    return (xf - lam * (xf @ v)[..., None] * v).to(x.dtype)


def _unit(hidden=HIDDEN):
    v = torch.randn(hidden, device="cuda")
    return v / v.norm()


@pytest.mark.parametrize("shape", [(1, HIDDEN), (7, 4, HIDDEN)])
@pytest.mark.parametrize("lam", [1.0, 0.5, 1.5])
def test_matches_fp32_projection(shape, lam):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    v = _unit()
    expected = _reference(x, v, lam)

    out = ablate_(x, v * lam**0.5)

    assert out is x
    torch.testing.assert_close(x, expected, atol=0, rtol=1.6e-2)
    if lam == 1.0:
        assert (x.float() @ v).abs().max() < 0.05


def test_non_power_of_two_width_masks_the_padding():
    torch.manual_seed(0)
    x = torch.randn(3, 6656, dtype=torch.bfloat16, device="cuda")
    v = _unit(6656)
    expected = _reference(x, v, 1.0)

    ablate_(x, v)

    torch.testing.assert_close(x, expected, atol=0, rtol=1.6e-2)


def test_strided_rows_leave_the_rest():
    torch.manual_seed(0)
    wide = torch.randn(5, 3 * HIDDEN, dtype=torch.bfloat16, device="cuda")
    v = _unit()
    expected = torch.cat(
        [wide[:, :HIDDEN], _reference(wide[:, HIDDEN : 2 * HIDDEN], v, 1.0),
         wide[:, 2 * HIDDEN :]],
        dim=1,
    )

    ablate_(wide[:, HIDDEN : 2 * HIDDEN], v)

    torch.testing.assert_close(wide, expected, atol=0, rtol=1.6e-2)


def test_sharded_rows_are_rejected():
    x = torch.randn(3, HIDDEN // 2, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="full hidden rows"):
        ablate_(x, torch.ones(HIDDEN, device="cuda"))


def test_non_dense_rows_are_rejected():
    x = torch.randn(HIDDEN, 3, dtype=torch.bfloat16, device="cuda").t()
    with pytest.raises(ValueError, match="unit-stride"):
        ablate_(x, torch.ones(HIDDEN, device="cuda"))


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.ones(2 * HIDDEN, device="cuda")[::2],  # stride 2
        lambda: torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda"),
        lambda: torch.ones(HIDDEN, dtype=torch.float64, device="cuda"),
        lambda: torch.ones(1, HIDDEN, device="cuda"),
        lambda: torch.ones(HIDDEN),  # on the CPU, x is on the GPU
    ],
    ids=["strided", "bf16", "fp64", "2-d", "cpu"],
)
def test_a_direction_the_kernel_would_misread_is_rejected(make):
    x = torch.randn(3, HIDDEN, dtype=torch.bfloat16, device="cuda")
    before = x.clone()
    with pytest.raises(ValueError, match="contiguous 1-D float32 tensor"):
        ablate_(x, make())
    assert torch.equal(x, before)


def test_a_scalar_is_rejected():
    with pytest.raises(ValueError, match="full hidden rows"):
        ablate_(torch.tensor(1.0, device="cuda"), torch.ones(1, device="cuda"))


def test_rows_that_overlap_are_rejected():
    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device="cuda").expand(4, HIDDEN)
    before = x.clone()
    with pytest.raises(ValueError, match="do not overlap"):
        ablate_(x, torch.ones(HIDDEN, device="cuda"))
    assert torch.equal(x, before)


@pytest.mark.parametrize("mark", ["auto", "backed", "unbacked"])
def test_the_guards_trace_under_dynamo_for_any_row_count(mark):
    """The row count of a norm output is dynamic in vLLM's compiled graph; the
    overlap guard must not need its value (``dynamic_shapes_config`` may be
    ``unbacked``)."""
    v = _unit()

    def project(x):
        y = x * 1
        ablate_(y, v)
        return y

    compiled = torch.compile(project, fullgraph=True, backend="eager")
    torch._dynamo.reset()
    for rows in (8, 3, 17, 1):
        x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        if mark == "backed":
            torch._dynamo.mark_dynamic(x, 0)
        elif mark == "unbacked":
            torch._dynamo.decorators.mark_unbacked(x, 0)
        torch.testing.assert_close(compiled(x), _reference(x, v, 1.0), atol=0, rtol=1.6e-2)


def test_a_single_row_may_have_any_stride():
    x = torch.randn(3, 2 * HIDDEN, dtype=torch.bfloat16, device="cuda")[:1, :HIDDEN]
    v = _unit()
    expected = _reference(x, v, 1.0)

    ablate_(x, v)

    torch.testing.assert_close(x, expected, atol=0, rtol=1.6e-2)


def test_parse_folds_lambda_into_a_unit_direction():
    u = _parse({"lambda": 1.44, "direction": [3.0, 4.0]}, 2)
    assert u.tolist() == pytest.approx([0.72, 0.96])  # unit (0.6, 0.8) * sqrt(1.44)


@pytest.mark.parametrize(
    "block, error",
    [
        ({"lambda": 0.0, "direction": [1.0, 0.0]}, "must be positive"),
        ({"lambda": float("nan"), "direction": [1.0, 0.0]}, "must be positive"),
        ({"lambda": 2.5, "direction": [1.0, 0.0]}, "at most 2.0"),
        ({"lambda": 1e100, "direction": [1.0, 0.0]}, "at most 2.0"),
        ({"lambda": 1e-300, "direction": [1.0, 0.0]}, "folds to zero"),
        ({"lambda": None, "direction": [1.0, 0.0]}, "must be a number"),
        ({"lambda": True, "direction": [1.0, 0.0]}, "must be a number"),
        ({"direction": [1.0, 0.0]}, "no 'lambda'"),
        ({"lambda": 1.0}, "no 'direction'"),
        ({"lambda": 1.0, "direction": [1.0, 0.0, 0.0]}, r"shape \(3,\)"),
        ({"lambda": 1.0, "direction": [0.0, 0.0]}, "norm is 0"),
    ],
)
def test_parse_rejects_a_bad_block(block, error):
    with pytest.raises(ValueError, match=error):
        _parse(block, 2)


@pytest.mark.parametrize("block", [[1.0, 0.0], "on", 1.0, True])
def test_parse_rejects_a_block_that_is_not_an_object(block):
    with pytest.raises(ValueError, match="must be an object"):
        _parse(block, 2)


@pytest.mark.parametrize("device", ["meta", "cuda"])
def test_parse_builds_on_the_cpu_whatever_the_device_context(device):
    with torch.device(device):
        u = _parse({"lambda": 1.44, "direction": [3.0, 4.0]}, 2)
    assert (u.device.type, u.dtype) == ("cpu", torch.float32)
    assert u.tolist() == pytest.approx([0.72, 0.96])


class PPMissingLayer(nn.Identity):
    pass


class _Norm(nn.Module):
    """Stands in for the norms: returns a fresh tensor, like vLLM's."""

    def forward(self, x):
        return x * 2.0


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = _Norm()
        self.post_feedforward_layernorm = _Norm()

    def forward(self, x):
        x = x + self.post_attention_layernorm(x)
        return x + self.post_feedforward_layernorm(x)


class MuseGlimmerModel(nn.Module):
    """``stage`` is the (start, end) of the layers this pipeline rank holds; the
    rest of ``layers`` are placeholders, as vLLM's make_layers builds them."""

    def __init__(self, layers=3, embed_norm=True, stage=None):
        super().__init__()
        self.embed_norm = _Norm() if embed_norm else PPMissingLayer()
        self.start_layer, self.end_layer = stage or (0, layers)
        self.layers = nn.ModuleList(
            MuseGlimmerDecoderLayer()
            if self.start_layer <= i < self.end_layer
            else PPMissingLayer()
            for i in range(layers)
        )

    def embed_input_ids(self, embeddings):
        # vLLM's is ``self.embed_norm(self.embed_tokens(input_ids))``; this model
        # has no token table, so the "ids" are the embeddings.
        return self.embed_norm(embeddings)

    def forward(
        self, input_ids, positions=None, intermediate_tensors=None, inputs_embeds=None
    ):
        # vLLM's signature; a pipeline stage that is not the first reads the
        # stream it was given instead of embedding.
        if intermediate_tensors is not None:
            x = intermediate_tensors["hidden_states"]
        elif inputs_embeds is not None:
            x = inputs_embeds
        else:
            x = self.embed_input_ids(input_ids)
        for layer in self.layers[self.start_layer : self.end_layer]:
            x = layer(x)
        return x


def _attach(model, config, **kwargs):
    # vLLM builds a model under its target device; the buffer follows it.
    with torch.device("cuda"):
        attach_abliteration(model, config, MUSE_GLIMMER, **kwargs)


def _config(layers=3, lam=1.0, direction=None):
    v = _unit() if direction is None else direction
    block = {"lambda": lam, "direction": v.tolist()}
    text = SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=layers)
    return SimpleNamespace(abliteration_config=block, text_config=text), v


def test_hooks_project_every_write_in_place():
    torch.manual_seed(0)
    model = MuseGlimmerModel().cuda()
    config, v = _config()
    _attach(model, config)

    x = torch.randn(5, HIDDEN, dtype=torch.bfloat16, device="cuda")
    for norm in (
        model.embed_norm,
        *(getattr(layer, n) for layer in model.layers
          for n in ("post_attention_layernorm", "post_feedforward_layernorm")),
    ):
        out = norm(x)
        assert (out.float() @ v).abs().max() < 0.1 * out.float().abs().max()
        torch.testing.assert_close(out, _reference(x * 2.0, v, 1.0), atol=0, rtol=1.6e-2)
    assert model.ablit_direction.dtype == torch.float32
    assert "ablit_direction" not in model.state_dict()


def test_a_lambda_change_reaches_the_hooks_through_the_buffer():
    torch.manual_seed(0)
    model = MuseGlimmerModel(layers=1).cuda()
    config, v = _config(layers=1, lam=0.25)
    _attach(model, config)
    x = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="cuda")

    torch.testing.assert_close(
        model.embed_norm(x), _reference(x * 2.0, v, 0.25), atol=0, rtol=1.6e-2
    )
    model.ablit_direction.mul_(2.0)  # lambda 0.25 -> 1.0
    torch.testing.assert_close(
        model.embed_norm(x), _reference(x * 2.0, v, 1.0), atol=0, rtol=1.6e-2
    )


# vLLM forces the first form (CompilationConfig); torch defaults to the second.
@pytest.mark.parametrize("functionalized_v2", [False, True])
def test_compiled_graph_matches_eager_and_reads_the_buffer_at_run_time(
    functionalized_v2,
):
    with torch._inductor.config.patch(
        enable_auto_functionalized_v2=functionalized_v2
    ):
        _check_compiled_graph_matches_eager()


def _check_compiled_graph_matches_eager():
    torch.manual_seed(0)
    model = MuseGlimmerModel(layers=2).cuda()
    config, v = _config(layers=2, lam=0.5)
    _attach(model, config)
    x = torch.randn(6, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def run(m):
        return m.embed_norm(x) + sum(layer(x) for layer in m.layers)

    # bf16 sums are rounded in another order once inductor fuses them.
    close = dict(atol=2e-2, rtol=2e-2)
    compiled = torch.compile(run, fullgraph=True)
    before = compiled(model)
    torch.testing.assert_close(before, run(model), **close)

    # Another lambda through the buffer reaches the compiled graph.
    model.ablit_direction.mul_(2.0**0.5)  # lambda 0.5 -> 1.0
    after = compiled(model)
    torch.testing.assert_close(after, run(model), **close)
    assert not torch.allclose(before, after, **close)


def test_every_projection_traces_to_the_same_opaque_op():
    """vLLM's piecewise backend shares one compiled artifact between layers whose
    graphs read the same. A Triton launch traced into the graph is a higher-order
    op carrying a counter of its call site (``constant_args_idx``) that grows
    within one trace, so every layer's graph differed and each was compiled on
    its own; the projection must trace as one opaque op without such constants."""
    torch.manual_seed(0)
    layers = 3
    model = MuseGlimmerModel(layers=layers).cuda()
    config, _ = _config(layers=layers)
    _attach(model, config)
    x = torch.randn(6, HIDDEN, dtype=torch.bfloat16, device="cuda")

    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def run(m):
        return m.embed_norm(x) + sum(layer(x) for layer in m.layers)

    # One trace over every layer, as vLLM does before it splits the graph.
    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend=capture)(model)

    assert len(graphs) == 1
    nodes = list(graphs[0].graph.nodes)
    assert not [n for n in nodes if "triton_kernel_wrapper" in str(n.target)]
    assert not [n for n in nodes if "constant_args_idx" in n.kwargs]
    ops = [n for n in nodes if "muse_abliterated.ablate" in str(n.target)]
    assert len(ops) == 1 + 2 * layers  # embedding norm + two writes per layer
    # The written tensor, the shared buffer and the ``embedding`` flag, positional.
    assert {len(n.args) for n in ops} == {3} and not any(n.kwargs for n in ops)
    # The flag is the only constant and differs only on the one embedding call, so
    # the writes of every layer still read alike: True once, False in every layer.
    flags = [n.args[2] for n in ops]
    assert flags.count(True) == 1 and flags.count(False) == 2 * layers
    assert flags[0] is True  # it runs before the layers


def test_the_buffer_is_fp32_on_the_construction_device():
    model = MuseGlimmerModel()
    config, v = _config()
    _attach(model, config)
    assert model.ablit_direction.dtype == torch.float32
    assert model.ablit_direction.device.type == "cuda"
    torch.testing.assert_close(model.ablit_direction, v)


def test_attaching_on_the_meta_device_is_an_error_not_an_empty_buffer():
    model = MuseGlimmerModel()
    config, _ = _config()
    with torch.device("meta"):
        with pytest.raises(RuntimeError, match="meta"):
            attach_abliteration(model, config, MUSE_GLIMMER)
    assert not hasattr(model, "ablit_direction")
    assert all(not m._forward_hooks for m in model.modules())


def test_without_the_block_nothing_is_hooked():
    model = MuseGlimmerModel()
    attach_abliteration(model, SimpleNamespace(), MUSE_GLIMMER)
    assert not hasattr(model, "ablit_direction")
    assert all(not m._forward_hooks for m in model.modules())


def _pp(size=2):
    return SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=size))


def test_pipeline_stage_hooks_only_its_own_layers():
    model = MuseGlimmerModel(layers=4, stage=(1, 3))
    config, _ = _config(layers=4)
    attach_abliteration(model, config, MUSE_GLIMMER, _pp())
    held = [m for m in model.layers if isinstance(m, MuseGlimmerDecoderLayer)]
    assert len(held) == 2
    assert all(
        layer.post_attention_layernorm._forward_hooks
        and layer.post_feedforward_layernorm._forward_hooks
        for layer in held
    )
    assert model.embed_norm._forward_hooks


def test_pipeline_stage_without_decoder_layers_still_hooks_the_embedding_norm():
    # VLLM_PP_LAYER_PARTITION=0,52 leaves the first stage with only the embedding.
    model = MuseGlimmerModel(layers=4, stage=(0, 0))
    config, _ = _config(layers=4)
    attach_abliteration(model, config, MUSE_GLIMMER, _pp())
    assert model.embed_norm._forward_hooks
    assert all(isinstance(m, PPMissingLayer) for m in model.layers)


def test_pipeline_stage_without_layers_must_really_hold_none():
    model = MuseGlimmerModel(layers=4, stage=(1, 3))
    model.start_layer = model.end_layer = 0  # claims none, holds two
    config, _ = _config(layers=4)
    with pytest.raises(RuntimeError, match="found 2 MuseGlimmerDecoderLayer"):
        attach_abliteration(model, config, MUSE_GLIMMER, _pp())


class MuseGlimmerForCausalLM(nn.Module):
    """Top level: the text model plus the vision tower's feature norm."""

    def __init__(self, vision=True, **kwargs):
        super().__init__()
        self.model = MuseGlimmerModel(**kwargs)
        self.perception_emb_norm = _Norm() if vision else None

    def forward(
        self,
        input_ids,
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)


class AbliteratedMuseGlimmerForCausalLM(MuseGlimmerForCausalLM):
    """What the plugin serves: a subclass of vLLM's class."""


def test_the_perception_norm_of_the_served_subclass_is_projected():
    torch.manual_seed(0)
    model = AbliteratedMuseGlimmerForCausalLM(layers=2).cuda()
    config, v = _config(layers=2)
    _attach(model, config)

    x = torch.randn(5, HIDDEN, dtype=torch.bfloat16, device="cuda")
    out = model.perception_emb_norm(x)
    torch.testing.assert_close(out, _reference(x * 2.0, v, 1.0), atol=0, rtol=1.6e-2)
    assert model.model.embed_norm._forward_hooks


def test_a_text_only_checkpoint_has_no_perception_norm_to_hook():
    model = AbliteratedMuseGlimmerForCausalLM(vision=False, layers=2)
    config, _ = _config(layers=2)
    attach_abliteration(model, config, MUSE_GLIMMER)
    assert model.perception_emb_norm is None
    assert model.model.embed_norm._forward_hooks


def test_a_perception_norm_placeholder_is_an_error():
    model = AbliteratedMuseGlimmerForCausalLM(layers=2)
    model.perception_emb_norm = PPMissingLayer()
    config, _ = _config(layers=2)
    with pytest.raises(RuntimeError, match="perception_emb_norm"):
        attach_abliteration(model, config, MUSE_GLIMMER)


def test_pipeline_stage_missing_a_writer_is_an_error():
    model = MuseGlimmerModel(layers=4, stage=(1, 3))
    model.layers[1].post_feedforward_layernorm = PPMissingLayer()
    config, _ = _config(layers=4)
    with pytest.raises(RuntimeError, match="post_feedforward_layernorm"):
        attach_abliteration(model, config, MUSE_GLIMMER, _pp())


def test_pipeline_stage_with_the_wrong_layer_count_is_an_error():
    model = MuseGlimmerModel(layers=4, stage=(1, 3))
    model.layers[2] = PPMissingLayer()  # stage claims 2 layers, holds 1
    config, _ = _config(layers=4)
    with pytest.raises(RuntimeError, match="holds 2 of 4"):
        attach_abliteration(model, config, MUSE_GLIMMER, _pp())


def test_pipeline_stage_that_cannot_be_read_is_an_error():
    model = MuseGlimmerModel(layers=4, stage=(1, 3))
    del model.start_layer
    config, _ = _config(layers=4)
    with pytest.raises(RuntimeError, match="cannot tell which layers"):
        attach_abliteration(model, config, MUSE_GLIMMER, _pp())


def test_missing_embedding_norm_is_an_error():
    model = MuseGlimmerModel(embed_norm=False)
    config, _ = _config()
    with pytest.raises(RuntimeError, match="MuseGlimmerModel.embed_norm"):
        attach_abliteration(model, config, MUSE_GLIMMER)


def test_layer_count_must_match_the_config():
    model = MuseGlimmerModel(layers=3)
    config, _ = _config(layers=4)
    with pytest.raises(RuntimeError, match="found 3 MuseGlimmerDecoderLayer but this process holds 4 of 4"):
        attach_abliteration(model, config, MUSE_GLIMMER)


def test_no_decoder_layer_is_an_error():
    config, _ = _config()
    with pytest.raises(RuntimeError, match="found 0 MuseGlimmerDecoderLayer but this process holds 3 of 3"):
        attach_abliteration(nn.Linear(2, 2), config, MUSE_GLIMMER)


def test_a_writer_that_stops_returning_a_tensor_is_an_error():
    class Tupled(_Norm):
        def forward(self, x):
            return x, x

    model = MuseGlimmerModel(layers=1).cuda()
    model.layers[0].post_attention_layernorm = Tupled()
    config, _ = _config(layers=1)
    attach_abliteration(model, config, MUSE_GLIMMER)

    with pytest.raises(TypeError, match="expects a tensor output"):
        model.layers[0].post_attention_layernorm(torch.ones(2, HIDDEN, device="cuda"))


def test_abliterated_config_gets_its_own_compile_cache_key():
    config, _ = _config()
    extra = {"gdn_prefill_backend": "triton"}
    vllm_config = SimpleNamespace(additional_config=extra)
    key_compile_cache(vllm_config, config)
    assert vllm_config.additional_config == {**extra, CACHE_KEY: HOOK_REVISION}
    assert extra == {"gdn_prefill_backend": "triton"}  # the caller's dict is untouched


def test_plain_config_keeps_its_compile_cache_key():
    vllm_config = SimpleNamespace(additional_config={})
    key_compile_cache(vllm_config, SimpleNamespace())
    assert vllm_config.additional_config == {}


def test_non_dict_additional_config_is_an_error():
    config, _ = _config()
    vllm_config = SimpleNamespace(additional_config=SimpleNamespace())
    with pytest.raises(RuntimeError, match="needs additional_config to be a dict"):
        key_compile_cache(vllm_config, config)


def test_hook_revision_is_of_the_installed_package(tmp_path):
    import muse_abliterated

    package = Path(muse_abliterated.__file__).parent
    assert HOOK_REVISION == source_hash(package)
    # The sources next to ablation.py count, not ablation.py alone.
    (tmp_path / "ablation.py").write_bytes((package / "ablation.py").read_bytes())
    assert HOOK_REVISION != source_hash(tmp_path)
