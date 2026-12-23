# SPDX-License-Identifier: Apache-2.0
"""Per-architecture description of the residual-stream writers.

Everything else (config parsing, the projection, hooking, registration) is
shared, so supporting another vLLM architecture means adding one entry here.
This module imports nothing from vLLM so the CLI can use it without a GPU.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Adapter:
    # Modules that have defined the classes below, newest first. vLLM's own
    # registry entry for the architecture is tried before these (models.py), so
    # this list only matters for a vLLM whose registry cannot be read.
    modules: tuple[str, ...]
    # Architecture name in config.json -> class of the module that serves it.
    architectures: dict[str, str]
    # Decoder layer class; finding none means vLLM's model code has moved on.
    layer_class: str
    # Owner class name -> submodules whose output is added to the residual.
    writers: dict[str, tuple[str, ...]]
    # Same, for writers a checkpoint may lack (``None``): a vision tower. A
    # writer that is present but is a pipeline placeholder is still an error.
    optional_writers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Text model class, and its boolean attribute that makes the decoder layers
    # skip their post-norm modules (they run one fused kernel instead, so a hook
    # on the module would never fire). ``None``: the layers always call them.
    text_model_class: str = ""
    fuse_flag: str | None = None
    # Attribute of the served class that holds the vision tower (``None`` for a
    # text-only checkpoint) and the method that returns its embeddings. Used
    # when no ``optional_writers`` norm exists to hook the vision features.
    vision_tower: str = ""
    vision_embed: str = ""
    # Method of the text model that embeds token ids through the embedding norm
    # (``""``: nothing to check). vLLM's runner calls it outside the forward for
    # multimodal prompts, where the first-forward guard does not see the write.
    embed_method: str = ""


# Muse-Glimmer is a Gemma2-style sandwich: every block output goes through a
# post-norm (RMSNorm plus a learned channel gain) before the residual add, and
# the token embedding through a weightless RMSNorm; image and video features
# enter through their own weightless norm. The outputs of these norms are the
# only writes into the residual stream, so projecting them removes the refusal
# direction from it exactly. Editing o_proj/down_proj would not: the norm
# rescales per token and per channel after the edit. Prompt embeddings passed
# in directly (``enable_prompt_embeds``) bypass all of them.
#
# vLLM moved the model twice: the module (``vllm.model_executor.models.
# muse_glimmer`` to ``vllm.models.muse_glimmer``) and, with it, the layers
# (#76086: the decoder fuses each post-norm with the residual add and the next
# norm into one kernel, and the vision norm became a function). The first
# module name is the current one.
MUSE_GLIMMER = Adapter(
    modules=(
        "vllm.models.muse_glimmer",
        "vllm.model_executor.models.muse_glimmer",
    ),
    architectures={
        "MuseGlimmerForConditionalGeneration": "MuseGlimmerForCausalLM",
        "MuseGlimmerForCausalLM": "MuseGlimmerForCausalLM",
    },
    layer_class="MuseGlimmerDecoderLayer",
    writers={
        "MuseGlimmerModel": ("embed_norm",),
        "MuseGlimmerDecoderLayer": (
            "post_attention_layernorm",
            "post_feedforward_layernorm",
        ),
    },
    optional_writers={"MuseGlimmerForCausalLM": ("perception_emb_norm",)},
    text_model_class="MuseGlimmerModel",
    fuse_flag="fuse_across_layers",
    vision_tower="vision_encoder",
    vision_embed="embed_multimodal",
    embed_method="embed_input_ids",
)

ADAPTERS = (MUSE_GLIMMER,)


def find_adapter(architecture: str) -> Adapter | None:
    return next((a for a in ADAPTERS if architecture in a.architectures), None)
