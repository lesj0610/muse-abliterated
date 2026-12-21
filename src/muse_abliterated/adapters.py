# SPDX-License-Identifier: Apache-2.0
"""Per-architecture description of the residual-stream writers.

Everything else (config parsing, the projection, hooking, registration) is
shared, so supporting another vLLM architecture means adding one entry here.
This module imports nothing from vLLM so the CLI can use it without a GPU.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Adapter:
    # vLLM module that defines the classes below.
    module: str
    # Architecture name in config.json -> class of ``module`` that serves it.
    architectures: dict[str, str]
    # Decoder layer class; finding none means vLLM's model code has moved on.
    layer_class: str
    # Owner class name -> submodules whose output is added to the residual.
    writers: dict[str, tuple[str, ...]]
    # Same, for writers a checkpoint may lack (``None``): a vision tower. A
    # writer that is present but is a pipeline placeholder is still an error.
    optional_writers: dict[str, tuple[str, ...]] = field(default_factory=dict)


# Muse-Glimmer is a Gemma2-style sandwich: every block output goes through a
# post-norm (RMSNorm plus a learned channel gain) before the residual add, and
# the token embedding through a weightless RMSNorm; image and video features
# enter through their own weightless norm. The outputs of these norms are the
# only writes into the residual stream, so projecting them removes the refusal
# direction from it exactly. Editing o_proj/down_proj would not: the norm
# rescales per token and per channel after the edit. Prompt embeddings passed
# in directly (``enable_prompt_embeds``) bypass all of them.
MUSE_GLIMMER = Adapter(
    module="vllm.model_executor.models.muse_glimmer",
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
)

ADAPTERS = (MUSE_GLIMMER,)


def find_adapter(architecture: str) -> Adapter | None:
    return next((a for a in ADAPTERS if architecture in a.architectures), None)
