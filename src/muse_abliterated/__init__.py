# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for inference-time abliteration of Muse-Glimmer models.

Off unless the server is started with ``MUSE_ABLITERATED=1`` (or ``on``,
``true``, ``yes``): then nothing is registered and nothing is logged, whatever
model vLLM serves. When on, a Muse-Glimmer checkpoint whose config.json carries
an ``abliteration_config`` block (see the ``muse-abliterate`` CLI) is
abliterated; one without it runs unchanged.
"""

import os

from .adapters import ADAPTERS

ENV = "MUSE_ABLITERATED"
RAY_COPY = "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"
_ON = frozenset({"1", "on", "true", "yes"})
_OFF = frozenset({"", "0", "off", "false", "no"})


def enabled() -> bool:
    value = os.environ.get(ENV, "").strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    # A typo must not look like "off" while the checkpoint expects "on".
    raise ValueError(
        f"{ENV}={value!r}: use 1, on, true or yes to enable, 0, off, false or no "
        "(or unset) to disable"
    )


def _copy_to_ray_workers() -> None:
    """Ray workers get only the environment variables vLLM lists, and they load
    this plugin again: without the switch they would serve the unprojected
    model. Runs in the driver, before vLLM builds its executor."""
    names = [n.strip() for n in os.environ.get(RAY_COPY, "").split(",") if n.strip()]
    if ENV not in names:
        os.environ[RAY_COPY] = ",".join([*names, ENV])


def register() -> None:
    if not enabled():
        return
    _copy_to_ray_workers()

    from vllm import ModelRegistry

    from .models import PREFIX, remember_entry

    try:
        from ._modelinfo import key_modelinfo_cache
    except Exception:
        # vLLM moved its registry internals; keep its own cache behaviour.
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").warning(
            "Model-info cache keying unavailable; after a vLLM update, clear "
            "$VLLM_CACHE_ROOT/modelinfos if the model fails to start.",
            exc_info=True,
        )
        key_modelinfo_cache = None

    for adapter in ADAPTERS:
        for arch in adapter.architectures:
            # Before register_model replaces vLLM's own entry for this name.
            remember_entry(ModelRegistry, arch)
            ModelRegistry.register_model(
                arch, f"muse_abliterated.models:{PREFIX}{arch}"
            )
            if key_modelinfo_cache is not None:
                key_modelinfo_cache(ModelRegistry, arch)
