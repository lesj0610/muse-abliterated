# SPDX-License-Identifier: Apache-2.0
"""``Abliterated<Arch>`` subclasses for every architecture in adapters.py.

They are built on first lookup, so vLLM only imports the model code it serves,
and they subclass whatever class vLLM itself resolves for the platform.
"""

import importlib

from .ablation import attach_abliteration, key_compile_cache
from .adapters import find_adapter

PREFIX = "Abliterated"


def __getattr__(name: str):
    arch = name.removeprefix(PREFIX)
    adapter = find_adapter(arch)
    if not name.startswith(PREFIX) or adapter is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        base = getattr(importlib.import_module(adapter.module), adapter.architectures[arch])
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            f"{arch} needs {adapter.module}.{adapter.architectures[arch]}, which "
            "this vLLM does not provide; update vLLM"
        ) from e

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        hf_config = vllm_config.model_config.hf_config
        key_compile_cache(vllm_config, hf_config)
        base.__init__(self, vllm_config=vllm_config, prefix=prefix)
        attach_abliteration(self, hf_config, adapter, vllm_config)

    cls = type(name, (base,), {"__init__": __init__, "__module__": __name__})
    globals()[name] = cls
    return cls
