# SPDX-License-Identifier: Apache-2.0
"""``Abliterated<Arch>`` subclasses for every architecture in adapters.py.

They are built on first lookup, so vLLM only imports the model code it serves,
and they subclass whatever class vLLM itself resolves for the platform.

Where that class lives is not fixed: vLLM has moved its model modules before and
will again. ``register()`` records the location of vLLM's own registry entry
before replacing it (``remember_entry``), and that is tried first; the module
names in adapters.py come second.
"""

import importlib

from vllm.logger import init_logger

from .ablation import attach_abliteration, key_compile_cache
from .adapters import Adapter, find_adapter

logger = init_logger(f"vllm.{__name__}")

PREFIX = "Abliterated"

# arch -> (module, class) of the entry vLLM had registered before this plugin.
_VLLM_ENTRIES: dict[str, tuple[str, str]] = {}


def remember_entry(registry, arch: str) -> None:
    """Record where vLLM itself serves ``arch``; call before overriding it. Only
    a hint: a registry this cannot read leaves the module names of adapters.py."""
    try:
        entry = registry.models.get(arch)
    except AttributeError:
        return
    module = getattr(entry, "module_name", None)
    cls = getattr(entry, "class_name", None)
    # A second call (or another plugin) must not make this plugin its own base.
    if isinstance(module, str) and isinstance(cls, str) and not module.startswith(
        f"{__package__}."
    ):
        _VLLM_ENTRIES.setdefault(arch, (module, cls))


def locations(adapter: Adapter, arch: str) -> list[tuple[str, str]]:
    """(module, class) candidates for the class vLLM serves ``arch`` with."""
    found = [_VLLM_ENTRIES[arch]] if arch in _VLLM_ENTRIES else []
    found += [(module, adapter.architectures[arch]) for module in adapter.modules]
    return list(dict.fromkeys(found))


def _is_absent(module: str, error: ModuleNotFoundError) -> bool:
    """Whether ``error`` says ``module`` (or a package above it) is not there, as
    opposed to a module inside it failing to import something of its own."""
    return error.name is not None and (
        module == error.name or module.startswith(f"{error.name}.")
    )


def resolve_base(adapter: Adapter, arch: str) -> type:
    """The class vLLM serves ``arch`` with: the first candidate that exists.

    Only a candidate that is not there (no such module, no such class in it) is
    skipped. A model module that is there but fails to import (a dependency of
    its own, a renamed vLLM helper) is an error that names it, not a reason to
    serve another module's class."""
    tried = []
    for module, cls in locations(adapter, arch):
        try:
            imported = importlib.import_module(module)
        except ModuleNotFoundError as e:
            if not _is_absent(module, e):
                raise
            tried.append(f"{module}.{cls} (no such module)")
            continue
        try:
            found = getattr(imported, cls)
        except AttributeError:
            tried.append(f"{module}.{cls} (no such class)")
            continue
        if tried:
            logger.info(
                "%s is served by %s.%s; not found: %s", arch, module, cls, "; ".join(tried)
            )
        return found
    raise RuntimeError(
        f"{arch} is served by none of: {'; '.join(tried)}. This vLLM keeps the "
        "model somewhere muse-abliterated does not know; update muse-abliterated"
    )


def __getattr__(name: str):
    arch = name.removeprefix(PREFIX)
    adapter = find_adapter(arch)
    if not name.startswith(PREFIX) or adapter is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    base = resolve_base(adapter, arch)

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        hf_config = vllm_config.model_config.hf_config
        key_compile_cache(vllm_config, hf_config)
        base.__init__(self, vllm_config=vllm_config, prefix=prefix)
        attach_abliteration(self, hf_config, adapter, vllm_config)

    cls = type(name, (base,), {"__init__": __init__, "__module__": __name__})
    globals()[name] = cls
    return cls
