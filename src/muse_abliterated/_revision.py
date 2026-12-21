# SPDX-License-Identifier: Apache-2.0
"""Revision of the plugin's own sources, used as part of vLLM's compile cache key."""

import hashlib
from pathlib import Path


def source_hash(package_dir: Path) -> str:
    """Hash of the sources that decide which writes are hooked and how: every
    module of the package except the checkpoint-writing CLI, by name and content.
    Raises when ``ablation.py`` is not among them (an install without sources),
    because a key that cannot follow the code would let two versions of the plugin
    share one compiled graph."""
    digest = hashlib.sha256()
    names = []
    for path in sorted(package_dir.glob("*.py")):
        if path.name.startswith(".") or path.name == "cli.py" or not path.is_file():
            continue  # editor lock files, the CLI
        names.append(path.name)
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    if "ablation.py" not in names:
        raise RuntimeError(
            f"no ablation.py source in {package_dir}: the compile cache key cannot "
            "follow the plugin's code"
        )
    return digest.hexdigest()[:16]
