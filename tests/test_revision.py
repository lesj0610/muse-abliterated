# SPDX-License-Identifier: Apache-2.0
"""The compile cache key follows the plugin's sources. Needs neither vLLM nor CUDA."""

from pathlib import Path

import pytest

from muse_abliterated._revision import source_hash


def _package(path, **files):
    for name, text in {"ablation.py": "a = 1\n", **files}.items():
        (path / name).write_text(text)
    return path


def test_one_byte_of_a_module_moves_the_hash(tmp_path):
    _package(tmp_path, **{"adapters.py": "writers = 1\n"})
    before = source_hash(tmp_path)
    (tmp_path / "adapters.py").write_text("writers = 2\n")
    assert source_hash(tmp_path) != before


def test_a_new_module_moves_the_hash(tmp_path):
    _package(tmp_path)
    before = source_hash(tmp_path)
    (tmp_path / "adapters.py").write_text("")
    assert source_hash(tmp_path) != before


def test_a_rename_moves_the_hash(tmp_path):
    _package(tmp_path, **{"adapters.py": "x = 1\n"})
    before = source_hash(tmp_path)
    (tmp_path / "adapters.py").rename(tmp_path / "models.py")
    assert source_hash(tmp_path) != before


def test_the_cli_never_changes_a_graph(tmp_path):
    _package(tmp_path, **{"cli.py": "c = 1\n"})
    before = source_hash(tmp_path)
    (tmp_path / "cli.py").write_text("c = 2\n")
    assert source_hash(tmp_path) == before


def test_editor_lock_files_and_directories_are_ignored(tmp_path):
    _package(tmp_path)
    before = source_hash(tmp_path)
    (tmp_path / ".#ablation.py").symlink_to("nowhere:123")  # dangling, as Emacs leaves it
    (tmp_path / ".hidden.py").write_text("x = 1\n")
    (tmp_path / "package.py").mkdir()
    assert source_hash(tmp_path) == before


def test_the_hash_is_short_hex(tmp_path):
    value = source_hash(_package(tmp_path))
    assert len(value) == 16
    int(value, 16)


@pytest.mark.parametrize("files", [{}, {"adapters.py": "x = 1\n", "cli.py": "c = 1\n"}])
def test_sources_without_ablation_py_are_an_error(tmp_path, files):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    with pytest.raises(RuntimeError, match="ablation.py"):
        source_hash(tmp_path)


def test_the_installed_package_has_a_hash():
    import muse_abliterated

    assert source_hash(Path(muse_abliterated.__file__).parent)
