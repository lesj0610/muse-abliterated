# SPDX-License-Identifier: Apache-2.0
"""Which class the served model subclasses: a module or class that is not there
is skipped, a module that is there but broken is an error that names it."""

import sys

import pytest

pytest.importorskip("vllm")

from muse_abliterated import models  # noqa: E402
from muse_abliterated.adapters import MUSE_GLIMMER  # noqa: E402

ARCH = next(iter(MUSE_GLIMMER.architectures))


@pytest.fixture
def modules(tmp_path, monkeypatch):
    """Write modules under tmp_path; ``locations`` names them in the order given."""
    monkeypatch.syspath_prepend(str(tmp_path))
    written = []

    def make(name, source):
        path = tmp_path.joinpath(*name.split("."))
        if "." in name:
            path.parent.mkdir(parents=True, exist_ok=True)
            (path.parent / "__init__.py").touch()
        path.with_suffix(".py").write_text(source)
        written.append(name)

    def use(*candidates):
        monkeypatch.setattr(models, "locations", lambda adapter, arch: list(candidates))

    yield make, use
    for name in list(sys.modules):
        if name.split(".")[0] in {w.split(".")[0] for w in written}:
            del sys.modules[name]


def test_a_module_that_is_not_there_is_skipped_and_said(modules, monkeypatch):
    make, use = modules
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_gone", "Model"), ("muse_t_new", "Model"))
    said = []
    monkeypatch.setattr(models.logger, "info", lambda msg, *a: said.append(msg % a))

    base = models.resolve_base(MUSE_GLIMMER, ARCH)

    assert base.__module__ == "muse_t_new"
    assert len(said) == 1 and "muse_t_gone.Model (no such module)" in said[0]


def test_a_package_that_is_not_there_is_skipped(modules):
    make, use = modules
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_gone_pkg.sub.model", "Model"), ("muse_t_new", "Model"))
    assert models.resolve_base(MUSE_GLIMMER, ARCH).__module__ == "muse_t_new"


def test_a_class_that_is_not_in_the_module_is_skipped(modules):
    make, use = modules
    make("muse_t_old", "class Other:\n    pass\n")
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_old", "Model"), ("muse_t_new", "Model"))
    assert models.resolve_base(MUSE_GLIMMER, ARCH).__module__ == "muse_t_new"


def test_the_first_candidate_that_exists_wins_without_a_note(modules, monkeypatch):
    make, use = modules
    make("muse_t_first", "class Model:\n    pass\n")
    make("muse_t_second", "class Model:\n    pass\n")
    use(("muse_t_first", "Model"), ("muse_t_second", "Model"))
    monkeypatch.setattr(models.logger, "info", lambda *a: pytest.fail("noted"))
    assert models.resolve_base(MUSE_GLIMMER, ARCH).__module__ == "muse_t_first"


def test_a_module_that_is_there_but_lacks_a_dependency_is_an_error(modules):
    """Serving the next candidate would hide that vLLM's own model module no longer
    imports; the missing module's name is in the error."""
    make, use = modules
    make("muse_t_broken", "import muse_t_dependency_that_is_not_there\n")
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_broken", "Model"), ("muse_t_new", "Model"))
    with pytest.raises(ModuleNotFoundError, match="muse_t_dependency_that_is_not_there"):
        models.resolve_base(MUSE_GLIMMER, ARCH)


def test_a_module_that_fails_to_import_a_name_is_an_error(modules):
    make, use = modules
    make("muse_t_helper", "x = 1\n")
    make("muse_t_broken", "from muse_t_helper import renamed\n")
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_broken", "Model"), ("muse_t_new", "Model"))
    with pytest.raises(ImportError, match="renamed"):
        models.resolve_base(MUSE_GLIMMER, ARCH)


def test_a_module_that_raises_on_import_is_an_error(modules):
    make, use = modules
    make("muse_t_broken", "raise AttributeError('its own bug')\n")
    make("muse_t_new", "class Model:\n    pass\n")
    use(("muse_t_broken", "Model"), ("muse_t_new", "Model"))
    with pytest.raises(AttributeError, match="its own bug"):
        models.resolve_base(MUSE_GLIMMER, ARCH)


def test_no_candidate_names_every_place_tried(modules):
    make, use = modules
    make("muse_t_old", "class Other:\n    pass\n")
    use(("muse_t_gone", "Model"), ("muse_t_old", "Model"))
    with pytest.raises(RuntimeError) as info:
        models.resolve_base(MUSE_GLIMMER, ARCH)
    message = str(info.value)
    assert "muse_t_gone.Model (no such module)" in message
    assert "muse_t_old.Model (no such class)" in message
    assert ARCH in message
