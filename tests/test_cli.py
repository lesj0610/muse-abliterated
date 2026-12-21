# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal

import pytest
import torch

from muse_abliterated.cli import main


def _base(tmp_path, hidden_size=8):
    base = tmp_path / "base"
    (base / "tensors").mkdir(parents=True)
    (base / "tensors" / "shard.safetensors").write_bytes(b"weights")
    (base / ".cache").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "linked.json").write_text("{}")
    (base / "linked").symlink_to(tmp_path / "elsewhere")
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {"hidden_size": hidden_size},
    }
    (base / "config.json").write_text(json.dumps(config))
    return base, config


def test_writes_config_block_and_links_the_rest(tmp_path):
    base, config = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save(torch.full((8,), 2.0), direction)

    main([str(base), str(tmp_path / "out"), "--direction", str(direction), "--lambda", "1.5"])

    out = tmp_path / "out"
    written = json.loads((out / "config.json").read_text())
    block = written.pop("abliteration_config")
    assert written == config
    assert block["lambda"] == 1.5
    assert block["direction"] == pytest.approx([8**-0.5] * 8)
    shard = out / "tensors" / "shard.safetensors"
    assert shard.samefile(base / "tensors" / "shard.safetensors")
    assert (out / "linked" / "linked.json").read_text() == "{}"
    assert not (out / ".cache").exists()


@pytest.mark.parametrize(
    "values, error", [(torch.ones(4), r"shape \(4,\)"), (torch.ones(2, 4), r"shape \(2, 4\)"), (torch.zeros(8), "norm is 0")]
)
def test_rejects_an_unusable_direction(tmp_path, values, error):
    base, _ = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save(values, direction)

    with pytest.raises(SystemExit, match=error):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])


@pytest.mark.parametrize("lam", ["0", "-1", "nan", "inf", "2.5", "1e100", "1e-300"])
def test_rejects_a_bad_lambda(tmp_path, lam):
    base, _ = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="lambda"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction),
              "--lambda", lam])
    assert not (tmp_path / "out").exists()


def test_rejects_an_unknown_architecture(tmp_path):
    base, config = _base(tmp_path)
    config["architectures"] = ["LlamaForCausalLM"]
    (base / "config.json").write_text(json.dumps(config))
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="no adapter"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])


def test_refuses_to_abliterate_twice(tmp_path):
    base, _ = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)
    main([str(base), str(tmp_path / "once"), "--direction", str(direction)])

    with pytest.raises(SystemExit, match="already abliterated"):
        main([str(tmp_path / "once"), str(tmp_path / "twice"), "--direction", str(direction)])


def test_rejects_an_output_inside_the_base(tmp_path):
    base, _ = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="is inside"):
        main([str(base), str(base / "out"), "--direction", str(direction)])
    assert not (base / "out").exists()


def test_rejects_a_symlink_loop_and_leaves_no_output(tmp_path):
    base, _ = _base(tmp_path)
    (base / "tensors" / "loop").symlink_to(base)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="links back"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
@pytest.mark.parametrize("what", ["directory", "file"])
def test_an_unreadable_part_of_the_base_is_an_error_not_a_gap(tmp_path, what):
    # Without os.walk(onerror=...) the unreadable directory is skipped and a
    # checkpoint without its weights is published as complete.
    base, _ = _base(tmp_path)
    (base / "weights").mkdir()
    (base / "weights" / "model.safetensors").write_bytes(b"weights")
    (base / "weights" / "tokenizer.json").write_text("{}")
    locked = base / "weights" if what == "directory" else base / "weights" / "tokenizer.json"
    locked.chmod(0o000)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)
    try:
        with pytest.raises(SystemExit, match="weights"):
            main([str(base), str(tmp_path / "out"), "--direction", str(direction)])
    finally:
        locked.chmod(0o755)
    assert not (tmp_path / "out").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base", "elsewhere", "v.pt"]


def test_links_the_file_behind_a_relative_symlink(tmp_path):
    # A Hugging Face cache snapshot is made of relative symlinks into blobs/.
    base, _ = _base(tmp_path)
    (base / "blobs").mkdir()
    (base / "blobs" / "abc").write_bytes(b"weights")
    (base / "snap.safetensors").symlink_to("blobs/abc")
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    main([str(base), str(tmp_path / "out"), "--direction", str(direction)])

    linked = tmp_path / "out" / "snap.safetensors"
    assert linked.read_bytes() == b"weights"
    assert linked.samefile(base / "blobs" / "abc")


def test_rejects_a_broken_symlink_and_leaves_no_output(tmp_path):
    base, _ = _base(tmp_path)
    (base / "gone.safetensors").symlink_to("blobs/missing")
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="gone.safetensors cannot be resolved"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])
    assert not (tmp_path / "out").exists()


def test_only_weights_are_linked_the_rest_is_copied(tmp_path):
    base, _ = _base(tmp_path)
    (base / "tokenizer.json").write_text("{}")
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    main([str(base), str(tmp_path / "out"), "--direction", str(direction)])

    out = tmp_path / "out"
    assert (out / "tensors" / "shard.safetensors").samefile(
        base / "tensors" / "shard.safetensors"
    )
    assert not (out / "tokenizer.json").samefile(base / "tokenizer.json")
    (out / "tokenizer.json").write_text('{"edited": true}')
    assert (base / "tokenizer.json").read_text() == "{}"


def test_rejects_a_direction_that_is_not_a_tensor(tmp_path):
    base, _ = _base(tmp_path)
    direction = tmp_path / "v.pt"
    torch.save({"direction": torch.ones(8)}, direction)

    with pytest.raises(SystemExit, match="holds a dict"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])


@pytest.mark.parametrize("what", ["missing", "damaged_safetensors", "damaged_pickle"])
def test_an_unreadable_direction_is_a_usage_error_not_a_traceback(tmp_path, what):
    base, _ = _base(tmp_path)
    direction = tmp_path / ("v.safetensors" if what == "damaged_safetensors" else "v.pt")
    if what != "missing":
        direction.write_bytes(b"not a tensor file")

    with pytest.raises(SystemExit, match="cannot read direction"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])
    assert not (tmp_path / "out").exists()


def test_the_shipped_direction_is_found_by_name_and_matches_its_recorded_hash(
    tmp_path, monkeypatch
):
    import hashlib

    from muse_abliterated.cli import BUNDLED_DIRECTIONS

    shipped = BUNDLED_DIRECTIONS / "muse-glimmer-1.5-30b_point28.pt"
    assert shipped.is_file()
    assert hashlib.sha256(shipped.read_bytes()).hexdigest().startswith("bb3f3d13b4182b24")

    base, _ = _base(tmp_path, hidden_size=6656)
    monkeypatch.chdir(tmp_path)  # no file of that name here, so the shipped one is used
    main([str(base), str(tmp_path / "out"), "--direction", "muse-glimmer-1.5-30b_point28",
          "--lambda", "0.875"])

    block = json.loads((tmp_path / "out" / "config.json").read_text())["abliteration_config"]
    assert len(block["direction"]) == 6656
    assert block["lambda"] == 0.875


def test_the_shipped_name_also_works_with_its_suffix(tmp_path, monkeypatch):
    base, _ = _base(tmp_path, hidden_size=6656)
    monkeypatch.chdir(tmp_path)

    main([str(base), str(tmp_path / "out"), "--direction", "muse-glimmer-1.5-30b_point28.pt"])

    assert len(json.loads((tmp_path / "out" / "config.json").read_text())
               ["abliteration_config"]["direction"]) == 6656


def test_a_dangling_symlink_of_the_shipped_name_is_an_error_not_the_shipped_file(
    tmp_path, monkeypatch
):
    base, _ = _base(tmp_path, hidden_size=6656)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "muse-glimmer-1.5-30b_point28").symlink_to(tmp_path / "gone")

    with pytest.raises(SystemExit, match="cannot read direction"):
        main([str(base), str(tmp_path / "out"), "--direction", "muse-glimmer-1.5-30b_point28"])
    assert not (tmp_path / "out").exists()


def test_a_file_in_the_working_directory_wins_over_the_shipped_name(tmp_path, monkeypatch):
    base, _ = _base(tmp_path)
    monkeypatch.chdir(tmp_path)
    torch.save(torch.ones(8), tmp_path / "muse-glimmer-1.5-30b_point28")

    main([str(base), str(tmp_path / "out"), "--direction", "muse-glimmer-1.5-30b_point28"])

    block = json.loads((tmp_path / "out" / "config.json").read_text())["abliteration_config"]
    assert len(block["direction"]) == 8


def test_a_copied_file_is_writable_even_when_its_source_is_read_only(tmp_path):
    base, _ = _base(tmp_path)
    (base / "tokenizer.json").write_text("{}")
    (base / "tokenizer.json").chmod(0o444)
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    main([str(base), str(tmp_path / "out"), "--direction", str(direction)])

    copy = tmp_path / "out" / "tokenizer.json"
    assert copy.stat().st_mode & 0o200
    copy.write_text('{"edited": true}')


def test_rejects_an_existing_output(tmp_path):
    base, _ = _base(tmp_path)
    (tmp_path / "out").mkdir()
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit, match="already exists"):
        main([str(base), str(tmp_path / "out"), "--direction", str(direction)])
    assert list((tmp_path / "out").iterdir()) == []


def test_a_failure_removes_the_parents_it_created(tmp_path):
    base, _ = _base(tmp_path)
    (base / "gone.safetensors").symlink_to("blobs/missing")
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)

    with pytest.raises(SystemExit):
        main([str(base), str(tmp_path / "new" / "deeper" / "out"),
              "--direction", str(direction)])
    assert not (tmp_path / "new").exists()


def test_a_failure_keeps_what_another_process_wrote_into_a_new_parent(tmp_path, monkeypatch):
    base, _ = _base(tmp_path)
    (base / "gone.safetensors").symlink_to("blobs/missing")
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)
    out = tmp_path / "new" / "deeper" / "out"
    # Another run drops a file into a parent this run created.
    original_mkdir = type(out).mkdir

    def mkdir_then_write_sibling(self, *args, **kwargs):
        original_mkdir(self, *args, **kwargs)
        if self.name.startswith(".out."):  # the staging directory
            (tmp_path / "new" / "other.txt").write_text("keep")

    monkeypatch.setattr(type(out), "mkdir", mkdir_then_write_sibling)
    with pytest.raises(SystemExit):
        main([str(base), str(out), "--direction", str(direction)])
    assert (tmp_path / "new" / "other.txt").read_text() == "keep"
    assert not (tmp_path / "new" / "deeper").exists()


def _direction(tmp_path):
    direction = tmp_path / "v.pt"
    torch.save(torch.ones(8), direction)
    return direction


def test_an_interrupt_never_deletes_a_directory_that_replaced_the_staging_one(
    tmp_path, monkeypatch
):
    import muse_abliterated.cli as cli

    base, _ = _base(tmp_path)
    out = tmp_path / "out"
    link_tree = cli._link_tree

    def swap_then_interrupt(src, dst, *rest):
        link_tree(src, dst, *rest)
        dst.rename(tmp_path / "moved")  # the staging name is taken over by someone else
        dst.mkdir()
        (dst / "theirs.txt").write_text("keep")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_link_tree", swap_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        main([str(base), str(out), "--direction", str(_direction(tmp_path))])
    survivors = [p for p in tmp_path.iterdir() if p.name.startswith(".out.")]
    assert [(p / "theirs.txt").read_text() for p in survivors] == ["keep"]
    assert not out.exists()


def test_an_output_that_appears_with_data_is_never_replaced(tmp_path, monkeypatch):
    import muse_abliterated.cli as cli

    base, _ = _base(tmp_path)
    out = tmp_path / "out"
    link_tree = cli._link_tree

    def occupy(src, dst, *rest):
        link_tree(src, dst, *rest)
        out.mkdir()
        (out / "theirs.txt").write_text("keep")

    monkeypatch.setattr(cli, "_link_tree", occupy)
    with pytest.raises(SystemExit, match="appeared meanwhile"):
        main([str(base), str(out), "--direction", str(_direction(tmp_path))])
    assert [p.name for p in out.iterdir()] == ["theirs.txt"]
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out.")] == []


def test_a_dangling_symlink_as_output_is_rejected(tmp_path):
    base, _ = _base(tmp_path)
    (tmp_path / "out").symlink_to(tmp_path / "target")

    with pytest.raises(SystemExit, match="already exists"):
        main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    assert not (tmp_path / "target").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_no_staging_directory_is_left_behind(tmp_path, fail):
    base, _ = _base(tmp_path)
    if fail:
        (base / "gone.safetensors").symlink_to("blobs/missing")
    args = [str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))]
    if fail:
        with pytest.raises(SystemExit):
            main(args)
        assert not (tmp_path / "out").exists()
    else:
        main(args)
        assert (tmp_path / "out" / "config.json").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out.")] == []


def test_the_output_directory_has_the_mode_of_a_plain_mkdir(tmp_path):
    base, _ = _base(tmp_path)
    main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    (tmp_path / "plain").mkdir()
    assert (tmp_path / "out").stat().st_mode == (tmp_path / "plain").stat().st_mode


def test_a_symlinked_parent_is_followed_once(tmp_path):
    base, _ = _base(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    main([str(base), str(tmp_path / "alias" / "out"), "--direction", str(_direction(tmp_path))])
    assert (tmp_path / "real" / "out" / "config.json").exists()
    assert [p.name for p in (tmp_path / "real").iterdir()] == ["out"]


def test_a_linked_directory_that_leads_to_the_output_is_not_copied_into_it(tmp_path):
    base, _ = _base(tmp_path)
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "note.txt").write_text("n")
    (base / "extra").symlink_to(shared)

    main([str(base), str(shared / "new"), "--direction", str(_direction(tmp_path))])

    out = shared / "new"
    assert (out / "extra" / "note.txt").read_text() == "n"
    assert not (out / "extra" / "new").exists()
    assert sorted(p.name for p in (out / "extra").iterdir() if p.name.startswith(".new.")) == []
    assert sorted(p.name for p in shared.iterdir()) == ["new", "note.txt"]


@pytest.mark.parametrize("name", ["tokenizer.json", "model.safetensors"])
def test_nothing_is_written_into_a_file_already_in_the_staging_directory(
    tmp_path, monkeypatch, name
):
    import muse_abliterated.cli as cli

    base, _ = _base(tmp_path)
    (base / name).write_text("{}")
    foreign = tmp_path / "foreign.bin"
    foreign.write_text("theirs")
    link_tree = cli._link_tree

    def plant_then_build(src, dst, *rest):
        (dst / name).hardlink_to(foreign)  # someone linked a file in first
        link_tree(src, dst, *rest)

    monkeypatch.setattr(cli, "_link_tree", plant_then_build)
    with pytest.raises((FileExistsError, SystemExit)):
        main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    assert foreign.read_text() == "theirs"
    assert not (tmp_path / "out").exists()


@pytest.fixture(autouse=True)
def _signal_handlers_are_given_back():
    names = [n for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
    before = {n: signal.getsignal(getattr(signal, n)) for n in names}
    yield
    assert {n: signal.getsignal(getattr(signal, n)) for n in names} == before


@pytest.fixture
def default_signal_handlers():
    """nohup, background shells and CI runners start Python with SIGHUP ignored."""
    names = [n for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
    saved = {n: signal.signal(getattr(signal, n), signal.SIG_DFL) for n in names}
    yield
    for name, handler in saved.items():
        signal.signal(getattr(signal, name), handler)


def _fail_on_second_copy(monkeypatch, how):
    """Let the first copied file through, then ``how()`` while the next is copied."""
    import muse_abliterated.cli as cli

    copy_new, seen = cli._copy_new, []

    def copy_then(src, dst):
        seen.append(dst)
        if len(seen) == 2:
            how()
        copy_new(src, dst)

    monkeypatch.setattr(cli, "_copy_new", copy_then)


def _interrupted_run(tmp_path):
    base, _ = _base(tmp_path)
    (base / "a.json").write_text("{}")
    (base / "b.json").write_text("{}")
    out = tmp_path / "new" / "deeper" / "out"
    return [str(base), str(out), "--direction", str(_direction(tmp_path))]


def test_ctrl_c_in_the_middle_of_the_copy_leaves_nothing(tmp_path, monkeypatch):
    def interrupt():
        raise KeyboardInterrupt

    _fail_on_second_copy(monkeypatch, interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(_interrupted_run(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base", "elsewhere", "v.pt"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_a_killed_run_cleans_up_and_exits_with_the_signal_status(
    tmp_path, monkeypatch, default_signal_handlers, sig
):
    before = signal.getsignal(sig)
    _fail_on_second_copy(monkeypatch, lambda: os.kill(os.getpid(), sig))
    with pytest.raises(SystemExit) as raised:
        main(_interrupted_run(tmp_path))
    assert raised.value.code == 128 + sig
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base", "elsewhere", "v.pt"]
    assert signal.getsignal(sig) == before


@pytest.mark.parametrize("via", ["base", "out"])
def test_an_output_inside_the_base_is_found_through_a_symlink(tmp_path, via):
    base, _ = _base(tmp_path)
    (tmp_path / "alias").symlink_to(base)
    args = (
        [str(tmp_path / "alias"), str(base / "out")]
        if via == "base"
        else [str(base), str(tmp_path / "alias" / "out")]
    )
    with pytest.raises(SystemExit, match="is inside"):
        main([*args, "--direction", str(_direction(tmp_path))])
    assert not (base / "out").exists()


def test_empty_directories_and_git_history(tmp_path):
    base, _ = _base(tmp_path)
    (base / "empty").mkdir()
    (base / ".git" / "lfs").mkdir(parents=True)
    (base / ".git" / "lfs" / "object").write_text("history")
    (base / "sub" / ".git").mkdir(parents=True)  # only the top level is a clone's own

    main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])

    out = tmp_path / "out"
    assert (out / "empty").is_dir()
    assert not (out / ".git").exists()
    assert (out / "sub" / ".git").is_dir()


@pytest.mark.parametrize(
    "patch, error",
    [
        ({"text_config": None, "hidden_size": None}, "no integer hidden_size"),
        # An explicit null or {} is not "absent": the root hidden_size does not stand in.
        ({"text_config": None, "hidden_size": 8}, "no integer hidden_size"),
        ({"text_config": {}, "hidden_size": 8}, "no integer hidden_size"),
        ({"text_config": {}}, "no integer hidden_size"),
        ({"text_config": {"hidden_size": "8"}}, "no integer hidden_size"),
        ({"text_config": "text"}, "no integer hidden_size"),
        ({"text_config": {"hidden_size": True}}, "no integer hidden_size"),
    ],
)
def test_a_config_without_a_hidden_size_is_an_error_message(tmp_path, patch, error):
    base, config = _base(tmp_path)
    (base / "config.json").write_text(json.dumps({**config, **patch}))
    with pytest.raises(SystemExit, match=error):
        main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    assert not (tmp_path / "out").exists()


def test_a_config_that_is_not_an_object_is_an_error_message(tmp_path):
    base, _ = _base(tmp_path)
    (base / "config.json").write_text("[1, 2]")
    with pytest.raises(SystemExit, match="not a JSON object"):
        main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_an_output_parent_that_cannot_be_written_is_an_error_message(tmp_path):
    base, _ = _base(tmp_path)
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro").chmod(0o555)
    try:
        with pytest.raises(SystemExit, match="cannot write"):
            main([str(base), str(tmp_path / "ro" / "out"), "--direction", str(_direction(tmp_path))])
    finally:
        (tmp_path / "ro").chmod(0o755)
    assert list((tmp_path / "ro").iterdir()) == []


def test_the_summary_says_what_was_linked_and_what_was_copied(tmp_path, capsys):
    base, _ = _base(tmp_path)
    (base / "tokenizer.json").write_text("{}")
    main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    summary = capsys.readouterr().out
    assert "1 weight files hard-linked" in summary
    assert "never edit them in place" in summary
    assert "2 files copied" in summary  # tokenizer.json and linked/linked.json
    assert "MUSE_ABLITERATED=1" in summary


def test_a_config_without_text_config_takes_hidden_size_from_the_root(tmp_path):
    base, config = _base(tmp_path)
    (base / "config.json").write_text(
        json.dumps({"architectures": config["architectures"], "hidden_size": 8})
    )
    main([str(base), str(tmp_path / "out"), "--direction", str(_direction(tmp_path))])
    assert (tmp_path / "out" / "config.json").exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_an_ignored_signal_does_not_stop_the_run(tmp_path, monkeypatch, sig):
    # nohup muse-abliterate ... &: closing the terminal must not stop the run.
    _fail_on_second_copy(monkeypatch, lambda: os.kill(os.getpid(), sig))
    previous = signal.signal(sig, signal.SIG_IGN)
    try:
        main(_interrupted_run(tmp_path))
        assert signal.getsignal(sig) is signal.SIG_IGN
    finally:
        signal.signal(sig, previous)
    assert (tmp_path / "new" / "deeper" / "out" / "config.json").exists()


def test_a_run_outside_the_main_thread_leaves_signal_handlers_alone(
    tmp_path, monkeypatch, default_signal_handlers
):
    # Python allows signal.signal in the main thread only; a library caller may not be on it.
    import threading

    during, errors = [], []
    _fail_on_second_copy(monkeypatch, lambda: during.append(signal.getsignal(signal.SIGTERM)))

    def run():
        try:
            main(_interrupted_run(tmp_path))
        except BaseException as error:  # reported below, on the test's own thread
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert errors == []
    assert during == [signal.SIG_DFL]
    assert (tmp_path / "new" / "deeper" / "out" / "config.json").exists()
