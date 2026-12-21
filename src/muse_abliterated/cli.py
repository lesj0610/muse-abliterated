# SPDX-License-Identifier: Apache-2.0
"""Write an abliterated checkpoint: the base files (weights hard-linked where
possible) plus an ``abliteration_config`` block in config.json."""

import argparse
import json
import os
import shutil
import signal
import stat
import threading
import uuid
from pathlib import Path

import torch

from . import ENV
from .adapters import find_adapter
from .direction import fold_lambda, unit_direction


BUNDLED_DIRECTIONS = Path(__file__).parent / "directions"


def _resolve_direction(path: Path) -> Path:
    """A bare name (``muse-glimmer-1.5-30b_point28``, with or without ``.pt``) is a
    direction shipped in the package, unless something of that name exists here."""
    if len(path.parts) == 1 and not (path.exists() or path.is_symlink()):
        bundled = BUNDLED_DIRECTIONS / f"{path.name.removesuffix('.pt')}.pt"
        if bundled.is_file():
            return bundled
    return path


def _load_direction(path: Path) -> torch.Tensor:
    try:
        return _read_direction(path)
    except Exception as error:  # a missing, damaged or unsupported file is a usage error
        raise SystemExit(f"cannot read direction {path}: {error}") from None


def _read_direction(path: Path) -> torch.Tensor:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        tensors = list(load_file(path).values())
        if len(tensors) != 1:
            raise SystemExit(f"{path} holds {len(tensors)} tensors, expected one")
        return tensors[0]
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor):
        raise SystemExit(f"{path} holds a {type(tensor).__name__}, expected one tensor")
    return tensor


# Hard-linked, not copied: big and never edited. A hard link shares storage with
# the base file, so these files of the new checkpoint must not be rewritten in
# place. Everything else (tokenizer, templates, small json) is copied and can be
# edited freely.
WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".gguf"})

# Top-level entries that are not checkpoint files: huggingface_hub download
# state, and a git clone's history (LFS objects there would be copied whole).
NOT_CHECKPOINT = frozenset({".cache", ".git"})


def _copy_new(src: Path, dst: Path) -> None:
    """``shutil.copy2`` that fails instead of writing into an existing file."""
    try:
        with open(src, "rb") as source, open(dst, "xb") as target:
            shutil.copyfileobj(source, target)
        shutil.copystat(src, dst)
        os.chmod(dst, dst.stat().st_mode | stat.S_IWUSR)  # a copy is ours to edit
    except FileExistsError:
        raise SystemExit(f"{dst} exists already") from None
    except OSError as error:
        raise SystemExit(f"cannot copy {src} to {dst}: {error.strerror}") from None


def _walk_error(error: OSError) -> None:
    """``os.walk`` skips a directory it cannot list unless told otherwise; a
    checkpoint copied without it would be published incomplete."""
    raise SystemExit(f"cannot read {error.filename}: {error.strerror}")


def _link_tree(
    base: Path, out: Path, skip: frozenset[Path] = frozenset()
) -> tuple[int, int]:
    """Put every file of ``base`` into ``out`` except config.json: weight files
    hard-linked (copied across filesystems), the rest copied. Directories whose
    real path is in ``skip`` are left out: a linked directory of ``base`` can
    lead to where the output is being built. Returns how many files were
    hard-linked and how many copied."""
    linked = copied = 0
    # followlinks: a checkpoint may symlink whole directories (e.g. tensors/).
    for root, dirs, files in os.walk(base, followlinks=True, onerror=_walk_error):
        rel = Path(root).relative_to(base)
        real = Path(root).resolve()
        if real in {base.joinpath(*rel.parts[:i]).resolve() for i in range(len(rel.parts))}:
            raise SystemExit(f"{root} links back to one of its own parent directories")
        top = rel == Path(".")
        dirs[:] = sorted(
            d
            for d in dirs
            if not (top and d in NOT_CHECKPOINT) and (Path(root) / d).resolve() not in skip
        )
        (out / rel).mkdir(exist_ok=top)  # never reuse a directory that is already there
        for name in sorted(files):
            if top and name == "config.json":
                continue
            # Link the file itself: on Linux link() would copy a symlink (a
            # Hugging Face cache snapshot is made of them) and its relative
            # target breaks in the new directory.
            try:
                src = (Path(root) / name).resolve(strict=True)
            except (OSError, RuntimeError):
                raise SystemExit(
                    f"{Path(root) / name} cannot be resolved (broken or looping "
                    "symlink, or not accessible)"
                )
            dst = out / rel / name
            # By the name in the checkpoint: a Hugging Face blob is named by hash.
            if Path(name).suffix in WEIGHT_SUFFIXES:
                try:
                    os.link(src, dst)
                    linked += 1
                    continue
                except FileExistsError:
                    raise SystemExit(f"{dst} exists already") from None
                except OSError:
                    pass  # another file system, or one that cannot link
            _copy_new(src, dst)
            copied += 1
    return linked, copied


def _is_dir_with_identity(path: Path, identity: tuple[int, int] | None) -> bool:
    if identity is None:
        return False
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == identity


def _publish(base: Path, out: Path, config: dict) -> tuple[int, int]:
    """Build the checkpoint in a private staging directory next to ``out`` and
    rename it to ``out`` once complete. The rename never replaces data: it fails
    if ``out`` is a file or a non-empty directory. A failure removes only what
    this run made: its staging directory, if the name still refers to the
    directory it created, and the parents it created while they are still empty.
    Whatever another process put under those names stays. (Guarded by the
    directory's identity at the moment of removal, not by a lock: a process that
    swaps a directory in within that instant is not defended against.)
    Returns the numbers of files hard-linked and copied."""
    made: list[Path] = []  # parent directories this run created, outermost first
    stage = None
    stage_id = None
    try:
        for parent in reversed([p for p in out.parents if not p.exists()]):
            try:
                parent.mkdir()
            except FileExistsError:
                continue  # created by someone else meanwhile: not ours to remove
            made.append(parent)
        stage = out.parent / f".{out.name}.{uuid.uuid4().hex[:12]}"
        stage.mkdir()  # default mode, so the published directory matches a plain mkdir
        info = stage.lstat()
        stage_id = (info.st_dev, info.st_ino)
        counts = _link_tree(base, stage, frozenset({stage.resolve(), out}))
        with open(stage / "config.json", "x", encoding="utf-8") as handle:
            handle.write(json.dumps(config, indent=2) + "\n")
        try:
            os.rename(stage, out)
        except OSError:
            if out.exists() or out.is_symlink():
                raise SystemExit(f"{out} appeared meanwhile; pick a new output directory") from None
            raise
        stage = None
        return counts
    except BaseException:
        if stage is not None and _is_dir_with_identity(stage, stage_id):
            shutil.rmtree(stage, ignore_errors=True)
        for directory in reversed(made):
            try:
                directory.rmdir()
            except OSError:
                break
        raise


def _exit_on_signal(signum: int, frame) -> None:
    """Turn SIGTERM/SIGHUP into an exit, so a killed run cleans up as Ctrl-C does."""
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="muse-abliterate", description=__doc__)
    parser.add_argument("base", type=Path, help="base checkpoint directory")
    parser.add_argument("out", type=Path, help="output directory, must not exist")
    parser.add_argument(
        "--direction",
        type=Path,
        required=True,
        help="refusal direction: one hidden_size tensor (.pt or .safetensors), or the "
        "name of one shipped in the package (muse-glimmer-1.5-30b_point28)",
    )
    parser.add_argument("--lambda", dest="lam", type=float, default=1.0)
    parser.add_argument("--source", help="where the direction came from")
    args = parser.parse_args(argv)
    config_path = args.base / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read {config_path}: {error}") from None
    if not isinstance(config, dict):
        raise SystemExit(f"{config_path} is not a JSON object")
    architectures = config.get("architectures") or []
    if not any(find_adapter(a) for a in architectures):
        raise SystemExit(f"no adapter for {architectures}")
    if "abliteration_config" in config:
        raise SystemExit(f"{args.base} is already abliterated")
    # The root holds hidden_size only when there is no text_config at all: an
    # explicit null or {} is normalised by Transformers to the model's default.
    text_config = config["text_config"] if "text_config" in config else config
    hidden_size = text_config.get("hidden_size") if isinstance(text_config, dict) else None
    if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
        raise SystemExit(f"{config_path} has no integer hidden_size")
    try:
        unit = unit_direction(_load_direction(_resolve_direction(args.direction)), hidden_size)
        fold_lambda(unit, args.lam)  # the checks the server runs at startup
    except ValueError as error:
        raise SystemExit(str(error)) from None
    block = {"lambda": args.lam, "direction": unit.tolist()}
    if args.source:
        block["source"] = args.source
    config["abliteration_config"] = block

    base, out = args.base.resolve(), args.out.resolve()
    if out == base or base in out.parents:
        raise SystemExit(f"{args.out} is inside {args.base}; pick another output directory")
    # By the name given, before it is resolved: a dangling symlink resolves to a
    # free name behind it.
    if args.out.is_symlink() or out.exists():
        raise SystemExit(f"{args.out} already exists; pick a new output directory")
    # Only signals still at their default action: one that is ignored (nohup) or
    # handled by an embedding program stays as it was.
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None and signal.getsignal(sig) is signal.SIG_DFL:
                handlers[sig] = signal.signal(sig, _exit_on_signal)
    try:
        linked, copied = _publish(args.base, out, config)
    except OSError as error:
        raise SystemExit(f"cannot write {out}: {error.strerror or error}") from None
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    print(
        f"wrote {out}: {linked} weight files hard-linked to {base} (never edit them "
        f"in place), {copied} files copied\n"
        f"serve it with {ENV}=1 set, or it runs unabliterated"
    )


if __name__ == "__main__":
    main()
