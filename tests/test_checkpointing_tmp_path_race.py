"""`checkpointing.py`'s tmp paths must be per-writer, not deterministic.

The pid plus uuid salt that fixed the torn-tmp race in
`checkpoint_manager.save_iter` (commit 3efbf8d, pinned by
`tests/test_checkpoint_manager_tmp_path_race.py`) never reached this
module. `save_checkpoint_atomic` built its GA tmp name and the
`curriculum.json` tmp name from the final name alone, and `save_winner`
did the same for `winners/best.pt` and `best.json`. Two writers on one
checkpoint dir therefore opened the identical tmp inode, torch.save's
buffered writes could interleave, and whichever os.replace ran last
promoted the torn blob. For `best.pt` that is the worst place to be
torn: it is excluded from rotation on purpose and has no older sibling
to fall back to.

These tests drive the REAL `save_winner` and `save_checkpoint_atomic`.
The concurrent tests hold both writers at `os.replace` behind a barrier
so both have finished writing their tmp file before either promotes
it. With a shared tmp name that sequence is a deterministic failure:
the first replace moves the file and the second raises
FileNotFoundError, or the promoted file is a blend of two writes. With
per-writer names each thread promotes its own whole file. Reverting
the salt turns these red.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from unittest import mock

import torch

from src.training.checkpointing import (
    load_winner,
    save_checkpoint_atomic,
    save_winner,
    winner_paths,
)


class _TorchGA:
    """A GA stand-in whose save_checkpoint is a real torch.save, so the
    tmp file is written through the same buffered path the race hits."""

    def __init__(self, bias: float) -> None:
        self.bias = bias

    def save_checkpoint(self, path: str) -> None:
        torch.save({"genome": torch.full((4096,), self.bias)}, path)


class _Curriculum:
    def __init__(self, stage: str) -> None:
        self._stage = stage

    def state_dict(self) -> dict:
        return {"stage": self._stage, "episodes": 0}


def _state(bias: float) -> dict:
    return {"w": torch.full((4096,), bias)}


class _ReplaceSpy:
    """Records every tmp path handed to os.replace and, when given a
    barrier, holds each caller there until every writer has arrived."""

    def __init__(self, barrier: threading.Barrier | None = None) -> None:
        self.seen: list[str] = []
        self.barrier = barrier
        self._lock = threading.Lock()
        self._real = os.replace

    def __call__(self, src_path, dst_path):
        with self._lock:
            self.seen.append(str(src_path))
        if self.barrier is not None:
            self.barrier.wait(timeout=30)
        return self._real(src_path, dst_path)


def _patched_replace(spy: _ReplaceSpy):
    return mock.patch("src.training.checkpointing.os.replace", side_effect=spy)


def _run_writers(
    fns, barrier: threading.Barrier | None = None
) -> list[BaseException]:
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _wrap(fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            with lock:
                errors.append(exc)
            # A writer that died must not leave its partner waiting out
            # the barrier timeout; break it so the failure is immediate.
            if barrier is not None:
                barrier.abort()

    threads = [threading.Thread(target=_wrap, args=(fn,)) for fn in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "writer thread hung"
    return errors


# --------------------------------------------------------------------------- #
# save_winner
# --------------------------------------------------------------------------- #


def test_save_winner_tmp_path_is_not_deterministic_across_writers(
    tmp_path: Path,
) -> None:
    """Two winner saves must never target the identical tmp file for
    `best.pt` or for `best.json`. Before the fix both tmp names were
    derived from the final name alone, so every writer shared them."""
    spy = _ReplaceSpy()
    with _patched_replace(spy):
        assert save_winner(_state(1.0), "mario", 0.5, tmp_path, source_iter=10)
        assert save_winner(_state(2.0), "mario", 0.6, tmp_path, source_iter=20)

    # pt, json, pt, json
    assert len(spy.seen) == 4
    pt_tmps = [p for p in spy.seen if "best.pt" in p]
    json_tmps = [p for p in spy.seen if "best.json" in p]
    assert len(pt_tmps) == 2 and len(json_tmps) == 2
    assert pt_tmps[0] != pt_tmps[1], (
        "two save_winner calls produced the identical best.pt tmp path"
    )
    assert json_tmps[0] != json_tmps[1], (
        "two save_winner calls produced the identical best.json tmp path"
    )
    for p in spy.seen:
        assert f".tmp.{os.getpid()}." in p, (
            f"tmp path {p!r} is not salted with the writer's pid"
        )


def test_concurrent_save_winner_does_not_corrupt_best_pt(
    tmp_path: Path,
) -> None:
    """Two threads standing in for two processes that share an `out_dir`
    and both decide, at the same moment, that they hold the new best.
    Both are held at os.replace until both have written their tmp
    file. Whichever promotion lands last must leave one WHOLE, loadable
    `best.pt` whose tensor is entirely one writer's, never a blend and
    never a torn file, and its sidecar must parse."""
    barrier = threading.Barrier(2)
    spy = _ReplaceSpy(barrier=barrier)

    def _writer(bias: float):
        def run():
            save_winner(_state(bias), "mario", 0.5, tmp_path, source_iter=10)
        return run

    with _patched_replace(spy):
        errors = _run_writers([_writer(1.0), _writer(2.0)], barrier)

    assert not errors, f"writer thread(s) raised: {errors}"
    assert len(spy.seen) == 4
    assert len(set(spy.seen)) == 4, f"tmp paths were shared: {spy.seen}"

    best_pt, best_json = winner_paths(tmp_path)
    assert best_pt.exists() and best_json.exists()
    blob = load_winner("mario", tmp_path)
    assert blob is not None, "best.pt did not load as a whole checkpoint"
    w = blob["net_state_dict"]["w"]
    assert w.shape == (4096,)
    assert w.min().item() == w.max().item(), "best.pt is a blend of two writers"
    assert w[0].item() in (1.0, 2.0)
    assert blob["metric_value"] == 0.5
    meta = json.loads(best_json.read_text())
    assert meta["metric_value"] == 0.5

    leftovers = list((tmp_path / "winners").glob("*.tmp*"))
    assert leftovers == [], f"tmp file(s) left behind: {leftovers}"


# --------------------------------------------------------------------------- #
# save_checkpoint_atomic
# --------------------------------------------------------------------------- #


def test_save_checkpoint_atomic_tmp_path_is_not_deterministic_across_writers(
    tmp_path: Path,
) -> None:
    """Two saves of the same gen file must never share a tmp path for the
    GA file or for `curriculum.json`."""
    target = tmp_path / "gen_00010.pt"
    spy = _ReplaceSpy()
    with _patched_replace(spy):
        save_checkpoint_atomic(target, _TorchGA(1.0), _Curriculum("a"), tmp_path)
        save_checkpoint_atomic(target, _TorchGA(2.0), _Curriculum("b"), tmp_path)

    assert len(spy.seen) == 4
    ga_tmps = [p for p in spy.seen if "gen_00010.pt" in p]
    curr_tmps = [p for p in spy.seen if "curriculum.json" in p]
    assert len(ga_tmps) == 2 and len(curr_tmps) == 2
    assert ga_tmps[0] != ga_tmps[1]
    assert curr_tmps[0] != curr_tmps[1]
    for p in spy.seen:
        assert f".tmp.{os.getpid()}." in p, (
            f"tmp path {p!r} is not salted with the writer's pid"
        )


def test_concurrent_save_checkpoint_atomic_does_not_corrupt(
    tmp_path: Path,
) -> None:
    """Two writers on the same gen file and the same `curriculum.json`,
    both held at os.replace until both tmp files are written. The
    promoted GA file must load as one writer's whole tensor and the
    curriculum must parse as one writer's state."""
    target = tmp_path / "gen_00010.pt"
    barrier = threading.Barrier(2)
    spy = _ReplaceSpy(barrier=barrier)

    def _writer(bias: float, stage: str):
        def run():
            save_checkpoint_atomic(
                target, _TorchGA(bias), _Curriculum(stage), tmp_path
            )
        return run

    with _patched_replace(spy):
        errors = _run_writers([_writer(1.0, "a"), _writer(2.0, "b")], barrier)

    assert not errors, f"writer thread(s) raised: {errors}"
    assert len(spy.seen) == 4
    assert len(set(spy.seen)) == 4, f"tmp paths were shared: {spy.seen}"

    payload = torch.load(str(target), map_location="cpu")
    g = payload["genome"]
    assert g.shape == (4096,)
    assert g.min().item() == g.max().item(), "gen file is a blend of two writers"
    assert g[0].item() in (1.0, 2.0)
    curr = json.loads((tmp_path / "curriculum.json").read_text())
    assert curr["stage"] in ("a", "b")

    leftovers = list(tmp_path.glob("*.tmp*"))
    assert leftovers == [], f"tmp file(s) left behind: {leftovers}"
