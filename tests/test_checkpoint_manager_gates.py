"""Resume-safety gates on src/training/checkpoint_manager.py.

AUTHORED STATICALLY 2026-12-18 — run before merge.

Three gates the 2026-12-17 audit added to the vanilla-PPO resume path,
pinned here because nothing else exercises them:

  * format_version gate — a payload stamped NEWER than
    `_FORMAT_VERSION` is refused with a ValueError naming the file,
    deliberately OUTSIDE the tear-tolerance try/except so an intact
    newer-format file is never quarantined as .corrupt. The flip side
    is pinned too: a payload with NO `format_version` (the legacy
    layout every pre-2026-12-17 checkpoint carries) still loads, and
    the current version stamp loads — legacy compat cannot rot.
  * the resume scan skips a non-numeric checkpoint stem without
    crashing (`vanilla_ppo_iter_backup.pt` used to `int()`-crash EVERY
    resume) and deliberately does NOT quarantine it — a non-numeric
    name may not be a checkpoint at all, and renaming a hand-placed
    file would be destructive.
  * a payload without `rng_state` resumes with a loud log.warning —
    the silent-reseed defect: every stream below was freshly seeded at
    process start and stays that way, so the resume is a NEARBY run,
    not a continuation of the interrupted run's draw sequence.

The trainer side of the manager is a duck-typed shell: `resume` only
READS `checkpoint_dir` + `device` and WRITES the `_pending_*` /
`_vppo_resumed_from_iter` / `_gx_counts` attributes — no Trainer boot,
no ROM, no pool.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.training.checkpoint_manager import (
    _FORMAT_VERSION,
    CheckpointManager,
)


class _TinyNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 3)


def _payload(iter_: int = 10, **extra) -> dict:
    """A payload shaped exactly as save_iter writes it: net + optimizer
    state_dicts + the absolute iter, plus any extra keys."""
    net = _TinyNet()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    return {
        "iter": iter_,
        "net_state_dict": net.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        **extra,
    }


def _shell(tmp_path: Path) -> SimpleNamespace:
    """The trainer attributes `resume` touches — reads: checkpoint_dir
    and device; writes: the `_pending_*` / resume-marker attributes."""
    return SimpleNamespace(
        checkpoint_dir=tmp_path, device=torch.device("cpu"))


def _mgr(tmp_path: Path) -> tuple[CheckpointManager, SimpleNamespace]:
    shell = _shell(tmp_path)
    return (
        CheckpointManager(shell, checkpoint_dir=tmp_path,
                          device=torch.device("cpu")),
        shell,
    )


def _fresh_pair() -> tuple:
    net = _TinyNet()
    return net, torch.optim.SGD(net.parameters(), lr=0.1)


def test_resume_refuses_newer_format_version(tmp_path: Path) -> None:
    """A payload stamped newer than the loader's `_FORMAT_VERSION` must
    fail LOUD (ValueError naming the file), not load partially — and
    the refusal sits outside the tear-tolerance loop, so the intact
    newer-format file is left on disk rather than quarantined as
    .corrupt."""
    torch.save(
        _payload(iter_=10, format_version=_FORMAT_VERSION + 1),
        str(tmp_path / "vanilla_ppo_iter_00010.pt"),
    )
    mgr, shell = _mgr(tmp_path)
    net, opt = _fresh_pair()
    with pytest.raises(ValueError, match="format_version"):
        mgr.resume(net, optimizer=opt)
    assert (tmp_path / "vanilla_ppo_iter_00010.pt").exists()
    assert not (tmp_path / "vanilla_ppo_iter_00010.pt.corrupt").exists()
    assert shell._vppo_resumed_from_iter is None


def test_resume_accepts_unversioned_legacy_payload(tmp_path: Path) -> None:
    """A payload with NO `format_version` is the legacy layout — the
    gate must treat absence as accepted, or every pre-2026-12-17
    checkpoint stops resuming."""
    payload = _payload(iter_=10)
    assert "format_version" not in payload
    torch.save(payload, str(tmp_path / "vanilla_ppo_iter_00010.pt"))
    mgr, shell = _mgr(tmp_path)
    net, opt = _fresh_pair()
    off = mgr.resume(net, optimizer=opt)
    assert off == 10
    assert shell._vppo_resumed_from_iter == 10
    assert torch.equal(
        net.state_dict()["fc.weight"], payload["net_state_dict"]["fc.weight"]
    )


def test_resume_accepts_current_format_version_stamp(tmp_path: Path) -> None:
    """`format_version: 1` is what save_iter stamps today — a payload
    stamped at (not above) the loader's version must load."""
    torch.save(
        _payload(iter_=4, format_version=_FORMAT_VERSION),
        str(tmp_path / "vanilla_ppo_iter_00004.pt"),
    )
    mgr, shell = _mgr(tmp_path)
    net, opt = _fresh_pair()
    assert mgr.resume(net, optimizer=opt) == 4
    assert shell._vppo_resumed_from_iter == 4


def test_resume_scan_skips_non_numeric_stem(tmp_path: Path, capsys) -> None:
    """One malformed sibling (`vanilla_ppo_iter_backup.pt`) must not
    crash every resume: the scan skips it with a stderr note and still
    loads the numeric checkpoint beside it. The skipper is deliberately
    NOT a quarantine — the hand-placed file must survive the scan
    untouched."""
    (tmp_path / "vanilla_ppo_iter_backup.pt").write_bytes(
        b"not-a-checkpoint")
    torch.save(
        _payload(iter_=3), str(tmp_path / "vanilla_ppo_iter_00003.pt"))
    mgr, _ = _mgr(tmp_path)
    net, opt = _fresh_pair()
    off = mgr.resume(net, optimizer=opt)
    assert off == 3
    err = capsys.readouterr().err
    assert "non-numeric checkpoint name" in err
    assert "vanilla_ppo_iter_backup.pt" in err
    assert (tmp_path / "vanilla_ppo_iter_backup.pt").exists()
    assert not list(tmp_path.glob("*.corrupt"))


def test_resume_warns_when_payload_has_no_rng_state(
    tmp_path: Path, caplog,
) -> None:
    """No `rng_state` in the payload means every stream was freshly
    seeded at process start and stays that way — the resume must say so
    loudly, not silently reseed."""
    torch.save(
        _payload(iter_=7), str(tmp_path / "vanilla_ppo_iter_00007.pt"))
    mgr, shell = _mgr(tmp_path)
    net, opt = _fresh_pair()
    with caplog.at_level(
            logging.WARNING, logger="src.training.checkpoint_manager"):
        off = mgr.resume(net, optimizer=opt)
    assert off == 7
    assert shell._vppo_resumed_from_iter == 7
    assert any(
        "no rng_state" in r.getMessage() for r in caplog.records
    ), "a rng_state-less resume must warn, not silently reseed"
