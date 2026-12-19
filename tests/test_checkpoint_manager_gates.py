"""Resume-safety gates on src/training/checkpoint_manager.py.

Two gates on the vanilla-PPO resume path that nothing else exercises.
The `ckpt_version` refusal is pinned in tests/test_checkpoint_manager.py.

  * the resume scan skips a non-numeric checkpoint stem without
    crashing (`vanilla_ppo_iter_backup.pt` used to `int()`-crash EVERY
    resume) and deliberately does NOT quarantine it -- a non-numeric
    name may not be a checkpoint at all, and renaming a hand-placed
    file would be destructive.
  * a payload without `rng_state` resumes with a loud log.warning --
    the silent-reseed defect: every stream below was freshly seeded at
    process start and stays that way, so the resume is a NEARBY run,
    not a continuation of the interrupted run's draw sequence.

The trainer side of the manager is a duck-typed shell: `resume` only
READS `checkpoint_dir` + `device` and WRITES the `_pending_*` /
`_vppo_resumed_from_iter` / `_gx_counts` attributes -- no Trainer boot,
no ROM, no pool.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import torch

from src.training.checkpoint_manager import CheckpointManager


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
        CheckpointManager.CKPT_VERSION_KEY: CheckpointManager.CKPT_VERSION,
        **extra,
    }


def _shell(tmp_path: Path) -> SimpleNamespace:
    """The trainer attributes `resume` touches -- reads: checkpoint_dir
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


def test_resume_scan_skips_non_numeric_stem(tmp_path: Path, capsys) -> None:
    """One malformed sibling (`vanilla_ppo_iter_backup.pt`) must not
    crash every resume: the scan skips it with a stderr note and still
    loads the numeric checkpoint beside it. The skipper is deliberately
    NOT a quarantine -- the hand-placed file must survive the scan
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
    seeded at process start and stays that way -- the resume must say so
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
