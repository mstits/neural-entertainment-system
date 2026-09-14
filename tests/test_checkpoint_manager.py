"""BL-44: `vanilla_ppo_iter_*.pt` carries a format version and resume refuses
a file without it, or with one this build does not speak.

The payload was a plain dict that grew a key at a time, and `resume()`
resolved each addition with an `if key in state` guard. Nothing recorded
which format a file was written in, so a checkpoint from before a
mechanism existed and one whose mechanism was off this run looked the
same. `save_iter` now stamps `ckpt_version` and `resume` checks it before
loading a single tensor. A missing field is refused, never defaulted: a
default is a guess about history (MISTAKES.md 2026-08-27, "Resumed an
archive from before the mechanism existed").

These tests drive the REAL `save_iter` and the REAL `resume` through
`CheckpointManager` on the ROM-free `_bare_tile_trainer` shell.
"""

from __future__ import annotations

import logging
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.training.checkpoint_manager import CheckpointManager
from tests.test_vanilla_ppo_characterization import _bare_tile_trainer


def _seed_all(seed: int = 1234) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _cpu_state(net) -> dict:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def _manager(trainer) -> CheckpointManager:
    return CheckpointManager(
        trainer,
        checkpoint_dir=trainer.checkpoint_dir,
        device=torch.device("cpu"),
    )


def _save_iter(trainer, net, opt, *, it: int) -> bool:
    """Drive the REAL `save_iter` with the minimal collaborators."""
    return _manager(trainer).save_iter(
        net=net,
        optimizer=opt,
        adv_net=None,
        adv_opt=None,
        bwd_on=False,
        bwd_sched=None,
        anticollapse=(None, float("-inf"), 0),
        it=it,
        global_it=it,
    )


def _shell_with_net(tmp: Path):
    t = _bare_tile_trainer(tmp)
    net = t._make_network()
    net.to("cpu")
    opt = t._build_ppo_optimizer(net)
    return t, net, opt


def _write_raw(tmp: Path, iter_n: int, net, opt, **extra) -> Path:
    """Write a payload the way a checkpoint from before the version stamp
    looked: the three original keys and nothing else, plus `extra`."""
    path = tmp / f"vanilla_ppo_iter_{iter_n:05d}.pt"
    torch.save(
        {
            "iter": iter_n,
            "net_state_dict": _cpu_state(net),
            "optimizer_state_dict": opt.state_dict(),
            **extra,
        },
        str(path),
    )
    return path


def test_save_iter_stamps_ckpt_version() -> None:
    """The real writer puts `ckpt_version` in the payload, equal to the
    version this build speaks."""
    _seed_all()
    with tempfile.TemporaryDirectory(prefix="bl44_stamp_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        assert _save_iter(t, net, opt, it=10) is True
        payload = torch.load(
            str(tmp / "vanilla_ppo_iter_00010.pt"), map_location="cpu",
            weights_only=True,
        )
        assert CheckpointManager.CKPT_VERSION_KEY == "ckpt_version"
        assert payload["ckpt_version"] == CheckpointManager.CKPT_VERSION
        assert payload["ckpt_version"] == 1


def test_resume_roundtrips_ckpt_version_and_logs_it(caplog) -> None:
    """A real save resumes through the real reader, and the resume log line
    states which format it loaded."""
    _seed_all()
    with tempfile.TemporaryDirectory(prefix="bl44_roundtrip_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        assert _save_iter(t, net, opt, it=10) is True

        t2, net2, opt2 = _shell_with_net(tmp)
        with caplog.at_level(logging.INFO, "src.training.checkpoint_manager"):
            iter_offset = _manager(t2).resume(net2, opt2, fresh_start=False)

        assert iter_offset == 10
        assert t2._vppo_resumed_from_iter == 10
        resumed = [m for m in caplog.messages if "RESUMED" in m]
        assert resumed, caplog.messages
        assert "ckpt_version 1" in resumed[0], resumed[0]


def test_resume_refuses_checkpoint_without_ckpt_version_naming_the_field() -> None:
    """The gate: a checkpoint without the field is refused at resume with
    the field named. Nothing is loaded from it, and the file is left where
    it is (it is not torn, so it is not quarantined)."""
    _seed_all()
    with tempfile.TemporaryDirectory(prefix="bl44_missing_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        path = _write_raw(tmp, 20, net, opt)

        t2, net2, opt2 = _shell_with_net(tmp)
        before = _cpu_state(net2)
        with pytest.raises(ValueError, match="ckpt_version") as excinfo:
            _manager(t2).resume(net2, opt2, fresh_start=False)

        msg = str(excinfo.value)
        assert "no 'ckpt_version' field" in msg, msg
        assert path.name in msg, msg
        assert "does not default" in msg, msg
        # Nothing was loaded and nothing was staged.
        after = _cpu_state(net2)
        assert all(torch.equal(before[k], after[k]) for k in before)
        assert t2._vppo_resumed_from_iter is None
        # The file stays put; it is an old format, not a torn file.
        assert path.exists()
        assert list(tmp.glob("*.corrupt")) == []


def test_resume_refuses_checkpoint_with_a_version_this_build_does_not_speak() -> None:
    """A stamped checkpoint from a newer (or older) format is refused by
    name with both versions in the message."""
    _seed_all()
    with tempfile.TemporaryDirectory(prefix="bl44_mismatch_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        other = CheckpointManager.CKPT_VERSION + 1
        path = _write_raw(tmp, 30, net, opt, ckpt_version=other)

        t2, net2, opt2 = _shell_with_net(tmp)
        with pytest.raises(ValueError, match="ckpt_version") as excinfo:
            _manager(t2).resume(net2, opt2, fresh_start=False)

        msg = str(excinfo.value)
        assert f"ckpt_version={other}" in msg, msg
        assert f"ckpt_version={CheckpointManager.CKPT_VERSION}" in msg, msg
        assert path.name in msg, msg
        assert t2._vppo_resumed_from_iter is None
        assert path.exists()


def test_old_format_checkpoint_is_not_quarantined_or_skipped() -> None:
    """A refused file must not be renamed aside so the scan falls through to
    an older candidate of the same format and ends in a from-scratch
    restart. The newest file is refused, the older one is never opened."""
    _seed_all()
    with tempfile.TemporaryDirectory(prefix="bl44_noskip_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        older = _write_raw(tmp, 10, net, opt)
        newer = _write_raw(tmp, 20, net, opt)

        t2, net2, opt2 = _shell_with_net(tmp)
        with pytest.raises(ValueError) as excinfo:
            _manager(t2).resume(net2, opt2, fresh_start=False)

        assert newer.name in str(excinfo.value)
        assert older.name not in str(excinfo.value)
        assert sorted(p.name for p in tmp.iterdir()) == [older.name, newer.name]
