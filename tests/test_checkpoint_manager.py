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


# --------------------------------------------------------------------------- #
# BL-43, trainer half: one save-failure counter, one halt, for iter saves
# and winner saves alike.
# --------------------------------------------------------------------------- #


def _enospc() -> OSError:
    return OSError(28, "No space left on device")


def _capture_notify(monkeypatch) -> list:
    """Replace the macOS notifier with a recorder; returns the call list."""
    import src.training.notifications as notifications

    calls: list = []

    def _fake(title, message, *, subtitle=None):
        calls.append((title, message))
        return True

    monkeypatch.setattr(notifications, "notify_macos", _fake)
    return calls


def test_record_save_failure_halts_and_notifies_at_the_limit(
    monkeypatch, caplog,
) -> None:
    """The gate's second half at the manager: SAVE_FAILURE_LIMIT failed
    saves reported through `record_save_failure` raise the halt and send
    the notification; one fewer does neither."""
    with tempfile.TemporaryDirectory(prefix="bl43_limit_") as _tmp:
        t = _bare_tile_trainer(Path(_tmp))
        mgr = _manager(t)
        calls = _capture_notify(monkeypatch)
        limit = CheckpointManager.SAVE_FAILURE_LIMIT
        assert limit == 3

        with caplog.at_level(logging.WARNING, "src.training.checkpoint_manager"):
            for _ in range(limit - 1):
                mgr.record_save_failure(_enospc())
        assert calls == []
        assert mgr._consecutive_save_failures == limit - 1

        with pytest.raises(RuntimeError, match="3 consecutive") as excinfo:
            mgr.record_save_failure(_enospc())
        assert "No space left on device" in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, OSError)
        assert excinfo.value.__cause__.errno == 28
        assert len(calls) == 1
        title, message = calls[0]
        assert title == "Training halted: checkpoint saves failing"
        assert "3 consecutive" in message
        assert str(t.checkpoint_dir) in message
        warned = [m for m in caplog.messages if "save failed" in m]
        assert len(warned) == limit


def test_winner_save_enospc_three_times_halts_through_the_manager(
    monkeypatch,
) -> None:
    """`save_winner` raising ENOSPC, caught the way the five trainer sites
    catch it and reported to `record_save_failure`, halts and notifies on
    the third failure. Before BL-43 these writes logged and continued."""
    from src.training.checkpointing import save_winner

    def _no_space(*args, **kwargs):
        raise _enospc()

    monkeypatch.setattr(torch, "save", _no_space)
    with tempfile.TemporaryDirectory(prefix="bl43_winner_") as _tmp:
        tmp = Path(_tmp)
        t = _bare_tile_trainer(tmp)
        mgr = _manager(t)
        calls = _capture_notify(monkeypatch)
        state = {"w": torch.zeros(2)}

        def _site(it: int) -> None:
            try:
                save_winner(
                    state, game="mario", metric_value=0.5, out_dir=tmp,
                    metric_name="cold_seq_clear_rate", source_iter=it,
                    filename="best_cold.pt",
                )
            except Exception as exc:
                mgr.record_save_failure(exc)

        _site(10)
        _site(20)
        assert calls == []
        with pytest.raises(RuntimeError, match="3 consecutive"):
            _site(30)
        assert len(calls) == 1
        assert calls[0][0] == "Training halted: checkpoint saves failing"
        assert not (tmp / "best_cold.pt").exists()
        assert not (tmp / "best_cold.json").exists()


def test_save_iter_and_winner_failures_share_one_counter(monkeypatch) -> None:
    """A failed periodic save and a failed winner save move the same
    counter, so ENOSPC that hits both halts after three failures in total,
    not three of each."""
    _seed_all()
    calls = _capture_notify(monkeypatch)
    with tempfile.TemporaryDirectory(prefix="bl43_shared_") as _tmp:
        tmp = Path(_tmp)
        t, net, opt = _shell_with_net(tmp)
        # The successful save reads the rotation knob from the profile.
        t.game_profile = {}
        mgr = _manager(t)
        real_save = torch.save

        def _no_space(*args, **kwargs):
            raise _enospc()

        monkeypatch.setattr(torch, "save", _no_space)
        # One failed periodic save (it=10 is a save boundary).
        mgr.save_iter(
            net=net, optimizer=opt, adv_net=None, adv_opt=None,
            bwd_on=False, bwd_sched=None,
            anticollapse=(None, float("-inf"), 0), it=10, global_it=10,
        )
        assert mgr._consecutive_save_failures == 1
        # One failed winner save, reported the way the trainer sites do.
        mgr.record_save_failure(_enospc())
        assert mgr._consecutive_save_failures == 2
        # The next periodic failure is the third and halts through save_iter.
        with pytest.raises(RuntimeError, match="3 consecutive"):
            mgr.save_iter(
                net=net, optimizer=opt, adv_net=None, adv_opt=None,
                bwd_on=False, bwd_sched=None,
                anticollapse=(None, float("-inf"), 0), it=20, global_it=20,
            )
        assert len(calls) == 1
        # A periodic save that lands resets the counter.
        monkeypatch.setattr(torch, "save", real_save)
        mgr2 = _manager(t)
        mgr2.record_save_failure(_enospc())
        assert mgr2._consecutive_save_failures == 1
        assert mgr2.save_iter(
            net=net, optimizer=opt, adv_net=None, adv_opt=None,
            bwd_on=False, bwd_sched=None,
            anticollapse=(None, float("-inf"), 0), it=30, global_it=30,
        ) is True
        assert mgr2._consecutive_save_failures == 0
