"""Tests for scripts/bc_distill.py's holdout split and save gate.

The gate must hold out whole demo files, never rows: consecutive frames
of one Go-Explore trajectory are near-duplicates, so a row-level random
split would score holdout accuracy within a point of train accuracy and
make the gate decorative. The refusal to save must key on holdout
accuracy only -- never on train accuracy, which reaches 1.000 on a
memorized single trajectory that then fails completely off-distribution
(DOSSIER_V3 section 4.3).
"""
from __future__ import annotations

import re
import sys

import numpy as np
import yaml

ACTION_SPACE = [[], ["right"], ["left"], ["A"], ["B"], ["right", "A"]]
NUM_ACTIONS = len(ACTION_SPACE)


def _write_profile(path):
    path.write_text(yaml.safe_dump({"action_space": ACTION_SPACE}))
    return path


def _write_demo(path, n_rows, seed):
    rng = np.random.default_rng(seed)
    obs_0 = rng.integers(0, 127, size=(n_rows, 16), dtype=np.int8)
    act_0 = rng.integers(0, NUM_ACTIONS, size=(n_rows,), dtype=np.int64)
    np.savez(path, obs_0=obs_0, act_0=act_0)
    return path


def test_bc_distill_reports_holdout_beside_train(tmp_path, monkeypatch, capsys):
    import scripts.bc_distill as m

    _write_demo(tmp_path / "demos_lvl_sol_000.npz", 24, seed=1)
    _write_demo(tmp_path / "demos_lvl_sol_001.npz", 24, seed=2)
    profile = _write_profile(tmp_path / "profile.yaml")
    out_dir = tmp_path / "out"

    argv = ["bc_distill.py",
            "--demos", str(tmp_path / "demos_lvl_sol_*.npz"),
            "--profile", str(profile),
            "--out", str(out_dir),
            "--epochs", "2",
            "--hidden-dim", "8",
            "--trunk-dim", "8",
            "--seed", "0"]
    monkeypatch.setattr(sys, "argv", argv)

    ret = m.main()

    captured = capsys.readouterr()
    assert ret == 0
    assert "train_acc=" in captured.out
    assert "holdout_acc=" in captured.out
    assert (out_dir / "vanilla_ppo_iter_00000.pt").exists()


def test_bc_distill_refuses_to_save_below_the_holdout_floor(
    tmp_path, monkeypatch, capsys,
):
    import scripts.bc_distill as m

    _write_demo(tmp_path / "demos_lvl_sol_000.npz", 24, seed=1)
    _write_demo(tmp_path / "demos_lvl_sol_001.npz", 24, seed=2)
    profile = _write_profile(tmp_path / "profile.yaml")
    out_dir = tmp_path / "out"

    argv = ["bc_distill.py",
            "--demos", str(tmp_path / "demos_lvl_sol_*.npz"),
            "--profile", str(profile),
            "--out", str(out_dir),
            "--epochs", "2",
            "--hidden-dim", "8",
            "--trunk-dim", "8",
            "--seed", "0",
            "--min-holdout-acc", "1.01"]
    monkeypatch.setattr(sys, "argv", argv)

    ret = m.main()

    captured = capsys.readouterr()
    assert ret == 1
    assert not (out_dir / "vanilla_ppo_iter_00000.pt").exists()
    assert "NOT saved" in captured.out


def test_bc_distill_holds_out_whole_files_not_rows(tmp_path, monkeypatch, capsys):
    import scripts.bc_distill as m

    # Distinct row counts so "one file's row count" is unambiguous.
    # Sorted glob order is a.npz then b.npz; the tail file (b, 30 rows)
    # is the one whole file held out at the default --holdout-frac 0.1.
    _write_demo(tmp_path / "demos_lvl_sol_a.npz", 20, seed=1)
    _write_demo(tmp_path / "demos_lvl_sol_b.npz", 30, seed=2)
    profile = _write_profile(tmp_path / "profile.yaml")
    out_dir = tmp_path / "out"

    argv = ["bc_distill.py",
            "--demos", str(tmp_path / "demos_lvl_sol_*.npz"),
            "--profile", str(profile),
            "--out", str(out_dir),
            "--epochs", "2",
            "--hidden-dim", "8",
            "--trunk-dim", "8",
            "--seed", "0"]
    monkeypatch.setattr(sys, "argv", argv)

    ret = m.main()

    captured = capsys.readouterr()
    assert ret == 0
    match = re.search(r"(\d+) holdout pairs", captured.out)
    assert match is not None, captured.out
    assert int(match.group(1)) == 30


def test_bc_distill_engine_driver_argv_still_saves(tmp_path, monkeypatch):
    """Mirrors scripts/engine_driver.py:687-693's anchor_* action argv
    exactly (flag names, order, and values), except --epochs 2 for test
    speed. No --min-holdout-acc is passed, so the default of 0.0 must
    keep this caller saving unconditionally."""
    import scripts.bc_distill as m

    demos_dir = tmp_path / "checkpoints" / "bc_lvl" / "demos"
    demos_dir.mkdir(parents=True)
    _write_demo(demos_dir / "demos_lvl_sol_000.npz", 24, seed=1)
    _write_demo(demos_dir / "demos_lvl_sol_001.npz", 24, seed=2)
    profile = _write_profile(tmp_path / "profile.yaml")
    out_dir = tmp_path / "checkpoints" / "bc_lvl" / "anchor_h256"

    argv = ["scripts/bc_distill.py", "--demos",
            str(demos_dir / "demos_lvl_sol_*.npz"),
            "--profile", str(profile), "--out", str(out_dir),
            "--hidden-dim", "256", "--trunk-dim", "64",
            "--epochs", "2", "--lr", "1e-3", "--seed", "0"]
    monkeypatch.setattr(sys, "argv", argv)

    ret = m.main()

    assert ret == 0
    assert (out_dir / "vanilla_ppo_iter_00000.pt").exists()
