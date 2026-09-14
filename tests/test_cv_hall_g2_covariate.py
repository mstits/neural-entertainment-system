"""docs/receipts/forge/cv_hall_g2/verdict_analysis/covariate.py, the dose
covariate on grant 2's ten ortho blocks.

Two tests, no parametrize. Both run the script as a subprocess, the way a
reader would, and nothing here launches an emulator, a solver or a block.

The first re-derives the ten (armed seconds, S) pairs and the Pearson
correlation from run_summary.json on its own, with the standard library,
and holds the script's printed lines to them; it also pins the refuter's
figure, r = -0.4405, so a drift in either the receipts or the script is a
red test and not a silently different number. Revert-verified: with the
script printing rho where it prints r, or reading the baseline arm, the
pair lines and the r line both fail.

The second copies the receipts the script reads into tmp_path, moves one
block's S in the run record away from that block's own cycle receipt, and
expects the script to refuse with that block's id, so the cross-check
is a gate and not a print.
"""
from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G2 = ROOT / "docs" / "receipts" / "forge" / "cv_hall_g2"
SCRIPT = G2 / "verdict_analysis" / "covariate.py"
ARM = "ortho"


def _run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=60)


def _ortho_rows():
    summary = json.loads((G2 / "run_record" / "run_summary.json").read_text())
    return [b for b in summary["blocks"] if b["arm_id"] == ARM]


def test_the_script_prints_the_ten_pairs_and_the_correlation_off_the_receipts():
    rows = _ortho_rows()
    assert len(rows) == 10
    armed = [float(b["armed_secs_by_pin_clock"]) for b in rows]
    s = [float(b["S"]) for b in rows]
    r = statistics.correlation(armed, s)

    proc = _run()
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()

    pair_lines = [l for l in lines if l.startswith("block ")]
    assert len(pair_lines) == 10
    for b, line in zip(rows, pair_lines):
        assert line.startswith(f"block {b['block_number']:2d} {b['cycle_id']}")
        assert f"armed_s={float(b['armed_secs_by_pin_clock']):6.1f}" in line
        assert f"S={float(b['S']):10.4f}" in line

    printed_r = [l for l in lines if l.startswith("pearson_r=")]
    assert printed_r == [f"pearson_r={r:.4f}"]
    # the refuter's figure, recomputed from the same two committed columns
    assert printed_r == ["pearson_r=-0.4405"]
    assert min(armed) == 0.0 and max(armed) == 481.0
    assert "spearman_rho=-0.2727" in lines
    assert any(l.startswith("ols_slope=-0.3016 cells per armed second, se=0.2173")
               for l in lines)
    assert any("does not clear that bar" in l for l in lines)


def test_the_script_refuses_a_run_record_whose_s_disagrees_with_the_block_receipt(tmp_path):
    copy = tmp_path / "cv_hall_g2"
    (copy / "run_record").mkdir(parents=True)
    summary = json.loads((G2 / "run_record" / "run_summary.json").read_text())
    for b in summary["blocks"]:
        if b["arm_id"] != ARM:
            continue
        (copy / b["cycle_id"]).mkdir()
        shutil.copy(G2 / b["cycle_id"] / "cycle_receipt.json",
                    copy / b["cycle_id"] / "cycle_receipt.json")
    victim = [b for b in summary["blocks"] if b["arm_id"] == ARM][4]
    victim["S"] = victim["S"] + 1.0
    (copy / "run_record" / "run_summary.json").write_text(json.dumps(summary))

    clean = _run(str(G2))
    assert clean.returncode == 0, clean.stderr

    proc = _run(str(copy))
    assert proc.returncode != 0
    assert victim["cycle_id"] in proc.stderr
    assert "cycle_receipt.json says" in proc.stderr
    assert "pearson_r=" not in proc.stdout
