"""Unit tests for the shared free-disk floor (src/utils/disk_floor.py).

Extracted from scripts/run_online_campaign.py's disk_floor_breach so
scripts/go_explore_chain.py and scripts/night2_runner.py can share the
launch-time guard; see tests/test_disk_floor_and_save_escalation.py for
the per-caller wiring (train_game.py + run_online_campaign.py) this
module preserves byte-for-byte.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.utils import disk_floor  # noqa: E402


def test_refuses_below_floor():
    reason = disk_floor.disk_floor_breach(REPO, free_gb_fn=lambda p: 3.0)
    assert reason is not None
    assert "disk floor" in reason
    assert "3.0 GB free" in reason


def test_passes_with_headroom():
    reason = disk_floor.disk_floor_breach(
        REPO, free_gb_fn=lambda p: disk_floor.DISK_FLOOR_GB + 1)
    assert reason is None


def test_passes_with_override_even_when_low():
    reason = disk_floor.disk_floor_breach(
        REPO, free_gb_fn=lambda p: 3.0, allow_low_disk=True)
    assert reason is None, "allow_low_disk must bypass the refusal outright"


def test_fails_open_on_stat_error():
    def boom(p):
        raise OSError("statvfs hiccup")
    reason = disk_floor.disk_floor_breach(REPO, free_gb_fn=boom)
    assert reason is None, (
        "a stat error must never be the reason a run is refused")


def test_default_free_gb_fn_reads_real_disk(tmp_path):
    # No free_gb_fn override: exercises the real shutil.disk_usage path.
    free = disk_floor.disk_free_gb(tmp_path)
    assert free > 0


# ---- one source for the floor (BL-41) ----------------------------------
#
# Until 2026-09-13 scripts/train_game.py and scripts/engine_driver.py each
# redeclared DISK_FLOOR_GB = 40.0 with a private shutil.disk_usage reader,
# and nothing checked the three copies against each other. Raising the
# floor in one launcher would then leave the other two refusing at a
# different number, and every launcher's own tests would keep passing
# because each tested its own copy against itself. These scan the source
# rather than comparing values: three equal copies still drift.

SCANNED = sorted(
    [*(REPO / "scripts").glob("*.py"), *(REPO / "src").rglob("*.py")])
CANONICAL = "src/utils/disk_floor.py"


def _floor_assignments(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(), filename=str(path))
    lines = []
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name) and t.id == "DISK_FLOOR_GB":
                lines.append(node.lineno)
    return lines


def _disk_usage_calls(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return [node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == "disk_usage"]


def test_disk_floor_gb_is_assigned_in_exactly_one_module():
    where = {p.relative_to(REPO).as_posix(): _floor_assignments(p)
             for p in SCANNED}
    where = {k: v for k, v in where.items() if v}
    assert where == {CANONICAL: [18]}, where


def test_no_launcher_reads_disk_usage_itself():
    # Launchers take the number from disk_floor.disk_free_gb. The scan
    # stops at scripts/: src/training/go_explore.py's per-flush headroom
    # check measures bytes for one archive write and is not a floor.
    where = {p.relative_to(REPO).as_posix(): _disk_usage_calls(p)
             for p in SCANNED if p.parent == REPO / "scripts"}
    where = {k: v for k, v in where.items() if v}
    assert where == {}, where
    assert _disk_usage_calls(REPO / CANONICAL) == [23]


def test_launchers_bind_the_shared_floor_and_reader():
    import scripts.engine_driver as ed
    import scripts.train_game as tg
    assert tg.DISK_FLOOR_GB is disk_floor.DISK_FLOOR_GB
    assert ed.DISK_FLOOR_GB is disk_floor.DISK_FLOOR_GB
    assert tg._disk_free_gb is disk_floor.disk_free_gb
    # The scheduler keeps a fail-closed wrapper (a stat error blocks a
    # launch instead of crashing the tick); the number it reads still
    # comes from the shared reader.
    assert ed.disk_free_gb(REPO) == pytest.approx(
        disk_floor.disk_free_gb(REPO), abs=1.0)
