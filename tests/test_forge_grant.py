"""src/forge/grant.py -- the grant-ceiling arithmetic five hand-rolled
drivers each summed for themselves, promoted to one place.

Two tests. The first reads the real committed cv_hall receipt tree (the
grant this arithmetic was extracted from) and proves the sum matches
what CLAIMS.md's addenda and the block5 driver both already assert by
hand: 5 of 5 spent, so a sixth block has no room. The second builds a
synthetic four-receipt wall under ``tmp_path`` so the boundary itself
(a fifth fits, a sixth does not) is proven independent of the real
tree ever changing shape, and covers the missing-directory case the
row's own risk note calls out: an absent wall directory must raise,
never read as zero spent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.grant import (  # noqa: E402
    GrantExhausted, assert_grant_has_room, blocks_spent_under_grant)

CV_HALL_GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"


def _write_receipt(cycle_dir: Path, *, grant_entry, blocks_under_grant):
    cycle_dir.mkdir(parents=True, exist_ok=True)
    (cycle_dir / "cycle_receipt.json").write_text(json.dumps({
        "grant_entry": grant_entry,
        "blocks_under_grant": blocks_under_grant,
    }))


def test_cv_hall_grant_reads_five_spent_and_a_sixth_block_has_no_room():
    """Corrupt: in ``assert_grant_has_room``, change ``spent + spending
    > allowed`` to ``spent + spending > allowed + 1`` (one block of
    slack). Five real committed cycles (blocks 1-5, each
    ``blocks_under_grant`` 1) plus the control-only cycle (0) sum to 5
    under this grant on both the docs twin and the runs original; a
    sixth granted block should read as no room left at allowed=5, and
    with the corruption it would not raise until a seventh."""
    for wall_dir in (ROOT / "docs/receipts/forge/cv_hall",
                     ROOT / "runs/forge/cv_hall"):
        assert blocks_spent_under_grant(wall_dir, CV_HALL_GRANT) == 5

        with pytest.raises(GrantExhausted) as excinfo:
            assert_grant_has_room(wall_dir, CV_HALL_GRANT, allowed=5)
        assert excinfo.value.spent == 5
        assert excinfo.value.spending == 1
        assert excinfo.value.allowed == 5


def test_synthetic_four_receipt_wall_admits_a_fifth_and_refuses_a_sixth(
        tmp_path):
    """Corrupt: same as above, ``allowed + 1`` slack in
    ``assert_grant_has_room``. Four synthetic receipts under a grant
    read 4 spent; spending one more (the fifth block) stays inside
    allowed=5 and does not raise, spending two more (skipping straight
    to a sixth) does. Also covers the row's own risk note: a wall
    directory that does not exist yet must raise ``FileNotFoundError``,
    never silently read as 0 spent -- ``runs/forge/<wall>/`` is
    gitignored and machine-local, so "missing" and "untouched" must
    not collapse into the same reading.
    """
    missing = tmp_path / "no_such_wall"
    with pytest.raises(FileNotFoundError):
        blocks_spent_under_grant(missing, "CLAIMS.md#FORGE-GRANT-x")

    wall_dir = tmp_path / "synthetic_wall"
    grant_entry = "CLAIMS.md#FORGE-GRANT-synthetic-2026-09-08"
    for i in range(4):
        _write_receipt(wall_dir / f"block{i + 1}_arm_2026090800000{i}",
                        grant_entry=grant_entry, blocks_under_grant=1)
    # A receipt under a different grant must not count toward this one.
    _write_receipt(wall_dir / "other_grant_block_20260908000099",
                    grant_entry="CLAIMS.md#FORGE-GRANT-other",
                    blocks_under_grant=1)

    assert blocks_spent_under_grant(wall_dir, grant_entry) == 4

    spent = assert_grant_has_room(wall_dir, grant_entry, allowed=5,
                                   spending=1)
    assert spent == 4

    with pytest.raises(GrantExhausted) as excinfo:
        assert_grant_has_room(wall_dir, grant_entry, allowed=5, spending=2)
    assert excinfo.value.spent == 4
    assert excinfo.value.spending == 2
    assert excinfo.value.allowed == 5
