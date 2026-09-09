"""src/forge/grant.py -- the grant-ceiling arithmetic five hand-rolled
drivers each summed for themselves, promoted to one place.

Two tests on the receipt ledger by itself. The first reads the real
committed cv_hall receipt tree (the grant this arithmetic was extracted
from) and proves the sum matches what CLAIMS.md's addenda and the
block5 driver both already assert by hand: 5 of 5 spent, so a sixth
block has no room. The second builds a synthetic four-receipt wall
under ``tmp_path`` so the boundary itself (a fifth fits, a sixth does
not) is proven independent of the real tree ever changing shape, and
covers the missing-directory case the row's own risk note calls out: an
absent wall directory must raise, never read as zero spent.

Five more on the second ledger, the block index at
``runs/forge/blocks.jsonl``. ``run_block`` appends a block's index row
before its cycle receipt is written and the receipt is written only out
of ``_finish()``, which no ``raise`` reaches, so a crash between the two
leaves a block that ran and reads as unspent. These prove the ceiling
takes the larger of the two readings in both directions, that the index
reading is scoped by grant entry (one index file serves every wall),
that a control row and a repeated row do not inflate it, and that a row
the index reading cannot parse is refused by file and line number
rather than skipped the way ``bundle._arms_tried`` skips it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.grant import (  # noqa: E402
    GrantExhausted, GrantIndexUnreadable, assert_grant_has_room,
    blocks_spent_from_index, blocks_spent_from_receipts,
    blocks_spent_under_grant, grant_spend_readings)

CV_HALL_GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"
GRANT_2 = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"
OTHER_GRANT = "CLAIMS.md#FORGE-GRANT-contra_wall-2026-09-01"


def _write_receipt(cycle_dir: Path, *, grant_entry, blocks_under_grant):
    cycle_dir.mkdir(parents=True, exist_ok=True)
    (cycle_dir / "cycle_receipt.json").write_text(json.dumps({
        "grant_entry": grant_entry,
        "blocks_under_grant": blocks_under_grant,
    }))


def _wall(base: Path, name: str = "cv_hall"):
    """A wall directory in the shape ``runs/forge/<wall>/`` has, with
    the shared block index beside it rather than inside it. Returns
    both paths; the caller writes whichever ledger its case needs."""
    wall_dir = base / "runs" / "forge" / name
    wall_dir.mkdir(parents=True, exist_ok=True)
    return wall_dir, wall_dir.parent / "blocks.jsonl"


def _index_row(block_id: str, grant_entry: str) -> dict:
    """One row in the shape ``append_block_index`` writes: the five
    fields grant 1's own ``runs/forge/blocks.jsonl`` rows carry."""
    return {
        "block": block_id,
        "grant_entry": grant_entry,
        "receipt_path": f"/tmp/{block_id}/block_receipt.json",
        "run_lock_hours": 0.2779,
        "written_at": "2026-09-08T00:00:00",
    }


def _write_index(index_path: Path, rows, *, extra_lines=()):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    lines.extend(extra_lines)
    index_path.write_text("\n".join(lines) + "\n")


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


def test_three_receipts_and_four_index_rows_read_four_spent(tmp_path):
    """Corrupt: in ``blocks_spent_under_grant``, return
    ``grant_spend_readings(...).from_receipts`` instead of ``.spent``.
    Four granted pilot blocks ran and each appended its index row
    (``block.py:1662-1669``, before the receipt); the fourth cycle
    raised on its way out and never reached ``_finish()``
    (``loop.py:775-784``), so it wrote no ``cycle_receipt.json`` and
    the receipt ledger reads 3. With the corruption the spend reads 3,
    ``assert_grant_has_room`` at allowed=4 finds room for a fifth, and
    the grant runs one block past its signed count for every crash of
    that shape.
    """
    wall_dir, index_path = _wall(tmp_path)
    blocks = [f"block{i}_ortho_2026090800{i}000" for i in range(1, 5)]
    for block in blocks[:3]:
        _write_receipt(wall_dir / block, grant_entry=GRANT_2,
                        blocks_under_grant=1)
    _write_index(index_path,
                  [_index_row(f"{b}-pilot_0", GRANT_2) for b in blocks])

    assert blocks_spent_from_receipts(wall_dir, GRANT_2) == 3
    assert blocks_spent_from_index(index_path, GRANT_2) == 4

    readings = grant_spend_readings(wall_dir, GRANT_2)
    assert readings.from_receipts == 3
    assert readings.from_index == 4
    assert readings.index_present is True
    assert readings.index_path == index_path
    assert readings.spent == 4
    assert blocks_spent_under_grant(wall_dir, GRANT_2) == 4

    with pytest.raises(GrantExhausted) as excinfo:
        assert_grant_has_room(wall_dir, GRANT_2, allowed=4)
    assert excinfo.value.spent == 4


def test_four_receipts_and_three_index_rows_read_four_spent(tmp_path):
    """Corrupt: in ``GrantSpend.spent``, return ``self.from_index``
    instead of ``max(...)`` (or take ``min`` of the two readings).
    Four granted blocks each wrote a cycle receipt; the fourth block's
    index append hit ``OSError`` and was swallowed (``run_block`` wraps
    it in ``except OSError: pass``, so an unwritable index costs the
    block its row and not its receipt), leaving the index at 3. With
    the corruption the spend reads 3 and a fifth block is admitted
    against a four-block grant, the same overrun as the receipt-only
    reading with the ledgers swapped.
    """
    wall_dir, index_path = _wall(tmp_path)
    blocks = [f"block{i}_ortho_2026090800{i}000" for i in range(1, 5)]
    for block in blocks:
        _write_receipt(wall_dir / block, grant_entry=GRANT_2,
                        blocks_under_grant=1)
    _write_index(index_path,
                  [_index_row(f"{b}-pilot_0", GRANT_2) for b in blocks[:3]])

    readings = grant_spend_readings(wall_dir, GRANT_2)
    assert readings.from_receipts == 4
    assert readings.from_index == 3
    assert readings.spent == 4
    assert blocks_spent_under_grant(wall_dir, GRANT_2) == 4

    with pytest.raises(GrantExhausted) as excinfo:
        assert_grant_has_room(wall_dir, GRANT_2, allowed=4)
    assert excinfo.value.spent == 4


def test_index_rows_under_another_grant_are_not_counted(tmp_path):
    """Corrupt: drop the ``row.get("grant_entry") != grant_entry``
    filter in ``_pilot_ids_under_grant``. One
    ``runs/forge/blocks.jsonl`` serves every wall and every grant, and
    the row carries no wall field, so the grant entry is the only thing
    scoping it: without the filter, four rows belonging to another
    grant count against this one and a grant that has spent one block
    reads five, refusing four blocks it never ran.
    """
    wall_dir, index_path = _wall(tmp_path)
    _write_receipt(wall_dir / "block1_ortho_20260908001000",
                    grant_entry=GRANT_2, blocks_under_grant=1)
    rows = [_index_row("block1_ortho_20260908001000-pilot_0", GRANT_2)]
    rows += [_index_row(f"prior{i}_lock_2026090100{i}000-pilot_0",
                        OTHER_GRANT) for i in range(1, 5)]
    _write_index(index_path, rows)

    readings = grant_spend_readings(wall_dir, GRANT_2)
    assert readings.from_receipts == 1
    assert readings.from_index == 1
    assert readings.spent == 1
    assert blocks_spent_from_index(index_path, OTHER_GRANT) == 4

    # One block spent of a 21-block grant leaves room for the next.
    assert assert_grant_has_room(wall_dir, GRANT_2, allowed=21) == 1


def test_control_rows_and_a_repeated_row_do_not_inflate_the_index_count(
        tmp_path):
    """Corrupt: in ``_pilot_ids_under_grant``, count rows instead of
    distinct ids -- append to a list and drop the ``_PILOT_BLOCK_RE``
    match. Every block writes two index rows, one ``-positive_control``
    and one ``-pilot_0``, which is why grant 1's own index holds eight
    rows for four blocks; counting rows would read 8 for 4 blocks and
    refuse a grant at half its signed size. A retried append after a
    partial write leaves the same pilot id twice, which would read 5
    for 4. The control row is the index-side twin of a control receipt
    reading ``blocks_under_grant`` 0.
    """
    wall_dir, index_path = _wall(tmp_path)
    blocks = [f"block{i}_ortho_2026090800{i}000" for i in range(1, 5)]
    rows = []
    for block in blocks:
        rows.append(_index_row(f"{block}-positive_control", GRANT_2))
        rows.append(_index_row(f"{block}-pilot_0", GRANT_2))
    rows.append(_index_row(f"{blocks[0]}-pilot_0", GRANT_2))
    _write_index(index_path, rows)

    assert len(rows) == 9
    readings = grant_spend_readings(wall_dir, GRANT_2)
    assert readings.from_receipts == 0
    assert readings.from_index == 4
    assert readings.spent == 4


def test_a_malformed_index_row_is_refused_by_name_not_skipped(tmp_path):
    """Corrupt: replace each ``raise GrantIndexUnreadable`` in
    ``_pilot_ids_under_grant`` with ``continue``, which is what
    ``bundle._arms_tried`` does with the same file
    (``bundle.py:404-412``). A crash mid-append leaves a truncated last
    line, and that line is the block whose cycle receipt is missing
    too, so a skip reads the spend as 2 where three blocks ran and the
    ceiling grants a block that has already run. The JSON-list case
    also fixes the order: it carries no ``grant_entry`` at all and is
    still refused, because a row that will not parse cannot be shown to
    belong to some other grant. Each refusal carries the file and the
    1-based line number, so the message names the row to open.
    """
    good = [_index_row(f"block{i}_ortho_2026090800{i}000-pilot_0", GRANT_2)
            for i in (1, 2)]
    cases = [
        ('{"block": "block3_ortho_20260908003000-pilot_0", "grant_ent',
         "is not JSON"),
        ('["block3_ortho_20260908003000-pilot_0"]', "not a row object"),
        (json.dumps({"grant_entry": GRANT_2, "run_lock_hours": 0.2779}),
         "carries no 'block' id string"),
    ]
    for i, (bad_line, expected) in enumerate(cases):
        wall_dir, index_path = _wall(tmp_path / f"case{i}")
        _write_index(index_path, good, extra_lines=[bad_line])

        with pytest.raises(GrantIndexUnreadable) as excinfo:
            blocks_spent_from_index(index_path, GRANT_2)
        assert excinfo.value.lineno == 3
        assert excinfo.value.index_path == index_path
        message = str(excinfo.value)
        assert expected in message
        assert f"{index_path}:3" in message

        # The ceiling does not swallow it: a spend that cannot be read
        # stops the run rather than reading as the two rows above it.
        with pytest.raises(GrantIndexUnreadable):
            assert_grant_has_room(wall_dir, GRANT_2, allowed=21)

        # Same index without the bad line reads the two good rows, so
        # the refusal is about that row and not about the file.
        _write_index(index_path, good)
        assert blocks_spent_from_index(index_path, GRANT_2) == 2
