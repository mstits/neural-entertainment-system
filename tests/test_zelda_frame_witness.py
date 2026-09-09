"""The Triforce frame witness, tested without a ROM and without an emulator.

Nine tests. Every fixture they touch is committed: the 98 Zelda PNGs, the
run 5 frame manifest, and the entrance nametable NPZ. The positives are
geometric composites labelled `positive_control: synthetic`, because no
committed frame anywhere shows the fragment held and the charter says so
in section 2. Nothing here asserts a `present` reading on real data, and
nothing here should: that assertion waits on the positive-control fixture
`docs/receipts/zelda_l1/witness/positive_control/`, and test 9 fails over
into a skip that names it the day it lands.

Each test's docstring names the corruption it catches, and each of those
corruptions is one the test's own assertions tell apart.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.zelda_frame_witness import (
    BOT_W_MIN,
    CALIBRATION,
    CENTRE_X,
    CENTRE_Y,
    MIN_AREA,
    OAM_OFFSCREEN_Y,
    PLAY_ROWS,
    PLAY_TOP,
    POSITIVE_CONTROL_NONE,
    POSITIVE_CONTROL_SYNTHETIC,
    SYNTHETIC_RGB,
    TOP_W_MAX,
    VERDICT_A_ONLY,
    VERDICT_FAIL,
    VERDICT_PASS_INSTRUMENT,
    YELLOW,
    checklist,
    components,
    composite_synthetic,
    is_triangle,
    keep_mask_excluding,
    read_a,
    read_b,
    room_identity,
    synthetic_oam,
    yellow_mask,
)

#: bounding boxes, in frame coordinates, of the three synthetic shapes the
#: tests paint. `composite_synthetic` isolates each with a one-pixel dark
#: margin, so each is its own 4-connected component whatever the base
#: frame's floor colour turns out to be, and a test can name it rather
#: than hoping it is the largest thing on screen.
TRIANGLE_CENTRE_BBOX = [113, 140, 143, 155]
TRIANGLE_OFF_CENTRE_BBOX = [25, 200, 55, 215]
RECTANGLE_CENTRE_BBOX = [120, 140, 136, 155]


def _component_at(frame, bbox):
    """The one yellow component with this bounding box."""
    found = [c for c in components(yellow_mask(frame)) if c["bbox"] == bbox]
    assert len(found) == 1, (bbox, [c["bbox"] for c in found])
    return found[0]

REPO = Path(__file__).resolve().parents[1]
WITNESS_DIR = REPO / "docs/receipts/zelda_l1/witness"
AWAITED_POSITIVE_CONTROL = WITNESS_DIR / "positive_control"

#: The 98 committed Zelda PNGs, from `git ls-files | grep 'zelda_l1.*\\.png'`
#: at 2370f970fac12e36c30fb0358dd75f3e3e22dccf. Written out rather than
#: discovered at run time, so a new frame has to be admitted to the
#: negative class ON PURPOSE by someone who has looked at it.
NEGATIVE_CLASS = (
    "docs/receipts/zelda_l1/door/zelda_l1_before_frame.png",
    "docs/receipts/zelda_l1/door/zelda_l1_cave_control_frame.png",
    "docs/receipts/zelda_l1/door/zelda_l1_entrance_frame.png",
    "docs/receipts/zelda_l1/pass1_false_positive_frame.png",
    "docs/receipts/zelda_l1/pass3_false_positive_gameover_frame.png",
    "docs/receipts/zelda_l1/positive_control_cave_frame.png",
    "docs/receipts/zelda_l1/run1/frames/room_00_2a04842fe82f81b7.png",
    "docs/receipts/zelda_l1/run1/frames/room_01_59298207ec1dd44c.png",
    "docs/receipts/zelda_l1/run1/frames/room_02_7a864545dcff85b7.png",
    "docs/receipts/zelda_l1/run1/frames/room_04_6f2a39611c6421bd.png",
    "docs/receipts/zelda_l1/run1/frames/room_05_2c29908f15b718b8.png",
    "docs/receipts/zelda_l1/run1/frames/room_06_f0aa41eda0251f7e.png",
    "docs/receipts/zelda_l1/run1/frames/room_08_064635c869a60391.png",
    "docs/receipts/zelda_l1/run1/frames/room_09_1b9a3618549a8c50.png",
    "docs/receipts/zelda_l1/run1/frames/room_10_e0e3f59f3c76f5a9.png",
    "docs/receipts/zelda_l1/run1/frames/room_11_a6d1adc76269a6b1.png",
    "docs/receipts/zelda_l1/run1/frames/room_12_7be44e932cd4d5d8.png",
    "docs/receipts/zelda_l1/run1/frames/room_14_4447fe5c61f48696.png",
    "docs/receipts/zelda_l1/run1/frames/root_entrance.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_00_2a04842fe82f81b7.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_01_59298207ec1dd44c.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_02_7a864545dcff85b7.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_04_6f2a39611c6421bd.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_05_2c29908f15b718b8.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_06_f0aa41eda0251f7e.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_08_064635c869a60391.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_09_1b9a3618549a8c50.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_10_e0e3f59f3c76f5a9.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_11_a6d1adc76269a6b1.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_12_7be44e932cd4d5d8.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_13_f2558fa1fa5acbd4.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_14_4447fe5c61f48696.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_15_ed6f6a8602e6e9ef.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_16_f49a0d5d65713eaf.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_17_d36a0b1f9266fc34.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_18_416a17dead4f6f6b.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_19_a59098fcdf8a43e8.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_20_cdf76baac2b10dd4.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_21_0455270d96075cd0.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_23_4057e41e238929bc.png",
    "docs/receipts/zelda_l1/run2_registered/frames/room_25_71f83ca29c112436.png",
    "docs/receipts/zelda_l1/run2_registered/frames/root_entrance.png",
    "docs/receipts/zelda_l1/run3/frames/room_00_2a04842fe82f81b7.png",
    "docs/receipts/zelda_l1/run3/frames/room_01_59298207ec1dd44c.png",
    "docs/receipts/zelda_l1/run3/frames/room_02_7a864545dcff85b7.png",
    "docs/receipts/zelda_l1/run3/frames/room_04_6f2a39611c6421bd.png",
    "docs/receipts/zelda_l1/run3/frames/room_05_2c29908f15b718b8.png",
    "docs/receipts/zelda_l1/run3/frames/room_06_f0aa41eda0251f7e.png",
    "docs/receipts/zelda_l1/run3/frames/room_09_71f83ca29c112436.png",
    "docs/receipts/zelda_l1/run3/frames/room_10_bcb5447920045378.png",
    "docs/receipts/zelda_l1/run3/frames/room_11_83739c5109e45c05.png",
    "docs/receipts/zelda_l1/run3/frames/room_12_a2e05e5e4597c922.png",
    "docs/receipts/zelda_l1/run3/frames/room_13_53aedca5498b1097.png",
    "docs/receipts/zelda_l1/run3/frames/room_14_4057e41e238929bc.png",
    "docs/receipts/zelda_l1/run3/frames/room_15_13f3438e9e948fbc.png",
    "docs/receipts/zelda_l1/run3/frames/room_16_5e33ed11e6776a2c.png",
    "docs/receipts/zelda_l1/run3/frames/room_17_383ddf95a5d7581b.png",
    "docs/receipts/zelda_l1/run3/frames/root_entrance.png",
    "docs/receipts/zelda_l1/run4/frames/room_00_2a04842fe82f81b7.png",
    "docs/receipts/zelda_l1/run4/frames/room_01_59298207ec1dd44c.png",
    "docs/receipts/zelda_l1/run4/frames/room_02_7a864545dcff85b7.png",
    "docs/receipts/zelda_l1/run4/frames/room_04_6f2a39611c6421bd.png",
    "docs/receipts/zelda_l1/run4/frames/room_05_2c29908f15b718b8.png",
    "docs/receipts/zelda_l1/run4/frames/room_08_71f83ca29c112436.png",
    "docs/receipts/zelda_l1/run4/frames/room_09_bcb5447920045378.png",
    "docs/receipts/zelda_l1/run4/frames/room_10_83739c5109e45c05.png",
    "docs/receipts/zelda_l1/run4/frames/room_11_a2e05e5e4597c922.png",
    "docs/receipts/zelda_l1/run4/frames/room_13_383ddf95a5d7581b.png",
    "docs/receipts/zelda_l1/run4/frames/room_14_eb103ae1d7992601.png",
    "docs/receipts/zelda_l1/run4/frames/room_15_4057e41e238929bc.png",
    "docs/receipts/zelda_l1/run4/frames/room_16_173ed9fa28ad1780.png",
    "docs/receipts/zelda_l1/run4/frames/room_17_086c08878e2a76c2.png",
    "docs/receipts/zelda_l1/run4/frames/room_18_16c243ee35083f32.png",
    "docs/receipts/zelda_l1/run4/frames/room_19_d5ceecbc25d30096.png",
    "docs/receipts/zelda_l1/run4/frames/room_22_5e33ed11e6776a2c.png",
    "docs/receipts/zelda_l1/run4/frames/room_23_b1bbf3264d8def8e.png",
    "docs/receipts/zelda_l1/run4/frames/room_25_53d2b886ad607acc.png",
    "docs/receipts/zelda_l1/run4/frames/room_26_0c67da3926529519.png",
    "docs/receipts/zelda_l1/run4/frames/room_27_e04f52897c175131.png",
    "docs/receipts/zelda_l1/run4/frames/room_28_37c1cfd7fe1f1d8d.png",
    "docs/receipts/zelda_l1/run4/frames/room_30_612232d37a5d1970.png",
    "docs/receipts/zelda_l1/run4/frames/room_31_65a6f85f257c84ae.png",
    "docs/receipts/zelda_l1/run4/frames/room_33_5a62503f3752c7be.png",
    "docs/receipts/zelda_l1/run4/frames/root_entrance.png",
    "docs/receipts/zelda_l1/run5/frames/room_00_2a04842fe82f81b7.png",
    "docs/receipts/zelda_l1/run5/frames/room_01_59298207ec1dd44c.png",
    "docs/receipts/zelda_l1/run5/frames/room_02_7a864545dcff85b7.png",
    "docs/receipts/zelda_l1/run5/frames/room_03_2c29908f15b718b8.png",
    "docs/receipts/zelda_l1/run5/frames/room_04_ed5ecea29010b950.png",
    "docs/receipts/zelda_l1/run5/frames/room_06_6f2a39611c6421bd.png",
    "docs/receipts/zelda_l1/run5/frames/room_08_71f83ca29c112436.png",
    "docs/receipts/zelda_l1/run5/frames/room_09_bcb5447920045378.png",
    "docs/receipts/zelda_l1/run5/frames/room_10_83739c5109e45c05.png",
    "docs/receipts/zelda_l1/run5/frames/room_11_a2e05e5e4597c922.png",
    "docs/receipts/zelda_l1/run5/frames/room_13_4057e41e238929bc.png",
    "docs/receipts/zelda_l1/run5/frames/room_15_5e33ed11e6776a2c.png",
    "docs/receipts/zelda_l1/run5/frames/room_16_383ddf95a5d7581b.png",
    "docs/receipts/zelda_l1/run5/frames/root_entrance.png",
)

#: the profile's status band, `configs/zelda_l1_roomgraph.yaml:176`. The
#: test carries it as a literal because the module must not read a config
#: two other runs are editing.
HUD_BAND = ((0, 256), (1024, 1280))

#: the entrance nametable's HUD map panel, decoded in the charter: seven
#: LEVEL-1 label tiles on row 2, and nothing at all where a minimap would
#: draw room blocks.
BLANK_TILE = 0x24
LABEL_TILES_ROW2_COLS2_8 = (0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x62, 0x01)


def _frame(rel: str) -> np.ndarray:
    with Image.open(REPO / rel) as im:
        return np.asarray(im.convert("RGB"))


def _root_frame() -> np.ndarray:
    return _frame("docs/receipts/zelda_l1/run5/frames/root_entrance.png")


def _entrance_nt() -> np.ndarray:
    with np.load(REPO / "tests/fixtures/roomgraph/zelda_l1_entrance_nt_fs4.npz") as z:
        return np.asarray(z["nt"], dtype=np.uint8).reshape(-1)[:2048]


def _readings(a_frames, b_triples=None) -> dict:
    """Assemble the three capture points the checklist consumes."""
    points = ("before_60", "at_predicate", "after_45")
    out = {}
    for i, p in enumerate(points):
        entry = {"read_a": read_a(a_frames[i])}
        if b_triples is not None:
            entry["read_b"] = b_triples[i]
        out[p] = entry
    return out


# =====================================================================


def test_registered_constants_are_the_charter_values():
    """Catches a silent retune: a threshold moved to make some frame read
    the way somebody wanted, without the addendum that voids every earlier
    reading. The assertions are the charter's own numbers, so a changed
    constant fails here before it can change any verdict.
    """
    assert (PLAY_TOP, PLAY_ROWS) == (64, 176)
    assert YELLOW == {"r_min": 160, "g_min": 120,
                      "b_max": 96, "rb_min": 96, "gb_min": 64}
    assert (MIN_AREA, TOP_W_MAX, BOT_W_MIN) == (48, 4, 8)
    assert CENTRE_X == (96, 160)
    assert CENTRE_Y == (112, 192)
    assert OAM_OFFSCREEN_Y == 0xEF
    assert CALIBRATION == "uncalibrated_no_positive_control"
    assert VERDICT_PASS_INSTRUMENT == "PASS_instrument"
    assert VERDICT_PASS_INSTRUMENT != "PASS"


def test_every_committed_zelda_png_reads_absent():
    """Catches a detector that fires on an ordinary room: the whole
    negative class must read absent, and it is the only real data this
    instrument has ever seen. Also catches a negative class that has
    quietly drifted from the tree, by pinning the count at 98, by
    checking each run 5 frame's file hash against the committed manifest,
    and by requiring the receipt's own input list to be this same list.
    """
    assert len(NEGATIVE_CLASS) == 98
    assert len(set(NEGATIVE_CLASS)) == 98

    manifest = json.loads(
        (REPO / "docs/receipts/zelda_l1/run5/frames_manifest.json").read_text())
    committed = {manifest["root"]["png"]: manifest["root"]["png_sha256"]}
    for rec in manifest["ordinals"].values():
        committed[rec["png"]] = rec["png_sha256"]

    for rel in NEGATIVE_CLASS:
        path = REPO / rel
        assert path.exists(), rel
        if rel.startswith("docs/receipts/zelda_l1/run5/frames/"):
            want = committed.get(path.name)
            assert want is not None, rel
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            assert got == want, rel
        reading = read_a(_frame(rel))
        assert reading["present"] is False, (rel, reading["component"])

    receipt = json.loads((WITNESS_DIR / "negative_class.json").read_text())
    assert tuple(receipt["inputs"]) == NEGATIVE_CLASS
    assert receipt["expected_reading_per_input"] == "absent"


def test_synthetic_triangle_at_centre_reads_present():
    """Catches a detector that cannot fire at all: a dead colour band, a
    broken flood fill, an inverted monotone test, an off-by-one centre
    box. The shape is geometric and labelled synthetic, so it proves the
    code path runs and proves nothing about the game's own palette.
    """
    frame = composite_synthetic(_root_frame(), apex=(128, 140), height=16)
    reading = read_a(frame)
    assert reading["present"] is True
    comp = reading["component"]
    assert comp["bbox"] == TRIANGLE_CENTRE_BBOX
    assert comp["area"] >= MIN_AREA
    assert comp["row_widths"][0] <= TOP_W_MAX
    assert comp["row_widths"][-1] >= BOT_W_MIN
    assert CENTRE_X[0] <= comp["centroid"][0] <= CENTRE_X[1]
    assert CENTRE_Y[0] <= comp["centroid"][1] <= CENTRE_Y[1]

    result = checklist(
        _readings([_root_frame(), frame, _root_frame()]),
        positive_control=POSITIVE_CONTROL_SYNTHETIC)
    assert result["positive_control"] == POSITIVE_CONTROL_SYNTHETIC
    assert result["calibration"] == CALIBRATION


def test_synthetic_rectangle_reads_absent():
    """Catches a detector that is really only a colour detector. Same
    yellow, same place, same area, constant row extents: it must read
    absent, and the assertions show the colour did land (the band found
    the pixels) while the shape rule rejected them.
    """
    frame = composite_synthetic(_root_frame(), apex=(128, 140), height=16,
                                shape="rectangle")
    block = _component_at(frame, RECTANGLE_CENTRE_BBOX)
    assert block["area"] >= MIN_AREA
    assert CENTRE_X[0] <= block["centroid"][0] <= CENTRE_X[1]
    assert CENTRE_Y[0] <= block["centroid"][1] <= CENTRE_Y[1]
    assert block["row_widths"] == [17] * 16
    assert block["row_widths"][0] > TOP_W_MAX
    assert is_triangle(block) is False

    reading = read_a(frame)
    assert reading["present"] is False
    assert reading["component"] is None


def test_synthetic_triangle_off_centre_reads_absent():
    """Catches a detector that has dropped the centre box, or widened it.
    The same triangle that reads present at (128, 140) must read absent
    with its apex at (40, 200): the shape assertions confirm the profile
    still qualifies, so only the position can be doing the rejecting.
    """
    frame = composite_synthetic(_root_frame(), apex=(40, 200), height=16)
    shape = _component_at(frame, TRIANGLE_OFF_CENTRE_BBOX)
    assert is_triangle(shape) is True
    assert shape["row_widths"][0] <= TOP_W_MAX
    assert shape["row_widths"][-1] >= BOT_W_MIN
    assert not (CENTRE_X[0] <= shape["centroid"][0] <= CENTRE_X[1])

    reading = read_a(frame)
    assert reading["present"] is False
    assert reading["n_qualifying_components"] == 0


def test_checklist_needs_absence_before():
    """Catches four separate rots in the verdict rule: a checklist that
    ignores `before_60` and so fires on an item lying at rest; one that
    fires with no present frame at all; one that emits a word containing
    PASS from a PNG triple, where no OAM was read; and one that can never
    reach PASS_instrument even with both readings in hand. The four cases
    below differ in exactly one input each.
    """
    root = _root_frame()
    comp = composite_synthetic(root, apex=(128, 140), height=16)

    always_there = checklist(_readings([comp, comp, comp]))
    assert always_there["absent_at_before"] is False
    assert always_there["verdict"] == VERDICT_FAIL

    appears = checklist(_readings([root, comp, root]))
    assert appears["absent_at_before"] is True
    assert appears["present_at_or_after"] is True
    assert appears["readings_used"] == "A"
    assert appears["verdict"] == VERDICT_A_ONLY
    assert "PASS" not in appears["verdict"]

    never = checklist(_readings([root, root, root]))
    assert never["present_at_or_after"] is False
    assert never["verdict"] == VERDICT_FAIL

    absent_b = {"present": False}
    present_b = {"present": True}
    both = checklist(_readings([root, comp, root],
                               [absent_b, present_b, absent_b]),
                     room_identity_before="a" * 16, room_identity_at="a" * 16)
    assert both["readings_used"] == "A+B"
    assert both["verdict"] == VERDICT_PASS_INSTRUMENT
    assert both["room_other_contents_unchanged"] is True


def test_read_b_names_no_tile_index():
    """Catches the purity failure this reading exists to avoid, and two
    ways the reading could go hollow. First: any hex literal in the module
    other than the off-screen y bound would be a named index or an
    address, so the source must carry exactly one. Second: two identical
    OAM tables contain nothing new and must read absent, or "new" means
    nothing. Third: the same new-and-stacked sprite whose pixels are not
    yellow must read absent, or the colour half of B is decoration.
    """
    source = (REPO / "scripts/zelda_frame_witness.py").read_text()
    hex_lines = [ln for ln in source.splitlines() if "0x" in ln]
    assert len(hex_lines) == 1, hex_lines
    assert hex_lines[0].startswith("OAM_OFFSCREEN_Y = ")

    persistent = (150, 17, 1, 120)
    newcomer = (141, 200, 2, 120)
    before = synthetic_oam([persistent])
    at = synthetic_oam([persistent, newcomer])

    yellow = np.zeros((240, 256, 3), dtype=np.uint8)
    yellow[142:150, 120:128] = SYNTHETIC_RGB

    assert read_b(before, before, yellow)["present"] is False
    hit = read_b(before, at, yellow)
    assert hit["present"] is True
    assert hit["n_new_central"] == 1
    assert hit["n_persistent_central"] == 1

    dark = np.zeros((240, 256, 3), dtype=np.uint8)
    assert read_b(before, at, dark)["present"] is False


def test_room_identity_matches_the_frame_tests_arithmetic():
    """Catches a room-identity hash that has stopped honouring its mask,
    or that has swapped the byte order the solver's fingerprint uses. The
    first assertion re-derives the digest with plain stdlib bytes instead
    of the module's numpy path; the next two prove the mask is applied by
    changing a byte inside the status band (identity must not move) and
    then outside it (identity must move). The last pins the charter's
    blank-panel fact, so the day the game starts drawing room blocks a
    test says so rather than a reader noticing.
    """
    nt = _entrance_nt()
    assert nt.shape == (2048,)
    mask = keep_mask_excluding(HUD_BAND)
    got = room_identity(nt, mask)

    masked = bytes(int(b) * int(m) for b, m in zip(nt.tolist(), mask.tolist()))
    want = "%016x" % int.from_bytes(
        hashlib.blake2b(masked, digest_size=8).digest(), "little")
    assert got == want
    assert len(got) == 16

    inside = nt.copy()
    inside[32 * 3 + 5] = (int(inside[32 * 3 + 5]) + 1) % 256
    assert room_identity(inside, mask) == got

    outside = nt.copy()
    outside[500] = (int(outside[500]) + 1) % 256
    assert room_identity(outside, mask) != got

    for row in (3, 4, 5, 6):
        for col in range(2, 11):
            assert nt[32 * row + col] == BLANK_TILE, (row, col)
    assert tuple(int(nt[32 * 2 + c]) for c in range(2, 9)) == \
        LABEL_TILES_ROW2_COLS2_8


def test_output_carries_the_uncalibrated_label():
    """Catches the label rotting into a decoration. Every object this
    instrument emits must say it is uncalibrated and must name its
    positive control, because there is no real positive to calibrate
    against. The last assertion is the trip wire: the day the
    positive-control fixture lands, this test stops passing quietly and
    skips with the fixture's path in the reason, which forces the
    addendum (charter 6.3) rather than letting a stale `none` label ride
    on top of real data.
    """
    root = _root_frame()
    for reading in (read_a(root),
                    read_b(synthetic_oam([]), synthetic_oam([]), root)):
        assert reading["calibration"] == CALIBRATION

    result = checklist(_readings([root, root, root]))
    assert result["calibration"] == CALIBRATION
    assert result["positive_control"] == POSITIVE_CONTROL_NONE
    assert result["room_other_contents_unchanged"] == "not_assessable_from_png"
    assert "no CPU RAM address" in result["purity"]

    receipt = json.loads((WITNESS_DIR / "negative_class.json").read_text())
    assert receipt["calibration"] == CALIBRATION
    assert receipt["positive_control"] == POSITIVE_CONTROL_NONE

    if AWAITED_POSITIVE_CONTROL.exists():
        pytest.skip(
            "positive-control fixture has landed at "
            f"{AWAITED_POSITIVE_CONTROL.relative_to(REPO)}; the registration "
            "addendum (charter 6.3 items 1-4) and the calibration label must "
            "be written before this test can assert anything again")
    assert not AWAITED_POSITIVE_CONTROL.exists()
