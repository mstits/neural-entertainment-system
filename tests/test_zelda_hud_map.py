"""Static tests for `scripts/zelda_hud_map.py`, the HUD map panel reader.

ROM-free and emulator-free by construction. Every input is either a committed
fixture (the entrance nametable capture, run 5's receipt JSONs, run 5's
committed PNG) or a frame this file paints itself out of two flat colours.
Nothing here loads a save state, opens a ROM or steps an emulator, so the
whole file runs on a clean checkout that has no `roms/` directory.

THE TEST THAT CANNOT EXIST YET. There is no test that a Triforce marker is
told apart from the current-room marker, because no committed frame contains
either one: run 5's README records `solutions` as the compile-time 0 with an
empty `solutions/` directory, and the panel signature is the same 5152 on all
13 lit ordinals. The test that would be added, by name, is
`test_the_triforce_marker_is_told_apart_from_the_current_room_marker`, and the
fixture it awaits is the human-played positive-control tape rooted at
`docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin` and committed under
`docs/receipts/zelda_l1/witness/positive_control/`. Until that fixture exists
the module's `calibration` label is what stands in for it, and
`test_output_carries_the_uncalibrated_label` below is what keeps the label
from rotting out of the outputs.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from scripts import zelda_hud_map as HM

REPO = Path(__file__).resolve().parents[1]
MODULE = REPO / "scripts" / "zelda_hud_map.py"
FIX = REPO / "tests" / "fixtures" / "roomgraph"
RUN5 = REPO / "docs" / "receipts" / "zelda_l1" / "run5"
ENTRANCE_NT = FIX / "zelda_l1_entrance_nt_fs4.npz"

#: The panel signature every committed dungeon state reads, and the ten
#: non-blank tiles behind it: seven label tiles plus three counter icons.
COMMITTED_PANEL_SIG = "5152"
COMMITTED_PANEL_NONBLANK = 10


def _pinned(name: str) -> Path:
    """A run 5 receipt, checked against the digest run 5 itself committed for
    it in `SHA256SUMS`, so a silently edited fixture fails here rather than
    quietly changing what these tests measure."""
    want = {}
    for line in (RUN5 / "SHA256SUMS").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            want[parts[1]] = parts[0]
    path = RUN5 / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    assert got == want[name], (name, got, want[name])
    return path


def _entrance_nt() -> np.ndarray:
    z = np.load(ENTRANCE_NT)
    nt = np.asarray(z["nt"], dtype=np.uint8)
    assert nt.ndim == 2 and nt.shape[1] == 2048, nt.shape
    return nt[0]


def _flat_frame(value: int) -> np.ndarray:
    return np.full((240, 256, 3), value, dtype=np.uint8)


def _offscreen_oam() -> bytes:
    return bytes([HM.OFFSCREEN_Y]) * 256


def _furniture_regions():
    """The label strip and the icon column, as pixel rectangles derived from
    the module's own tile lists. Glyphs in adjacent tiles can touch and form
    one component across two tiles, so the regions are the unions rather than
    the single tile boxes; a component outside both is a component the panel
    rectangle should never have contained."""

    def union(tiles):
        cols = [i % HM.ROW_TILES for i in tiles]
        rows = [i // HM.ROW_TILES for i in tiles]
        return (
            min(cols) * HM.TILE,
            min(rows) * HM.TILE,
            (max(cols) + 1) * HM.TILE,
            (max(rows) + 1) * HM.TILE,
        )

    return [union(HM.LABEL_TILES), union(HM.ICON_TILES)]


# ---------------------------------------------------------------------------
# 1
# ---------------------------------------------------------------------------
def test_panel_tiles_on_the_entrance_are_label_and_icons_only():
    """Catches a panel rectangle that has slipped off the fifty tiles the
    runs measured, and a tile table that decodes the wrong glyphs.

    The three assertions separate the two corruptions. `sig` and `nonblank`
    are computed from the raw bytes, so they move if and only if the fifty
    tile indices move; `text_rows[0]` is computed through the tile table, so
    it moves if and only if the table is wrong; and
    `nonblank_outside_label_and_icons` moves if the label and icon tile
    positions are wrong even when the rectangle is right. The pixel rectangle
    is asserted against the tile list in the same test because a reader whose
    pixels and tiles disagree reads two different panels.
    """
    out = HM.panel_tiles(_entrance_nt())
    assert out["sig"] == COMMITTED_PANEL_SIG
    assert out["nonblank"] == COMMITTED_PANEL_NONBLANK
    assert out["nonblank_outside_label_and_icons"] == 0
    assert out["text_rows"][0].strip() == "LEVEL.1"
    assert len(out["tiles_hex"]) == 50

    cols = [i % HM.ROW_TILES for i in HM.PANEL_TILES]
    rows = [i // HM.ROW_TILES for i in HM.PANEL_TILES]
    assert HM.PANEL_PX["x0"] == min(cols) * HM.TILE
    assert HM.PANEL_PX["x1"] == (max(cols) + 1) * HM.TILE
    assert HM.PANEL_PX["y0"] == min(rows) * HM.TILE
    assert HM.PANEL_PX["y1"] == (max(rows) + 1) * HM.TILE


# ---------------------------------------------------------------------------
# 2
# ---------------------------------------------------------------------------
def test_run5_panel_is_constant_across_two_odometer_rows():
    """Catches the premise error this piece was scoped to avoid: reading the
    nametable panel as though it carried a current-room marker.

    Ordinals 9 and 11 sit on odometer row -905 and ordinals 0, 2, 3, 6, 8, 10
    and 15 sit on -724, and every one of the thirteen lit ordinals hashes to
    the same panel signature with the same ten non-blank tiles. A marker
    drawn into the panel's tiles would have to differ between two rooms on
    two different screens, so it would move the signature. It does not. The
    inference is stated here rather than in prose only, and the two receipts
    are hash-pinned so a swapped fixture cannot make the inference vacuous.
    """
    frame_test = json.loads(_pinned("rooms_frame_test.json").read_text())
    index = json.loads(_pinned("room_index.json").read_text())

    per_ord = frame_test["per_ordinal"]
    assert len(per_ord) == 13
    assert set(frame_test["map_panel_sig_histogram"]) == {COMMITTED_PANEL_SIG}
    for key, reading in per_ord.items():
        assert reading["map_panel_sig"] == COMMITTED_PANEL_SIG, key
        assert reading["map_panel_nonblank_tiles"] == COMMITTED_PANEL_NONBLANK, key

    meta = index["meta"]
    for ordinal in (9, 11):
        assert meta[str(ordinal)]["bbox"][1] == -905, ordinal
    for ordinal in (0, 2, 3, 6, 8, 10, 15):
        assert meta[str(ordinal)]["bbox"][1] == -724, ordinal


# ---------------------------------------------------------------------------
# 3
# ---------------------------------------------------------------------------
def test_at_rest_pairs_from_run5():
    """Catches an at-rest classifier that admits a moving room, and one that
    absorbs an off-lattice point instead of naming it.

    Run 5 committed thirteen ordinals with a frame. Three of them (1, 4, 13)
    have a bbox whose corners differ, so the room was still scrolling and its
    point is not a screen; one (16) is at rest at x 102, which fails the
    committed lattice predicate. The remaining nine are the pairs a fit may
    use. Admitting the movers would add three ordinals; absorbing ordinal 16
    would add a fourth distinct point and silently change the number of
    screens run 5 reported. Both are distinguished here: the ordinal sets and
    the distinct-point list are asserted separately, and the point list is
    compared against run 5's own committed lattice receipt rather than
    against a number typed into this file.
    """
    manifest = json.loads(_pinned("frames_manifest.json").read_text())
    index = json.loads(_pinned("room_index.json").read_text())
    lattice = json.loads(_pinned("f1b_lattice_2026-09-08.json").read_text())["run5"]

    with_frames = sorted(int(k) for k in manifest["ordinals"])
    assert len(with_frames) == 13

    out = HM.at_rest_points(index["meta"], with_frames)
    assert sorted(out["at_rest_on_lattice"]) == [0, 2, 3, 6, 8, 9, 10, 11, 15]
    assert out["moving"] == [1, 4, 13]
    assert out["off_lattice"] == [[16, [102, -724]]]
    assert out["missing_bbox"] == []
    assert out["n_distinct_points"] == lattice["count_lattice"] == 3
    assert sorted(out["distinct_points"]) == sorted(lattice["points_lattice"])


# ---------------------------------------------------------------------------
# 4
# ---------------------------------------------------------------------------
def test_fit_refuses_below_three_points_and_recovers_the_synthetic_lattice():
    """Catches a fit that returns coefficients from an under-determined
    system, and a sign error in the vertical scale.

    Two pairs cannot pin two slopes and two offsets, and three pairs that all
    share a row cannot pin the vertical slope however many distinct points
    they carry. Both are refused, with different statuses, so the caller can
    tell which failure it hit. On the well-posed set the recovered scales are
    asserted with their signs: the odometer's y grows downward in negative
    numbers, so a reader that dropped the sign would place every room one
    screen row away from where it is and still report a zero residual on the
    magnitudes.
    """
    pairs = [((3, 4), (0, -724)), ((3, 5), (0, -905)), ((4, 4), (256, -724))]

    thin = HM.fit_lattice(pairs[:2])
    assert thin["status"] == "insufficient"
    assert "a" not in thin

    one_row = HM.fit_lattice(
        [((3, 4), (0, -724)), ((4, 4), (256, -724)), ((5, 4), (512, -724))]
    )
    assert one_row["status"] == "degenerate"
    assert one_row["n_distinct_points"] == 3

    fit = HM.fit_lattice(pairs)
    assert fit["status"] == "ok"
    assert fit["a"] == pytest.approx(256.0)
    assert fit["c"] == pytest.approx(-181.0)
    assert fit["max_abs_residual"] == pytest.approx(0.0, abs=1e-9)

    placed = HM.place((4, 5), fit, committed_rows=(-724, -905, -1086))
    assert placed["x"] == pytest.approx(256.0)
    assert placed["y"] == pytest.approx(-905.0)
    assert placed["nearest_committed_row"] == -905

    d = HM.distance_in_screens((0, -724), (256, -905), fit)
    assert d["screens"] == pytest.approx(2.0)
    assert HM.distance_in_screens((0, -724), (256, -905), thin) is None


# ---------------------------------------------------------------------------
# 5
# ---------------------------------------------------------------------------
def test_markers_on_a_committed_png_report_rather_than_guess():
    """Catches a reader that invents a marker where nothing is drawn, and a
    furniture rule that lets the LEVEL-1 glyphs be counted as rooms.

    Three legs, each distinguishing a different failure. On a flat frame with
    every sprite off screen there is nothing to find, so a reader that
    manufactures a cell fails the first leg. On a painted 4 by 4 block with a
    matching OAM entry the marker must land in the cell the declared 8 by 4
    geometry puts it in, so a cell arithmetic error fails the second leg. On
    run 5's committed root frame the panel does draw the label, so components
    exist; every one the reader calls furniture must lie inside the label and
    icon boxes, and the marker count must be exactly the components it did
    not call furniture. That last leg deliberately does not pin the marker
    count: whether a current-room marker is on the sprite layer of the
    committed states is the open question the receipts script answers, and a
    test that guessed either answer would be asserting the thing being
    measured.
    """
    empty = HM.markers(_flat_frame(50), _offscreen_oam())
    assert HM.panel_oam(_offscreen_oam()) == []
    assert empty["n_markers"] == 0
    assert empty["no_marker"] is True
    assert empty["sprite_layer"] == [] and empty["tile_layer"] == []

    frame = _flat_frame(50)
    frame[32:36, 41:45, :] = 200
    oam = bytearray(_offscreen_oam())
    oam[0:4] = bytes((32, 1, 0, 40))
    painted = HM.markers(frame, bytes(oam))
    assert painted["no_marker"] is False
    assert len(painted["sprite_layer"]) == 1
    assert painted["tile_layer"] == []
    marker = painted["sprite_layer"][0]
    assert marker["cell"] == [3, 4]
    assert marker["area"] == 16
    assert len(marker["oam"]) == 1 and marker["oam"][0]["x"] == 40

    Image = pytest.importorskip("PIL.Image")
    png = _pinned("frames/root_entrance.png")
    real = np.asarray(Image.open(png).convert("RGB"))
    assert real.shape == (240, 256, 3)
    out = HM.markers(real, _offscreen_oam())
    assert out["n_components"] > 0
    for comp in out["furniture"]:
        x0, y0, x1, y1 = comp["bbox"]
        assert any(
            b[0] <= x0 and b[1] <= y0 and x1 <= b[2] and y1 <= b[3]
            for b in _furniture_regions()
        ), comp["bbox"]
    assert out["n_markers"] == len(out["sprite_layer"]) + len(out["tile_layer"])
    assert out["no_marker"] == (out["n_markers"] == 0)


# ---------------------------------------------------------------------------
# 6
# ---------------------------------------------------------------------------
def test_no_colour_and_no_tile_index_is_named():
    """Catches knowledge this repo does not own being smuggled into the
    reader as a constant.

    Two smells, each with its own assertion. A registered colour is a literal
    triple of channel values, so no tuple or list of exactly three integer
    constants may appear anywhere in the module; the marker's colour is
    measured out of the frame instead. A named tile index or a named PPU
    address is written in hexadecimal, so the only hexadecimal literals
    allowed are the frame test's blank tile and the OAM off-screen threshold,
    and each must appear on the line that defines the constant it names. A
    literal that passed either test by being written in decimal would still
    have to survive the first check, which does not care about the base.
    """
    src = MODULE.read_text()
    hexes = sorted(set(re.findall(r"0x[0-9a-fA-F]+", src)))
    assert hexes == ["0x24", "0xEF"]
    for name, literal in (("BLANK", "0x24"), ("OFFSCREEN_Y", "0xEF")):
        lines = [ln for ln in src.splitlines() if literal in ln]
        assert lines == ["%s = %s" % (name, literal)], (name, lines)

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Tuple, ast.List)):
            continue
        vals = [
            e.value
            for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, int)
        ]
        assert not (len(node.elts) == 3 and len(vals) == 3), ast.dump(node)


# ---------------------------------------------------------------------------
# 7
# ---------------------------------------------------------------------------
def test_output_carries_the_uncalibrated_label():
    """Catches the label rotting out of an output object.

    No committed frame carries a Triforce marker, a compass marker or a drawn
    room block, so nothing this module returns has ever been calibrated
    against a real positive. The label is the only thing stopping a reading
    from being lifted into a receipt as though one existed. It is asserted on
    every object a caller can serialise, including the two refusal objects,
    because a refusal that lost the label is the one a caller is most likely
    to paste somewhere as a null result.
    """
    assert HM.CALIBRATION == "uncalibrated_no_positive_control"
    outs = [
        HM.panel_tiles(_entrance_nt()),
        HM.markers(_flat_frame(50), _offscreen_oam()),
        HM.at_rest_points({}, []),
        HM.fit_lattice([((3, 4), (0, -724))]),
        HM.fit_lattice(
            [((3, 4), (0, -724)), ((3, 5), (0, -905)), ((4, 4), (256, -724))]
        ),
    ]
    fit = outs[-1]
    outs.append(HM.place((3, 4), fit))
    outs.append(HM.distance_in_screens((0, -724), (0, -905), fit))
    for out in outs:
        assert out["calibration"] == HM.CALIBRATION, out.get("status")
