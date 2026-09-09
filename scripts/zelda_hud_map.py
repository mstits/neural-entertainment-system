"""Pure reader for the Zelda Level 1 HUD map panel, and the panel-cell to
odometer-lattice fit that milestone M4 needs.

WHAT IT READS, AND WHY EVERY BYTE IS FRAME DATA. Three PPU surfaces and one
committed receipt field, nothing else:

* the rendered RGB frame, `NESEnvironment.get_frame()`
  (`nes_core/src/python.rs:828`), used as pixels only: the panel rectangle is
  cut out of it, its modal colour is measured rather than named, and the
  connected components that differ from that colour are reported with their
  own measured mean RGB. No pixel is ever indexed by a game address.
* the 2 KB physical nametable VRAM, `peek_nametables()`
  (`python.rs:811-816`: "Hardware surface, same purity class as pixels and
  OAM"), used only for the 50 panel tile bytes, decoded with the tile table
  the committed frame test already uses
  (`docs/receipts/zelda_l1/run6/cell1/rooms_frame_test.py.txt`).
* the 256-byte primary OAM, `peek_oam()` (`python.rs:822-826`: 64 sprites of
  y, tile, attr, x), used for sprite position and for an equality-only
  comparison of tile and attr across frames. No tile index is named and none
  is looked up, so no meaning is imported from a table this repo does not
  own.
* the PPU scroll odometer bounding box, taken from the committed
  `room_index.json` `meta.bbox` field that a run already wrote
  (`python.rs:765-796`). It is read out of a JSON receipt here, never
  re-derived from CPU RAM.

Bytes NOT read: every CPU RAM address, the quarantined win chain in
particular, and pattern memory, for which the environment exposes no
accessor at all.

THE FACT THIS MODULE STARTS FROM. On every committed dungeon state the 50
panel tiles hold only the LEVEL-1 label and three counter icons: run 5's
`rooms_frame_test.json` reports panel signature 5152 and 10 non-blank panel
tiles on all 13 lit ordinals and on the root, and the committed entrance
nametable fixture is blank on all 36 tiles of rows 3 to 6, columns 2 to 10.
Ordinals 9 and 11 sit on odometer row -905 and the rest on -724 and the
signature does not move, so no current-room marker and no visited-room block
is on the nametable surface of those states. The reader therefore reads the
panel's pixels and OAM first and reports the tiles for the day they stop
being blank; `panel_tiles()["nonblank_outside_label_and_icons"]` is that day's
alarm, and it is 0 on every committed state.

WHAT IS NOT CALIBRATED. Nothing here has ever seen a Triforce marker, a
compass marker or a drawn room block, because no committed frame contains
one. Every object this module returns carries
`calibration = "uncalibrated_no_positive_control"` so that a reading cannot
be lifted into a receipt as though a positive had ever been observed. The
fixture that would change that is a human-played tape from the committed
entrance state, recorded under
`docs/receipts/zelda_l1/witness/positive_control/`, whose standing is the
route's standing: declared knowledge, admitted for calibration and named as
such, never the tape a claim cites.

Pure by construction: numpy and the standard library only. It imports neither
`nes_core` nor `scripts/go_explore_solve.py`, so no test of it depends on the
landing order of any run that edits the solver.
"""

from __future__ import annotations

import hashlib

import numpy as np

#: Nametable geometry. A nametable row is 32 tiles, a tile is 8 by 8 pixels.
ROW_TILES = 32
TILE = 8

#: The frame test's own 50-tile panel: rows 2 to 6, columns 2 to 11.
PANEL_ROWS = (2, 7)
PANEL_COLS = (2, 12)
PANEL_TILES = [
    ROW_TILES * r + c
    for r in range(PANEL_ROWS[0], PANEL_ROWS[1])
    for c in range(PANEL_COLS[0], PANEL_COLS[1])
]

#: The same 50 tiles in frame pixels, derived from the tile geometry above so
#: the rectangle and the tile list cannot drift apart.
PANEL_PX = {
    "x0": PANEL_COLS[0] * TILE,
    "x1": PANEL_COLS[1] * TILE,
    "y0": PANEL_ROWS[0] * TILE,
    "y1": PANEL_ROWS[1] * TILE,
}

#: The seven LEVEL-1 label tiles and the three counter icons at column 11,
#: which are the only non-blank panel tiles on every committed state.
LABEL_TILES = [ROW_TILES * 2 + c for c in range(2, 9)]
ICON_TILES = [ROW_TILES * 3 + 11, ROW_TILES * 5 + 11, ROW_TILES * 6 + 11]

#: Declared HUD layout: the panel draws one dungeon room per 8 by 4 pixel
#: cell. A declared fact about the layout, of the same standing as the
#: 50-tile panel rectangle itself, and the fit below is what turns it into a
#: measured claim.
CELL_W, CELL_H = 8, 4

#: The frame test's space tile, decimal 36.
BLANK = 0x24

#: A sprite is on screen when its OAM y byte is below this, decimal 239.
OFFSCREEN_Y = 0xEF

#: Sprite box assumed 8 by 8. The PPU can be in 8 by 16 sprite mode and no
#: accessor here reads that bit, so the assumed box is the top half of a tall
#: sprite and still intersects the panel when a tall sprite does. One extra
#: scanline of height absorbs the hardware's draw-at-y-plus-one convention,
#: so a marker cannot fall out of the panel on an off-by-one.
SPRITE_W = 8
SPRITE_H = 8
SPRITE_Y_SLACK = 1

#: Copied from the committed lattice receipt
#: `docs/receipts/zelda_l1/run5/f1b_lattice_2026-09-08.py.txt`, whose
#: predicate is `x % 256 == 0 and (y + 724) % 181 == 0`. Odometer units.
LATTICE_X_PITCH = 256
LATTICE_Y_PITCH = 181
LATTICE_Y_ORIGIN = -724

CALIBRATION = "uncalibrated_no_positive_control"

DIGIT_MAX = 9
LETTER_MIN = 10
LETTER_MAX = 35


def _as_u8(buf):
    """A flat uint8 view of a nametable or OAM snapshot, whether the caller
    handed over the environment's `bytes`, a bytearray or an array. `bytes`
    is the shape the committed frame test passes, and numpy will not coerce
    it through `asarray`, so it is converted rather than assumed."""
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(buf), dtype=np.uint8)
    return np.asarray(buf, dtype=np.uint8).reshape(-1)


def tile_char(b: int) -> str:
    """The committed frame test's tile table, byte for byte, written in
    decimal so the module holds no hexadecimal literal but the two named
    constants above. Digits, then A to Z, then the space tile, then a dot for
    everything else. No byte outside those ranges is given a meaning."""
    b = int(b)
    if b <= DIGIT_MAX:
        return chr(ord("0") + b)
    if LETTER_MIN <= b <= LETTER_MAX:
        return chr(ord("A") + b - LETTER_MIN)
    if b == BLANK:
        return " "
    return "."


def panel_tiles(nt) -> dict:
    """The 50 panel tiles from a 2 KB nametable snapshot.

    `sig` is the runs' own `map_panel_sig`: blake2b of the 50 bytes in panel
    order, digest_size 2. `nonblank_outside_label_and_icons` is 0 on every
    committed state and becomes non-zero the day room blocks are drawn, which
    is the only thing on the nametable surface worth watching.
    """
    nt = _as_u8(nt)
    raw = bytes(int(nt[i]) for i in PANEL_TILES)
    furniture = set(LABEL_TILES) | set(ICON_TILES)
    rows = []
    for r in range(PANEL_ROWS[0], PANEL_ROWS[1]):
        rows.append(
            "".join(
                tile_char(nt[ROW_TILES * r + c])
                for c in range(PANEL_COLS[0], PANEL_COLS[1])
            )
        )
    return {
        "tiles_hex": ["%02x" % b for b in raw],
        "text_rows": rows,
        "sig": hashlib.blake2b(raw, digest_size=2).hexdigest(),
        "nonblank": sum(1 for b in raw if b != BLANK),
        "nonblank_outside_label_and_icons": sum(
            1 for i in PANEL_TILES if i not in furniture and int(nt[i]) != BLANK
        ),
        "calibration": CALIBRATION,
    }


def _boxes_intersect(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _tile_box(idx: int):
    r, c = divmod(int(idx), ROW_TILES)
    return (c * TILE, r * TILE, c * TILE + TILE, r * TILE + TILE)


def furniture_boxes():
    """Pixel boxes of the label and icon tiles, derived from the tile indices
    so the pixel geometry and the tile geometry have one source. A component
    lying entirely inside these is the panel's own furniture, not a marker."""
    return [_tile_box(i) for i in LABEL_TILES + ICON_TILES]


def panel_oam(oam) -> list:
    """On-screen OAM entries whose sprite box intersects the panel rectangle.

    Tile and attr are carried through for equality comparisons between frames
    and for the palette class in `attr & 3`. Neither is looked up anywhere.
    """
    oam = _as_u8(oam)
    out = []
    rect = (PANEL_PX["x0"], PANEL_PX["y0"], PANEL_PX["x1"], PANEL_PX["y1"])
    for i in range(0, len(oam) - 3, 4):
        y, tile, attr, x = (int(v) for v in oam[i : i + 4])
        if y >= OFFSCREEN_Y:
            continue
        box = (x, y, x + SPRITE_W, y + SPRITE_H + SPRITE_Y_SLACK)
        if not _boxes_intersect(box, rect):
            continue
        out.append(
            {
                "index": i // 4,
                "y": y,
                "tile": tile,
                "attr": attr,
                "x": x,
                "palette": attr & 3,
                "box": list(box),
                "sprite_box_height_assumed": SPRITE_H,
            }
        )
    return out


def _components(mask):
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    groups = []
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            pix = []
            while stack:
                y, x = stack.pop()
                pix.append((y, x))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            groups.append(pix)
    return groups


def panel_pixels(frame) -> list:
    """4-connected components of panel pixels that differ from the panel's
    modal colour.

    The background is whatever colour dominates the rectangle, measured on
    the frame in hand. No colour is named in advance and none is registered,
    so a palette change moves the measurement rather than breaking it.
    """
    arr = np.asarray(frame)
    sub = arr[PANEL_PX["y0"] : PANEL_PX["y1"], PANEL_PX["x0"] : PANEL_PX["x1"], :]
    flat = sub.reshape(-1, sub.shape[-1])
    colours, counts = np.unique(flat, axis=0, return_counts=True)
    modal = colours[int(np.argmax(counts))]
    mask = np.any(sub != modal, axis=2)
    boxes = furniture_boxes()
    out = []
    for pix in _components(mask):
        ys = [p[0] + PANEL_PX["y0"] for p in pix]
        xs = [p[1] + PANEL_PX["x0"] for p in pix]
        bbox = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        rgb = sub[[p[0] for p in pix], [p[1] for p in pix], :].astype(float)
        out.append(
            {
                "area": len(pix),
                "bbox": list(bbox),
                "centroid": [cx, cy],
                "centroid_panel_local": [cx - PANEL_PX["x0"], cy - PANEL_PX["y0"]],
                "cell": list(cell_of((cx, cy))),
                "mean_rgb": [float(v) for v in rgb.mean(axis=0)],
                "modal_background_rgb": [int(v) for v in modal],
                "inside_label_or_icon": all(
                    any(bx[0] <= x < bx[2] and bx[1] <= y < bx[3] for bx in boxes)
                    for x, y in zip(xs, ys)
                ),
            }
        )
    return out


def cell_of(centroid):
    """Panel cell of a frame-coordinate centroid at the declared 8 by 4
    geometry. Returns (col, row) counted from the panel's top left."""
    cx, cy = centroid
    return (
        int((cx - PANEL_PX["x0"]) // CELL_W),
        int((cy - PANEL_PX["y0"]) // CELL_H),
    )


def markers(frame, oam) -> dict:
    """Panel markers, split by the layer that drew them.

    A component that coincides with an on-screen OAM box is a sprite-layer
    marker; one that does not is a tile-layer marker, of which none is
    expected today. Components lying wholly inside the label and icon tiles
    are the panel's furniture and are counted separately, so the LEVEL-1
    glyphs cannot be read as rooms.

    `no_marker` is the honest reading on a blink phase that hides the sprite:
    the reader says it saw nothing rather than guessing a cell.
    """
    comps = panel_pixels(frame)
    sprites = panel_oam(oam)
    furniture, sprite_layer, tile_layer = [], [], []
    for c in comps:
        if c["inside_label_or_icon"]:
            furniture.append(c)
            continue
        hits = [s for s in sprites if _boxes_intersect(c["bbox"], s["box"])]
        if hits:
            sprite_layer.append(dict(c, oam=hits))
        else:
            tile_layer.append(c)
    n = len(sprite_layer) + len(tile_layer)
    return {
        "sprite_layer": sprite_layer,
        "tile_layer": tile_layer,
        "furniture": furniture,
        "n_components": len(comps),
        "n_markers": n,
        "no_marker": n == 0,
        "panel_oam_entries": sprites,
        "calibration": CALIBRATION,
    }


def on_lattice(point) -> bool:
    """The committed lattice predicate, copied from
    `f1b_lattice_2026-09-08.py.txt`."""
    x, y = point
    return x % LATTICE_X_PITCH == 0 and (y - LATTICE_Y_ORIGIN) % LATTICE_Y_PITCH == 0


def at_rest_points(index_meta, ordinals) -> dict:
    """Classify a run's ordinals by their committed odometer bbox.

    At rest when both bbox corners are equal, which is the committed report's
    own F1b grouping. A point that is at rest but off the lattice is reported
    by ordinal rather than merged or dropped, so a lattice failure stays
    visible, and a moving bbox is excluded and named.
    """
    at_rest, moving, off_lattice, missing = {}, [], [], []
    for o in ordinals:
        m = (index_meta or {}).get(str(o))
        b = (m or {}).get("bbox")
        if b is None:
            missing.append(int(o))
            continue
        if b[0] == b[2] and b[1] == b[3]:
            pt = (int(b[0]), int(b[1]))
            if on_lattice(pt):
                at_rest[int(o)] = list(pt)
            else:
                off_lattice.append([int(o), list(pt)])
        else:
            moving.append(int(o))
    pts = sorted({tuple(v) for v in at_rest.values()})
    return {
        "at_rest_on_lattice": at_rest,
        "off_lattice": sorted(off_lattice),
        "moving": sorted(moving),
        "missing_bbox": sorted(missing),
        "distinct_points": [list(p) for p in pts],
        "n_distinct_points": len(pts),
        "calibration": CALIBRATION,
    }


def fit_lattice(pairs) -> dict:
    """Least squares of x = a*col + b and y = c*row + d over (cell, point)
    pairs, with the residual of every pair reported.

    Refuses below three distinct lattice points, and refuses when the cells
    do not vary in both axes, because a slope through one column or one row
    is not determined. Refusing is the point: an under-determined fit that
    returns numbers would place a marker anywhere the caller wanted.
    """
    pairs = list(pairs)
    pts = sorted({(int(p[0]), int(p[1])) for _, p in pairs})
    cols = sorted({int(c[0]) for c, _ in pairs})
    rows = sorted({int(c[1]) for c, _ in pairs})
    base = {
        "n_pairs": len(pairs),
        "n_distinct_points": len(pts),
        "n_distinct_cols": len(cols),
        "n_distinct_rows": len(rows),
        "calibration": CALIBRATION,
    }
    if len(pts) < 3:
        return dict(base, status="insufficient",
                    reason="fewer than three distinct lattice points")
    if len(cols) < 2 or len(rows) < 2:
        return dict(base, status="degenerate",
                    reason="cells do not vary in both axes")
    col = np.array([[c[0], 1.0] for c, _ in pairs], dtype=float)
    row = np.array([[c[1], 1.0] for c, _ in pairs], dtype=float)
    xs = np.array([p[0] for _, p in pairs], dtype=float)
    ys = np.array([p[1] for _, p in pairs], dtype=float)
    (a, b) = np.linalg.lstsq(col, xs, rcond=None)[0]
    (c_, d) = np.linalg.lstsq(row, ys, rcond=None)[0]
    res = [
        [float(xs[i] - (a * pairs[i][0][0] + b)), float(ys[i] - (c_ * pairs[i][0][1] + d))]
        for i in range(len(pairs))
    ]
    return dict(
        base,
        status="ok",
        a=float(a),
        b=float(b),
        c=float(c_),
        d=float(d),
        residuals=res,
        max_abs_residual=float(max((max(abs(u), abs(v)) for u, v in res), default=0.0)),
    )


def place(cell, fit, committed_rows=()):
    """A panel cell on the odometer lattice, with the nearest committed row
    named. Returns None unless the fit succeeded, so an unfitted reader
    cannot emit a coordinate."""
    if fit.get("status") != "ok":
        return None
    x = fit["a"] * int(cell[0]) + fit["b"]
    y = fit["c"] * int(cell[1]) + fit["d"]
    near, gap = None, None
    if committed_rows:
        near = min(committed_rows, key=lambda r: abs(r - y))
        gap = float(abs(near - y))
    return {
        "x": float(x),
        "y": float(y),
        "nearest_committed_row": near,
        "row_gap": gap,
        "calibration": CALIBRATION,
    }


def distance_in_screens(p, q, fit):
    """Milestone M4's number: the separation of two lattice points in
    screens. Returns None unless the fit succeeded and both scales are
    non-zero, so no distance is ever emitted without a fit behind it."""
    if fit.get("status") != "ok" or not fit.get("a") or not fit.get("c"):
        return None
    return {
        "dx_screens": abs(p[0] - q[0]) / abs(fit["a"]),
        "dy_screens": abs(p[1] - q[1]) / abs(fit["c"]),
        "screens": abs(p[0] - q[0]) / abs(fit["a"]) + abs(p[1] - q[1]) / abs(fit["c"]),
        "calibration": CALIBRATION,
    }
