"""Pure detector for the registration's section 3 predicate: a Triforce
fragment held above Link's head, read from PPU surfaces and nothing else.

WHAT THIS READS, AND WHY EVERY BYTE IS FRAME DATA
-------------------------------------------------
Three surfaces enter this module, all of them the hardware surfaces the
repository's own rulings put in the same purity class as pixels:

  * the rendered RGB frame, 240 rows by 256 columns by 3 channels, as
    `NESEnvironment.get_frame()` returns it (`nes_core/src/python.rs:828`).
    Used for a colour band, for 4-connected components of that band, and
    for the majority-colour test on a sprite's own pixel box. It is never
    indexed by a game address; the only coordinates used are the frame
    test's own play-field window and the registered centre box.
  * the primary OAM, 256 bytes, 64 entries of (y, tile, attr, x), as
    `peek_oam()` returns it (`nes_core/src/python.rs:822-826`, ruled
    "same purity class as pixels and OAM" at `:815`). Positions are used
    as positions. The tile index and the attribute byte are compared for
    EQUALITY ACROSS FRAMES ONLY: no index is named, none is looked up,
    and no table maps one to a meaning. That is the whole of what makes
    Reading B admissible.
  * the physical nametable VRAM, 2048 bytes, as `peek_nametables()`
    returns it (`nes_core/src/python.rs:811-816`, "Hardware surface,
    same purity class as pixels and OAM"). Used only for the room
    identity hash, under a mask the CALLER supplies, so that "the room's
    other contents unchanged" is a check and not an assumption.

Bytes NOT read here: any CPU RAM address, any pattern or palette memory,
any save state field, anything from the solver. This module imports
neither `nes_core` nor `go_explore_solve`; it takes bytes and arrays and
returns dicts, so its tests need no ROM and no emulator.

THE VERDICT WORD IS `PASS_instrument`, NEVER `PASS`
---------------------------------------------------
Readings A and B are two methods over one PPU state by one author. They
are independent in method and not in provenance, and the T1 witness
block already ruled that a hook may not witness itself. In the ledger's
sense this whole module is ONE reading. The second reading the
registration requires is a named human reading the same three PNGs
against the same checklist. So the strongest word this code can emit is
`PASS_instrument`.

CALIBRATION
-----------
No committed frame anywhere in the repository shows the fragment held.
Every output object therefore carries
`calibration = "uncalibrated_no_positive_control"`. The thresholds below
are registered, not measured: they are what the positive-control fixture
is for, and changing one after that fixture is recorded voids readings
taken with it.
"""

from __future__ import annotations

import hashlib

import numpy as np

# --------------------------------------------------------------------
# Registered constants (charter section 3.1, brief W). These names exist
# so the registration addendum can quote them and a test can pin them.
# A silent retune is the failure mode they are here to make loud.
# --------------------------------------------------------------------

#: the frame test's own play-field window, `f[64:64 + 176]`
PLAY_TOP = 64
PLAY_ROWS = 176

#: the yellow hue band. A band over rendered pixels, not a game byte:
#: which NES colour lands inside it is the emulator's palette's business
#: and the positive control's to record.
YELLOW = {
    "r_min": 160,
    "g_min": 120,
    "b_max": 96,
    "rb_min": 96,
    "gb_min": 64,
}

#: "large", and the triangle profile: row extents non-decreasing from the
#: component's top row to its bottom row, narrow at the top, wide at the
#: bottom.
MIN_AREA = 48
TOP_W_MAX = 4
BOT_W_MIN = 8

#: "centre of the play field, at Link's position", in FRAME coordinates.
#: Link is not localised by colour: green is registered nowhere, and this
#: dungeon's boss is green in the same palette class.
CENTRE_X = (96, 160)
CENTRE_Y = (112, 192)

#: An OAM entry is on screen when its y byte is below this. The one hex
#: literal in this file, and a PPU fact, not a RAM address.
OAM_OFFSCREEN_Y = 0xEF

#: OAM geometry. Height 8 is the default; 16 is the tall-sprite mode, and
#: the caller declares it because PPUCTRL is not an exposed surface.
OAM_ENTRIES = 64
OAM_STRIDE = 4
SPRITE_WIDTH = 8
SPRITE_HEIGHT = 8
SPRITE_HEIGHT_TALL = 16

#: "stacked directly above": horizontal overlap, and a vertical gap no
#: larger than this many pixels.
SPRITE_STACK_GAP_MAX = 8

#: the colour the synthetic positive is painted in, and the margin that
#: isolates it. Tests only; the receipts script never paints.
SYNTHETIC_RGB = (248, 184, 0)
SYNTHETIC_MARGIN_RGB = (0, 0, 0)

CALIBRATION = "uncalibrated_no_positive_control"
POSITIVE_CONTROL_NONE = "none"
POSITIVE_CONTROL_SYNTHETIC = "synthetic"
NOT_FROM_PNG = "not_assessable_from_png"

#: what the checklist may say, and nothing else
VERDICT_PASS_INSTRUMENT = "PASS_instrument"
VERDICT_FAIL = "FAIL"
VERDICT_A_ONLY = "A_only"

#: the three capture points, on the registration's own convention
POINTS = ("before_60", "at_predicate", "after_45")

#: which component `read_a` promotes to the reading. The charter's
#: sentence is "the largest 4-connected component of yellow pixels in the
#: play field WITH area at least 48, WHOSE row widths are non-decreasing
#: ... [and] whose centroid [is] inside" - the largest component that
#: satisfies the profile, not the largest component full stop. The
#: distinction is load-bearing and is recorded in the output: a dungeon
#: floor is one large connected region of one colour, and whether that
#: colour falls in the band above is not measured anywhere in the
#: repository, so a rule that compares the fragment against the floor
#: would depend on an unmeasured fact. This rule does not.
COMPONENT_RULE = "largest_qualifying_component"

PURITY_LINE = ("reads get_frame, peek_nametables, peek_oam; "
               "no CPU RAM address; no tile index named")


# --------------------------------------------------------------------
# Reading A: the rendered pixels
# --------------------------------------------------------------------

def yellow_mask(frame) -> np.ndarray:
    """bool[PLAY_ROWS, 256]: the registered yellow band over the play field.

    The window is the frame test's `f[64:64 + 176]`, so the status bar,
    the map panel and the heart row cannot contribute a pixel. Arithmetic
    is done in int32 because `r - b` on uint8 wraps, and a wrapped
    difference would put dark blue in the yellow band.
    """
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[0] < PLAY_TOP + PLAY_ROWS or a.shape[2] < 3:
        raise ValueError(
            "frame must be at least (%d, w, 3); got %r"
            % (PLAY_TOP + PLAY_ROWS, (a.shape,)))
    play = a[PLAY_TOP:PLAY_TOP + PLAY_ROWS, :, :3].astype(np.int32)
    r, g, b = play[:, :, 0], play[:, :, 1], play[:, :, 2]
    return ((r >= YELLOW["r_min"])
            & (g >= YELLOW["g_min"])
            & (b <= YELLOW["b_max"])
            & ((r - b) >= YELLOW["rb_min"])
            & ((g - b) >= YELLOW["gb_min"]))


def _summarise(pixels) -> dict:
    """One component's geometry, in FRAME coordinates.

    `row_widths[i]` is the row's horizontal EXTENT, `x_max - x_min + 1`,
    not its pixel count. A sprite drawn as a hatched or outlined triangle
    has a monotone extent profile and a non-monotone pixel count, and the
    registered word is "width". `area` stays the pixel count.

    Every row between the top and the bottom row is occupied: reaching
    row y + 1 from row y - 1 under 4-connectivity requires a pixel in
    row y, so the extent list has no gaps to paper over.
    """
    rows: dict[int, list[int]] = {}
    sx = sy = 0
    for y, x in pixels:
        sx += x
        sy += y
        span = rows.get(y)
        if span is None:
            rows[y] = [x, x]
        else:
            if x < span[0]:
                span[0] = x
            if x > span[1]:
                span[1] = x
    y_min, y_max = min(rows), max(rows)
    widths = [rows[y][1] - rows[y][0] + 1 for y in range(y_min, y_max + 1)]
    x_min = min(span[0] for span in rows.values())
    x_max = max(span[1] for span in rows.values())
    area = len(pixels)
    return {
        "area": area,
        "bbox": [int(x_min), int(y_min) + PLAY_TOP,
                 int(x_max), int(y_max) + PLAY_TOP],
        "centroid": [sx / area, sy / area + PLAY_TOP],
        "row_widths": [int(w) for w in widths],
        "height": int(y_max - y_min + 1),
        "width": int(x_max - x_min + 1),
    }


def components(mask) -> list[dict]:
    """Every 4-connected component of `mask`, as geometry dicts.

    An explicit flood fill rather than a library labeller: the module's
    only dependency is numpy, so a test needs nothing a clean clone
    lacks.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    seen = np.zeros((h, w), dtype=bool)
    out = []
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(y0, x0)]
        pixels = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(_summarise(pixels))
    return out


def is_triangle(component: dict) -> bool:
    """The registered profile: big enough, narrow on top, wide at the
    bottom, and never narrowing on the way down."""
    widths = component["row_widths"]
    if component["area"] < MIN_AREA:
        return False
    if widths[0] > TOP_W_MAX or widths[-1] < BOT_W_MIN:
        return False
    return all(widths[i] <= widths[i + 1] for i in range(len(widths) - 1))


def in_centre_box(centroid) -> bool:
    """Registered "centre of the play field", in frame coordinates."""
    cx, cy = float(centroid[0]), float(centroid[1])
    return (CENTRE_X[0] <= cx <= CENTRE_X[1]
            and CENTRE_Y[0] <= cy <= CENTRE_Y[1])


def read_a(frame) -> dict:
    """Reading A, pixels only. `present` is the section 3 words, made
    operational: a large yellow triangle in the centre of the play field.

    The output also carries the largest yellow component whatever its
    shape, and the raw band pixel count, so a receipt over the negative
    class shows how much of an ordinary room falls in the band. That
    number is the calibration evidence the fixture will be read against.
    """
    mask = yellow_mask(frame)
    comps = components(mask)
    qualifying = [c for c in comps
                  if is_triangle(c) and in_centre_box(c["centroid"])]
    hit = max(qualifying, key=lambda c: c["area"]) if qualifying else None
    largest = max(comps, key=lambda c: c["area"]) if comps else None
    return {
        "reading": "A",
        "rule": COMPONENT_RULE,
        "present": hit is not None,
        "component": hit,
        "n_yellow_components": len(comps),
        "n_yellow_pixels": int(mask.sum()),
        "n_qualifying_components": len(qualifying),
        "largest_yellow_component": largest,
        "largest_is_the_hit": bool(hit is not None and largest is not None
                                   and largest["bbox"] == hit["bbox"]),
        "calibration": CALIBRATION,
    }


# --------------------------------------------------------------------
# Reading B: the sprite structure, from OAM
# --------------------------------------------------------------------

def oam_entries(oam, height: int = SPRITE_HEIGHT) -> list[dict]:
    """The on-screen entries of a 256-byte primary OAM dump.

    Four bytes each, in hardware order: y, tile, attr, x. The box is the
    hardware's: a sprite's top row is y + 1. `tile` and `attr` are
    carried through so later code can compare them to other frames'; no
    value of either is interpreted here or anywhere else in this file.
    """
    b = bytes(oam)
    if len(b) != OAM_ENTRIES * OAM_STRIDE:
        raise ValueError("OAM dump must be %d bytes; got %d"
                         % (OAM_ENTRIES * OAM_STRIDE, len(b)))
    out = []
    for i in range(OAM_ENTRIES):
        y, tile, attr, x = b[i * OAM_STRIDE:(i + 1) * OAM_STRIDE]
        if y >= OAM_OFFSCREEN_Y:
            continue
        top = y + 1
        out.append({
            "index": i,
            "y": y,
            "tile": tile,
            "attr": attr,
            "x": x,
            "box": [x, top, x + SPRITE_WIDTH - 1, top + height - 1],
            "centre": [x + SPRITE_WIDTH / 2.0, top + height / 2.0],
            "palette_class": attr & 3,
        })
    return out


def _central(entries) -> list[dict]:
    return [e for e in entries if in_centre_box(e["centre"])]


def _stacked_above(upper: dict, lower: dict) -> bool:
    """`upper` sits directly above `lower`: their columns overlap and the
    vertical gap between them is at most SPRITE_STACK_GAP_MAX."""
    ux0, _, ux1, uy1 = upper["box"]
    lx0, ly0, lx1, _ = lower["box"]
    if ux1 < lx0 or lx1 < ux0:
        return False
    gap = ly0 - uy1
    return 0 <= gap <= SPRITE_STACK_GAP_MAX


def _majority_yellow(box, mask) -> bool:
    """More than half of the box's pixels, clipped to the play field,
    are in the yellow band. A box entirely outside the play field is not
    majority yellow: it has no evidence, and no evidence is not a hit."""
    x0, y0, x1, y1 = box
    ry0 = max(y0 - PLAY_TOP, 0)
    ry1 = min(y1 - PLAY_TOP, PLAY_ROWS - 1)
    rx0 = max(x0, 0)
    rx1 = min(x1, mask.shape[1] - 1)
    if ry1 < ry0 or rx1 < rx0:
        return False
    window = mask[ry0:ry1 + 1, rx0:rx1 + 1]
    return bool(window.sum() * 2 > window.size)


def read_b(oam_before, oam_at, frame_at, height: int = SPRITE_HEIGHT) -> dict:
    """Reading B, structure only: is something NEW stacked on top of
    something PERSISTENT, in the centre, and yellow where it is drawn?

    New: an on-screen entry in the centre box at the candidate step whose
    `(tile, attr)` pair matches no on-screen entry at all sixty steps
    earlier. Equality of the pair is the entire use made of it. Nothing
    reads the pair, nothing looks it up, and swapping the game would
    change the answer without changing a line here.

    Persistent: an entry in the centre box at the candidate step whose
    pair also appears among the centre-box entries sixty steps earlier.
    That stands in for "Link, still where he was". It is a structural
    claim about sprites, not a claim about a character.
    """
    before = oam_entries(oam_before, height)
    at = oam_entries(oam_at, height)
    before_pairs = {(e["tile"], e["attr"]) for e in before}
    before_central_pairs = {(e["tile"], e["attr"]) for e in _central(before)}
    at_central = _central(at)
    new = [e for e in at_central if (e["tile"], e["attr"]) not in before_pairs]
    persistent = [e for e in at_central
                  if (e["tile"], e["attr"]) in before_central_pairs]
    mask = yellow_mask(frame_at)
    hits = []
    for cand in new:
        if not any(_stacked_above(cand, low) for low in persistent):
            continue
        if not _majority_yellow(cand["box"], mask):
            continue
        hits.append(cand)
    return {
        "reading": "B",
        "present": bool(hits),
        "sprite_height_declared": height,
        "n_on_screen_before": len(before),
        "n_on_screen_at": len(at),
        "n_central_at": len(at_central),
        "n_new_central": len(new),
        "n_persistent_central": len(persistent),
        "hits": hits,
        "calibration": CALIBRATION,
    }


# --------------------------------------------------------------------
# Room identity, so "the room's other contents unchanged" is a check
# --------------------------------------------------------------------

def room_identity(nt, mask) -> str:
    """blake2b-64 of the masked 2 KB nametable snapshot, as 16 lowercase
    hex digits.

    The arithmetic is the solver's `nt_fingerprint` re-implemented, not
    imported: the module must not depend on a file two other runs are
    editing. Mask semantics are the solver's too, a uint8[2048] KEEP mask
    multiplied in, and the caller builds it, so this file declares no
    band of its own.
    """
    a = (np.frombuffer(bytes(nt), dtype=np.uint8)
         if isinstance(nt, (bytes, bytearray)) else
         np.asarray(nt, dtype=np.uint8))
    m = np.asarray(mask, dtype=np.uint8)
    if a.shape != m.shape:
        raise ValueError("nametable %r and mask %r must have one shape"
                         % (a.shape, m.shape))
    d = hashlib.blake2b(digest_size=8)
    d.update((a * m).tobytes())
    return "%016x" % int.from_bytes(d.digest(), "little")


def keep_mask_excluding(ranges, size: int = 2048) -> np.ndarray:
    """uint8[size] of ones with each declared byte span zeroed.

    The receipts script passes the profile's `hud` band here, which is
    what `room_identity_mask` folds in, so identity is hashed over the
    room and not over the status bar.
    """
    m = np.ones(int(size), dtype=np.uint8)
    for lo, hi in ranges:
        m[int(lo):int(hi)] = 0
    return m


# --------------------------------------------------------------------
# The checklist
# --------------------------------------------------------------------

def _a(reading):
    return bool(reading and reading.get("read_a", {}).get("present"))


def _b(reading):
    rb = reading.get("read_b") if reading else None
    return None if rb is None else bool(rb.get("present"))


def checklist(readings: dict,
              positive_control: str = POSITIVE_CONTROL_NONE,
              room_identity_before: str | None = None,
              room_identity_at: str | None = None) -> dict:
    """The T1 rule over the three capture points, absent/present per frame.

    Absent at `before_60`, present at `at_predicate` or `after_45`. The
    feature must APPEAR: an item lying on a pedestal is visible at all
    three points and fails here, which is the whole purpose of the first
    frame.

    Verdicts, and only these three:

      FAIL             the checklist is not satisfied on Reading A.
      A_only           satisfied on A, and at least one frame carried no
                       Reading B. That is PNG mode: charter 3.4 says the
                       verdict field reads `A_only` there, and this code
                       obeys the charter rather than the brief's shorter
                       paraphrase, because a PNG triple must not be able
                       to emit a word containing PASS.
      PASS_instrument  satisfied on both readings, at every point.

    `PASS_instrument` is not `PASS`. The ledger's PASS needs a second
    reading with a different provenance, which means a named human.

    A weakness worth stating rather than leaving to be discovered:
    Reading B is DEFINED relative to `before_60`, so B evaluated at
    `before_60` has nothing new in it and reads absent by construction.
    B constrains the present half of this checklist and contributes
    nothing to the absent half, which rests on Reading A alone.
    """
    missing = [p for p in POINTS if p not in readings]
    if missing:
        raise ValueError("checklist needs all of %r; missing %r"
                         % (list(POINTS), missing))
    before, at, after = (readings[p] for p in POINTS)
    a_absent_before = not _a(before)
    a_present_after = _a(at) or _a(after)
    b_before, b_at, b_after = _b(before), _b(at), _b(after)
    have_b = None not in (b_before, b_at, b_after)
    b_absent_before = (b_before is False)
    b_present_after = bool(b_at or b_after)

    if have_b:
        absent_at_before = a_absent_before and b_absent_before
        present_at_or_after = a_present_after and b_present_after
    else:
        absent_at_before = a_absent_before
        present_at_or_after = a_present_after

    if not (absent_at_before and present_at_or_after):
        verdict = VERDICT_FAIL
    elif have_b:
        verdict = VERDICT_PASS_INSTRUMENT
    else:
        verdict = VERDICT_A_ONLY

    if room_identity_before is None or room_identity_at is None:
        room_unchanged = NOT_FROM_PNG
    else:
        room_unchanged = bool(room_identity_before == room_identity_at)

    return {
        "per_frame": {p: {"read_a_present": _a(readings[p]),
                          "read_b_present": _b(readings[p])}
                      for p in POINTS},
        "absent_at_before": absent_at_before,
        "present_at_or_after": present_at_or_after,
        "readings_used": "A+B" if have_b else "A",
        "room_other_contents_unchanged": room_unchanged,
        "verdict": verdict,
        "calibration": CALIBRATION,
        "positive_control": positive_control,
        "second_reading": "REQUIRED: a named human, recorded in the addendum",
        "purity": PURITY_LINE,
    }


# --------------------------------------------------------------------
# The synthetic positive. Tests only.
# --------------------------------------------------------------------

def composite_synthetic(frame, apex=(128, 140), height=16, shape="triangle"):
    """A geometric positive painted onto a COPY of a committed frame.

    Not the game's own tile pattern, and it cannot be: this cartridge
    carries no CHR ROM (its header's CHR bank count is zero), tile
    patterns live in CHR RAM at runtime, and the environment exposes no
    accessor for pattern memory. Lifting the pattern out of PRG data
    would need the copy routine's address, which is the quarantined kind
    of knowledge. So this exercises the code path and the checklist
    logic, never the calibration, and everything it touches is labelled
    `positive_control: synthetic` so no receipt can carry it as real.

    A one-pixel margin in the margin colour is painted around the shape's
    bounding box. That is deliberate: it isolates the shape as its own
    4-connected component whatever colour the base frame's floor is, so
    the test measures the shape rules rather than the segmentation of a
    room whose palette nobody here has measured.

    `shape="rectangle"` paints the same colour in a constant-width block,
    which the triangle profile must reject.
    """
    out = np.array(frame, copy=True)
    x0, y0 = int(apex[0]), int(apex[1])
    height = int(height)
    if shape == "triangle":
        spans = [(y0 + i, x0 - i, x0 + i) for i in range(height)]
    elif shape == "rectangle":
        half = height // 2
        spans = [(y0 + i, x0 - half, x0 + half) for i in range(height)]
    else:
        raise ValueError("shape must be triangle or rectangle; got %r" % shape)
    bx0 = min(s[1] for s in spans) - 1
    bx1 = max(s[2] for s in spans) + 1
    by0 = y0 - 1
    by1 = y0 + height
    h, w = out.shape[0], out.shape[1]
    out[max(by0, 0):min(by1 + 1, h), max(bx0, 0):min(bx1 + 1, w), :3] = \
        SYNTHETIC_MARGIN_RGB
    for y, xa, xb in spans:
        if 0 <= y < h:
            out[y, max(xa, 0):min(xb + 1, w), :3] = SYNTHETIC_RGB
    return out


def synthetic_oam(entries) -> bytes:
    """A 256-byte OAM dump built from `(y, tile, attr, x)` tuples, the
    rest of the table parked off screen. For tests; the receipts script
    reads the hardware's own dump."""
    table = bytearray([OAM_OFFSCREEN_Y, 0, 0, 0] * OAM_ENTRIES)
    for i, (y, tile, attr, x) in enumerate(entries):
        table[i * OAM_STRIDE:(i + 1) * OAM_STRIDE] = bytes(
            (int(y), int(tile), int(attr), int(x)))
    return bytes(table)
