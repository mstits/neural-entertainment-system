"""Zelda Level 1 EXHIBITION target: the cell-key ruling, the status-
overlay split, the next-room detector and graph chaining.

THE RULING THIS FILE ENFORCES. Room identity is FRAME-DERIVED (a masked
hash of the 2 KB physical nametable VRAM, a hardware surface) plus two
RAM coordinates independently re-derived on this ROM and receipted at
`docs/receipts/rediscovery/zelda_coordinates_2026-08-26.json`. A
meaning-free hash over a RAM byte range is NOT admitted as a cell key.
The two ledger lines that decide it, quoted in the profile header:

  * `docs/research/PURITY_BREACH_2026-08-26.md`, breach path 2's
    "Closed by": "Only solve-block coordinate bytes are excluded - those
    ARE the archive's cell key." Solve-block addresses become pre-probe
    exclusions in `scripts/observatory.py`, so a RAM-range hash in the
    cell key either blinds the discovery instrument to every byte it
    covers or makes unnamed bytes load-bearing with nothing to audit.
  * `configs/zelda.yaml:45-52`, `rediscovery_rule`: a quarantined byte
    is dead "until re-derived from scratch by this project's own
    differential protocol on this ROM", and one that passes "enters a
    NEW ram_mapping entry with its own [VERIFIED: ...] tag". The exit
    condition is per byte and carries a receipt; a hash has neither.

No ledger line permits the hash reading, so the strict reading stands
and these tests hold the profile to it.

Everything here runs WITHOUT a ROM: the fixtures under
tests/fixtures/roomgraph/ are captured hardware-surface streams (2 KB
nametable VRAM + odometer + scene + rendered lines per solver step)
from our own scripted rollouts, re-mintable from the commands in
docs/receipts/room_fp/zelda_l1_2026-09-03.md.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import yaml

from scripts.go_explore_solve import (
    HUD_SIG,
    ODO_ALT,
    ODO_LO,
    ROOM_HI,
    ROOM_LO,
    ROOM_UNKNOWN,
    GenericGame,
    RoomIndex,
    Solver,
    hud_signature,
    nt_fingerprint,
    nt_panel_signature,
    nt_play_area_text,
    nt_tile_row_text,
    outside_target_area,
    room_fp_config_sha,
    room_fp_keep_mask,
    room_fp_mask,
    room_identity_mask,
    settled_on_game_over,
)
from scripts.room_fp_calibrate import load_capture, replay_room_stream

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "roomgraph"
PROFILE = REPO / "configs" / "zelda_l1_roomgraph.yaml"

#: The twelve addresses `configs/zelda.yaml` holds under quarantine, less
#: the two this project re-derived by its own differential and receipted.
#: None of the ten may appear in this target's profile or in the adapter
#: code it runs on, in any form.
FORBIDDEN = ("0x0672", "0x0609", "0x0671", "0x0010", "0x066F", "0x00EB",
             "0x00EC", "0x066D", "0x0658", "0x066E")

#: The two that MAY appear, each only with a `rediscovered_addresses`
#: entry naming a receipt that exists in the tree.
RECEIPTED = {0x0070, 0x0084}

RECEIPT = "docs/receipts/rediscovery/zelda_coordinates_2026-08-26.json"

#: The status-overlay band, measured (see the receipt named in the
#: profile). Pinned here so a silent widening of the band - which would
#: quietly delete play-field content from room identity - fails.
HUD_BAND = [[0, 256], [1024, 1280]]


@pytest.fixture(scope="module")
def profile() -> dict:
    return yaml.safe_load(PROFILE.read_text())


@pytest.fixture(scope="module")
def game(profile) -> GenericGame:
    return GenericGame(profile)


@pytest.fixture(scope="module")
def cfg(game) -> dict:
    assert game.room_fp is not None
    return game.room_fp


# ---------------------------------------------------------------------
# 1. the ruling, as assertions on the shipped profile
# ---------------------------------------------------------------------

def test_the_profile_declares_generic_and_carries_no_ram_mapping(profile):
    """BREACH PATH 1, held shut on a new file. A profile with no reward
    weights that inherits a hand-authored win predicate by display name
    is the defect this whole family was quarantined for."""
    assert profile["reward_id"] == "generic"
    assert "ram_mapping" not in profile
    assert not profile.get("reward_weights")


def test_level_key_is_empty_and_a_no_clear_predicate_is_declared(profile):
    solve = profile["solve"]
    assert solve["level_key"] == []
    ack = solve["no_clear_predicate"]
    assert isinstance(ack, str) and len(ack) > 40
    # The acknowledgment has to say where the clear DOES come from, or it
    # is a silence with a string in front of it.
    assert "frame witness" in ack
    assert "solutions" in ack


def test_room_identity_rides_the_pseudo_addresses(profile):
    solve = profile["solve"]
    assert solve["area"] == ROOM_LO
    assert solve["room_sig"] == [ROOM_LO, ROOM_HI]
    assert solve["room_advance"]["addr"] == ROOM_LO


def _addresses_under_solve(node) -> list[int]:
    """Every int in the `solve:` block that is used as an address.

    Deliberately structural rather than a blanket int sweep: `settle`,
    `steps`, `max_rooms` and the mask bounds are counts, not addresses,
    and a checker that flagged them would be ignored within a week.
    """
    out: list[int] = []
    solve = node
    p = solve["progress"]
    out.append(int(p["lo"]))
    if "hi" in p:
        out.append(int(p["hi"]))
    out.append(int(solve["y"]))
    out.extend(int(a) for a in solve["level_key"])
    if solve.get("lives") is not None:
        out.append(int(solve["lives"]))
    if "area" in solve:
        out.append(int(solve["area"]))
    out.extend(int(a) for a in solve.get("room_sig", ()))
    out.extend(int(e["addr"]) for e in solve.get("state_sig", ()))
    if "room_advance" in solve:
        out.append(int(solve["room_advance"]["addr"]))
    for key in ("boss", "boss_typed", "clear", "finale"):
        assert key not in solve, (
            f"solve.{key} would introduce addresses this target has not "
            f"re-derived")
    return out


def test_every_solve_address_is_a_pseudo_address_or_a_receipted_coordinate(
        profile):
    """The whole ruling in one assertion: >= 0x800 means the solver wrote
    the byte itself from a hardware surface; below that, only the two
    coordinates this project re-derived and receipted are admissible."""
    declared = {int(e["address"], 16): e
                for e in profile.get("rediscovered_addresses", ())}
    for a in _addresses_under_solve(profile["solve"]):
        if a >= 0x800:
            continue
        assert a in RECEIPTED, (
            f"solve address {a:#06x} is neither a pseudo-address (>= "
            f"0x800) nor one of the two receipted coordinates "
            f"{sorted(hex(x) for x in RECEIPTED)}")
        assert a in declared, (
            f"{a:#06x} is used but not declared under "
            f"rediscovered_addresses")
        assert declared[a]["receipt"] == RECEIPT
        assert (REPO / declared[a]["receipt"]).exists()
        assert declared[a]["method"].strip()


def test_no_quarantined_address_survives_in_the_profile_or_the_adapter():
    """The ten quarantined addresses this target may not touch, in any
    form, in either the profile or the solver module it runs on."""
    targets = [PROFILE,
               REPO / "scripts" / "go_explore_solve.py",
               REPO / "scripts" / "room_fp_calibrate.py"]
    hits = []
    for path in targets:
        text = path.read_text()
        for addr in FORBIDDEN:
            # Case-insensitive: 0x066f and 0x066F are the same byte, and
            # a checker that only knew one spelling would be theatre.
            if re.search(re.escape(addr), text, re.IGNORECASE):
                hits.append((path.name, addr))
    assert hits == [], f"quarantined address(es) present: {hits}"


def test_lives_is_omitted_so_no_ram_state_can_report_a_death(game):
    """Death detection is DISARMED, and disarmed means it cannot fire -
    not that it fires on a byte nobody measured."""
    assert game._lives is None
    rng = np.random.default_rng(20260903)
    for _ in range(64):
        ram = rng.integers(0, 256, size=0x80A, dtype=np.uint8)
        for start in (0, 1, 3, 255):
            assert game.is_dead(ram, start) is False


# ---------------------------------------------------------------------
# 2. the witness: is_clear can never fire off RAM
# ---------------------------------------------------------------------

def test_is_clear_is_false_for_every_ram_state(game):
    """The Level 1 clear is the frame witness in the pre-registration and
    nothing else. `level_key: []` makes the only RAM-side clear hook a
    comparison of () against (), and no `clear:` block arms a second one,
    so there is no RAM image at all that this adapter calls a clear."""
    rng = np.random.default_rng(7)
    starts = [(), (0,), (255,)]
    for ram in ([np.zeros(0x80A, dtype=np.uint8),
                 np.full(0x80A, 255, dtype=np.uint8)]
                + [rng.integers(0, 256, size=0x80A, dtype=np.uint8)
                   for _ in range(200)]):
        for start in starts:
            assert game.is_clear(start, ram, None) is False
            assert game.is_clear(start, ram, {}) is False


def test_the_profile_header_states_the_solutions_rule(profile):
    """`solutions: 0` has to be a compile-time constant on the page a
    reader lands on, not an inference from an empty block."""
    ack = profile["solve"]["no_clear_predicate"]
    assert "stays 0" in ack
    assert "never a search result" in ack


# ---------------------------------------------------------------------
# 3. the status-overlay split, on a real captured stream
# ---------------------------------------------------------------------

def test_the_declared_band_is_the_measured_one(cfg):
    assert cfg["hud"] == HUD_BAND
    assert cfg["mask"] == []      # `hud` is folded in, never repeated


def test_the_overlay_band_is_masked_out_of_room_identity(cfg):
    """One room, 270 idle frames, Link taking octorok hits: the room must
    be ONE room. The shipped `configs/zelda_roomfp.yaml` mask does not
    manage it - its own receipt predicted that ("a full 16-heart HUD may
    span neighbouring bytes"), and byte 215 is the one that does it."""
    nt, _, _, lines, _ = load_capture(FIX / "zelda_l1_hud_damage_fs4.npz")
    frames = nt[lines >= cfg["min_lines"]]
    assert len(frames) == 270

    def n_hashes(mask):
        return len({nt_fingerprint(f, mask) for f in frames})

    assert n_hashes(room_identity_mask(cfg)) == 1          # this profile
    assert n_hashes(room_fp_mask([[214, 215]])) == 2       # the shipped one
    assert n_hashes(room_fp_mask([])) == 4                 # unmasked


def test_the_overlay_signature_keeps_what_room_identity_dropped(cfg):
    """Masking is not deletion. The four overlay states the room hash now
    ignores are still visible - on their own axis, where a cell key can
    read them without forking a room."""
    nt, _, _, lines, _ = load_capture(FIX / "zelda_l1_hud_damage_fs4.npz")
    frames = nt[lines >= cfg["min_lines"]]
    keep = room_fp_keep_mask(cfg["hud"])
    sigs = {hud_signature(f, keep) for f in frames}
    assert len(sigs) == 4
    assert all(0 <= s <= 255 for s in sigs)


def test_the_two_masks_partition_the_snapshot(cfg):
    ident = room_identity_mask(cfg)
    keep = room_fp_keep_mask(cfg["hud"])
    assert ident.shape == keep.shape == (2048,)
    assert int((ident & keep).sum()) == 0          # disjoint
    assert int((ident | keep).sum()) == 2048       # and exhaustive


# ---------------------------------------------------------------------
# 4. the next-room detector and graph chaining, on real captured streams
# ---------------------------------------------------------------------

def _replay(name, cfg, index=None):
    nt, odo, scene, lines, meta = load_capture(FIX / name)
    return replay_room_stream(nt, odo, scene, lines, cfg, index=index)


def test_the_next_room_detector_reads_a_real_exit_as_one_new_room(cfg):
    """A west exit from the parent screen: adoption, then exactly one
    settled new room reached by a full-width pan, one directed edge,
    zero warps. This is the detector the L1 search depends on to know it
    is somewhere new, replayed on the hardware surfaces it will see."""
    index, events = _replay("zelda_l1_parent_west_fs4.npz", cfg)
    assert index.n_rooms() == 2
    assert index.warp_count == 0
    adopt, exit_ = events
    assert adopt["src"] is None            # adoption from unknown, no edge
    assert exit_["kind"] == "pan" and exit_["dir"] == "W"
    assert exit_["d_odo"] == [-256, 0]     # the full pan, onset-integrated
    edges = [(s, d, e["kind"], e["dir"])
             for s, dsts in index.adj.items() for d, e in dsts.items()]
    assert edges == [(0, 1, "pan", "W")]


def test_two_children_of_one_parent_are_kept_as_separate_rooms(cfg):
    """GRAPH, NOT LINE. Two independent rollouts from the same parent
    state leave it by opposite edges. Replayed into ONE index the parent
    must re-intern to its own ordinal (identity is reproducible across
    runs) and the two children must be two ordinals with two edges - not
    one child overwriting the other, and not a third parent."""
    index = RoomIndex(cap=cfg["max_rooms"])
    index, west = _replay("zelda_l1_parent_west_fs4.npz", cfg, index=index)
    index, east = _replay("zelda_l1_parent_east_fs4.npz", cfg, index=index)
    assert [e["dst"] for e in west] == [0, 1]
    assert [e["dst"] for e in east] == [0, 2]     # parent re-interned as 0
    assert index.n_rooms() == 3
    assert index.warp_count == 0
    edges = sorted((s, d, e["kind"], e["dir"])
                   for s, dsts in index.adj.items() for d, e in dsts.items())
    assert edges == [(0, 1, "pan", "W"), (0, 2, "pan", "E")]


def test_the_two_children_are_distinct_cells_not_just_distinct_ordinals(
        game, cfg):
    """An ordinal that never reaches the archive is telemetry. Compose
    the pseudo-RAM the solver writes for each of the three rooms and
    check the adapter's own cell key and room id separate them."""
    index = RoomIndex(cap=cfg["max_rooms"])
    index, _ = _replay("zelda_l1_parent_west_fs4.npz", cfg, index=index)
    index, _ = _replay("zelda_l1_parent_east_fs4.npz", cfg, index=index)

    def ram_for(ordinal):
        ram = np.zeros(0x80A, dtype=np.uint8)
        ram[ROOM_LO] = ordinal & 0xFF
        ram[ROOM_HI] = (ordinal >> 8) & 0xFF
        return ram

    keys = [game.cell_fn(ram_for(o)) for o in range(3)]
    rooms = [game.room_id(ram_for(o)) for o in range(3)]
    assert len(set(keys)) == 3
    assert len(set(rooms)) == 3


def test_the_overlay_axis_moves_the_cell_but_never_the_room(game):
    """The split, at the place it has to hold: a changed overlay is a
    different CELL and the same ROOM. If it moved room_id it would fire
    a sect/psig transit and bank room progress for standing still."""
    base = np.zeros(0x80A, dtype=np.uint8)
    base[ROOM_LO], base[ROOM_HI] = 3, 0
    other = base.copy()
    other[HUD_SIG] = 0b1011
    assert game.cell_fn(base) != game.cell_fn(other)
    assert game.cell_fn(other)[2] == 0b1011      # the sig slot, 4 bits
    assert game.room_id(base) == game.room_id(other)


# ---------------------------------------------------------------------
# 5. the pseudo-RAM extension carries the byte
# ---------------------------------------------------------------------

def _xram_self(hud_mask=None, sig=0, room_fp=None):
    return SimpleNamespace(
        _odo=True, _odo_now=[(0x123456, 0x0ABCDE)], _odo_scene=[7],
        game=SimpleNamespace(odometer_axis=None),
        room_fp=room_fp,
        _hud_mask=hud_mask,
        _hud_sig=np.array([sig], dtype=np.uint8),
        _room_ord=np.array([5], dtype=np.uint16))


def test_a_profile_without_a_band_keeps_its_exact_extension(cfg):
    """The default-off contract: no band, no tenth byte, and the seven
    bytes a room_fp profile already had are untouched."""
    ext = Solver._xram(_xram_self(room_fp=dict(cfg, hud=None)),
                       bytes(0x800), 0)
    assert len(ext) == 0x800 + 7
    assert (ext[ROOM_LO], ext[ROOM_HI]) == (5, 0)


def test_a_band_extends_the_snapshot_and_writes_the_overlay_byte(cfg):
    ext = Solver._xram(
        _xram_self(hud_mask=room_fp_keep_mask(cfg["hud"]), sig=0xA7,
                   room_fp=cfg),
        bytes(0x800), 0)
    assert len(ext) == 0x800 + 10
    assert ext[HUD_SIG] == 0xA7
    # everything the odometer/room-fp block already carried is intact
    assert (ext[ODO_LO], ext[ODO_LO + 1], ext[ODO_LO + 2]) == \
        (0x56, 0x34, 0x12)
    assert ext[ODO_LO + 3] == 7
    assert (ext[ROOM_LO], ext[ROOM_HI]) == (5, 0)
    assert ext[ODO_ALT] == (0x0ABCDE >> 4) & 0xFF


def test_the_prefix_is_byte_identical_with_and_without_the_band(cfg):
    ram = bytes(range(256)) * 8
    off = Solver._xram(_xram_self(room_fp=cfg), ram, 0)
    on = Solver._xram(
        _xram_self(hud_mask=room_fp_keep_mask(cfg["hud"]), sig=1,
                   room_fp=cfg), ram, 0)
    assert bytes(off) == bytes(on[:0x800 + 7])


# ---------------------------------------------------------------------
# 6. lineage identity
# ---------------------------------------------------------------------

def test_the_band_is_an_identity_knob_and_moves_the_config_sha(cfg):
    """Two profiles with different bands mean different rooms by the same
    ordinal, so an archive banked under one must not resume under the
    other."""
    without = dict(cfg)
    without.pop("hud")
    assert room_fp_config_sha(cfg) != room_fp_config_sha(without)


def test_declaring_no_band_leaves_every_banked_sha_where_it_was():
    """The equal-and-opposite defect: a knob that moves the digest of
    every lineage that does not use it invalidates history to tidy a
    dict. `configs/zelda_roomfp.yaml`'s sha is quoted in
    docs/receipts/room_fp/zelda.md and must not move."""
    shipped = GenericGame(
        yaml.safe_load((REPO / "configs" / "zelda_roomfp.yaml").read_text()))
    assert shipped.room_fp_sha == "2d698930"


def test_the_l1_identity_sha_is_pinned(game):
    """Pre-registered in ZELDA_L1_PREREG_2026-09-03.md. A silent change
    to the mask, the settle or the band is a different room graph, and a
    run reported against the registration has to be the run it names."""
    assert game.room_fp_sha == "f2783324"


def test_the_new_fixtures_carry_their_generation_record():
    for name in ("zelda_l1_parent_west_fs4.npz",
                 "zelda_l1_parent_east_fs4.npz",
                 "zelda_l1_hud_damage_fs4.npz",
                 "zelda_l1_entrance_nt_fs4.npz"):
        _, _, _, _, meta = load_capture(FIX / name)
        for key in ("tool", "rom_sha256", "state_sha256", "frame_skip",
                    "script", "steps"):
            assert key in meta, (name, key)


def test_no_byte_outside_the_declared_band_moves_while_the_play_area_holds():
    """The band is a MEASUREMENT, and this is the measurement, run over
    every checked-in Zelda room-graph fixture at test time.

    Group every rendered frame by a PLAY-AREA-ONLY hash over NAMETABLE
    0's play area alone (`room_fp_keep_mask([[256, 1024]])`, not the
    full-snapshot HUD_BAND mask this test used before). Inside a group
    nametable 0's play area did not change, so any byte in nametable 0
    that still moves is status overlay by construction; over 1389
    frames from nine fixtures that is exactly three bytes - 214, 215,
    216 - and all three are inside the declared band.
    `configs/zelda_roomfp.yaml` masks byte 214 alone, which is why 215
    forks its rooms on an HP change
    (test_the_overlay_band_is_masked_out_of_room_identity).

    This assertion is SCOPED TO NAMETABLE 0 ([0, 1024)) on purpose.
    Nametable 1 ([1024, 2048), the PPU's off-screen page during a
    horizontal scroll) is not part of the grouping key above, so bytes
    there move inside a held-nametable-0 group as a matter of course -
    that is not overlay drift, it is a receipted, separate mechanism
    pinned by
    test_the_off_screen_nametable_moves_inside_a_held_nametable_0_group
    below. A grouping mask and an assertion that share one band would
    make this test tautological (members agree outside the band by
    construction); scoping the grouping key to nametable 0's play area
    while widening the assertion's target is what keeps it able to
    fail.
    """
    play_only = room_fp_keep_mask([[256, 1024]])
    groups: dict[int, list] = {}
    frames = 0
    for path in sorted(FIX.glob("zelda*.npz")):
        nt, _, _, lines, _ = load_capture(path)
        for f in nt[lines >= 200]:
            groups.setdefault(nt_fingerprint(f, play_only), []).append(f)
            frames += 1
    assert frames >= 1388
    moved = np.zeros(2048, dtype=bool)
    compared = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        compared += len(members)
        a = np.stack(members)
        moved |= (a != a[0]).any(axis=0)
    assert compared >= 1369, "the survey compared almost nothing"
    idx = set(np.nonzero(moved)[0].tolist())
    nt0_idx = {i for i in idx if i < 1024}
    in_band = {i for i in nt0_idx
               if any(lo <= i < hi for lo, hi in HUD_BAND)}
    assert nt0_idx - in_band == set(), (
        f"bytes outside the declared status-overlay band move in "
        f"nametable 0 while its play area holds: "
        f"{sorted(nt0_idx - in_band)} - the band is wrong, or play-field "
        f"content is being masked out of room identity")
    assert nt0_idx == {214, 215, 216}


def test_the_off_screen_nametable_moves_inside_a_held_nametable_0_group():
    """RECEIPT, not a guard: pins BL-16's off-screen-nametable mechanism
    so a change to it is a change to the model, not silence.

    Nametable 1 (bytes [1024, 2048)) is off-screen VRAM the PPU keeps
    writing during a horizontal scroll regardless of what nametable 0's
    play area shows, and it is excluded from the grouping key in
    test_no_byte_outside_the_declared_band_moves_while_the_play_area_holds
    above. Measured the same way (group by
    `room_fp_keep_mask([[256, 1024]])`, diff within a group) over the
    same nine fixtures: 752 bytes outside the declared HUD_BAND move,
    every one of them in [1280, 2047] - nametable 1's play area, never
    its own HUD mirror at [1024, 1280).

    Attribution is the REVERSE of a room-approach-vs-death split: the
    two death fixtures (zelda_death_fs4, zelda_death_full_fs4)
    contribute 0 out-of-band bytes each, because a death screen has no
    off-screen page to hold. Every out-of-band byte comes from the
    three fixtures that pan across a room boundary:
    zelda_l1_parent_east (752), zelda_l1_parent_west (752),
    zelda_east_exit (396). Excluding the death fixtures from the survey
    cannot turn this receipt from red to green - they were never where
    the movement comes from.
    """
    play_only = room_fp_keep_mask([[256, 1024]])
    groups: dict[int, list] = {}
    per_fixture: dict[str, int] = {}
    frames = 0
    for path in sorted(FIX.glob("zelda*.npz")):
        nt, _, _, lines, _ = load_capture(path)
        fixture_moved = np.zeros(2048, dtype=bool)
        fixture_groups: dict[int, list] = {}
        for f in nt[lines >= 200]:
            key = nt_fingerprint(f, play_only)
            fixture_groups.setdefault(key, []).append(f)
            groups.setdefault(key, []).append(f)
            frames += 1
        for members in fixture_groups.values():
            if len(members) < 2:
                continue
            a = np.stack(members)
            fixture_moved |= (a != a[0]).any(axis=0)
        fixture_idx = set(np.nonzero(fixture_moved)[0].tolist())
        fixture_in_band = {i for i in fixture_idx
                            if any(lo <= i < hi for lo, hi in HUD_BAND)}
        per_fixture[path.stem] = len(fixture_idx - fixture_in_band)
    assert frames >= 1388
    moved = np.zeros(2048, dtype=bool)
    compared = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        compared += len(members)
        a = np.stack(members)
        moved |= (a != a[0]).any(axis=0)
    assert compared >= 1369
    idx = set(np.nonzero(moved)[0].tolist())
    in_band = {i for i in idx
               if any(lo <= i < hi for lo, hi in HUD_BAND)}
    out_of_band = idx - in_band
    assert in_band == {214, 215, 216}
    assert len(out_of_band) == 752
    assert min(out_of_band) == 1280
    assert max(out_of_band) == 2047
    assert per_fixture["zelda_l1_parent_east_fs4"] == 752
    assert per_fixture["zelda_l1_parent_west_fs4"] == 752
    assert per_fixture["zelda_east_exit_fs4"] == 396
    assert per_fixture["zelda_death_fs4"] == 0
    assert per_fixture["zelda_death_full_fs4"] == 0


# ---------------------------------------------------------------------
# 8. the one-way door (registered 2026-09-04, section 10 of
#    reports/macos-emulation-and-training/2026-09-03-resolve/
#    ZELDA_L1_PREREG_2026-09-03.md; repo copy at
#    docs/receipts/zelda_l1/run3/PREREG_ADDENDUM_2026-09-04.md)
#
# THE MEASUREMENT THIS RULE ANSWERS. Both runs left Level 1 through the
# entrance room's own door inside three minutes and spent part of the
# budget outside it (run 2: 3 exit edges, 12 lineages out, 16 back in,
# 13 of 30 ordinals overworld screens -
# docs/receipts/zelda_l1/run2_registered/README.md).
#
# THE RULE. A settle whose destination frame reads as OUTSIDE the target
# area ends that lineage at the transition and banks no cell for it.
# Room identity and the exit edge are untouched.
#
# The frames below are captured hardware surfaces, not descriptions of
# one: `zelda_l1_entrance_nt_fs4.npz` is the nametable of the minted
# Level 1 entrance state (sha256 528dfbfd..., the door receipt's root)
# and reads LEVEL-1 / map panel 5152; `zelda_l1_parent_east_fs4.npz` is
# the overworld screen the Level 1 door sits on and reads blank label /
# panel e7f5. Those four values are the run receipts' own frame test,
# re-derived here from the fixtures rather than quoted.
# ---------------------------------------------------------------------

PROFILE_RUN3 = REPO / "configs" / "zelda_l1_roomgraph_run3.yaml"

#: The captured entrance room (inside Level 1) and the captured
#: overworld screen its door leads out to.
DUNGEON_FIX = "zelda_l1_entrance_nt_fs4.npz"
OVERWORLD_FIX = "zelda_l1_parent_east_fs4.npz"


@pytest.fixture(scope="module")
def run3_profile() -> dict:
    return yaml.safe_load(PROFILE_RUN3.read_text())


@pytest.fixture(scope="module")
def door_cfg(run3_profile) -> dict:
    d = GenericGame(run3_profile).room_fp["one_way_door"]
    assert d["enabled"] is True
    return d


def _nt_of(name: str) -> np.ndarray:
    nt, _, _, lines, _ = load_capture(FIX / name)
    assert (lines >= 200).all(), name
    return np.array(nt[0], dtype=np.uint8)


def _second_dungeon_room(nt: np.ndarray) -> np.ndarray:
    """A SECOND lit LEVEL-1 room, made from the captured entrance frame
    by moving play-field bytes only. Every byte the door rule reads -
    tile row 2 and the map panel at rows 2..6, columns 2..11 - is the
    captured dungeon frame's own, byte for byte; what changes is the
    room, which is what has to change for a transition to fire at all.
    Asserted below rather than assumed."""
    other = nt.copy()
    other[1400:1500] ^= 0x1F           # play field, well outside the band
    return other


class _DoorPool:
    """Pool stand-in the settle loop reads, same shape as the T2 harness
    in tests/test_room_fp.py."""

    def __init__(self):
        self.nt = np.zeros(2048, dtype=np.uint8)
        self.lines = 240

    def odo_debug(self, wid):
        return (0, 0, self.lines)

    def peek_nametables(self, wid):
        return self.nt

    def palette_ram(self, wid):
        return bytes(32)


def _door_solver(cfg: dict, door: dict | None):
    """A duck-typed Solver carrying the SHIPPED room_fp config and the
    two methods under test, bound off the real class - the same
    stand-in pattern the rest of the solver suite uses."""
    s = SimpleNamespace(
        room_fp=cfg,
        _room_mask=room_identity_mask(cfg),
        _hud_mask=room_fp_keep_mask(cfg["hud"]),
        _hud_sig=np.zeros(1, dtype=np.uint8),
        room_index=RoomIndex(cap=cfg["max_rooms"], config_sha="f2783324"),
        _room_ord=np.full(1, ROOM_UNKNOWN, dtype=np.uint16),
        _room_psig_off=None,
        _room_settle_rejects=0, _room_edges_committed=0,
        _room_edges_dropped=0, _room_restore_transits=0,
        _room_adoptions=0,
        _one_way_door=door, _one_way_kills=0,
        _death_arm=(door or {}).get("game_over"), _death_kills=0,
        _odo_now=[(0, 0)], _odo_scene=[0],
        pool=_DoorPool(), frame_skip=4)
    s._room_seed = MethodType(Solver._room_seed, s)
    s._room_step = MethodType(Solver._room_step, s)
    s._one_way_door_terminal = MethodType(Solver._one_way_door_terminal, s)
    s._death_terminal = MethodType(Solver._death_terminal, s)
    return s


def _settle_on(s, c, nt, odo=(0, 0), scene=0):
    """Hold one frame for exactly the profile's `settle` samples, which
    is what fires it - one explore()-ordered iteration slice per step.
    Not one more: a staged edge lives exactly one step, and the step
    after the settle is the one that drops it."""
    s.pool.nt = nt
    s._odo_now[0] = odo
    s._odo_scene[0] = scene
    for _ in range(int(s.room_fp["settle"])):
        c["pending"] = 0
        s._room_step(0, c)
        c["burst_step"] += 1
    assert c["fp_pend"] is None, "the settle did not fire"
    return int(s._room_ord[0])


def _lineage_into(s, dest_nt):
    """One lineage: settle inside the entrance room, then transition to
    `dest_nt`. Returns the burst ctx after the second settle."""
    c = {"burst_step": 0, "p0750": None, "pending": 0, "cur_key": None}
    s._room_seed(0, c)
    entrance = _settle_on(s, c, _nt_of(DUNGEON_FIX))
    assert entrance == 0 and c["fp_live"] is True
    assert "_one_way_exit" not in c, (
        "the entrance room itself read as outside the target area")
    _settle_on(s, c, dest_nt, odo=(0, 240), scene=1)
    return c


def test_a_lineage_that_settles_on_an_overworld_frame_is_dropped(cfg,
                                                                 door_cfg):
    """THE RULE, on the two frames it was registered for. The
    destination is the captured overworld screen the Level 1 door leads
    out to; the lineage ends there and no cell is banked for it."""
    over = _nt_of(OVERWORLD_FIX)
    # The frame test, re-derived on this fixture rather than quoted.
    assert nt_tile_row_text(over, door_cfg["label_row"]) == ""
    assert nt_panel_signature(over, door_cfg["panel_rows"],
                              door_cfg["panel_cols"]) == "e7f5"
    assert outside_target_area(over, door_cfg) is True

    s = _door_solver(cfg, door_cfg)
    c = _lineage_into(s, over)

    assert c.get("_one_way_exit") is True
    assert s._one_way_door_terminal(c) is True, (
        "the lineage settled on an overworld frame and was not ended")
    assert s._one_way_kills == 1
    # Popped, not read: one settle, one kill.
    assert s._one_way_door_terminal(c) is False and s._one_way_kills == 1

    # What the rule does NOT touch: identity still adopted the room the
    # door leads to, and the exit edge is still staged, so run 2's exit
    # telemetry stays measurable on a door-on run.
    assert int(s._room_ord[0]) == 1
    assert c["fp_edge"] is not None and c["fp_edge"][:2] == (0, 1)


def test_a_lineage_that_settles_on_a_lit_level_1_room_is_kept(cfg,
                                                              door_cfg):
    """The other side of the same rule: a transition INSIDE Level 1 ends
    nothing. The destination carries the captured entrance frame's own
    status band, so the label and the map panel are the dungeon's."""
    inside = _second_dungeon_room(_nt_of(DUNGEON_FIX))
    assert nt_tile_row_text(inside, door_cfg["label_row"]) == "LEVEL.1"
    assert nt_panel_signature(inside, door_cfg["panel_rows"],
                              door_cfg["panel_cols"]) == "5152"
    assert outside_target_area(inside, door_cfg) is False

    s = _door_solver(cfg, door_cfg)
    c = _lineage_into(s, inside)

    assert "_one_way_exit" not in c
    assert s._one_way_door_terminal(c) is False, (
        "a lineage was ended on a lit LEVEL-1 room")
    assert s._one_way_kills == 0
    assert int(s._room_ord[0]) == 1
    assert c["fp_edge"] is not None and c["fp_edge"][:2] == (0, 1)


def test_the_same_transition_ends_nothing_while_the_rule_is_off(cfg):
    """DEFAULT OFF, on the exact frames that fire it when it is on -
    which is what makes runs 1 and 2 untouched by this commit."""
    s = _door_solver(cfg, None)
    c = _lineage_into(s, _nt_of(OVERWORLD_FIX))
    assert "_one_way_exit" not in c
    assert s._one_way_door_terminal(c) is False and s._one_way_kills == 0
    assert int(s._room_ord[0]) == 1


def test_the_rule_is_resolved_before_a_cell_can_be_banked():
    """"Its cell is not archived" is an ORDER property of explore(): the
    door branch has to sit in the terminal-stasis slot, ahead of the
    observe() call that banks, or the state would be banked first and
    the lineage retired after. Read off the shipped source."""
    src = inspect.getsource(Solver.explore)
    door = src.index("_one_way_door_terminal")
    assert 'c["_dead_cause"] = "one_way_door"' in src
    assert door < src.index("status = self.observe(")


def test_a_death_inside_level_1_is_not_an_exit(door_cfg):
    """BOTH halves of the test are required, and the death screens are
    why. The death MENU carries its own map-panel signature (5007, the
    2026-09-03 false positive) while printing no label; a panel test
    that treated "not the dungeon panel" as "outside" would end the
    lineage for dying in the target area. It reads as inside."""
    nt, _, _, lines, _ = load_capture(FIX / "zelda_death_full_fs4.npz")
    menu = [f for f in nt[lines >= 200]
            if nt_panel_signature(f, door_cfg["panel_rows"],
                                  door_cfg["panel_cols"]) == "5007"]
    assert menu, "the death-menu frames are gone from the fixture"
    assert outside_target_area(menu[0], door_cfg) is False


def test_the_door_rule_is_not_an_identity_knob(profile, run3_profile):
    """The registered room_fp config_sha is f2783324 and this commit
    must not move it: a door-on run's ordinals have to mean what run 2's
    ordinals meant, or the two cannot be compared at all."""
    assert GenericGame(profile).room_fp_sha == "f2783324"
    assert GenericGame(run3_profile).room_fp_sha == "f2783324"


def test_the_run3_profile_differs_only_in_the_one_way_door_switch(
        profile, run3_profile):
    """Run 3's profile is the registered profile with ONE key flipped.
    Parsed, not diffed as text, so a comment may explain it and nothing
    else may drift."""
    base = yaml.safe_load(yaml.safe_dump(profile))
    base["solve"]["room_fp"]["one_way_door"]["enabled"] = True
    assert run3_profile == base
    assert profile["solve"]["room_fp"]["one_way_door"]["enabled"] is False


@pytest.mark.parametrize("bad, why", [
    ({"enabled": True, "outside_panel_sigs": ["e7f5"]}, "label_prefix"),
    ({"enabled": True, "label_prefix": "LEVEL"}, "outside_panel_sigs"),
    ({"enabled": True, "label_prefix": "LEVEL", "label_row": 99,
      "outside_panel_sigs": ["e7f5"]}, "label_row"),
    ({"enabled": True, "label_prefix": "LEVEL", "panel_rows": [7, 2],
      "outside_panel_sigs": ["e7f5"]}, "panel_rows"),
    ({"enabled": True, "label_prefix": "LEVEL", "panel_cols": [2, 99],
      "outside_panel_sigs": ["e7f5"]}, "panel_cols"),
    ({"enabled": True, "label_prefix": "LEVEL", "panel_digest_bytes": 0,
      "outside_panel_sigs": ["e7f5"]}, "panel_digest_bytes"),
])
def test_a_door_that_could_never_mean_what_it_says_fails_at_construction(
        profile, bad, why):
    """Loud and at construction, like every other room_fp knob. An
    enabled rule with no label half or no outside signature is not a
    conservative rule, it is one that ends the wrong lineages or none."""
    p = yaml.safe_load(yaml.safe_dump(profile))
    p["solve"]["room_fp"]["one_way_door"] = bad
    with pytest.raises(SystemExit) as e:
        GenericGame(p)
    assert why in str(e.value)


# ---------------------------------------------------------------------
# 9. the one-way door's SECOND terminal arm: GAME OVER
#    (registered 2026-09-04, section 11 of
#    reports/macos-emulation-and-training/2026-09-03-resolve/
#    ZELDA_L1_PREREG_2026-09-03.md; repo copy at
#    docs/receipts/zelda_l1/run4/PREREG_AMENDMENT_2026-09-04.md)
#
# THE MEASUREMENT THIS ARM ANSWERS. Run 3 ran the first arm for 120
# minutes and banked 34,840 room visits, 23.63% of its 147,457, on its
# two GAME OVER ordinals and the out-degree-0 screen after them
# (`meta.visits` for ordinals 6, 13 and 7 in
# docs/receipts/zelda_l1/run3/room_index.json). Adding the two dying
# frames the death chain is 55,440 visits, 37.60%. The frontier room at
# coordinate reading (0,-905) received 375, 0.25%.
#
# WHY THE FIRST ARM CANNOT SEE IT. A death does not leave the target
# area: run 3's ordinals 6 and 13 print the room's own LEVEL-1 label
# with the dungeon map panel 5152, which is what the first arm reads,
# and it correctly reads them as inside. The play area is where a death
# is legible, and it is the same 2 KB nametable surface.
#
# THE ARM. A settle whose play area (nametable rows 8 to 29 of BOTH
# nametables, decoded with the committed tile table) prints GAME OVER
# ends that lineage at that settle and banks no cell for it. The ordinal
# is still adopted and the edge still commits.
# ---------------------------------------------------------------------

PROFILE_RUN4 = REPO / "configs" / "zelda_l1_roomgraph_run4.yaml"

#: A real captured death stream. 24 of its settled frames print GAME
#: OVER in the play area; it was captured on the overworld, so those
#: frames also read as outside the target area, which is why the
#: in-dungeon fixture below is built rather than taken from it.
DEATH_FIX = "zelda_death_full_fs4.npz"

#: The frontier room's health reading, verbatim from run 3's frame test
#: (`rooms_frame_test.json` per_ordinal["10"].inventory.hearts_row): one
#: full heart and two empty, out of three containers.
ONE_HEART_ROW = [0xF2, 0x66, 0x66, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24,
                 0x24]


@pytest.fixture(scope="module")
def run4_profile() -> dict:
    return yaml.safe_load(PROFILE_RUN4.read_text())


@pytest.fixture(scope="module")
def run4_door_cfg(run4_profile) -> dict:
    d = GenericGame(run4_profile).room_fp["one_way_door"]
    assert d["enabled"] is True
    assert d["game_over"] == {"enabled": True, "play_rows": [8, 30],
                              "text": "GAME OVER"}
    return d


def _captured_game_over_nt() -> np.ndarray:
    """One REAL captured GAME OVER nametable, chosen by the same reading
    the arm uses rather than by index, so a re-mint of the fixture that
    moved the frames cannot silently hand this suite a live screen."""
    nt, _, _, lines, _ = load_capture(FIX / DEATH_FIX)
    hits = [f for f in nt[lines >= 200]
            if "GAME OVER" in nt_play_area_text(f)]
    assert hits, "the GAME OVER frames are gone from the fixture"
    return np.array(hits[0], dtype=np.uint8)


def _game_over_inside_level_1() -> np.ndarray:
    """A GAME OVER screen INSIDE Level 1, which is the case the arm
    exists for and the one no committed fixture holds on its own.

    Built, and built out of two captured hardware surfaces only: the
    status band (nametable rows 0 to 7, both tables) is the captured
    Level 1 entrance frame's own bytes, and the play area (rows 8 to 29,
    both tables) is a captured GAME OVER frame's own bytes. Nothing is
    typed in. The result is what run 3's ordinals 6 and 13 are: the
    dungeon's LEVEL-1 label and map panel over a play area that prints
    GAME OVER. Every one of those four readings is asserted below rather
    than assumed."""
    nt = _nt_of(DUNGEON_FIX).copy()
    go = _captured_game_over_nt()
    for base in (0, 1024):
        nt[base + 32 * 8: base + 32 * 30] = go[base + 32 * 8: base + 32 * 30]
    return nt


def _lit_room_with_one_heart() -> np.ndarray:
    """A second lit LEVEL-1 room at one heart of three. The play field
    change is what makes it a different room (the arm must be given a
    transition to fire on at all); the hearts row is run 3's frontier
    reading, and it sits in the HUD band, which room identity masks
    out."""
    nt = _second_dungeon_room(_nt_of(DUNGEON_FIX))
    for i, b in enumerate(ONE_HEART_ROW):
        nt[32 * 6 + 22 + i] = b
    return nt


def test_the_arm_reads_a_real_captured_game_over_screen(run4_door_cfg):
    """The predicate, on hardware-captured bytes and nothing else,
    before any of the constructed frames below are trusted."""
    assert settled_on_game_over(_captured_game_over_nt(),
                                run4_door_cfg) is True
    assert settled_on_game_over(_nt_of(DUNGEON_FIX),
                                run4_door_cfg) is False
    assert settled_on_game_over(_nt_of(OVERWORLD_FIX),
                                run4_door_cfg) is False


def test_a_lineage_that_settles_on_game_over_is_dropped(cfg,
                                                        run4_door_cfg):
    """THE ARM. The destination is a GAME OVER screen inside Level 1,
    the case run 3 banked 34,840 visits on; the lineage ends there and
    no cell is banked for it."""
    over = _game_over_inside_level_1()
    # The frame readings, re-derived on this frame rather than quoted.
    assert nt_tile_row_text(over, run4_door_cfg["label_row"]) == "LEVEL.1"
    assert nt_panel_signature(over, run4_door_cfg["panel_rows"],
                              run4_door_cfg["panel_cols"]) == "5152"
    assert "GAME OVER" in nt_play_area_text(over)
    # The FIRST arm reads it as inside the target area, correctly, which
    # is exactly why a second arm was registered rather than a wider one.
    assert outside_target_area(over, run4_door_cfg) is False
    assert settled_on_game_over(over, run4_door_cfg) is True

    s = _door_solver(cfg, run4_door_cfg)
    c = _lineage_into(s, over)

    assert c.get("_death_exit") is True
    assert "_one_way_exit" not in c, (
        "the death was counted as an exit from the target area")
    assert s._death_terminal(c) is True, (
        "the lineage settled on GAME OVER and was not ended")
    assert s._death_kills == 1 and s._one_way_kills == 0
    # Popped, not read: one settle, one kill.
    assert s._death_terminal(c) is False and s._death_kills == 1

    # What the arm does NOT touch: the ordinal is still adopted and the
    # edge is still staged, so the room graph keeps recording that the
    # death is there.
    assert int(s._room_ord[0]) == 1
    assert c["fp_edge"] is not None and c["fp_edge"][:2] == (0, 1)


def test_a_lineage_on_a_lit_level_1_room_with_one_heart_is_kept(
        cfg, run4_door_cfg):
    """The other side of the same arm, and the line it must not cross:
    one heart is not a death. The destination is a lit LEVEL-1 room
    reading run 3's frontier hearts row, and nothing ends."""
    inside = _lit_room_with_one_heart()
    assert nt_tile_row_text(inside, run4_door_cfg["label_row"]) == "LEVEL.1"
    assert nt_panel_signature(inside, run4_door_cfg["panel_rows"],
                              run4_door_cfg["panel_cols"]) == "5152"
    hearts = "".join("%02x" % inside[32 * 6 + c] for c in range(22, 32))
    assert hearts == "f2666624242424242424"
    assert "GAME OVER" not in nt_play_area_text(inside)
    assert outside_target_area(inside, run4_door_cfg) is False
    assert settled_on_game_over(inside, run4_door_cfg) is False

    s = _door_solver(cfg, run4_door_cfg)
    c = _lineage_into(s, inside)

    assert "_death_exit" not in c and "_one_way_exit" not in c
    assert s._death_terminal(c) is False, (
        "a lineage was ended on a lit LEVEL-1 room at one heart")
    assert s._death_kills == 0 and s._one_way_kills == 0
    assert int(s._room_ord[0]) == 1
    assert c["fp_edge"] is not None and c["fp_edge"][:2] == (0, 1)


def test_the_arm_is_off_on_run_3s_profile_and_on_the_base_profile(
        cfg, door_cfg):
    """DEFAULT OFF BY ABSENCE, on the exact frame that fires it when it
    is on. Neither configs/zelda_l1_roomgraph.yaml nor run 3's profile
    declares the block, so this commit cannot move run 3's numbers and
    its committed profile did not have to be edited to say so."""
    assert "game_over" not in door_cfg
    assert settled_on_game_over(_game_over_inside_level_1(),
                                door_cfg) is False
    s = _door_solver(cfg, door_cfg)
    c = _lineage_into(s, _game_over_inside_level_1())
    assert "_death_exit" not in c
    assert s._death_terminal(c) is False and s._death_kills == 0
    assert s._one_way_door_terminal(c) is False and s._one_way_kills == 0
    assert int(s._room_ord[0]) == 1


def test_the_arm_is_resolved_before_a_cell_can_be_banked():
    """"Its cell is not archived" is an ORDER property of explore(), for
    the second arm exactly as for the first: the branch has to sit ahead
    of the observe() call that banks. Read off the shipped source."""
    src = inspect.getsource(Solver.explore)
    arm = src.index("_death_terminal")
    assert 'c["_dead_cause"] = "game_over"' in src
    assert arm < src.index("status = self.observe(")


def test_an_overworld_game_over_is_one_kill_and_it_is_the_door(
        cfg, run4_door_cfg):
    """The two arms never double-count. The captured GAME OVER screen is
    an overworld one, so both readings are true of it; the door arm is
    the one that fires, because it is the arm registered first."""
    over = _captured_game_over_nt()
    assert outside_target_area(over, run4_door_cfg) is True
    assert settled_on_game_over(over, run4_door_cfg) is True

    s = _door_solver(cfg, run4_door_cfg)
    c = _lineage_into(s, over)
    assert c.get("_one_way_exit") is True and "_death_exit" not in c
    assert s._one_way_door_terminal(c) is True
    assert s._death_terminal(c) is False
    assert s._one_way_kills == 1 and s._death_kills == 0


def test_the_arm_is_not_an_identity_knob(profile, run3_profile,
                                         run4_profile):
    """The registered room_fp config_sha is f2783324 and this commit
    must not move it either: run 4's ordinals have to mean what run 2's
    and run 3's ordinals meant, or the three cannot be compared."""
    assert GenericGame(profile).room_fp_sha == "f2783324"
    assert GenericGame(run3_profile).room_fp_sha == "f2783324"
    assert GenericGame(run4_profile).room_fp_sha == "f2783324"


def test_the_run4_profile_differs_only_in_the_door_switch_and_the_arm(
        profile, run4_profile):
    """Run 4's profile is the registered profile with the run 3 switch
    flipped and ONE block added. Parsed, not diffed as text."""
    base = yaml.safe_load(yaml.safe_dump(profile))
    base["solve"]["room_fp"]["one_way_door"]["enabled"] = True
    base["solve"]["room_fp"]["one_way_door"]["game_over"] = {
        "enabled": True, "play_rows": [8, 30], "text": "GAME OVER"}
    assert run4_profile == base
    assert "game_over" not in profile["solve"]["room_fp"]["one_way_door"]


def test_run_3s_committed_profile_is_untouched_by_this_commit(
        run3_profile, profile):
    """Receipts are immutable. Run 3's profile is the record of what ran
    and section 10 registers its sha256; it still differs from the base
    profile in exactly the one key it did, and it declares no arm."""
    base = yaml.safe_load(yaml.safe_dump(profile))
    base["solve"]["room_fp"]["one_way_door"]["enabled"] = True
    assert run3_profile == base
    assert "game_over" not in run3_profile["solve"]["room_fp"][
        "one_way_door"]


@pytest.mark.parametrize("bad, why", [
    ({"enabled": True}, "text"),
    ({"enabled": True, "text": "GAME OVER", "play_rows": [30, 8]},
     "play_rows"),
    ({"enabled": True, "text": "GAME OVER", "play_rows": [8, 99]},
     "play_rows"),
])
def test_an_arm_that_could_never_mean_what_it_says_fails_at_construction(
        profile, bad, why):
    """Loud and at construction, like every other room_fp knob. An
    enabled arm with no text is not a conservative arm: the empty string
    is in every play area, so it would end every lineage at its first
    settle."""
    p = yaml.safe_load(yaml.safe_dump(profile))
    p["solve"]["room_fp"]["one_way_door"]["enabled"] = True
    p["solve"]["room_fp"]["one_way_door"]["game_over"] = bad
    with pytest.raises(SystemExit) as e:
        GenericGame(p)
    assert why in str(e.value)


def test_an_arm_armed_on_a_disarmed_door_fails_at_construction(profile):
    """The arm is read only while the predicate it belongs to is armed,
    so declaring it on a disarmed door is a rule that can never fire and
    it fails loudly rather than silently doing nothing."""
    p = yaml.safe_load(yaml.safe_dump(profile))
    p["solve"]["room_fp"]["one_way_door"]["enabled"] = False
    p["solve"]["room_fp"]["one_way_door"]["game_over"] = {
        "enabled": True, "text": "GAME OVER"}
    with pytest.raises(SystemExit) as e:
        GenericGame(p)
    assert "can never fire" in str(e.value)


def test_death_kills_is_written_on_every_progress_row_including_zero():
    """TELEMETRY. `death_kills` rides every progress row while the arm
    is armed, at 0 as well, so "armed and never fired" and "never armed"
    cannot look the same - the same contract `one_way_door_kills` is
    held to. Read off the shipped source."""
    src = inspect.getsource(Solver.progress_line)
    assert 'line["death_kills"]' in src
    guard = src.index('getattr(self, "_death_arm", None) is not None')
    assert guard < src.index('line["death_kills"]')
