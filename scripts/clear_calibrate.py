"""Measure a clear signal's NULL from a profile's own play, and refuse to guess.

WHY THIS EXISTS. Three of the six clear signals refuse a global default in
their own docstrings, in writing:

  * SceneCutSignal -- "NO DEFENSIBLE GLOBAL DEFAULT for scene_min/blank_min
    ... A profile must measure its own null d_scene/d_blank distribution ...
    and set both minimums above the observed null, or declare the signal
    `enabled: false` with a reason -- never guess a number."
  * entity_wipe_windows -- "min_bytes and tol MUST come from a measured
    per-profile null ... A profile whose null has no separable upper tail
    should declare this signal `enabled: false` rather than pick a number."
  * LockReleaseNoveltyTrack -- lock_max and m are "REQUIRED, no default".

Every document in this campaign that cites a null says "scripts/
clear_calibrate.py does not exist". It does now, for the first of those
three. That matters more than its size: COORD_RESET_DROP_MIN = 300 is an
SMB-shaped constant that was applied to 45 games and made `coord`
arithmetically dead on most of them, and the only thing that stops the
replacement signals repeating it is a measurement per profile.

WHAT IT MEASURES. Two gates, from the same play:

  scene_cut -- the largest per-check window delta this profile's own
    ordinary play produces, for the two quantities SceneCutSignal gates on:

      d_scene  -- change in the odometer scene ordinal across the window
      d_blank  -- dropped (blackout) folds across the window

  coord -- whether the SHIPPED drop/landing gate (COORD_RESET_DROP_MIN /
    COORD_RESET_ABS_MAX, the last unmeasured SMB-shaped constants in the
    clear stack) separates this profile's ordinary play at all: every
    check scores the progress series over coord's own window/stride and
    endpoint frames, and `n_gate_fires` counts how many of those
    checks the gate would have accepted. See CoordResetNull.

over the SAME window/stride arithmetic SceneCutSignal itself uses, so the
number measured is the number the signal will be compared against, not a
proxy for it. That includes the CADENCE: the live hook feeds the detector
once per ACTION step -- `frame_skip` raw frames apart -- and SceneCut-
Signal's window/stride are counted in those observations, so the null is
pushed at that cadence too (the emulator runs at frame_skip=1 for
precision, but one push is taken only after each fs raw frames). Calibrat-
ing per raw frame instead would measure a window one frame_skip-th as
long in game time, report a smaller null, and set the gate BELOW the live
null it was measured against -- the gate would then pass exactly the
ordinary-play windows it exists to refuse. The offline harness
(clear_detect.run_episode) observes per raw frame, so a gate calibrated
here is LOOSER there, which is the safe direction: an offline miss costs
a re-score, never a fabricated clear. The recommended gate is then the
smallest integer strictly above the observed null -- and when the null is
not separable (it already reaches the magnitudes a real transition
produces), the recommendation is `enabled: false` with the measured
reason attached, not a bigger number.

TWO SOURCES OF "ORDINARY PLAY", and the difference is the whole reliability
of the answer:

  --drive       NOOP + forward-hold from the profile's own start state.
                Cheap, available for every profile, and WEAK: a few hundred
                frames of standing still is not evidence about what an hour
                of real play does.
  --runs        the PRE-CLEAR portion of banked solution tapes. Strong: it
                is this game's real play, at the real frame cadence, for
                thousands of frames, and it is scored only up to the
                adapter's own clear predicate so the transition being
                calibrated FOR cannot leak into the null it is measured
                against. Use this whenever a tape exists.

WHAT WOULD THIS REPORT IF THE MECHANISM WERE ABSENT? A profile whose scene
ordinal and blank counter never move at all reports a null of (0, 0) and a
gate of (1, 1) -- and that is indistinguishable, HERE, from a game whose
odometer is not wired. So the receipt also carries `n_checks` and the
POST-clear deltas when a tape supplies a clear frame: a null of 0 next to a
post-clear delta of 0 means the surface is silent for this game and the
signal must be declined, while a null of 0 next to a post-clear delta of 4
means the surface separates. Reporting the gate without that second column
would be a number travelling without its meaning, which is the failure this
whole campaign is named after.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nes_core  # noqa: E402
from clear_detect import (  # noqa: E402
    CLEAR_MARGIN_ACTIONS,
    COORD_RESET_ABS_MAX,
    COORD_RESET_DROP_MIN,
    COORD_STRIDE,
    COORD_WINDOW,
    SCENE_CUT_STRIDE,
    SCENE_CUT_WINDOW,
    _file_md5,
)
from go_explore_solve import make_game  # noqa: E402
from src.training.profile_utils import action_space_to_bitmasks  # noqa: E402


class SceneCutNull:
    """Rolling max of (d_scene, d_blank) over SceneCutSignal's own window.

    Deliberately a separate, tiny reimplementation of the window arithmetic
    rather than a call into SceneCutSignal: the signal needs a gate to be
    constructed, and asking a gated instrument what its null is would mean
    the answer depended on the guess being calibrated away."""

    def __init__(self, window: int = SCENE_CUT_WINDOW,
                 stride: int = SCENE_CUT_STRIDE):
        self.window = max(2, int(window))
        self.stride = max(1, int(stride))
        self._buf: deque = deque(maxlen=self.window)
        self._n = 0
        self.max_scene = 0
        self.max_blank = 0
        self.n_checks = 0

    def push(self, scene: int, blank: int) -> None:
        self._n += 1
        self._buf.append((int(scene), int(blank)))
        if self._n % self.stride or len(self._buf) < 2:
            return
        self.n_checks += 1
        self.max_scene = max(self.max_scene, self._buf[-1][0] - self._buf[0][0])
        self.max_blank = max(self.max_blank, self._buf[-1][1] - self._buf[0][1])

    def as_dict(self) -> dict:
        return {"max_d_scene": self.max_scene, "max_d_blank": self.max_blank,
                "n_checks": self.n_checks, "n_observations": self._n,
                "window": self.window, "stride": self.stride}


def _env_for(profile: dict):
    game = make_game(profile)
    env = nes_core.NESEnvironment(game.rom, frame_skip=1)
    env.reset()
    env.set_odometer_enabled(True)
    return game, env


class CoordResetNull:
    """The drop/landing null for the `coord` gate, over coord's own window.

    coord_entity_windows is the last signal in the clear stack whose gate
    is shipped constants with no measurement behind them:
    COORD_RESET_DROP_MIN=300 / COORD_RESET_ABS_MAX=200 are SMB-shaped
    numbers -- the campaign's own documents name 300 as the constant that
    was applied to 45 games and made `coord` arithmetically dead on most
    of them -- and nothing anywhere measures whether THEY separate a
    given profile's ordinary play. This class measures exactly that, with
    the same window/stride and the same SINGLE-FRAME endpoint reading the
    signal itself uses (first and last sample of the window), so the
    number reported is the number the gate will be compared against.

    The decisive statistic is `n_gate_fires`: how many checks of THIS
    profile's own ordinary play the shipped gate would have accepted. Any
    nonzero count means the gate does not separate this profile -- coord
    must not be relied on as transition evidence there, whatever the
    quorum's arithmetic-only status says. It is deliberately a RECEIPT,
    not a knob: there is no `drop_min` knob to tune to the measurement,
    because a per-profile dial on the last unmeasured default is a dial
    for manufacturing a fire (the same reasoning that keeps
    SHELF_WEIGHT non-tunable)."""

    def __init__(self, window: int = COORD_WINDOW,
                 stride: int = COORD_STRIDE):
        self.window = max(2, int(window))
        self.stride = max(1, int(stride))
        self._buf: deque = deque(maxlen=self.window)
        self._n = 0
        self.max_drop = 0
        self.min_landing: int | None = None
        self.n_gate_fires = 0
        self.n_checks = 0

    def push(self, gx: int) -> None:
        self._n += 1
        self._buf.append(int(gx))
        if self._n % self.stride or len(self._buf) < 4:
            return
        self.n_checks += 1
        vals = list(self._buf)
        # coord_entity_windows' own reading: the window's FIRST sample is
        # `before`, its LAST is `after` (single-frame endpoints -- the
        # sub-window hardening was reverted; see that function's
        # docstring). A full deque here is exactly the signal's window,
        # so first/last of `vals` are the frames the gate compares.
        before = vals[0]
        after = vals[-1]
        drop = max(0, before - after)
        self.max_drop = max(self.max_drop, drop)
        self.min_landing = (after if self.min_landing is None
                            else min(self.min_landing, after))
        if (drop >= COORD_RESET_DROP_MIN
                and after <= COORD_RESET_ABS_MAX):
            self.n_gate_fires += 1

    def as_dict(self) -> dict:
        return {"max_drop": self.max_drop,
                "min_landing": self.min_landing,
                "n_gate_fires": self.n_gate_fires,
                "n_checks": self.n_checks, "window": self.window,
                "stride": self.stride}


def recommend_coord(nulls: list[dict]) -> dict:
    """The shipped coord gate vs this profile's measured drop null.

    The gate constants are NOT tunable here (see CoordResetNull's
    docstring) -- the honest outputs are "the shipped gate separates this
    profile's null, with this much margin" and "it does not, and coord
    must not be relied on as transition evidence on this profile". A
    measurement source that produced no checks at all (a drive too short,
    a tape too short) reports exactly that rather than a verdict."""
    checks = sum(n.get("n_checks", 0) for n in nulls)
    drops = [n["max_drop"] for n in nulls if "max_drop" in n]
    landings = [n["min_landing"] for n in nulls
                if n.get("min_landing") is not None]
    fires = sum(n.get("n_gate_fires", 0) for n in nulls)
    out = {"gate": {"drop_min": COORD_RESET_DROP_MIN,
                    "abs_max": COORD_RESET_ABS_MAX},
           "null_max_drop": max(drops) if drops else None,
           "null_min_landing": min(landings) if landings else None,
           "n_gate_fires_in_null": fires, "n_checks": checks}
    if checks == 0:
        out["recommendation"] = {"rely_on_coord": None}
        out["reason"] = ("no checks were measured (the play source is "
                         "shorter than coord's own window) -- nothing can "
                         "be said about the gate from this receipt")
        return out
    md = out["null_max_drop"]
    if fires:
        out["recommendation"] = {"rely_on_coord": False}
        out["reason"] = (
            f"NOT SEPARABLE: the shipped drop>={COORD_RESET_DROP_MIN}/"
            f"land<={COORD_RESET_ABS_MAX} gate fires {fires}x inside "
            f"this profile's own ordinary play (max measured drop "
            f"{md}, smallest landing {out['null_min_landing']}). coord "
            "must not be cited as transition evidence here: its gate "
            "does not separate ordinary play from a level load, and "
            "there is no knob to tune because a tuned default is the "
            "COORD_RESET_DROP_MIN story again.")
        return out
    out["recommendation"] = {"rely_on_coord": True}
    out["reason"] = (
        f"the shipped gate sits above this profile's measured null: max "
        f"drop {md} against {COORD_RESET_DROP_MIN} (margin "
        f"{COORD_RESET_DROP_MIN - md}), smallest landing "
        f"{out['null_min_landing']} over {checks} checks. Alive is still "
        "not separating -- this receipt measures the gate, not the "
        "signal's fire rate.")
    return out


def measure_drive(profile: dict, noop_frames: int | None = None,
                  hold_frames: int = 80) -> dict:
    """NOOP then forward-hold from the profile's own start state.

    The forward-hold is deliberately SHORT: continued long enough it runs
    the player into a hazard, and a death is a REAL re-anchor event, not
    seam noise -- it would poison the very null it is meant to measure.
    (tests/test_scene_cut_signal.py makes the same split for the same
    reason, and names the measured SMB case.)

    noop_frames/hold_frames budget RAW frames (frame_skip=1 emulator), but
    the null is PUSHED at the deployed cadence: once per action step, fs
    raw frames apart, matching the live hook's observation rate -- see the
    module docstring's CADENCE note for why a per-raw-frame push would
    set the gate below the null it was measured against. `noop_frames=None`
    (the default) derives the budget from the window itself, fs * (window
    + stride) raw frames, so a bare invocation fills the rolling window
    and passes one full check period: a shorter drive measures a
    partial-window null and the receipt says so in n_observations."""
    game, env = _env_for(profile)
    fs = max(1, int(profile.get("frame_skip", 4)))
    if noop_frames is None:
        noop_frames = fs * (SCENE_CUT_WINDOW + SCENE_CUT_STRIDE)
    space = [list(a) for a in profile["action_space"]]
    masks = action_space_to_bitmasks(space)
    fwd = next((i for i, a in enumerate(space) if "right" in a), 0)
    start = profile.get("start_state_path")
    start_state_present = False
    try:
        if start and (REPO / start).exists():
            env.load_state((REPO / start).read_bytes())
            start_state_present = True
        else:
            # 2026-12-17 (P2c): the old code fell back to the emulator's
            # cold boot SILENTLY. A cold boot is a different game position
            # with a different attract/atmosphere surface than the position
            # the solver actually launches from, so the null measured over
            # it is not the null the gate will face. The measurement still
            # happens (the numbers are real numbers) but it is labeled:
            # start_state_present: false travels in the measurement, the
            # warning is loud, and main() refuses to write a recommended
            # gate over a wrong-source null.
            print(
                f"[clear_calibrate] WARNING: start state "
                f"{start!r} not found on disk -- measuring the null over "
                "the emulator's COLD BOOT instead. The numbers below are "
                "real but were measured on the wrong source: the receipt's "
                "recommendation is withheld, and this drive must not be "
                "cited as the profile's ordinary-play null. Capture a start "
                "state (scripts/capture_start_state.py / onboard_game) and "
                "re-run.",
                file=sys.stderr)
        null = SceneCutNull()
        coord = CoordResetNull()
        for _ in range(0, noop_frames, fs):
            for _ in range(fs):
                env.step(0)
            null.push(env.get_odometer_scene(), env.get_odometer_blank())
            ram = np.array(env.get_ram_range(0, 2048), dtype=np.uint8)
            if hasattr(game, "progress"):
                coord.push(game.progress(ram))
        for _ in range(0, hold_frames, fs):
            for _ in range(fs):
                env.step(int(masks[fwd]))
            null.push(env.get_odometer_scene(), env.get_odometer_blank())
            ram = np.array(env.get_ram_range(0, 2048), dtype=np.uint8)
            if hasattr(game, "progress"):
                coord.push(game.progress(ram))
    finally:
        env.close()
    out = null.as_dict()
    out.update(source="drive", noop_frames=noop_frames,
               hold_frames=hold_frames, frame_skip=fs,
               start_state=start, start_state_present=start_state_present,
               post_clear=None, coord=coord.as_dict())
    return out


def measure_tape(profile: dict, base: str) -> dict:
    """The PRE-CLEAR portion of one banked solution tape.

    Scored only up to the adapter's own clear predicate, so the transition
    this gate exists to catch cannot leak into the null it is measured
    against. The post-clear deltas are reported alongside as the
    separability column -- a null of 0 means nothing on its own."""
    game, env = _env_for(profile)
    fs = max(1, int(profile.get("frame_skip", 4)))
    space = [list(a) for a in profile["action_space"]]
    masks = action_space_to_bitmasks(space)
    meta = json.loads(Path(str(base) + ".json").read_text())
    actions = np.load(str(base) + ".actions.npy").tolist()
    null, post = SceneCutNull(), SceneCutNull()
    coord, coord_post = CoordResetNull(), CoordResetNull()
    truth, f = None, -1
    try:
        env.load_state((REPO / meta["root_state"]).read_bytes())
        for _ in range(fs):
            env.step(0)
        ram0 = np.array(env.get_ram_range(0, 2048), dtype=np.uint8)
        if hasattr(game, "note_start"):
            game.note_start(ram0)
        start_wd = tuple(game.level_key(ram0))
        ctx: dict = {}
        # 2026-12-17 (P7a): the NOOP margin is clear_detect's
        # CLEAR_MARGIN_ACTIONS, not a retyped 90 -- run_episode appends the
        # same margin, so the tape null and the harness replay cover the
        # same span by construction.
        for a in list(actions) + [0] * CLEAR_MARGIN_ACTIONS:
            m = int(masks[int(a)])
            for _ in range(fs):
                env.step(m)
                f += 1
                ram = np.array(env.get_ram_range(0, 2048), dtype=np.uint8)
                if truth is None and (game.is_clear(start_wd, ram, ctx)
                                      or game.is_finale(start_wd, ram)):
                    truth = f
            # One push per ACTION, at the live hook's cadence. The split
            # is by SETTLED TRUTH, not by proximity to the clear frame:
            # every action from the one whose span contains the clear
            # onward belongs to `post` -- the transition this gate exists
            # to catch (the next level's load and scene re-anchor) sits
            # in that tail, and it must never leak into the null it is
            # measured against. The first cut here routed on
            # `truth > f - fs`, which keeps exactly ONE action in `post`
            # and pushes the whole post-clear tail -- the load, the
            # re-anchor, the appended noops -- into `null`, inflating the
            # measured null with the very transitions the gate refuses
            # and reducing post_clear to a one-push stub whose
            # separability column reads like a measurement but measures
            # nothing.
            cleared = truth is not None
            (post if cleared else null).push(
                env.get_odometer_scene(), env.get_odometer_blank())
            if hasattr(game, "progress"):
                (coord_post if cleared else coord).push(game.progress(ram))
    finally:
        env.close()
    out = null.as_dict()
    out.update(source="tape", tape=str(base), true_clear_frame=truth,
               n_frames=f + 1, frame_skip=fs, post_clear=post.as_dict(),
               coord=coord.as_dict(), coord_post=coord_post.as_dict())
    return out


def recommend(nulls: list[dict]) -> dict:
    """The gate, or a refusal. One integer above the worst observed null.

    A null that already reaches what the post-clear window produces is NOT
    separable, and the honest output there is `enabled: false` carrying the
    measurement -- never a larger number chosen until the null fits under
    it."""
    n_scene = max(n["max_d_scene"] for n in nulls)
    n_blank = max(n["max_d_blank"] for n in nulls)
    posts = [n["post_clear"] for n in nulls if n.get("post_clear")]
    p_scene = max((p["max_d_scene"] for p in posts), default=None)
    p_blank = max((p["max_d_blank"] for p in posts), default=None)
    scene_min, blank_min = n_scene + 1, n_blank + 1
    separable = None
    if posts:
        separable = (p_scene >= scene_min) or (p_blank >= blank_min)
    out = {"null_max_d_scene": n_scene, "null_max_d_blank": n_blank,
           "post_clear_max_d_scene": p_scene, "post_clear_max_d_blank": p_blank,
           "separable": separable,
           "n_checks": sum(n["n_checks"] for n in nulls)}
    if separable is False:
        out["recommendation"] = {"enabled": False}
        out["reason"] = (
            f"NOT SEPARABLE: the measured null reaches d_scene={n_scene} / "
            f"d_blank={n_blank} and the post-clear window only reaches "
            f"d_scene={p_scene} / d_blank={p_blank}, so no gate separates "
            "ordinary play from the transition. Declining the signal is the "
            "honest output; a larger number chosen until the null fits under "
            "it would be COORD_RESET_DROP_MIN again.")
        return out
    out["recommendation"] = {"scene_min": scene_min, "blank_min": blank_min}
    out["reason"] = (
        f"measured null over {out['n_checks']} checks of this profile's own "
        f"play: max d_scene={n_scene}, max d_blank={n_blank}. The gate is "
        f"the smallest integer strictly above it."
        + ("" if separable is None else
           f" Separability: the post-clear window reaches d_scene={p_scene} / "
           f"d_blank={p_blank}, which clears the gate."))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", required=True, help="configs/*.yaml")
    ap.add_argument("--signal", default="scene_cut", choices=("scene_cut",),
                    help="receipt label; scene_cut AND coord nulls are both "
                         "measured from the same play (the coord block "
                         "adjudicates the shipped drop/landing gate against "
                         "this profile's own ordinary play). entity_wipe and "
                         "lock_release_novelty still have no calibrator and "
                         "must not be armed without one")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="solution basenames (without .json/.actions.npy). "
                         "Strongly preferred over --drive.")
    ap.add_argument("--drive", action="store_true",
                    help="fall back to a NOOP + forward-hold drive from the "
                         "profile's own start state")
    ap.add_argument("--out", default=None, help="write the receipt here")
    args = ap.parse_args(argv)

    path = REPO / args.profile if not Path(args.profile).is_absolute() \
        else Path(args.profile)
    prof = yaml.safe_load(path.read_text())
    nulls = []
    if args.runs:
        for base in args.runs:
            b = base if Path(base).is_absolute() else str(REPO / base)
            nulls.append(measure_tape(prof, b))
    if args.drive or not nulls:
        nulls.append(measure_drive(prof))
    rec = recommend(nulls)
    rec_coord = recommend_coord([n.get("coord") for n in nulls
                                 if n.get("coord")])
    # 2026-12-17 (P2c): a drive measured without its start state is a
    # WRONG-SOURCE null (cold boot/attract, not the position the solver
    # launches from). The numbers stay in the receipt as measurements, but
    # no recommended gate is written over them -- a recommendation here
    # would read as "measured", and the downstream scene_cut gate check
    # (clear_reachability._check_scene_cut_gate) would then verify a knob
    # against a number this play never produced.
    wrong_source = [n for n in nulls
                    if n.get("start_state_present") is False]
    for blk in (rec, rec_coord):
        if wrong_source:
            blk["recommendation"] = None
            blk["reason"] = (
                "MEASURED ON THE WRONG SOURCE: the drive ran without the "
                "profile's start state (cold boot instead), so this null "
                "does not describe the play the gate will face. No "
                "recommendation is written from it -- recapture the start "
                "state and re-run this calibrator.")
    rom_hashes = [str(h) for h in (prof.get("rom_hashes") or []) if h]
    rom_md5 = _file_md5(REPO / prof["rom"]) if prof.get("rom") else None
    receipt = {"profile": args.profile, "signal": args.signal,
               "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               # 2026-12-17 (P2b): the ROM this null was measured ON, in
               # the same identity convention profile `rom_hashes` uses
               # (gen_auto_configs.parse_header's full-file md5), so the
               # consuming side (clear_detect.calibration_provenance) can
               # refuse a receipt banked for a different dump under the
               # same profile path. Absent halves are named, never guessed.
               "rom_md5": rom_md5,
               "rom_md5_source": (str(prof.get("rom")) if rom_md5 else None),
               "rom_hashes": rom_hashes,
               "measurements": nulls, **rec, "coord": rec_coord}
    if not rom_md5:
        print("[clear_calibrate] WARNING: no ROM md5 recorded in this "
              "receipt (profile declares no `rom:` the file could be read "
              "from) -- the receipt can only be matched to a consuming run "
              "by profile path, not by ROM identity.",
              file=sys.stderr)
    print(json.dumps(receipt, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"[clear_calibrate] receipt written to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
