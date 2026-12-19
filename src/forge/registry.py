"""The mechanism registry and index-only arm selection
(FORGE_SPEC_2026-09-01.md Section 2c).

``ARMS`` is the library of search arms a Forge cycle may select from or
extend: a tuple of ``Arm`` entries, one per mechanism that already ships
in ``scripts/go_explore_solve.py`` as an opt-in, default-off flag.
Modeled on the armed-signal + activity-counter pattern of ``Mechanism``
(``scripts/check_mechanism_receipt.py:95-118``) -- same ``activity_kind``
vocabulary (cumulative/nonzero/distinct/ladder), new field names, not the
same class: a registry entry also carries the flag surface, the knob
defaults, which wall classes it addresses, and its own trial history, none
of which ``Mechanism`` models.

``select_arm(bundle, arms=ARMS)`` is the index-only selector (LLM-guided-
exploration rules 1-3: an index cannot name an arm that does not exist).
Tonight's implementation is a deterministic table lookup on the bundle's
``mechanism_class`` list, not an agentic call -- the agentic version is a
two-way door (FORGE_SPEC Section 6).

Every value this module returns is JSON-safe. Nothing here touches the
emulator, the archive, or CLAIMS.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Arm:
    """One registry entry. Field order matches the JSON shape pre-
    registered in FORGE_SPEC_2026-09-01.md Section 2c."""

    name: str
    kind: str
    flag: str
    off_value: str
    knobs: dict
    armed_signal: Optional[str]
    activity_counter: Optional[str]
    activity_kind: Optional[str]
    gate_fn: Optional[str]
    inertness_test: str
    forge_entry: Optional[str]
    status: str
    wall_classes: tuple
    history: tuple = field(default_factory=tuple)


#: Certainty ranking a selector reads to prefer a confirmed mechanism
#: class over a merely-candidate one when a bundle lists more than one
#: (contra needs two at once, SD finding 13). Lower is more trusted.
_CERTAINTY_RANK = {"confirmed_by_receipt": 0, "candidate": 1, "not_probed": 2}

#: Statuses that mean "registered for the record, not pickable tonight."
#: An arm carrying one of these is never preferred over a live peer that
#: matches the same wall class, even though it still counts toward the
#: "3 seeded arms, each auditable or marked UNAUDITABLE" inventory.
_HALTED_STATUSES = {"K0-HALTED", "UNAUDITABLE"}

#: Deterministic per-arm primary value -- the top-level flag setting a
#: selection proposes when this arm is picked (ortho's `up`/`down`,
#: gate-opener's `enumerate`, lock's four named objectives). Recorded
#: under the `"mode"` key of the returned `knobs` dict, the same key
#: `arms_tried`/`history` entries use (CLAIMS.md:199-242's `--ortho up`
#: trial), so a redundancy check can compare like against like without
#: needing to know each arm's own flag name.
_DEFAULT_PRIMARY_VALUE = {
    "ortho": "up",
    "lock": "survival",
    "gate_opener": "enumerate",
}

ARMS: tuple[Arm, ...] = (
    Arm(
        name="ortho", kind="arm", flag="--ortho", off_value="off",
        knobs={"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30,
               "--ortho-band": 1, "--ortho-weight": 4.0,
               "--ortho-macro-p": 0.0},
        armed_signal="ortho_armed()", activity_counter="ortho_selections",
        activity_kind="cumulative", gate_fn="ortho_cols_improved>=8",
        inertness_test=(
            "tests/test_go_explore_solve.py::"
            "test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults"),
        forge_entry="CLAIMS.md:199", status="FORGE-PENDING-VALIDATION",
        # KEY_BLIND here is the FORGE bundle vocabulary's class
        # (src/forge/bundle.py MECHANISM_CLASSES, gate-opener receipt
        # docs/proposals/gate_opener_arm_2026-08-11.md:139-215): the
        # INTERACTION-blind key -- spatial projection live (cv_hall's
        # boundary resolves 308 distinct positions), non-spatial axes
        # constant, so the archive has "no memory in which an
        # interaction could have been recorded". It is NOT
        # wall_taxonomy.py's same-named class, which is the other
        # disease: the key's SPATIAL projection itself degenerate
        # (spatial_span < SPATIAL_SPAN_MIN), no coverage statistic over
        # it meaningful. The bundle's classifier fires on
        # interaction_blind regardless of which disease is present, so
        # one name reaches this registry carrying both -- and this
        # arm's premise (discover the missing interaction axis)
        # presupposes positions are distinguishable at all. A
        # spatially-degenerate wall needs its key's spatial axes fixed
        # before any interaction arm means anything; no registered arm
        # treats that disease yet, and an arm that did would declare
        # the taxonomy class explicitly, not this one.
        wall_classes=("KEY_BLIND",),
        # The real, receipted cv_hall trial (CLAIMS.md:223-242): armed
        # (37,345 selections, FIRED), MECHANISM VALIDATED as a selection-
        # pressure treatment, PREMISE STALE overall (the control also
        # reached y-band 7; the pre-registered ortho_cols_improved>=8
        # partial gate read 3, not >=8, in both runs).
        history=({"wall_id": "cv_hall", "knobs": {"mode": "up"},
                   "verdict": "FIRED",
                   "outcome": "MECHANISM_VALIDATED/PREMISE_STALE",
                   "receipt": "CLAIMS.md:223-242"},),
    ),
    Arm(
        # `--lock-objective` (scripts/go_explore_solve.py:9058), not a
        # bare `--lock` -- the four merit functions ('yield'/'survival'/
        # 'novelty', plus 'off') share this one flag. Positional/survival
        # objective, not an interaction-discovery mechanism, so it is
        # never offered for KEY_BLIND -- the spatial-only arm the
        # class filter must keep out of a KEY_BLIND selection.
        name="lock", kind="arm", flag="--lock-objective", off_value="off",
        knobs={"--lock-pin-secs": 300.0, "--lock-band": 0,
               "--lock-weight": 4.0, "--lock-survival-scale": 64.0,
               "--lock-novelty-scale": 4.0},
        armed_signal="lock_armed()",
        # progress_line() (scripts/go_explore_solve.py:8480-8498) emits
        # lock_mode/lock_pinned_secs/lock_armed_secs/lock_band_cells/
        # lock_cells unconditionally under lock_mode!="off", and
        # lock_bursts_tracked only under mode=="yield" with cells in the
        # band -- none of those is a cumulative "the objective selected
        # N cells" counter the way ortho_selections is. Read at build
        # time (2026-09-02) and found absent: UNAUDITABLE and unarmable,
        # logged here rather than patched with a fabricated counter.
        activity_counter=None, activity_kind=None, gate_fn=None,
        inertness_test=(
            "tests/test_go_explore_solve.py::"
            "test_t1_the_default_lock_stream_is_byte_identical_with_the_arm_off"),
        forge_entry=None, status="UNAUDITABLE",
        wall_classes=("SCRIPTED_RELEASE", "OBSERVABLE_DEFECT"),
        history=(),
    ),
    Arm(
        # gate_armed()/gate_armed_secs measure how long the ARMING
        # CONDITION held, not what the mechanism DID to any cell -- the
        # same category error check_mechanism_receipt.py exists to catch
        # (an armed clock ticking is not evidence of activity). The real
        # per-candidate counters (admitted/candidates/sweeps/...) exist
        # in the shadow ledger but were never wired to a registered
        # arming signal for this registry, so neither half is claimed
        # here (PA Section 4; check_mechanism_receipt.py:26-40). K0
        # halted this arm before its own validation ran (K0 verdict:
        # "mechanically SOUND... but NOT K0-certifiable on available
        # targets") -- parked pickable per PA open question 1 option B,
        # sound-but-uncertified, not evidence the registry needs a
        # different interaction-discovery mechanism.
        name="gate_opener", kind="arm", flag="--gate-opener",
        off_value="off", knobs={},
        armed_signal=None, activity_counter=None, activity_kind=None,
        gate_fn=None,
        inertness_test=(
            "tests/test_go_explore_solve.py::"
            "test_gate_telemetry_is_absent_from_a_default_progress_line"),
        forge_entry=None, status="K0-HALTED",
        wall_classes=("KEY_BLIND",),
        history=(),
    ),
)


def is_auditable(arm: Arm) -> str:
    """``"AUDITABLE"`` iff the arm carries both an armed-evidence signal
    and an activity counter (check_mechanism_receipt.py's own rule: a
    mechanism with either half missing is structurally unauditable, no
    matter what its ``status`` field says); ``"UNAUDITABLE"`` otherwise.
    Always one of exactly these two strings -- the "3 seeded arms, each
    auditable or marked UNAUDITABLE" inventory (FORGE_SPEC Section 4 row
    (c)) is this function run over ``ARMS``, not a hand count."""
    have_both = bool(arm.armed_signal) and bool(arm.activity_counter)
    return "AUDITABLE" if have_both else "UNAUDITABLE"


def audit_violations(arms: tuple[Arm, ...] = ARMS) -> list[str]:
    """Names of every arm that has no activity counter yet carries a
    ``status`` that does not admit it -- i.e. a status outside
    ``_HALTED_STATUSES``, which reads as a live/armed claim with no
    counter behind it to audit -- OR that has no entry in
    ``_DEFAULT_PRIMARY_VALUE`` (``missing_primary_value`` below, folded
    into the same audit sweep so a new arm cannot ship without either
    being named). Empty on a well-formed registry; the exact defect
    ``check_mechanism_receipt.py``'s UNAUDITABLE verdict exists to
    catch, applied to the registry's own static entries instead of a
    run's log."""
    return [a.name for a in arms
            if ((a.activity_counter is None
                 and a.status not in _HALTED_STATUSES)
                or a.name not in _DEFAULT_PRIMARY_VALUE)]


def missing_primary_value(arms: tuple[Arm, ...] = ARMS) -> list[str]:
    """Names of every arm with no registered primary value.

    The ``"mode"`` key of a selection's ``knobs`` dict is the single
    axis ``_knob_matches`` keys redundancy on and the only knob
    ``arms_tried``/``history`` entries are guaranteed to carry; an arm
    without a table entry has no comparable mode axis, so
    ``select_arm`` would emit knobs with no ``"mode"`` at it
    (redundancy silently never matching) and ``design_proposals``
    raises rather than manufacturing one. Registering the value is the
    fix; this audit is what names the gap instead of leaving both
    consumers to improvise."""
    return [a.name for a in arms if a.name not in _DEFAULT_PRIMARY_VALUE]


def _classes_by_certainty(bundle: dict) -> list[tuple[str, str]]:
    """``[(class, certainty), ...]`` from ``bundle["mechanism_class"]``,
    most-trusted certainty first; ties keep the bundle's own order."""
    entries = [(c.get("class"), c.get("certainty", "not_probed"))
               for c in bundle.get("mechanism_class", []) if c.get("class")]
    return sorted(entries, key=lambda ce: _CERTAINTY_RANK.get(ce[1], 3))


def _eligible(cls: str, arms: tuple[Arm, ...]) -> list[int]:
    """Indices of every arm whose ``wall_classes`` names ``cls`` -- the
    class filter. Deleting this call (returning every index regardless
    of ``cls``) is exactly the corruption
    test_select_on_key_blind_never_picks_spatial_only_arm guards: a
    KEY_BLIND bundle would then also match `lock` (SCRIPTED_RELEASE,
    OBSERVABLE_DEFECT only), the spatial-only arm the filter exists to
    keep out."""
    return [i for i, a in enumerate(arms) if cls in a.wall_classes]


#: Tolerance on a shared secondary numeric knob for two knob vectors to
#: count as the same point in knob space (the designer is a
#: deterministic table lookup, so a genuine repeat lands on the exact
#: same value; this only absorbs float round-trip noise). Lives here
#: since 2026-12-17 (F11) as the single home of the knob-space
#: comparison -- see ``_knob_matches`` below.
_REDUNDANCY_TOLERANCE = 1e-6


def _knob_space_distance(a_knobs: dict,
                          b_knobs: dict) -> Optional[float]:
    """Distance between two knob vectors on the axes both actually
    record (spec Section 3: "knob-space distance to arms_tried", not a
    label match on `mode` alone). ``None`` means "not comparable / not
    established as the same point":

    - different ``mode`` -> ``None`` (a different arm setting entirely,
      not a matter of degree).
    - same ``mode`` and at least one shared secondary numeric knob ->
      the max absolute difference over the knobs both sides specify.
    - same ``mode``, no secondary knob shared -> ``0.0`` (the same
      point) only if NEITHER side records any other knob either (an
      arm with no secondary knob, like the registry's `gate_opener`
      entry, has nothing else to vary); if either side has secondary
      knobs the other lacks, ``None`` -- a coarse arm-level history
      entry that recorded only `mode` (e.g. the seeded ortho
      `CLAIMS.md:223-242` trial, ``knobs={"mode": "up"}``) is not
      evidence any particular pin-secs/bias/band point was tried, so a
      knob proposal that varies those must not be treated as the same
      point merely because its primary label matches.

    2026-12-17 (F11): this function moved here from proposal.py,
    which imports it back -- it had TWO definitions of one judgment in
    the tree, because this module's ``_knob_matches`` still said
    same-mode = same trial regardless of secondary knobs, exactly the
    reading the refuter's own check had rejected. One definition now:
    ``_knob_matches`` defers to this function, and the refuter reads
    the same function directly.
    """
    if a_knobs.get("mode") != b_knobs.get("mode"):
        return None
    a_secondary = {k: v for k, v in a_knobs.items() if k != "mode"}
    b_secondary = {k: v for k, v in b_knobs.items() if k != "mode"}
    shared = [k for k in a_secondary if k in b_secondary
              and isinstance(a_secondary[k], (int, float))
              and isinstance(b_secondary[k], (int, float))]
    if not shared:
        if a_secondary or b_secondary:
            return None
        return 0.0
    return max(abs(a_secondary[k] - b_secondary[k]) for k in shared)


def _knob_matches(a_knobs: dict, b_knobs: dict) -> bool:
    """Whether a recorded trial's knobs already cover ``b_knobs`` as the
    SAME point in knob space (LE rule 14: novelty against tried arms).

    2026-12-17 (F11), reconciled with proposal.py's refuter check,
    which always read knob-space DISTANCE while this predicate still
    said same-mode = same trial regardless of any secondary knob's
    value: a mode match counts as redundant only when the recorded
    entry also covers the knob-space point -- distance ~0 over the
    numeric knobs both sides share -- and a coarse mode-only entry
    (like the seeded ortho `CLAIMS.md:223-242` history row) matches
    only for an arm with no numeric knobs at all. The refuter's
    ``_redundancy_violation`` reads the very same
    ``_knob_space_distance`` this defers to; the selector and the
    refuter cannot again hold two different opinions about whether a
    prior trial blocks a new one."""
    if a_knobs.get("mode") != b_knobs.get("mode"):
        return False
    distance = _knob_space_distance(a_knobs, b_knobs)
    return distance is not None and distance <= _REDUNDANCY_TOLERANCE


def _redundant_with(wall_id: Optional[str], arm: Arm, knobs: dict,
                     bundle: dict) -> list[str]:
    """Arm names whose recorded trial (bundle `arms_tried`, or this
    arm's own registered `history` for the same wall) already covers
    the same point in knob space -- via `_knob_matches`, which since
    F11 (2026-12-17) defers to the refuter's `_knob_space_distance`
    rather than matching the `mode` label alone. Checks both sources:
    the
    bundle's own `arms_tried` (populated by piece (b) when a wall's
    manifest-derived history is wired in) and the registry's own
    per-arm `history` (populated here at seed time from CLAIMS.md,
    independent of whatever a given bundle happens to carry) -- a real
    prior trial is caught whichever side supplies it."""
    hits: list[str] = []
    for entry in bundle.get("arms_tried", []):
        if entry.get("arm") != arm.name:
            continue
        if _knob_matches(entry.get("knobs", {}), knobs):
            hits.append(arm.name)
            break
    if arm.name not in hits:
        for entry in arm.history:
            if wall_id is not None and entry.get("wall_id") != wall_id:
                continue
            if _knob_matches(entry.get("knobs", {}), knobs):
                hits.append(arm.name)
                break
    return hits


def _pin_secs_flag(arm: Arm) -> Optional[str]:
    for flag in arm.knobs:
        if flag.endswith("-pin-secs"):
            return flag
    return None


def trailing_segment_span(rows: list) -> tuple[Optional[float], bool]:
    """Span of the trailing CONTIGUOUS run of cell-rate rows, in
    seconds, and whether a resume boundary or a hole truncated it.

    ``progress.jsonl`` is opened append-mode (solver :9382) and a
    resumed process restarts ``elapsed_s`` from ~0 while the file keeps
    every earlier segment's rows. First-to-last across such a boundary
    reads hours for a window that is minutes -- the pin-secs knob both
    this module and ``design_proposals`` derive from the span would
    then be set from clock time no run actually spent, the same
    constructed-signal defect class as everywhere else. A boundary is a
    row whose ``elapsed_s`` is strictly SMALLER than the row before it:
    within one process the series is monotone nondecreasing (rows
    inside the same second tie, which is not a restart). A NON-NUMERIC
    stamp (a row missing ``elapsed_s``, or carrying null) is a hole the
    contiguous run cannot be proven across, so it ends the run the same
    way a boundary does -- conservative, and never a crash: the stamps
    come straight off disk and any of them can be missing.

    Returns ``(span, truncated)``: the contiguous span from the last
    row back to the trailing segment's first row, and True when a
    boundary or hole sat inside the passed window (the naive
    first-to-last span was larger than the honest one). ``(None,
    False)`` for fewer than two rows or a non-numeric LAST stamp --
    callers already treat a missing span as "leave the registered
    default".
    """
    if len(rows) < 2:
        return None, False
    stamps = [r.get("elapsed_s") if isinstance(r, dict) else None
              for r in rows]
    last = len(stamps) - 1
    if not isinstance(stamps[last], (int, float)):
        return None, False
    # Walk backward from the last row: the trailing segment is the
    # longest suffix that is numeric, nondecreasing read forward, and
    # hole-free. Backward, that means: keep stepping left while the
    # previous stamp is numeric and <= the current one; stop at a
    # decrease (resume boundary) or a hole (missing stamp).
    start = last
    i = last
    while i > 0:
        prev, cur = stamps[i - 1], stamps[i]
        if not isinstance(prev, (int, float)):
            break
        if prev > cur:
            break
        i -= 1
        start = i
    span = float(stamps[last]) - float(stamps[start])
    return max(0.0, round(span, 1)), start > 0


def select_arm(bundle: dict, arms: tuple[Arm, ...] = ARMS) -> dict:
    """Index-only selection: the most promising arm for ``bundle``, by a
    deterministic table lookup on ``bundle["mechanism_class"]`` (LLM-
    guided-exploration rules 1-3 -- three bounded calls in the agentic
    version this stands in for tonight: index, knobs, novelty).

    Returns ``{"index": i, "knobs": {...}, "redundant_with": [...],
    "reason_codes": [...]}``. ``index`` is always an int in
    ``range(len(arms))``, never a name. ``knobs`` carries the picked
    arm's primary flag value under `"mode"` plus its registered
    secondary knobs, with the `*-pin-secs` knob (if the arm has one)
    overridden from ``bundle["cell_rate_history"]``'s observed window
    span when that data is present -- expressible from bundle fields
    only, never a bundle-independent guess.
    """
    reason_codes: list[str] = []
    ranked_classes = _classes_by_certainty(bundle)

    eligible: list[int] = []
    for cls, certainty in ranked_classes:
        idxs = _eligible(cls, arms)
        if idxs:
            eligible = idxs
            reason_codes.append(f"class_match:{cls}:{certainty}")
            break
        reason_codes.append(f"no_arm_for_class:{cls}:{certainty}")

    if not eligible:
        # No class in this bundle has a registered arm at all. Falls
        # back to the first registered arm rather than raising, so a
        # caller always gets a valid index; not exercised by tonight's
        # two real bundles (both resolve above) or by any enumerated
        # test.
        reason_codes.append("fallback:no_class_match")
        index = 0
    else:
        # Prefer a live (non-halted) arm over a parked one for the same
        # class; ties break on registration order, so the lookup stays
        # a deterministic table read, not a preference model.
        live = [i for i in eligible if arms[i].status not in _HALTED_STATUSES]
        pool = live or eligible
        index = pool[0]
        for i in eligible:
            if i == index:
                continue
            reason_codes.append(
                f"excluded:{arms[i].name}:status={arms[i].status}")

    arm = arms[index]
    reason_codes.append(f"picked:{arm.name}:status={arm.status}")

    knobs = dict(arm.knobs)
    mode = _DEFAULT_PRIMARY_VALUE.get(arm.name)
    if mode is not None:
        knobs["mode"] = mode

    pin_flag = _pin_secs_flag(arm)
    crh = bundle.get("cell_rate_history") or {}
    rows = crh.get("data") or []
    if pin_flag and len(rows) >= 2:
        span, truncated = trailing_segment_span(rows)
        if span:
            knobs[pin_flag] = span
            reason_codes.append(f"knob_from_bundle:{pin_flag}={span}")
            if truncated:
                # The window straddled a resume boundary; the span (and
                # so the knob) is the trailing segment's, not the naive
                # first-to-last one. Named so a reader of the reason
                # codes can never mistake the two.
                reason_codes.append("cell_rate_span_is_trailing_segment")

    wall_id = bundle.get("wall_id")
    redundant_with = _redundant_with(wall_id, arm, knobs, bundle)
    if redundant_with:
        reason_codes.append(f"redundant_with:{','.join(redundant_with)}")

    return {"index": index, "knobs": knobs, "redundant_with": redundant_with,
            "reason_codes": reason_codes}
