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

``ARMS`` also carries one entry that is not a mechanism: ``baseline``,
``kind="reference"`` -- the off configuration registered as a scored
comparator instead of only as ``proposal.null_candidate``'s vacuity
fixture. A reference arm makes no mechanism claim, so ``is_auditable``
and ``audit_violations`` exempt it BY KIND and never by a status string,
and it addresses no wall class, so the class filter cannot offer it as a
treatment. ``grant_pool``/``round_robin_pick`` are where a grant reads
the arms it samples round robin.

``gate_metric``/``gate_threshold`` parse an arm's ``gate_fn``. They live
here rather than in ``proposal.py`` so that the string a proposal's
``gate.stage2.metric`` carries and the string
``shared_channel_violations`` checks are the same string by
construction. That invariant -- an arm's gate metric must be a key
``progress_line`` emits unconditionally -- is asserted in
``tests/test_forge_registry.py`` against the key set of a committed
``positive_control/progress.jsonl`` row, because a metric only the pilot
side can emit leaves the matched control structurally unable to score on
it (on the first cv_hall grant the control emitted 24 keys and the pilot
30, and all six extra keys were arm-specific).

``gate_rule`` says which stage-2 rule a ``gate_fn`` is read under. A
metric in ``INTERVAL_GATE_METRICS`` (``cells``, the key the grant's
per-block statistic ``S`` is the time average of) registers the interval
rule of ``src/forge/interval.py`` (spec Clause F), and the number to the
right of ``>=`` is then the grant's ``delta_min`` rather than a
threshold; any other metric registers the threshold rule. The three arms
the second cv_hall grant samples (``baseline``, ``ortho``,
``gate_opener``) all carry ``cells>=179.1``, so a between-arm comparison
is defined on one key and read under one rule by construction.
``RETIRED_GATE_METRICS`` carries the receipt for every metric this
registry has retired, and ``retired_gate_metric_violations`` refuses a
retired metric at any threshold.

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


#: ``Arm.kind`` for the scored reference (off) configuration -- an arm a
#: grant samples like any other and ranks with the rest under ch33
#: Algorithm 20's ``argmax_i muhat_i(n)``, but which claims no mechanism.
#: Every by-kind carve-out below tests against this constant and none of
#: them reads ``status``, so parking or un-parking an arm can never turn
#: a mechanism into a reference or the other way round.
REFERENCE_KIND = "reference"

#: Certainty ranking a selector reads to prefer a confirmed mechanism
#: class over a merely-candidate one when a bundle lists more than one
#: (contra needs two at once, SD finding 13). Lower is more trusted.
_CERTAINTY_RANK = {"confirmed_by_receipt": 0, "candidate": 1, "not_probed": 2}

#: Statuses that mean "registered for the record, not pickable tonight."
#: An arm carrying one of these is never preferred over a live peer that
#: matches the same wall class, even though it still counts toward the
#: "3 seeded arms, each auditable or marked UNAUDITABLE" inventory.
_HALTED_STATUSES = {"K0-HALTED", "UNAUDITABLE"}

#: What ``proposal.py`` stamps into ``gate.stage2.metric`` for an arm
#: with no registered ``gate_fn``. ``gate_metric`` itself returns None
#: for such an arm: the registry reports the fact and does not
#: manufacture a metric name, the proposal builder applies this
#: fallback. Deliberately NOT a key ``progress_line`` emits: an arm that
#: registers no gate metric must read VOID at stage 2 (``forge_gate``'s
#: absent-metric branch, ``loop.py``'s ``PILOT_METRIC_ABSENT``), never a
#: MECHANISM_FAIL manufactured out of a zero nobody measured.
NO_GATE_METRIC = "activity"

#: Gate metrics this registry has retired, each with the receipt that
#: retired it. A retired metric may not be re-registered as any arm's
#: ``gate_fn`` at any threshold: what retires a metric here is that no
#: threshold on it separates the arm working from the solver working, so
#: "recalibrate it" is not a repair, and
#: ``retired_gate_metric_violations`` is what stops the next registry
#: edit putting it back one column lower.
RETIRED_GATE_METRICS = {
    "ortho_cols_improved": (
        "Retired 2026-09-08, second cv_hall grant. Five same-configuration "
        "granted blocks put its terminal value at one column (53, 54, 53, "
        "53, 54) across an armed window running from 23 to 482 seconds "
        "(CLAIMS.md:1122), and it gained a column while ortho_selections, "
        "the arm's own activity counter, was frozen for 278 and 458 seconds "
        "(CLAIMS.md:1099, :1110). A metric that moves while the arm is "
        "still cannot distinguish the arm working from the solver working "
        "at any threshold, so it is retired rather than recalibrated. It "
        "also sits outside the shared observation channel -- the matched "
        "control cannot emit it at all (see shared_channel_violations)."),
}

#: The two stage-2 rules a registered ``gate_fn`` can be read under.
#: The threshold rule is the original (one pilot reading against one
#: matched-control reading, MECHANISM_VALIDATED iff the delta clears the
#: number). The interval rule is the second cv_hall grant's
#: (``src/forge/interval.py``, spec Clause F): a confidence interval on
#: the difference of per-arm means of the per-block statistic S against
#: ``delta_min``, with MECHANISM_INDETERMINATE as its third verdict.
#: ``loop.py`` reads the interval spelling from here so the string a
#: proposal registers and the string the gate matches are one constant.
GATE_RULE_THRESHOLD = "threshold"
GATE_RULE_INTERVAL = "interval"

#: Gate metrics read under the interval rule. ``cells`` is the key the
#: grant's decision statistic S is built from (S is the mean of ``cells``
#: over a block's progress grid, and blocks are the unit of replication),
#: so a ``gate_fn`` of ``cells>=N`` registers "S per block, interval rule,
#: delta_min N" and never "end-of-block cells delta of at least N". Keyed
#: on the metric rather than on a new ``Arm`` field because the field
#: order of ``Arm`` is the JSON shape pre-registered in FORGE_SPEC
#: Section 2c, and because there is no other registered reading of
#: ``cells``: the statistic and the rule arrived together.
INTERVAL_GATE_METRICS = frozenset({"cells"})

#: Deterministic per-arm primary value -- the top-level flag setting a
#: selection proposes when this arm is picked (ortho's `up`/`down`,
#: gate-opener's `enumerate`, lock's four named objectives, and the
#: reference arm's own `off`, which `_default_block_plan` never appends
#: to a command line because it equals that arm's `off_value`). Recorded
#: under the `"mode"` key of the returned `knobs` dict, the same key
#: `arms_tried`/`history` entries use (CLAIMS.md:199-242's `--ortho up`
#: trial), so a redundancy check can compare like against like without
#: needing to know each arm's own flag name.
_DEFAULT_PRIMARY_VALUE = {
    "ortho": "up",
    "lock": "survival",
    "gate_opener": "enumerate",
    "baseline": "off",
}

ARMS: tuple[Arm, ...] = (
    Arm(
        name="ortho", kind="arm", flag="--ortho", off_value="off",
        knobs={"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30,
               "--ortho-band": 1, "--ortho-weight": 4.0,
               "--ortho-macro-p": 0.0},
        armed_signal="ortho_armed()", activity_counter="ortho_selections",
        activity_kind="cumulative",
        # `ortho_cols_improved>=8` is RETIRED, not recalibrated. Its
        # threshold was set against readings near 3 in the pre-Forge
        # trial (CLAIMS.md:223-242) and the five granted blocks read 53,
        # 54, 53, 53, 54 -- the counter's whole range is one column, so
        # no threshold on it separates the arm working from the solver
        # working, and blocks 3 and 4 each gained a column while
        # `ortho_selections` itself was frozen for 278 and 458 seconds
        # (CLAIMS.md:1099, :1110). It also fails the shared-channel
        # invariant outright: progress_line emits it only under
        # `ortho_mode != "off"` (go_explore_solve.py:9040-9050), so the
        # matched control cannot score on it at any threshold.
        #
        # The replacement is the grant's own decision statistic S, built
        # on `cells` -- one of the 24 keys every committed
        # positive_control row carries, so both sides of a comparison
        # emit it by construction. The threshold is
        # delta_min = 1.0 * sigma_prior = 179.1 cells, recomputed from
        # the five committed pilot receipts as sd(S) = 179.1446 on 4
        # degrees of freedom, 5.6425 percent of their time-averaged mean
        # 3174.9176. The CLAIMS entry declares delta_min as that
        # percentage so it survives a change of block length; 179.1
        # cells is its value at this grant's 1000 second blocks and
        # nowhere else.
        #
        # S is the MEAN of `cells` over a block's progress grid, and
        # `cells` is in INTERVAL_GATE_METRICS, so a proposal built from
        # this entry registers the interval rule (src/forge/interval.py,
        # spec Clause F) with 179.1 as its delta_min: loop.forge_gate
        # reads one S per block from the reading's `block_values`, never
        # the end-of-block scalar, and a reading that carries no block
        # series is VOID rather than a threshold verdict. The
        # time-averaging that turns a block's rows into its S and
        # divides the variance by 6.492x belongs to the reading side;
        # `_default_reading_fn` still tails the last row and hands back
        # a scalar, so no cycle reaches the rule until the grant 2
        # runner assembles the series. `retired_gate_metric_violations`
        # refuses `ortho_cols_improved` here at any threshold.
        gate_fn="cells>=179.1",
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
        #
        # The second cv_hall grant (CLAIMS.md#FORGE-GRANT-cv_hall-
        # 2026-09-08, closeout 2026-09-09): twenty blocks under the k = 2
        # fallback pool, ten `--ortho up` and ten baseline, byte-identical
        # per arm. ortho ranked first on mean(S) at D = 94.2705 cells,
        # +3.0685 percent of the reference mean, sigma_pool 109.2691 on
        # 18 degrees of freedom, 95 percent interval [-8.3944, +196.9355]
        # cells against delta_min 179.1: it straddles the floor and zero
        # both, so the grant read MECHANISM_INDETERMINATE and settled
        # nothing. `status` stays FORGE-PENDING-VALIDATION for that
        # reason. The verdict file is the receipt; its figures are
        # re-derived in verdict_analysis/analysis.json beside it.
        history=({"wall_id": "cv_hall", "knobs": {"mode": "up"},
                   "verdict": "FIRED",
                   "outcome": "MECHANISM_VALIDATED/PREMISE_STALE",
                   "receipt": "CLAIMS.md:223-242"},
                  {"wall_id": "cv_hall", "knobs": {"mode": "up"},
                   "grant_entry": "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08",
                   "verdict": "MECHANISM_INDETERMINATE",
                   "outcome": "ARMED/MECHANISM_INDETERMINATE/PREMISE_STALE",
                   "n_blocks": 20, "blocks_per_arm": 10,
                   "D_cells": 94.2705, "D_percent": 3.0685,
                   "sigma_pool": 109.2691, "df": 18,
                   "ci_cells": (-8.3944, 196.9355), "delta_min": 179.1,
                   "read": "2026-09-09",
                   "receipt": "docs/receipts/forge/cv_hall_g2/"
                              "GRANT_VERDICT_2026-09-08.md"}),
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
        #
        # WIRED 2026-09-08 (grant 2). The counters are not in a shadow
        # ledger any more: progress_line emits every one of them under
        # `gate_mode != "off"` (go_explore_solve.py:9052-9075),
        # `gate_armed` and `gate_armed_secs` among them, and the
        # cumulative increments are at :8122 (sweeps), :8438
        # (candidates) and :8446 (admitted). `gate_armed()` is the
        # module-level predicate at :3618 that the `_gate_armed` method
        # at :7589 calls, the same naming convention `ortho_armed()`
        # follows. Both halves are real readings now, so `is_auditable`
        # reads AUDITABLE here and loop.py:808-811 no longer refuses a
        # block for this arm.
        #
        # The K0 halt is NOT lifted by that wiring and is not lifted
        # here. `status` stays K0-HALTED, so `grant_pool` leaves this arm
        # out and the KEY_BLIND pool is k = 2 until the halt moves. The
        # precondition is one smoke block outside any grant, long enough
        # to read `gate_armed_secs > 0` and `gate_admitted > 0` on a
        # castlevania progress row: nothing in the repo shows this gate
        # arming on this wall, because it has never been run there. If
        # it reads zero the arm is inert on this wall and belongs out of
        # the pool rather than in it.
        name="gate_opener", kind="arm", flag="--gate-opener",
        off_value="off", knobs={},
        armed_signal="gate_armed()", activity_counter="gate_admitted",
        activity_kind="cumulative", gate_fn="cells>=179.1",
        inertness_test=(
            "tests/test_go_explore_solve.py::"
            "test_gate_telemetry_is_absent_from_a_default_progress_line"),
        forge_entry=None, status="K0-HALTED",
        wall_classes=("KEY_BLIND",),
        history=(),
    ),
    Arm(
        # The reference (off) configuration, promoted out of
        # `proposal.null_candidate` into an arm a grant scores. The null
        # candidate stays exactly what the spec made it -- an
        # anti-vacuity fixture whose cycle is VOID if it does not read
        # VOID -- and this entry is the other half of the job that one
        # object was doing: a comparator sampled the same number of
        # times as every other arm, under the same code, at the same
        # budget, from the same root. `proposal.reference_proposal`
        # builds its block.
        #
        # It claims no mechanism, and every consequence of that is
        # structural rather than a status string:
        #   - `armed_signal`/`activity_counter`/`activity_kind` are None
        #     and `is_auditable`/`audit_violations` exempt it BY KIND.
        #     There is no mechanism claim for the predicate to catch.
        #     Never exempt it by status: a status is one word any entry
        #     could copy, which is the defect
        #     check_mechanism_receipt.py exists to catch.
        #   - `wall_classes` is empty, so `_eligible` can never offer it
        #     as a treatment and `select_arm` can never return its
        #     index. A grant reaches it only through `grant_pool`.
        #   - `flag` is empty: the reference configuration is every
        #     registered arm at its own off_value, so there is no single
        #     flag to name. `_default_block_plan` (loop.py:287-288)
        #     appends an arm's flag only when the proposed mode differs
        #     from `off_value`, and this arm's mode IS its off_value, so
        #     the empty string can never reach a command line;
        #     `bundle._arm_trial_from_argv` only ever looks up tokens
        #     that start with "--", so it can never match it either.
        #
        # It is scored on the same shared-channel key as the mechanism
        # arms (`cells`, the grant's S, threshold delta_min = 179.1
        # cells), which is what makes a between-arm comparison defined
        # at all: both sides emit the statistic by construction.
        name="baseline", kind=REFERENCE_KIND, flag="", off_value="off",
        knobs={},
        armed_signal=None, activity_counter=None, activity_kind=None,
        gate_fn="cells>=179.1",
        inertness_test=(
            "tests/test_forge_registry.py::"
            "test_the_reference_arm_holds_every_arm_at_its_off_value"),
        forge_entry=None, status="FORGE-REFERENCE",
        wall_classes=(),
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
    (c)) is this function run over the ``kind="arm"`` entries of
    ``ARMS``, not a hand count.

    A ``kind=REFERENCE_KIND`` entry is exempt: it makes no mechanism
    claim, so there is no "armed" state to evidence and no activity for
    a counter to count, and the predicate has nothing to catch. The
    carve-out is on ``kind`` and never on ``status`` -- a status is one
    editable word, and letting it buy the exemption would reopen exactly
    the hole ``check_mechanism_receipt.py`` exists to close."""
    if arm.kind == REFERENCE_KIND:
        return "AUDITABLE"
    have_both = bool(arm.armed_signal) and bool(arm.activity_counter)
    return "AUDITABLE" if have_both else "UNAUDITABLE"


def audit_violations(arms: tuple[Arm, ...] = ARMS) -> list[str]:
    """Names of every arm that has no activity counter yet carries a
    ``status`` that does not admit it -- i.e. a status outside
    ``_HALTED_STATUSES``, which reads as a live/armed claim with no
    counter behind it to audit, or that has no entry in
    ``_DEFAULT_PRIMARY_VALUE`` (``missing_primary_value`` below). Empty
    on a well-formed registry; the exact defect
    ``check_mechanism_receipt.py``'s UNAUDITABLE verdict exists to
    catch, applied to the registry's own static entries instead of a
    run's log. Reference arms are skipped for the same reason
    ``is_auditable`` exempts them, and by the same test on ``kind``
    rather than on ``status``."""
    return [a.name for a in arms
            if a.kind != REFERENCE_KIND
            and ((a.activity_counter is None
                  and a.status not in _HALTED_STATUSES)
                 or a.name not in _DEFAULT_PRIMARY_VALUE)]


def missing_primary_value(arms: tuple[Arm, ...] = ARMS) -> list[str]:
    """Names of every selectable arm with no registered primary value.

    ``"mode"`` is the axis ``_knob_matches`` keys redundancy on. Without
    a table entry ``select_arm`` would emit knobs that never match a
    prior trial, and ``design_proposals`` raises. Reference arms hold
    every arm at its off value and are never selected, so they have no
    primary value to register."""
    return [a.name for a in arms
            if a.kind != REFERENCE_KIND
            and a.name not in _DEFAULT_PRIMARY_VALUE]


def gate_metric(arm: Arm) -> Optional[str]:
    """The bare metric name in ``arm.gate_fn`` (``"cells"`` out of
    ``"cells>=179.1"``), or ``None`` when the arm registers no gate at
    all. Lives here rather than in ``proposal.py`` so the name a
    proposal's ``gate.stage2.metric`` carries and the name
    ``shared_channel_violations`` checks cannot drift apart: they are
    the same call."""
    if not arm.gate_fn:
        return None
    return arm.gate_fn.split(">=", 1)[0].strip()


def gate_threshold(arm: Arm, default):
    """The number on the right of ``arm.gate_fn``'s ``>=``, as a float;
    ``default`` when the arm registers no gate, the gate carries no
    ``>=``, or the right-hand side does not parse. Callers pass their own
    default because the two call sites disagree on purpose (the null
    candidate's floor is 1, a designed proposal's is 8)."""
    if not arm.gate_fn or ">=" not in arm.gate_fn:
        return default
    try:
        return float(arm.gate_fn.split(">=", 1)[1])
    except ValueError:
        return default


def gate_rule(arm: Arm) -> Optional[str]:
    """Which stage-2 rule ``arm.gate_fn`` is read under:
    ``GATE_RULE_INTERVAL`` when its metric is in
    ``INTERVAL_GATE_METRICS``, ``GATE_RULE_THRESHOLD`` for any other
    metric, and None when the arm registers no gate at all. Read off
    the registered metric and nothing else, so the rule a proposal
    carries is fixed by the registry entry rather than by whatever a
    runner hands the gate."""
    metric = gate_metric(arm)
    if metric is None:
        return None
    if metric in INTERVAL_GATE_METRICS:
        return GATE_RULE_INTERVAL
    return GATE_RULE_THRESHOLD


def retired_gate_metric_violations(arms: tuple[Arm, ...] = ARMS) -> list[str]:
    """``["<arm>:<metric>", ...]`` for every arm whose registered
    ``gate_fn`` names a metric in ``RETIRED_GATE_METRICS``. Empty on a
    well-formed registry.

    A retired metric is retired at every threshold, so this reads the
    metric name and never the number beside it: re-registering
    ``ortho_cols_improved>=2`` is the exact repair the retirement
    refuses, and it is caught here. Arms with no ``gate_fn`` register no
    metric and are skipped."""
    out = []
    for a in arms:
        metric = gate_metric(a)
        if metric is not None and metric in RETIRED_GATE_METRICS:
            out.append(f"{a.name}:{metric}")
    return out


def shared_channel_violations(shared_keys, arms: tuple[Arm, ...] = ARMS
                               ) -> list[str]:
    """Names of every registered arm whose gate metric is NOT in
    ``shared_keys`` -- the shared-channel invariant, evaluated against a
    key set the caller supplies rather than a list written down here.
    Same shape as every other registry query: the subject first,
    ``arms=ARMS`` last (``select_arm(bundle, arms=ARMS)``,
    ``grant_pool(wall_class, arms=ARMS)``).

    The only honest source for ``shared_keys`` is a committed matched
    control's ``progress.jsonl`` row, e.g.
    ``docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/
    positive_control/progress.jsonl``: the control runs every arm at its
    ``off_value``, so a key it carries is a key ``progress_line`` emits
    unconditionally. An arm gated on a metric outside that set makes its
    own control structurally unable to score -- ``loop.forge_gate``
    returns ``reason="CONTROL_METRIC_ABSENT"`` and the cycle is VOID
    however the pilot read -- which is what retired
    ``ortho_cols_improved``.

    Arms with no ``gate_fn`` are skipped: they claim no metric, so there
    is nothing to check. Empty list on a well-formed registry."""
    keys = set(shared_keys)
    out = []
    for a in arms:
        metric = gate_metric(a)
        if metric is not None and metric not in keys:
            out.append(a.name)
    return out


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


def grant_pool(wall_class: str, arms: tuple[Arm, ...] = ARMS) -> list[int]:
    """Indices of the arms a grant samples round robin on a wall of
    ``wall_class``: every reference arm first, then every arm registered
    for that class whose ``status`` is not halted, in registration
    order.

    This is a different question from ``select_arm``'s. The selector
    picks the one mechanism a cycle will trial; a grant plays a whole
    pool and ranks it, so a halted arm is out (it is parked, and no
    ranking should be computed on blocks that were never allowed to
    run) while the reference arm is always in (a comparator is not
    class-specific, and it is the level the other arms are measured
    against).

    Today, on cv_hall's KEY_BLIND, this reads ``baseline`` then
    ``ortho`` -- k = 2, because ``gate_opener`` is still K0-HALTED. That
    is the grant design's own stated fallback, and lifting the halt is
    the single edit that takes the pool to k = 3."""
    pool = [i for i, a in enumerate(arms) if a.kind == REFERENCE_KIND]
    pool += [i for i in _eligible(wall_class, arms)
             if arms[i].status not in _HALTED_STATUSES]
    return pool


def round_robin_pick(pool: list, block_number: int):
    """``pool[block_number % len(pool)]`` -- the fixed rotation a grant
    schedules blocks on, written down once so a receipt reader can say
    which arm block n belonged to without re-deriving it.

    Uniform exploration (ch33 Algorithm 20) needs equal ``m`` per arm,
    which this gives only when the grant's block count is a multiple of
    the pool size: 21 blocks over 3 arms is 7 each; 21 over 2 is 11 and
    10. The helper does not round the count for you -- choosing
    ``n = k * m`` is the grant's decision and belongs in its entry."""
    if not pool:
        raise ValueError("round_robin_pick on an empty pool")
    if block_number < 0:
        raise ValueError(f"block_number must be >= 0, got {block_number}")
    return pool[block_number % len(pool)]
