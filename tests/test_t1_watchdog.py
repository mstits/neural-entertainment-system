"""Tests for scripts/t1_watchdog.py — arms registry, wall classifier,
diagnosis bundle, escalation controller.

Everything runs on fakes: scripted telemetry, scripted probes, injected
sys-load, and an explicit clock (tick(now)). No emulator, no solver
process, no sleeps; all I/O under tmp_path.

The two structural invariants come first:

- default-off: a default-config watchdog never emits armed / relaunched
  / escalated / yielded, no matter what the telemetry does;
- default-identical: with default config it never invokes any action
  callback at all, so a run with an unarmed watchdog attached is the
  same run as one without it.

Destructive rungs are additionally pinned by the wrongful-reset
asymmetry: nothing destructive without two no-agency probe verdicts a
hysteresis apart with no action between them, and recovery outranks
every rung — a false stall is the expensive error, so a healthy stream
must never be classified as stalled.
"""
import json
import sys
from collections import deque
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import t1_events  # noqa: E402
from t1_events import EventError, iter_events  # noqa: E402
from t1_watchdog import (  # noqa: E402
    ARMS,
    DESTRUCTIVE_ACTIONS,
    UNKNOWN,
    Actions,
    Watchdog,
    WatchdogConfig,
    classify_wall,
    default_sys_load,
    summarize_telemetry,
    write_bundle,
)

LOAD = {"loadavg1": 3.5, "loadavg5": 3.2, "loadavg15": 3.0}

WALL_CLASSES = frozenset(
    {"momentum", "coverage", "orthogonal", "doomed_tip", "discrete_transition"}
)


class Spy:
    """Records every call's positional args; the assertion surface."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)


class ScriptedProbe:
    """Returns scripted verdicts in order; over-calling fails the test.

    Bare bools are wrapped as {"agency": bool}; anything else (dicts,
    None, garbage) is returned raw so malformed shapes reach the
    watchdog unmodified."""

    def __init__(self, verdicts=()):
        self.verdicts = list(verdicts)
        self.calls = 0

    def __call__(self):
        assert self.verdicts, "probe called more times than the test scripted"
        self.calls += 1
        v = self.verdicts.pop(0)
        if isinstance(v, bool):
            return {"agency": v}
        return v


def spy_actions():
    return Actions(arm=Spy(), relaunch=Spy(), destructive=Spy(),
                   yield_slot=Spy())


def base_cfg(tmp_path, **over):
    kw = dict(
        run_id="r1",
        game="smb",
        events_path=str(tmp_path / "events.jsonl"),
        bundle_dir=str(tmp_path / "bundles"),
        hysteresis_wait_s=10.0,
    )
    kw.update(over)
    return WatchdogConfig(**kw)


def make_wd(records, probes, config, actions=None, sys_load=None):
    feed = deque(records)
    probe = ScriptedProbe(probes)
    wd = Watchdog(
        lambda: feed.popleft() if feed else None,
        probe,
        config,
        actions=actions,
        sys_load_fn=sys_load or (lambda: dict(LOAD)),
    )
    return wd, feed, probe


def kinds(wd):
    return [e["event"] for e in wd.events]


def bare_flat_records(n=4, cells=50):
    """Flat archive while steps advance — a stall with NO wall signature."""
    return [{"cells": cells, "steps": 100 * (i + 1)} for i in range(n)]


def coverage_stall_records():
    """Flat archive + high cell-key churn: the coverage-wall signature."""
    recs = bare_flat_records(4)
    recs[-1]["cell_key_churn"] = 0.95
    return recs


MOMENTUM_RECORDS = [
    {"cells": 10, "pinned_secs": 0, "stall_flat_windows": 0},
    {"cells": 11, "pinned_secs": 100, "stall_flat_windows": 0},
    {"cells": 12, "pinned_secs": 200, "stall_flat_windows": 0},
]


def run_momentum_arm_recovery(tmp_path):
    """stall(pin) -> probe pair -> momentum -> arm+relaunch -> recovery."""
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0,
                   enabled_arms=("heuristic_inversion",))
    actions = spy_actions()
    wd, feed, probe = make_wd(list(MOMENTUM_RECORDS), [False, False], cfg,
                              actions=actions)
    for t in (0, 1, 2, 7):  # trip at t=2; t=7 sits inside the hysteresis
        wd.tick(t)
    wd.tick(12)  # re-probe -> classify momentum -> arm -> relaunch
    feed.append({"cells": 13, "pinned_secs": 4, "stall_flat_windows": 0})
    wd.tick(13)  # pin released post-relaunch -> recovered
    return wd, actions, probe


def run_destruction_and_yield(tmp_path):
    """stall(flat) -> probe pair -> coverage -> kill -> fresh pair -> yield."""
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill",), allow_yield=True)
    actions = spy_actions()
    wd, feed, probe = make_wd(coverage_stall_records(),
                              [False, False, False, False], cfg,
                              actions=actions)
    for t in (0, 1, 2, 3):  # derived flat windows: trip at t=3
        wd.tick(t)
    wd.tick(13)  # re-probe -> classified coverage -> kill on the fresh pair
    feed.append({"cells": 50, "steps": 500, "stall_flat_windows": 3})
    wd.tick(14)  # still stalled post-kill -> yield pending, new probe
    wd.tick(24)  # second probe of the fresh pair -> yield
    return wd, actions, probe


# ---------------------------------------------------------------------
# 1. The two arm invariants: default-off, default-identical
# ---------------------------------------------------------------------

def test_default_config_enables_no_arms_and_no_destruction():
    cfg = WatchdogConfig(run_id="r1", game="smb")
    assert cfg.enabled_arms == ()
    assert cfg.allow_destructive is False
    assert cfg.allow_yield is False
    assert cfg.destructive_sequence is None
    assert cfg.resolved_destructive_sequence() == ()


def test_default_config_never_arms_even_on_a_classifiable_stall(tmp_path):
    # The stall classifies as a real wall class (coverage) whose arm
    # exists in the registry — and the default config still only holds.
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [False, False],
                       base_cfg(tmp_path), actions=actions)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert wd.state == "hold"
    assert kinds(wd) == ["stall_detected", "probe_result", "probe_result",
                         "classified"]
    for banned in ("armed", "relaunched", "escalated", "yielded"):
        assert banned not in kinds(wd)
    assert actions.arm.calls == []
    assert actions.relaunch.calls == []
    assert actions.destructive.calls == []
    assert actions.yield_slot.calls == []


def test_default_config_never_touches_absent_action_callbacks(tmp_path):
    # Default-identical, stronger form: no effectors exist at all
    # (Actions() is all None) and the full ladder still completes —
    # the unarmed watchdog observes, diagnoses, and does nothing.
    wd, _, _ = make_wd(coverage_stall_records(), [False, False],
                       base_cfg(tmp_path), actions=None)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert wd.state == "hold"
    assert kinds(wd)[-1] == "classified"


def test_healthy_stream_emits_zero_events(tmp_path):
    # Growth (with short sub-threshold plateaus) must never trip either
    # tripwire: no events, no files, state passive. A false stall is
    # the expensive error.
    cells = [10, 10, 11, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19, 20]
    records = []
    for i, c in enumerate(cells):
        r = {"cells": c, "steps": 100 * (i + 1), "pinned_secs": 12}
        if i % 2 == 0:  # the field is conditional in real telemetry
            r["stall_flat_windows"] = 0
        records.append(r)
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0)
    wd, _, probe = make_wd(records, [], cfg)
    for t in range(len(cells)):
        wd.tick(t)
    assert wd.events == []
    assert wd.state == "passive"
    assert probe.calls == 0
    assert not (tmp_path / "events.jsonl").exists()
    assert not (tmp_path / "bundles").exists()


def test_only_config_enabled_arms_are_armable(tmp_path):
    # coverage_recipes is enabled but the wall classifies as momentum,
    # whose arm (heuristic_inversion) is not: nothing may be armed.
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0,
                   enabled_arms=("coverage_recipes",))
    actions = spy_actions()
    wd, _, _ = make_wd(list(MOMENTUM_RECORDS), [False, False], cfg,
                       actions=actions)
    for t in (0, 1, 2, 12):
        wd.tick(t)
    assert [e["wall_class"] for e in wd.events
            if e["event"] == "classified"] == ["momentum"]
    assert wd.state == "hold"
    assert actions.arm.calls == []
    assert "armed" not in kinds(wd)


def test_registry_documents_every_arm_with_activation_and_validation():
    assert set(ARMS) == set(WALL_CLASSES)
    for wall_class, entry in ARMS.items():
        for key in ("arm", "flags", "activation", "validation"):
            assert entry.get(key), f"{wall_class} missing {key!r}"
    assert DESTRUCTIVE_ACTIONS == ("kill", "restore", "rotate")


def test_config_rejects_unknown_arm_names():
    with pytest.raises(ValueError, match="unknown arm"):
        WatchdogConfig(run_id="r1", game="smb", enabled_arms=("no_such_arm",))


def test_config_cannot_express_destruction_without_the_flag():
    with pytest.raises(ValueError, match="allow_destructive"):
        WatchdogConfig(run_id="r1", game="smb",
                       destructive_sequence=("kill",))


def test_config_rejects_unknown_destructive_actions():
    with pytest.raises(ValueError, match="unknown destructive"):
        WatchdogConfig(run_id="r1", game="smb", allow_destructive=True,
                       destructive_sequence=("format_disk",))


@pytest.mark.parametrize("over,match", [
    ({"stall_flat_windows": 0}, "stall_flat_windows"),
    ({"hysteresis_wait_s": 0.0}, "hysteresis"),
    ({"window_records": 1}, "window_records"),
])
def test_config_rejects_degenerate_ladder_parameters(over, match):
    with pytest.raises(ValueError, match=match):
        WatchdogConfig(run_id="r1", game="smb", **over)


def test_enabled_capabilities_require_their_effectors(tmp_path):
    poll, probe = (lambda: None), ScriptedProbe([])
    cfg = base_cfg(tmp_path, enabled_arms=("heuristic_inversion",))
    with pytest.raises(ValueError, match="arm and relaunch"):
        Watchdog(poll, probe, cfg, actions=Actions())
    cfg = base_cfg(tmp_path, allow_destructive=True)
    with pytest.raises(ValueError, match="destructive"):
        Watchdog(poll, probe, cfg, actions=Actions())
    cfg = base_cfg(tmp_path, allow_yield=True)
    with pytest.raises(ValueError, match="yield"):
        Watchdog(poll, probe, cfg, actions=Actions())


# ---------------------------------------------------------------------
# 2. Event-contract conformance (t1_events schema)
# ---------------------------------------------------------------------

def test_emitted_stream_validates_and_round_trips(tmp_path):
    wd, actions, _ = run_momentum_arm_recovery(tmp_path)
    on_disk = list(iter_events(str(tmp_path / "events.jsonl")))  # audit mode
    assert on_disk == wd.events
    assert kinds(wd) == ["stall_detected", "probe_result", "probe_result",
                         "classified", "armed", "relaunched", "recovered"]
    assert [e["rung"] for e in wd.events] == [1, 2, 3, 4, 5, 5, 0]
    armed = wd.events[4]
    assert armed["arm"] == "heuristic_inversion"
    assert armed["flags"] == ["--inversion-pin-secs", "180"]
    assert actions.arm.calls == [
        ("heuristic_inversion", ("--inversion-pin-secs", "180"), "momentum")]
    assert actions.relaunch.calls == [
        ("heuristic_inversion", ("--inversion-pin-secs", "180"))]


def test_stall_detected_always_carries_sys_load(tmp_path):
    wd, _, _ = run_momentum_arm_recovery(tmp_path)
    stall = wd.events[0]
    assert stall["event"] == "stall_detected"
    assert stall["sys_load"]["loadavg1"] == LOAD["loadavg1"]


def run_degraded_hold(tmp_path):
    """stall(flat) -> unusable probe verdict -> hold + degraded event."""
    wd, _, probe = make_wd(coverage_stall_records(), [{"status": "ok"}],
                           base_cfg(tmp_path))
    for t in (0, 1, 2, 3):
        wd.tick(t)
    return wd, probe


def test_full_event_vocabulary_is_exercised_and_valid(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    wd_a, _, _ = run_momentum_arm_recovery(tmp_path / "a")
    wd_b, actions_b, _ = run_destruction_and_yield(tmp_path / "b")
    wd_c, _ = run_degraded_hold(tmp_path / "c")
    assert wd_b.state == "yielded"
    assert actions_b.destructive.calls == [("kill",)]
    assert actions_b.yield_slot.calls == [()]
    assert wd_c.state == "hold"
    seen = set(kinds(wd_a)) | set(kinds(wd_b)) | set(kinds(wd_c))
    assert seen == set(t1_events.EVENT_TYPES)
    for sub in ("a", "b", "c"):  # every line passes audit-mode validation
        list(iter_events(str(tmp_path / sub / "events.jsonl")))


def test_diagnosis_bundle_is_versioned_and_arms_nothing(tmp_path):
    wd, _, _ = make_wd(bare_flat_records(), [False, False],
                       base_cfg(tmp_path), actions=spy_actions())
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    classified = [e for e in wd.events if e["event"] == "classified"][0]
    assert classified["wall_class"] == UNKNOWN
    bundle_path = Path(classified["evidence"]["bundle_path"])
    assert bundle_path.is_file()
    bundle = json.loads(bundle_path.read_text())
    assert bundle["schema"] == "t1_bundle/1"
    assert "arms nothing" in bundle["purpose"]
    assert bundle["candidate_wall_class"] == UNKNOWN
    assert bundle["sys_load"]["loadavg1"] == LOAD["loadavg1"]
    assert len(bundle["probes"]) == 2
    assert bundle["telemetry_summary"]["n_records"] == 4
    assert bundle["config"]["enabled_arms"] == []
    assert bundle["config"]["allow_destructive"] is False
    assert bundle["receipts"]["events_jsonl"] == str(tmp_path / "events.jsonl")


def test_watchdog_writes_only_its_events_and_bundles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # stray cwd-relative writes would land here
    wd, _, _ = make_wd(bare_flat_records(), [False, False],
                       base_cfg(tmp_path))
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert {p.name for p in tmp_path.iterdir()} == {"events.jsonl", "bundles"}
    assert len(list((tmp_path / "bundles").iterdir())) == 1


def test_default_sys_load_reports_loadavg1():
    assert "loadavg1" in default_sys_load()


def _bundle(bundle_dir, run_id):
    return write_bundle(str(bundle_dir), run_id=run_id, game="g", ts=1.0,
                        sys_load={"loadavg1": 1.0}, config_snapshot={},
                        telemetry_summary={}, probes=[],
                        wall_class=UNKNOWN, evidence={"why": "test"},
                        receipts={"events_jsonl": None})


def test_write_bundle_contains_traversal_run_id(tmp_path):
    # Audit attack: a ".." in a non-leading segment escaped bundle_dir
    # and auto-created a sibling directory tree.
    bundles = tmp_path / "bundles"
    path = Path(_bundle(bundles, "a/../../banked/injected"))
    assert path.resolve().parent == bundles.resolve()
    assert not (tmp_path / "banked").exists()
    assert set(tmp_path.iterdir()) == {bundles}


def test_write_bundle_deep_escape_cannot_plant_a_solutions_tree(tmp_path):
    # Fresh attack from re-verification: a deep relative escape used to
    # auto-create a runs/soak/solutions/-shaped sibling tree.
    bundles = tmp_path / "bundles"
    path = Path(_bundle(bundles, "x/../../runs/soak/solutions/PLANTED"))
    assert path.resolve().parent == bundles.resolve()
    assert not (tmp_path / "runs").exists()
    assert set(tmp_path.iterdir()) == {bundles}
    assert len(list(bundles.iterdir())) == 1


@pytest.mark.parametrize("hostile", [
    "a/../../x", "a/b", "..", "x\\y", "", "a\x00b", "a\nb",
])
def test_config_rejects_path_hostile_identifiers(hostile):
    with pytest.raises(ValueError, match="run_id"):
        WatchdogConfig(run_id=hostile, game="smb")
    with pytest.raises(ValueError, match="game"):
        WatchdogConfig(run_id="r1", game=hostile)


# ---------------------------------------------------------------------
# 3. Classifier: specific signatures only; abstention is the default
# ---------------------------------------------------------------------

@pytest.mark.parametrize("summary,expected", [
    # The five signatures, minimally stated:
    ({"room_delta": 2, "gx_delta": 0}, "discrete_transition"),
    ({"gx_delta": 0, "yband_starved_cols": 3}, "orthogonal"),
    ({"tip_deaths": 25, "tip_death_modal_frac": 0.6}, "doomed_tip"),
    ({"pinned_secs": 200, "cells_delta": 5}, "momentum"),
    ({"pinned_secs": 180, "cells_delta": 1}, "momentum"),  # boundary: >=
    ({"cell_key_churn": 0.95, "cells_delta": 0, "steps_delta": 900},
     "coverage"),
    # Room advance dominates when the transition signature is complete:
    ({"room_delta": 1, "gx_delta": 0, "yband_starved_cols": 2},
     "discrete_transition"),
    # A bare flat archive is NOT evidence of any wall class:
    ({}, UNKNOWN),
    ({"cells_delta": 0, "steps_delta": 900, "stall_flat_windows": 9},
     UNKNOWN),
    # Near-misses: missing or sub-threshold fields never default to a
    # match.
    ({"tip_deaths": 25}, UNKNOWN),
    ({"tip_deaths": 19, "tip_death_modal_frac": 0.9}, UNKNOWN),
    ({"pinned_secs": 200}, UNKNOWN),
    ({"pinned_secs": 200, "cells_delta": 0}, UNKNOWN),
    ({"pinned_secs": 179.9, "cells_delta": 5}, UNKNOWN),
    ({"cell_key_churn": 0.95, "cells_delta": 0}, UNKNOWN),
    ({"room_delta": 2}, UNKNOWN),
    ({"room_delta": 2, "gx_delta": 5}, UNKNOWN),
    ({"gx_delta": 0, "yband_starved_cols": 0}, UNKNOWN),
])
def test_classifier_fires_only_on_its_specific_signature(summary, expected):
    wall_class, evidence = classify_wall(summary)
    assert wall_class == expected
    assert evidence["predicate"]
    assert evidence["thresholds"]


def test_classifier_thresholds_are_overridable():
    summary = {"pinned_secs": 60, "cells_delta": 1}
    assert classify_wall(summary)[0] == UNKNOWN
    wall_class, evidence = classify_wall(summary, {"momentum_pin_s": 50})
    assert wall_class == "momentum"
    assert evidence["thresholds"]["momentum_pin_s"] == 50


def test_summarize_telemetry_deltas_and_latest_readings():
    records = [
        {"cells": 10, "steps": 0, "max_gx_in_max_area": 100},
        "not a record",  # ignored
        {"cells": 15, "steps": 500, "max_gx_in_max_area": 100, "sps": 3000},
    ]
    s = summarize_telemetry(records)
    assert s["n_records"] == 2
    assert s["cells_delta"] == 5
    assert s["steps_delta"] == 500
    assert s["gx_delta"] == 0
    assert s["room_delta"] is None  # never emitted -> never a number
    assert s["cells"] == 15
    assert s["sps"] == 3000
    assert "max_gx_in_max_area" in s["fields_present"]
    assert summarize_telemetry([]) == {"n_records": 0}


# ---------------------------------------------------------------------
# 4. Wrongful-reset asymmetry: recovery outranks everything
# ---------------------------------------------------------------------

def test_agency_on_first_probe_stands_down(tmp_path):
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [True],
                       base_cfg(tmp_path, allow_destructive=True),
                       actions=actions)
    for t in (0, 1, 2, 3):
        wd.tick(t)
    assert kinds(wd) == ["stall_detected", "probe_result", "recovered"]
    assert wd.state == "passive"
    assert wd.incident is None
    assert actions.destructive.calls == []
    assert not (tmp_path / "bundles").exists()  # never reached classify


def test_agency_on_the_hysteresis_reprobe_stands_down(tmp_path):
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [False, True],
                       base_cfg(tmp_path, allow_destructive=True),
                       actions=actions)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert kinds(wd) == ["stall_detected", "probe_result", "probe_result",
                         "recovered"]
    assert wd.state == "passive"
    assert actions.destructive.calls == []
    assert "classified" not in kinds(wd)


def test_resumed_progress_cancels_a_pending_destructive_step(tmp_path):
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill", "restore"))
    actions = spy_actions()
    wd, feed, _ = make_wd(coverage_stall_records(), [False, False, False],
                          cfg, actions=actions)
    for t in (0, 1, 2, 3, 13):  # confirm pair -> coverage -> kill executes
        wd.tick(t)
    assert actions.destructive.calls == [("kill",)]
    feed.append({"cells": 50, "steps": 600, "stall_flat_windows": 3})
    wd.tick(14)  # still stalled -> "restore" pending behind a fresh pair
    assert wd.state == "escalate_wait"
    feed.append({"cells": 60, "steps": 700})  # archive grew: run is live
    wd.tick(18)
    assert kinds(wd)[-1] == "recovered"
    assert wd.state == "passive"
    assert actions.destructive.calls == [("kill",)]  # restore never ran


def test_recovery_outranks_escalation_on_an_ambiguous_record(tmp_path):
    # The record both shows growth AND claims a high flat-window count;
    # recovery must win — acting on it would be the wrongful reset.
    wd, feed, _ = make_wd(bare_flat_records(), [False, False],
                          base_cfg(tmp_path))
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert wd.state == "hold"
    wd.tick(20)  # hold has no exit of its own
    wd.tick(30)
    assert wd.state == "hold"
    feed.append({"cells": 60, "steps": 900, "stall_flat_windows": 7})
    wd.tick(31)
    assert kinds(wd)[-1] == "recovered"
    assert wd.state == "passive"
    assert wd.incident is None


def test_recovery_resets_the_ladder_for_the_next_incident(tmp_path):
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0, allow_destructive=True,
                   destructive_sequence=("kill",))
    actions = spy_actions()
    records = [{"cells": 10, "pinned_secs": 0},
               {"cells": 11, "pinned_secs": 200}]
    wd, feed, probe = make_wd(records, [False, False, False, False], cfg,
                              actions=actions)
    wd.tick(0)
    wd.tick(1)   # pin trip -> incident 1, first probe
    wd.tick(11)  # re-probe -> momentum -> kill on the fresh pair
    assert actions.destructive.calls == [("kill",)]
    feed.append({"cells": 11, "pinned_secs": 4})
    wd.tick(12)  # pin released -> recovered
    assert kinds(wd)[-1] == "recovered"
    feed.append({"cells": 11, "pinned_secs": 260})
    # Past the post-recovery cooldown (60 s from the recovery at t=12),
    # so this is a genuinely new incident rather than the same evidence
    # re-judged; the old probe pair must not carry over into it.
    wd.tick(80)
    assert kinds(wd).count("stall_detected") == 2
    assert actions.destructive.calls == [("kill",)]
    wd.tick(85)  # inside the new hysteresis window: still nothing
    assert actions.destructive.calls == [("kill",)]
    wd.tick(90)  # fresh pair completes -> second kill is legitimate
    assert actions.destructive.calls == [("kill",), ("kill",)]
    assert probe.calls == 4


def test_one_stale_record_cannot_re_open_an_incident_every_tick(tmp_path):
    # Audit attack A3: the tripwire reads window[-1], which outlives the
    # incident it opened. A single stale record plus dry ticks produced
    # one full stall -> probe -> recover cycle PER TICK: 50 incidents,
    # 50 real (seconds-long) probes, from one piece of evidence.
    cfg = base_cfg(tmp_path)
    wd, _, probe = make_wd([{"cells": 50, "stall_flat_windows": 3}],
                           [True], cfg)
    for t in range(50):
        wd.tick(t * 5.0)   # only the first tick carries a record
    assert kinds(wd).count("stall_detected") == 1
    assert kinds(wd).count("recovered") == 1
    assert probe.calls == 1, "evidence is judged once, not once per tick"


def test_repeated_identical_records_do_not_storm_the_prober(tmp_path):
    # Audit attack DUP: 20 identical stall records on a fast cadence
    # re-opened the incident on each one (40 stall_detected, 40 probes).
    # Each record is new evidence, but a run that just stood down gets
    # a cooldown window before the tripwire re-arms.
    cfg = base_cfg(tmp_path)
    records = [{"cells": 50, "steps": 100, "stall_flat_windows": 3}
               for _ in range(20)]
    wd, _, probe = make_wd(records, [True], cfg)
    for t in range(40):
        wd.tick(t * 1.0)   # 20 records inside one 60 s cooldown window
    assert kinds(wd).count("stall_detected") == 1
    assert probe.calls == 1


def test_cooldown_expiry_re_arms_the_tripwire_on_fresh_evidence(tmp_path):
    # The cooldown must not become a blindfold: once it lapses, new
    # evidence of a continuing stall re-detects normally.
    cfg = base_cfg(tmp_path)
    wd, feed, probe = make_wd([{"cells": 50, "stall_flat_windows": 3}],
                              [True, True], cfg)
    wd.tick(0)
    assert kinds(wd).count("stall_detected") == 1
    feed.append({"cells": 50, "stall_flat_windows": 3})
    wd.tick(200)   # well past the 60 s cooldown, with a fresh record
    assert kinds(wd).count("stall_detected") == 2
    assert probe.calls == 2


# ---------------------------------------------------------------------
# 5. Escalation-ladder mechanics
# ---------------------------------------------------------------------

def test_bundle_never_carries_a_receipt_it_cannot_back(tmp_path):
    # Audit note N1: under the default config there is no event stream,
    # and the bundle still shipped receipts={"events_jsonl": None} — a
    # receipt-shaped field backing nothing. Empty entries are dropped
    # and the backing is stated.
    cfg = base_cfg(tmp_path, events_path=None)
    wd, _, _ = make_wd(coverage_stall_records(), [False, False], cfg)
    for t in (0, 1, 2, 3, 20):
        wd.tick(t)
    bundle = json.loads(
        Path(wd.incident["bundle_path"]).read_text())
    assert bundle["receipts"] == {}
    assert bundle["receipts_backed"] is False


def test_bundle_records_its_event_stream_when_there_is_one(tmp_path):
    cfg = base_cfg(tmp_path)
    wd, _, _ = make_wd(coverage_stall_records(), [False, False], cfg)
    for t in (0, 1, 2, 3, 20):
        wd.tick(t)
    bundle = json.loads(Path(wd.incident["bundle_path"]).read_text())
    assert bundle["receipts"]["events_jsonl"] == cfg.events_path
    assert bundle["receipts_backed"] is True


def test_a_killed_run_does_not_strand_its_own_recovery_queue(tmp_path):
    # Audit attack WEDGE: `kill` fires, the process dies, and a dead
    # process emits no telemetry — so watch never re-trips and the
    # `restore`/`rotate` steps that would revive the slot sat in the
    # queue forever. The kill alone destroyed the run and parked the
    # controller: strictly worse than dwelling.
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill", "restore", "rotate"))
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [False, False], cfg,
                       actions=actions)
    for t in range(400):
        wd.tick(t * 30.0)   # telemetry stops entirely after the records
    assert [c[0] for c in actions.destructive.calls] == [
        "kill", "restore", "rotate"]
    assert wd.incident["queue"] == []
    assert wd.state == "hold"
    why = [e["evidence"]["why"] for e in wd.events if e["event"] == "degraded"]
    assert any("no telemetry" in w for w in why)
    assert any("queue exhausted" in w for w in why)


def test_post_destruction_steps_are_recorded_as_a_distinct_gate(tmp_path):
    # The allowance that lets recovery steps run without a fresh probe
    # pair must be visible in the stream, not silent: an auditor has to
    # be able to tell which rule authorized each destructive step.
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill", "restore"))
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [False, False], cfg,
                       actions=actions)
    for t in range(400):
        wd.tick(t * 30.0)
    gates = [e["evidence"]["gate"] for e in wd.events
             if e["event"] == "escalated"]
    assert gates == ["probe_pair", "post_destruction_recovery"]


def test_telemetry_after_a_kill_revokes_the_post_destruction_allowance(
        tmp_path):
    # The allowance exists only because a run we killed went silent. If
    # telemetry returns, the run is alive again and destroying it needs
    # a full fresh probe pair like any other live run.
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill", "restore"))
    actions = spy_actions()
    wd, feed, probe = make_wd(coverage_stall_records(),
                              [False, False, False], cfg, actions=actions)
    for t in range(4):
        wd.tick(t * 1.0)
    wd.tick(20.0)   # past the hysteresis: the pair completes and kills
    assert [c[0] for c in actions.destructive.calls] == ["kill"]
    assert probe.calls == 2
    # The run reports again, still stalled, long after the kill — later
    # than watch_timeout_s, so the allowance would have fired by now.
    feed.append({"cells": 50, "steps": 900, "stall_flat_windows": 3})
    wd.tick(1000.0)
    assert wd.incident.get("recovery_after_destruction") is None
    # `restore` did NOT execute on the old pair. It opened a fresh one
    # instead: a third probe, and a wait for its partner.
    assert [c[0] for c in actions.destructive.calls] == ["kill"]
    assert probe.calls == 3 and wd.state == "escalate_wait"


def test_silence_after_an_arm_never_authorizes_an_ungated_destructive(
        tmp_path):
    # A relaunch that produces no telemetry looks the same from here,
    # but nothing destroyed the run — so the timeout may advance the
    # queue only through the normal probe path. With no usable probe
    # left, the ladder must hold rather than act.
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0,
                   enabled_arms=("heuristic_inversion",),
                   allow_destructive=True, destructive_sequence=("kill",))
    actions = spy_actions()
    wd, _, _ = make_wd(MOMENTUM_RECORDS, [False, False, None], cfg,
                       actions=actions)
    for t in range(400):
        wd.tick(t * 30.0)
    assert actions.arm.calls, "the arm rung must have fired"
    assert actions.destructive.calls == []
    assert wd.state == "hold"


def test_no_destructive_action_on_a_single_probe(tmp_path):
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill",))
    actions = spy_actions()
    wd, _, _ = make_wd(coverage_stall_records(), [False, False], cfg,
                       actions=actions)
    for t in (0, 1, 2, 3):
        wd.tick(t)
    assert actions.destructive.calls == []  # one no-agency verdict only
    wd.tick(8)  # inside the hysteresis window
    assert actions.destructive.calls == []
    wd.tick(13)  # second verdict, hysteresis apart -> now it may execute
    assert actions.destructive.calls == [("kill",)]
    probe_ts = [e["ts"] for e in wd.events if e["event"] == "probe_result"]
    assert probe_ts[1] - probe_ts[0] >= cfg.hysteresis_wait_s


def test_unknown_classification_holds_even_when_fully_armed(tmp_path):
    # No signature means no arm, no destruction, no yield — regardless
    # of what the config would permit. The bundle is the only output.
    cfg = base_cfg(tmp_path, enabled_arms=("heuristic_inversion",),
                   allow_destructive=True, allow_yield=True)
    actions = spy_actions()
    wd, _, _ = make_wd(bare_flat_records(), [False, False], cfg,
                       actions=actions)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert [e["wall_class"] for e in wd.events
            if e["event"] == "classified"] == [UNKNOWN]
    assert wd.state == "hold"
    assert actions.arm.calls == []
    assert actions.destructive.calls == []
    assert actions.yield_slot.calls == []
    assert len(list((tmp_path / "bundles").iterdir())) == 1


def test_destruction_after_an_arm_requires_a_fresh_probe_pair(tmp_path):
    cfg = base_cfg(tmp_path, enabled_arms=("coverage_recipes",),
                   allow_destructive=True, destructive_sequence=("kill",))
    actions = spy_actions()
    wd, feed, probe = make_wd(coverage_stall_records(),
                              [False, False, False, False], cfg,
                              actions=actions)
    for t in (0, 1, 2, 3, 13):  # confirm -> coverage -> arm + relaunch
        wd.tick(t)
    assert actions.arm.calls == [
        ("coverage_recipes", ("--sel-mode", "count"), "coverage")]
    assert actions.destructive.calls == []
    wd.tick(14)  # no post-relaunch telemetry yet: watch must not judge
    assert wd.state == "watch"
    assert actions.destructive.calls == []
    feed.append({"cells": 50, "steps": 500, "stall_flat_windows": 3})
    wd.tick(15)  # re-tripped, but the pre-arm pair is stale -> new probe
    assert actions.destructive.calls == []
    wd.tick(20)  # inside the fresh hysteresis window
    assert actions.destructive.calls == []
    wd.tick(25)  # fresh pair complete -> kill
    assert actions.destructive.calls == [("kill",)]
    assert probe.calls == 4
    pair_ts = [e["ts"] for e in wd.events if e["event"] == "probe_result"][-2:]
    assert pair_ts == [15, 25]


def test_armed_run_that_stays_stalled_parks_in_hold_not_a_rearm_loop(
        tmp_path):
    cfg = base_cfg(tmp_path, pin_tripwire_s=180.0,
                   enabled_arms=("heuristic_inversion",))
    actions = spy_actions()
    wd, feed, _ = make_wd(list(MOMENTUM_RECORDS), [False, False], cfg,
                          actions=actions)
    for t in (0, 1, 2, 12):
        wd.tick(t)
    assert kinds(wd)[-1] == "relaunched"
    wd.tick(13)  # no fresh telemetry: stay in watch, judge nothing
    wd.tick(20)
    assert wd.state == "watch"
    feed.append({"cells": 12, "pinned_secs": 300, "stall_flat_windows": 0})
    wd.tick(21)  # still pinned after the arm; queue exhausted -> hold
    assert wd.state == "hold"
    assert len(actions.arm.calls) == 1  # never re-arms in a loop
    assert kinds(wd).count("armed") == 1


def test_yield_is_terminal(tmp_path):
    wd, actions, _ = run_destruction_and_yield(tmp_path)
    assert wd.state == "yielded"
    assert wd.incident is None
    before = list(wd.events)
    wd.tick(100)
    wd.tick(200)
    assert wd.events == before
    assert actions.yield_slot.calls == [()]


def test_contention_holds_the_ladder_at_the_tripwire(tmp_path):
    load = {"loadavg1": 14.2}
    cfg = base_cfg(tmp_path, max_loadavg1=8.0)
    wd, _, probe = make_wd(coverage_stall_records(), [False], cfg,
                           sys_load=lambda: dict(load))
    for t in (0, 1, 2, 3):
        wd.tick(t)
    stall = wd.events[0]
    assert stall["event"] == "stall_detected"
    assert stall["sys_load"]["loadavg1"] == 14.2
    assert stall["evidence"]["contention_suspect"] is True
    assert stall["evidence"]["max_loadavg1"] == 8.0
    assert probe.calls == 0  # contention suspected: do not probe
    wd.tick(4)
    wd.tick(5)
    assert probe.calls == 0
    load["loadavg1"] = 2.0  # machine freed up: exclusion done, now probe
    wd.tick(6)
    assert probe.calls == 1
    assert kinds(wd) == ["stall_detected", "probe_result"]


def test_contention_hold_recovers_without_ever_probing(tmp_path):
    load = {"loadavg1": 14.2}
    cfg = base_cfg(tmp_path, max_loadavg1=8.0)
    wd, feed, probe = make_wd(coverage_stall_records(), [], cfg,
                              sys_load=lambda: dict(load))
    for t in (0, 1, 2, 3):
        wd.tick(t)
    feed.append({"cells": 60, "steps": 900})
    wd.tick(4)
    assert kinds(wd) == ["stall_detected", "recovered"]
    assert probe.calls == 0
    assert wd.state == "passive"


# ---------------------------------------------------------------------
# 6. Crash tolerance: fail loud or skip cleanly, never silently
# ---------------------------------------------------------------------

def test_nan_telemetry_does_not_swallow_a_stall(tmp_path):
    # Audit attack: a NaN cells value poisoned last_cells and every
    # later `c <= nan` comparison reset the flat counter, silently
    # swallowing a genuine stall. NaN is invalid telemetry, treated as
    # missing; the flat signal is evaluated from the valid records.
    nan = float("nan")
    records = [
        {"cells": 50, "steps": 100},
        {"cells": nan, "steps": 150},
        {"cells": 50, "steps": 200},
        {"cells": nan, "steps": 250},
        {"cells": 50, "steps": 300},
        {"cells": 50, "steps": 400},
    ]
    wd, _, _ = make_wd(records, [True], base_cfg(tmp_path))
    for t in range(len(records)):
        wd.tick(t)
    assert "stall_detected" in kinds(wd)


def test_no_bare_nan_token_ever_reaches_stream_or_bundle(tmp_path):
    # Audit attack: NaN telemetry flowed into emitted evidence and both
    # emitters wrote bare NaN tokens (allow_nan=True), breaking every
    # strict RFC-8259 consumer. Non-finite readings now serialize as
    # null and the emitters refuse NaN outright.
    nan = float("nan")
    records = [
        {"cells": 50, "steps": 100, "max_gx_in_max_area": nan,
         "pinned_secs": nan},
        {"cells": 50, "steps": 200, "max_gx_in_max_area": nan,
         "pinned_secs": nan, "sps": float("inf"),
         "stall_flat_windows": 3},
    ]
    probes = [{"agency": False, "confidence": nan},
              {"agency": False, "confidence": nan}]
    wd, _, _ = make_wd(records, probes, base_cfg(tmp_path))
    for t in (0, 1, 11):
        wd.tick(t)
    classified = [e for e in wd.events if e["event"] == "classified"]
    assert classified, "scenario must reach the classified event"

    def reject_constant(name):
        raise AssertionError(f"bare {name} token in serialized output")

    raw = (tmp_path / "events.jsonl").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    for line in raw.splitlines():
        json.loads(line, parse_constant=reject_constant)  # strict parse
    bundle_raw = Path(classified[0]["evidence"]["bundle_path"]).read_text()
    assert "NaN" not in bundle_raw and "Infinity" not in bundle_raw
    json.loads(bundle_raw, parse_constant=reject_constant)


def test_malformed_telemetry_is_skipped_and_detection_still_works(tmp_path):
    garbage = [None, "garbage", 42, ["not", "a", "record"],
               {"cells": "not-a-number"}, {"steps": 100},
               {"cells": 10}, {"cells": 11, "stall_flat_windows": "3"},
               {"cells": 12}]
    wd, feed, _ = make_wd(garbage, [True], base_cfg(tmp_path))
    for t in range(len(garbage)):
        wd.tick(t)
    assert wd.events == []  # nothing malformed ever tripped a stall
    assert wd.state == "passive"
    feed.append({"cells": 12, "stall_flat_windows": 3})
    wd.tick(len(garbage))  # a well-formed stall still trips afterwards
    assert kinds(wd)[0] == "stall_detected"


def test_probe_crash_degrades_to_hold_instead_of_killing_the_loop(tmp_path):
    # Audit attack: a probe raising (emulator fork failed / OOM) escaped
    # tick() and killed the watchdog. Probe failure under load is
    # expected, not exceptional: the supervisor must survive it, record
    # it, and hold — never act on a reading it could not take.
    def bad_probe():
        raise RuntimeError("probe transport down")

    actions = spy_actions()
    cfg = base_cfg(tmp_path, allow_destructive=True)
    wd = Watchdog(iter(coverage_stall_records()), bad_probe, cfg,
                  actions=actions, sys_load_fn=lambda: dict(LOAD))
    for t in range(8):
        wd.tick(t)  # must not raise, however many times it is driven
    assert "stall_detected" in kinds(wd)          # detection was recorded
    degraded = [e for e in wd.events if e["event"] == "degraded"]
    assert degraded, "the failure must be recorded, not swallowed"
    assert "probe transport down" in degraded[-1]["evidence"]["error"]
    assert wd.state == "hold"
    assert actions.destructive.calls == []


def test_bundle_write_failure_degrades_and_stops_reprobing(tmp_path):
    # Audit attack A10: an unwritable bundle_dir raised OSError out of
    # tick() on 6 of 10 ticks, and every retry re-probed (7 probes) —
    # burning probe budget while crashing. The boundary must hold after
    # the first failure so the probe storm cannot happen.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    cfg = base_cfg(tmp_path, bundle_dir=str(blocker / "bundles"))
    wd, _, probe = make_wd(coverage_stall_records(), [False, False], cfg)
    for t in range(10):
        wd.tick(t * 10.0)  # must not raise
    degraded = [e for e in wd.events if e["event"] == "degraded"]
    assert degraded and degraded[-1]["evidence"]["error_type"] in (
        "NotADirectoryError", "FileExistsError", "OSError")
    assert wd.state == "hold"
    assert probe.calls == 2, "held after the failure; no probe storm"


def test_unusable_sys_load_degrades_and_probes_nothing(tmp_path):
    # The schema makes sys_load mandatory on stall_detected; a sys-load
    # source that cannot produce it must abort the emit rather than
    # fabricate one — and abort into hold-and-record, not into a
    # traceback that takes supervision down.
    wd, _, probe = make_wd(coverage_stall_records(), [], base_cfg(tmp_path),
                           sys_load=lambda: {})
    for t in range(6):
        wd.tick(t)  # must not raise
    degraded = [e for e in wd.events if e["event"] == "degraded"]
    assert degraded and "sys_load" in degraded[-1]["evidence"]["error"]
    assert probe.calls == 0


@pytest.mark.parametrize("bad_result", [
    None,                                   # probe returned nothing
    {},                                     # missing the agency key
    {"agency": None},                       # explicit non-verdict
    {"agency": "yes"},                      # non-bool agency
    {"agency": 1},                          # int is not a verdict
    {"error": "probe_timeout", "agency": None},   # errored probe
    {"error": "oom", "agency": False},      # error invalidates the reading
    {"status": "ok", "confidence": 0.9},    # healthy report, wrong key
    "not-a-mapping",                        # wrong type entirely
])
def test_malformed_probe_result_must_not_confirm_destruction(
        tmp_path, bad_result):
    # The wrongful-reset asymmetry: a probe that cannot affirm "no
    # agency" must never count toward destruction. Every one of these
    # shapes previously coerced to a no-agency verdict and fired kill.
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill",))
    actions = spy_actions()
    wd, _, probe = make_wd(coverage_stall_records(),
                           [bad_result, bad_result], cfg, actions=actions)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert actions.destructive.calls == []
    assert wd.state == "hold"          # parked, not killed
    assert "degraded" in kinds(wd)     # and the hold is recorded in-stream
    assert "escalated" not in kinds(wd)
    assert "classified" not in kinds(wd)
    assert probe.calls == 1  # the first unusable verdict already parks


def test_invalid_reprobe_after_a_real_no_agency_verdict_still_holds(tmp_path):
    # One genuine no-agency reading plus one unusable reading is NOT a
    # confirmation pair; schema drift on the re-probe must fail safe.
    cfg = base_cfg(tmp_path, allow_destructive=True,
                   destructive_sequence=("kill",))
    actions = spy_actions()
    wd, _, probe = make_wd(coverage_stall_records(), [False, {}], cfg,
                           actions=actions)
    for t in (0, 1, 2, 3, 13):
        wd.tick(t)
    assert actions.destructive.calls == []
    assert wd.state == "hold"
    assert probe.calls == 2
    assert "classified" not in kinds(wd)
    assert kinds(wd)[-1] == "degraded"


def test_degraded_hold_still_recovers_on_resumed_progress(tmp_path):
    # The fail-safe hold is not a dead end: telemetry recovery exits it.
    wd, feed, _ = make_wd(coverage_stall_records(), [{"status": "ok"}],
                          base_cfg(tmp_path))
    for t in (0, 1, 2, 3):
        wd.tick(t)
    assert wd.state == "hold"
    feed.append({"cells": 60, "steps": 900})
    wd.tick(10)
    assert kinds(wd)[-1] == "recovered"
    assert wd.state == "passive"
