"""Tests for scripts/show_rotation.py - all stub subprocesses, no emulator.

Properties covered:
  * a failing component (launch failure or death) restarts or ends the
    SEGMENT, never the scheduler process (self-dying stub, external
    SIGKILL of a live component, and unlaunchable argv),
  * retries are bounded; an exhausted segment is recorded CRASH and the
    rotation advances,
  * the journal is the state: a SIGKILL'd process resumes from the
    journal, restarts the interrupted segment, and keeps its queue;
    replay tolerates torn and structurally-foreign lines,
  * a CLEAR outcome with a receipt path enqueues a replay item before
    the segment's end record; items survive a crash in any dispatch
    window (at-least-once delivery),
  * at most one live writer per journal (exclusive lock).
"""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scripts.show_overlay import LedgerError
from scripts.show_rotation import (
    ComponentSpec,
    ComponentWiringNotDone,
    RotationJournal,
    RotationLockError,
    ShowRotation,
    _unwired_components,
    entries_from_dicts,
    load_ledger_labels,
    load_show_roster,
    main,
)
from scripts.soak_harness import OUTCOME_BUDGET, OUTCOME_CLEAR, OUTCOME_CRASH

SLEEP = (sys.executable, "-c", "import time; time.sleep(3600)")
DIE_FAST = (sys.executable, "-c", "raise SystemExit(3)")


def die_once(marker: Path):
    """Exits 3 the first launch, sleeps forever on the next."""
    code = (
        "import os, sys, time\n"
        "m = sys.argv[1]\n"
        "if os.path.exists(m):\n"
        "    time.sleep(3600)\n"
        "open(m, 'w').close()\n"
        "sys.exit(3)\n"
    )
    return (sys.executable, "-c", code, str(marker))


def sleep_components(entry, seg_dir):
    return [ComponentSpec("emulator-feed", SLEEP),
            ComponentSpec("overlay", SLEEP),
            ComponentSpec("encoder", SLEEP)]


def stub_entries(budget_s=0.25):
    return entries_from_dicts([
        {"name": "a", "config": "<stub>", "budget_s": budget_s,
         "ledger": "EXHIBITION"},
        {"name": "b", "config": "<stub>", "budget_s": budget_s,
         "ledger": "LEARNED"},
    ])


def journal_events(out_dir):
    return [(r["event"], r) for r in
            RotationJournal(Path(out_dir) / "rotation_journal.jsonl").records()]


def make_rotation(entries, out_dir, components_fn=sleep_components, **kw):
    kw.setdefault("poll_interval", 0.02)
    kw.setdefault("term_grace_s", 2.0)
    return ShowRotation(entries, out_dir, components_fn, **kw)


# ---------------------------------------------------------------------------
# roster
# ---------------------------------------------------------------------------


def test_roster_entry_requires_ledger():
    with pytest.raises(ValueError, match="ledger"):
        entries_from_dicts([{"name": "a", "config": "x", "budget_s": 1}])


def test_roster_rejects_forge_and_invalid_ledgers():
    for bad in ("FORGE", "learned", None):
        with pytest.raises(LedgerError):
            entries_from_dicts(
                [{"name": "a", "config": "x", "ledger": bad}])


def test_roster_yaml_soak_shape_plus_ledger(tmp_path):
    p = tmp_path / "roster.yaml"
    p.write_text(
        "audio_sink: \"null\"\n"
        "games:\n"
        "  - name: smb\n"
        "    config: configs/x.yaml\n"
        "    budget_s: 480\n"
        "    ledger: EXHIBITION\n"
        "    root_state: runs/root.state\n"
        "  - name: tetris_b\n"
        "    config: configs/y.yaml\n"
        "    ledger: LEARNED\n")
    entries = load_show_roster(p)
    assert [e.name for e in entries] == ["smb", "tetris_b"]
    assert entries[0].root_state == "runs/root.state"
    assert entries[1].budget_s == 480.0  # default
    assert [e.ledger for e in entries] == ["EXHIBITION", "LEARNED"]


def test_roster_yaml_duplicate_names_rejected(tmp_path):
    p = tmp_path / "roster.yaml"
    p.write_text(
        "games:\n"
        "  - {name: a, config: x, ledger: EXHIBITION}\n"
        "  - {name: a, config: y, ledger: EXHIBITION}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_show_roster(p)


# ---------------------------------------------------------------------------
# rotation + journal
# ---------------------------------------------------------------------------


def test_rotation_round_robin_and_per_segment_records(tmp_path):
    rot = make_rotation(stub_entries(0.25), tmp_path, max_segments=3)
    summary = rot.run()
    assert summary == {"status": "completed", "segments": 3,
                       "pending_interstitials": 0}
    ends = [r for ev, r in journal_events(tmp_path) if ev == "segment_end"]
    assert [r["game"] for r in ends] == ["a", "b", "a"]
    assert [r["outcome"] for r in ends] == [OUTCOME_BUDGET] * 3
    assert [r["ledger"] for r in ends] == ["EXHIBITION", "LEARNED",
                                           "EXHIBITION"]
    for r in ends:
        assert r["receipt_path"] is None
        assert r["ended_at"] >= r["started_at"]
        assert r["attempts"] == 1


def test_component_death_restarts_segment_not_rotation(tmp_path):
    marker = tmp_path / "died_once"

    def components(entry, seg_dir):
        if entry.name == "a":
            return [ComponentSpec("emulator-feed", die_once(marker)),
                    ComponentSpec("overlay", SLEEP)]
        return sleep_components(entry, seg_dir)

    entries = entries_from_dicts([
        {"name": "a", "config": "<stub>", "budget_s": 1.0,
         "ledger": "EXHIBITION"},
        {"name": "b", "config": "<stub>", "budget_s": 0.2,
         "ledger": "EXHIBITION"},
    ])
    rot = make_rotation(entries, tmp_path, components, max_segments=2)
    summary = rot.run()
    events = journal_events(tmp_path)
    incidents = [r for ev, r in events if ev == "component_incident"]
    assert len(incidents) == 1
    assert incidents[0]["component"] == "emulator-feed"
    assert incidents[0]["returncode"] == 3
    assert incidents[0]["seq"] == 1
    restarts = [r for ev, r in events if ev == "segment_restart"]
    assert len(restarts) == 1 and restarts[0]["attempt"] == 2
    ends = [r for ev, r in events if ev == "segment_end"]
    assert [(r["game"], r["outcome"], r["attempts"]) for r in ends] == [
        ("a", OUTCOME_BUDGET, 2),  # restarted, then held to the slot's end
        ("b", OUTCOME_BUDGET, 1),  # the ROTATION was never restarted
    ]
    assert summary["status"] == "completed"
    starts = [r for ev, r in events if ev == "rotation_start"]
    assert len(starts) == 1  # one rotation lineage, no rotation restart


def test_retry_budget_exhausted_records_crash_and_advances(tmp_path):
    def components(entry, seg_dir):
        if entry.name == "a":
            return [ComponentSpec("emulator-feed", DIE_FAST),
                    ComponentSpec("overlay", SLEEP)]
        return sleep_components(entry, seg_dir)

    entries = entries_from_dicts([
        {"name": "a", "config": "<stub>", "budget_s": 5.0,
         "ledger": "EXHIBITION"},
        {"name": "b", "config": "<stub>", "budget_s": 0.2,
         "ledger": "EXHIBITION"},
    ])
    rot = make_rotation(entries, tmp_path, components,
                        max_segments=2, max_restarts=1)
    summary = rot.run()
    events = journal_events(tmp_path)
    incidents = [r for ev, r in events if ev == "component_incident"]
    assert len(incidents) == 2  # attempts = max_restarts + 1
    assert [ev for ev, _ in events].count("segment_retry_budget_exhausted") == 1
    ends = [r for ev, r in events if ev == "segment_end"]
    assert [(r["game"], r["outcome"]) for r in ends] == [
        ("a", OUTCOME_CRASH),
        ("b", OUTCOME_BUDGET),  # rotation advanced past the crashing segment
    ]
    assert summary["status"] == "completed" and summary["segments"] == 2


def test_launch_failure_records_crash_and_advances(tmp_path):
    """An unlaunchable argv is contained exactly like a component death."""
    def components(entry, seg_dir):
        if entry.name == "a":
            return [ComponentSpec("emulator-feed",
                                  ("/nonexistent/component_binary_xyz", "--go")),
                    ComponentSpec("overlay", SLEEP)]
        return sleep_components(entry, seg_dir)

    entries = entries_from_dicts([
        {"name": "a", "config": "<stub>", "budget_s": 5.0,
         "ledger": "EXHIBITION"},
        {"name": "b", "config": "<stub>", "budget_s": 0.2,
         "ledger": "EXHIBITION"},
    ])
    rot = make_rotation(entries, tmp_path, components,
                        max_segments=2, max_restarts=1)
    summary = rot.run()  # must not raise
    events = journal_events(tmp_path)
    incidents = [r for ev, r in events if ev == "component_incident"]
    assert len(incidents) == 2  # attempts = max_restarts + 1, bounded
    for r in incidents:
        assert r["component"] == "emulator-feed"
        assert r["returncode"] is None
        assert "component_binary_xyz" in r["error"]
    ends = [r for ev, r in events if ev == "segment_end"]
    assert [(r["game"], r["outcome"]) for r in ends] == [
        ("a", OUTCOME_CRASH),
        ("b", OUTCOME_BUDGET),  # rotation advanced past the failing launch
    ]
    assert summary["status"] == "completed" and summary["segments"] == 2


def test_partial_launch_failure_tears_down_started_components(tmp_path):
    """If the 2nd component cannot launch, the already-launched 1st dies."""
    from scripts.show_rotation import ComponentLaunchError, SegmentSupervisor

    journal = RotationJournal(tmp_path / "rotation_journal.jsonl")
    sup = SegmentSupervisor(journal, poll_interval=0.02, term_grace_s=2.0)
    stopped = []
    orig_stop = sup._stop_all

    def recording_stop(procs):
        stopped.extend(procs)
        orig_stop(procs)

    sup._stop_all = recording_stop
    specs = [ComponentSpec("overlay", SLEEP),
             ComponentSpec("encoder", ("/nonexistent/component_binary_xyz",))]
    with pytest.raises(ComponentLaunchError, match="encoder"):
        sup._launch(specs, tmp_path, 1)
    # the started part of the set was passed to teardown and is dead
    assert [s.name for s, _ in stopped] == ["overlay"]
    assert all(p.poll() is not None for _, p in stopped)


def test_components_fn_error_records_crash_and_advances(tmp_path):
    """A components_fn that raises (bad config path) is contained too."""
    def components(entry, seg_dir):
        if entry.name == "a":
            raise RuntimeError("config file missing: /no/such/config.yaml")
        return sleep_components(entry, seg_dir)

    rot = make_rotation(stub_entries(0.2), tmp_path, components,
                        max_segments=2)
    summary = rot.run()  # must not raise
    events = journal_events(tmp_path)
    incidents = [r for ev, r in events if ev == "component_incident"]
    assert len(incidents) == 1
    assert incidents[0]["component"] == "components_fn"
    assert "config file missing" in incidents[0]["error"]
    ends = [r for ev, r in events if ev == "segment_end"]
    assert [(r["game"], r["outcome"]) for r in ends] == [
        ("a", OUTCOME_CRASH),
        ("b", OUTCOME_BUDGET),
    ]
    assert summary["status"] == "completed" and summary["segments"] == 2


def test_wiring_refusal_is_not_contained(tmp_path):
    """The deliberate unwired-CLI refusal still propagates loudly."""
    rot = make_rotation(stub_entries(0.2), tmp_path, _unwired_components,
                        max_segments=1)
    with pytest.raises(ComponentWiringNotDone):
        rot.run()


def test_external_sigkill_of_component_restarts_segment(tmp_path):
    """Kill a live component mid-segment; only the segment restarts."""
    entries = entries_from_dicts([
        {"name": "a", "config": "<stub>", "budget_s": 2.0,
         "ledger": "EXHIBITION"}])
    rot = make_rotation(entries, tmp_path, max_segments=1)
    killed = {}

    def killer():
        comp_file = tmp_path / "segments" / "seg_0001_a" / "components.json"
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if comp_file.exists():
                info = json.loads(comp_file.read_text())
                if info["attempt"] == 1:
                    pid = next(c["pid"] for c in info["components"]
                               if c["name"] == "emulator-feed")
                    time.sleep(0.1)  # let the segment settle mid-flight
                    os.kill(pid, signal.SIGKILL)
                    killed["pid"] = pid
                    return
            time.sleep(0.02)

    th = threading.Thread(target=killer)
    th.start()
    summary = rot.run()
    th.join()
    assert killed, "killer thread never found a component to kill"
    events = journal_events(tmp_path)
    incidents = [r for ev, r in events if ev == "component_incident"]
    assert len(incidents) == 1
    assert incidents[0]["component"] == "emulator-feed"
    assert incidents[0]["returncode"] == -signal.SIGKILL
    ends = [r for ev, r in events if ev == "segment_end"]
    assert [(r["outcome"], r["attempts"]) for r in ends] == [
        (OUTCOME_BUDGET, 2)]
    assert summary["status"] == "completed"


# ---------------------------------------------------------------------------
# interstitial queue
# ---------------------------------------------------------------------------


def clear_a_outcome(entry, seg_dir):
    if entry.name == "a":
        return OUTCOME_CLEAR, "/receipts/sol_a.json"
    return OUTCOME_BUDGET, None


def test_clear_enqueues_interstitial_and_player_dispatches_in_order(tmp_path):
    played = []
    rot = make_rotation(
        stub_entries(0.2), tmp_path, max_segments=2,
        outcome_fn=clear_a_outcome, interstitial_player=played.append)
    rot.run()
    names = [ev for ev, _ in journal_events(tmp_path)]
    # CLEAR -> enqueue journaled BEFORE segment 1's end record (durable
    # across a crash in the window), dispatched at the boundary BEFORE
    # segment 2 starts
    first_end = names.index("segment_end")
    assert names.index("interstitial_enqueued") < first_end
    assert (first_end
            < names.index("interstitial_start")
            < names.index("interstitial_end")
            < len(names) - 1 - names[::-1].index("segment_start"))
    assert len(played) == 1
    assert played[0]["kind"] == "master_replay"
    assert played[0]["game"] == "a"
    assert played[0]["receipt_path"] == "/receipts/sol_a.json"
    assert played[0]["id"] == "iq_0001"


def test_without_player_queue_persists_not_pretends(tmp_path):
    rot = make_rotation(stub_entries(0.2), tmp_path, max_segments=2,
                        outcome_fn=clear_a_outcome)  # no player wired
    summary = rot.run()
    names = [ev for ev, _ in journal_events(tmp_path)]
    assert "interstitial_enqueued" in names
    assert "interstitial_start" not in names  # no player: nothing dispatched
    assert summary["pending_interstitials"] == 1
    state = RotationJournal.replay(
        Path(tmp_path) / "rotation_journal.jsonl")
    assert [q["id"] for q in state.queue] == ["iq_0001"]


def _journal_clear_segment(journal, *, enqueue=True, end=True):
    """Append one CLEAR segment lifecycle in production order."""
    journal.append("rotation_start", roster=[])
    journal.append("segment_start", seq=1, roster_index=0, game="a")
    if enqueue:
        journal.append("interstitial_enqueued", id="iq_0001",
                       kind="master_replay", game="a",
                       receipt_path="/receipts/sol_a.json", enqueued_at=1.0)
    if end:
        journal.append("segment_end", seq=1, roster_index=0, game="a",
                       outcome="CLEAR", receipt_path="/receipts/sol_a.json")


def test_replay_requeues_interstitial_started_but_not_ended(tmp_path):
    """A crash between interstitial_start and _end must not drop the item."""
    j = RotationJournal(tmp_path / "rotation_journal.jsonl")
    _journal_clear_segment(j)
    j.append("interstitial_start", id="iq_0001", game="a",
             receipt_path="/receipts/sol_a.json")
    state = RotationJournal.replay(j.path)
    assert [q["id"] for q in state.queue] == ["iq_0001"]  # re-dispatched


def test_replay_drops_interstitial_only_after_end_record(tmp_path):
    j = RotationJournal(tmp_path / "rotation_journal.jsonl")
    _journal_clear_segment(j)
    j.append("interstitial_start", id="iq_0001", game="a",
             receipt_path="/receipts/sol_a.json")
    j.append("interstitial_end", id="iq_0001")
    state = RotationJournal.replay(j.path)
    assert state.queue == []


def test_enqueue_survives_crash_before_segment_end(tmp_path):
    """The enqueue is journaled before segment_end, so this window holds."""
    j = RotationJournal(tmp_path / "rotation_journal.jsonl")
    _journal_clear_segment(j, end=False)  # crash before segment_end
    state = RotationJournal.replay(j.path)
    assert state.interrupted is not None  # segment restarts on resume
    assert [q["id"] for q in state.queue] == ["iq_0001"]  # item not lost


def test_replay_skips_journal_records_missing_fields(tmp_path):
    """Valid-JSON lines missing required keys are foreign: skipped."""
    jp = tmp_path / "rotation_journal.jsonl"
    jp.write_text(
        '{"t": 1.0, "event": "rotation_start", "roster": []}\n'
        '{"t": 2.0, "event": "interstitial_enqueued"}\n'   # no "id"
        '{"t": 3.0, "event": "interstitial_end"}\n'        # no "id"
        '[1, 2, 3]\n'                                      # valid JSON, not a record
        '"loose string"\n')
    state = RotationJournal.replay(jp)  # must not raise
    assert state.started is True
    assert state.queue == []


# ---------------------------------------------------------------------------
# journal writer exclusion
# ---------------------------------------------------------------------------


def test_second_writer_on_held_journal_refuses_loudly(tmp_path):
    lock_path = tmp_path / "rotation.lock"
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rot = make_rotation(stub_entries(0.2), tmp_path, max_segments=1)
        with pytest.raises(RotationLockError, match="held"):
            rot.run()
        # the refused writer journaled nothing
        assert not (tmp_path / "rotation_journal.jsonl").exists()


def test_lock_released_after_run_allows_sequential_runs(tmp_path):
    rot = make_rotation(stub_entries(0.2), tmp_path, max_segments=1)
    assert rot.run()["segments"] == 1
    rot2 = make_rotation(stub_entries(0.2), tmp_path, max_segments=2)
    summary = rot2.run()  # resume path; lock from run 1 was released
    assert summary["status"] == "completed" and summary["segments"] == 2


# ---------------------------------------------------------------------------
# kill / resume (the journal is the state)
# ---------------------------------------------------------------------------

_DRIVER = """
import sys
sys.path.insert(0, {scripts_dir!r})
from show_rotation import (ComponentSpec, ShowRotation, entries_from_dicts)

SLEEP = (sys.executable, "-c", "import time; time.sleep(3600)")

def components(entry, seg_dir):
    return [ComponentSpec("emulator-feed", SLEEP),
            ComponentSpec("encoder", SLEEP)]

def outcome(entry, seg_dir):
    if entry.name == "a":
        return "CLEAR", "/receipts/sol_a.json"
    return "BUDGET", None

entries = entries_from_dicts([
    {{"name": "a", "config": "<stub>", "budget_s": 0.15,
      "ledger": "EXHIBITION"}},
    {{"name": "b", "config": "<stub>", "budget_s": 3600,
      "ledger": "LEARNED"}},
])
rot = ShowRotation(entries, {out_dir!r}, components, outcome_fn=outcome,
                   max_segments=2, poll_interval=0.02, term_grace_s=2.0)
rot.run()
"""


def _wait_for(pred, timeout=15.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


def test_sigkill_and_resume_restarts_interrupted_segment(tmp_path):
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    out_dir = str(tmp_path / "rot")
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER.format(scripts_dir=scripts_dir,
                                     out_dir=out_dir))
    journal = Path(out_dir) / "rotation_journal.jsonl"

    def seg2_started():
        if not journal.exists():
            return False
        return any(r.get("event") == "segment_start" and r.get("seq") == 2
                   for r in RotationJournal(journal).records())

    proc = subprocess.Popen([sys.executable, str(driver)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT)
    orphans = []
    try:
        assert _wait_for(seg2_started), "driver never reached segment 2"
        comp_file = Path(out_dir) / "segments" / "seg_0002_b" / "components.json"
        assert _wait_for(comp_file.exists), "segment 2 components never spawned"
        orphans = [c["pid"] for c in
                   json.loads(comp_file.read_text())["components"]]
        os.kill(proc.pid, signal.SIGKILL)  # hard crash, no cleanup
        proc.wait(timeout=10)

        state = RotationJournal.replay(journal)
        assert state.interrupted is not None
        assert state.interrupted["game"] == "b"
        assert state.next_index == 1        # resume RESTARTS the interrupted
        assert state.seg_count == 1         # entry, it does not skip it
        assert [q["id"] for q in state.queue] == ["iq_0001"]  # queue survived

        entries = entries_from_dicts([
            {"name": "a", "config": "<stub>", "budget_s": 0.15,
             "ledger": "EXHIBITION"},
            {"name": "b", "config": "<stub>", "budget_s": 0.3,
             "ledger": "LEARNED"},
        ])
        rot = make_rotation(entries, out_dir, max_segments=2)
        summary = rot.run()
    finally:
        if proc.poll() is None:
            proc.kill()
        for pid in orphans:  # components orphaned by the SIGKILL
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert summary["status"] == "completed"
    assert summary["segments"] == 2
    assert summary["pending_interstitials"] == 1  # still no player wired
    events = journal_events(out_dir)
    names = [ev for ev, _ in events]
    assert names.count("rotation_start") == 1   # one lineage - the rotation
    assert names.count("rotation_resume") == 1  # itself was never restarted
    resumes = [r for ev, r in events if ev == "rotation_resume"]
    assert resumes[0]["interrupted"] == "b"
    assert resumes[0]["pending_interstitials"] == 1
    seg2_ends = [r for ev, r in events
                 if ev == "segment_end" and r["seq"] == 2]
    assert len(seg2_ends) == 1 and seg2_ends[0]["game"] == "b"


def test_journal_replay_tolerates_torn_tail(tmp_path):
    rot = make_rotation(stub_entries(0.2), tmp_path, max_segments=1)
    rot.run()
    journal = Path(tmp_path) / "rotation_journal.jsonl"
    with journal.open("a") as fh:
        fh.write('{"t": 1786800000.0, "event": "segme')  # torn write
    state = RotationJournal.replay(journal)
    assert state.seg_count == 1 and state.interrupted is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_unwired_components_refuse_loudly():
    entries = entries_from_dicts(
        [{"name": "a", "config": "x", "ledger": "EXHIBITION"}])
    with pytest.raises(ComponentWiringNotDone, match="Refusing to run"):
        _unwired_components(entries[0], Path("/tmp"))


def test_cli_selfcheck_runs_stub_rotation(tmp_path, capsys):
    rc = main(["--selfcheck", "--out", str(tmp_path / "sc")])
    assert rc == 0
    assert "selfcheck: OK" in capsys.readouterr().out


# --- ledger labels supplied alongside a byte-stable roster ----------------
# The frozen soak roster's sha256 is recorded in every soak manifest and
# checked at adjudication, so the show must be able to play it WITHOUT
# editing it. Tier resolution: inline key first, then the mapping, then
# an error. Never a default.


def _soak_shaped_games():
    """Roster entries shaped like the frozen soak roster: no ledger keys."""
    return [{"name": "smb", "config": "configs/a.yaml", "budget_s": 1},
            {"name": "castlevania", "config": "configs/b.yaml", "budget_s": 1},
            {"name": "metroid", "config": "configs/c.yaml", "budget_s": 1}]


def test_labels_mapping_labels_a_roster_that_has_no_ledger_keys():
    entries = entries_from_dicts(
        _soak_shaped_games(),
        labels={"smb": "EXHIBITION", "castlevania": "EXHIBITION",
                "metroid": "EXHIBITION"})
    assert [e.name for e in entries] == ["smb", "castlevania", "metroid"]
    assert all(e.ledger == "EXHIBITION" for e in entries)


def test_labels_mapping_missing_one_game_raises_and_names_it():
    with pytest.raises(ValueError, match="metroid"):
        entries_from_dicts(
            _soak_shaped_games(),
            labels={"smb": "EXHIBITION", "castlevania": "EXHIBITION"})


def test_inline_ledger_beats_the_labels_mapping():
    games = _soak_shaped_games()
    games[0]["ledger"] = "LEARNED"
    entries = entries_from_dicts(
        games, labels={"smb": "EXHIBITION", "castlevania": "EXHIBITION",
                       "metroid": "EXHIBITION"})
    assert entries[0].ledger == "LEARNED"
    assert entries[1].ledger == "EXHIBITION"


def test_inline_null_ledger_is_a_typo_not_a_lookup_request():
    games = _soak_shaped_games()
    games[0]["ledger"] = None
    with pytest.raises(LedgerError):
        entries_from_dicts(games, labels={"smb": "EXHIBITION",
                                          "castlevania": "EXHIBITION",
                                          "metroid": "EXHIBITION"})


def test_no_input_path_can_produce_an_unlabeled_segment():
    for labels in (None, {}, {"smb": "EXHIBITION"}):
        with pytest.raises((ValueError, LedgerError)):
            entries_from_dicts(_soak_shaped_games(), labels=labels)


def test_labels_file_round_trips_and_validates_every_value(tmp_path):
    p = tmp_path / "labels.yaml"
    p.write_text("smb: EXHIBITION\ncastlevania: EXHIBITION\nmetroid: EXHIBITION\n")
    assert load_ledger_labels(p) == {"smb": "EXHIBITION",
                                    "castlevania": "EXHIBITION",
                                    "metroid": "EXHIBITION"}
    nested = tmp_path / "nested.yaml"
    nested.write_text("labels:\n  smb: LEARNED\n")
    assert load_ledger_labels(nested) == {"smb": "LEARNED"}


def test_labels_file_rejects_forge_and_junk(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("smb: FORGE\n")
    with pytest.raises(ValueError, match="smb"):
        load_ledger_labels(bad)
    empty = tmp_path / "empty.yaml"
    empty.write_text("{}\n")
    with pytest.raises(ValueError, match="non-empty"):
        load_ledger_labels(empty)


def test_load_show_roster_accepts_labels(tmp_path):
    r = tmp_path / "roster.yaml"
    r.write_text(
        "games:\n"
        "  - {name: smb, config: configs/a.yaml, budget_s: 1}\n"
        "  - {name: castlevania, config: configs/b.yaml, budget_s: 1}\n")
    entries = load_show_roster(
        r, labels={"smb": "EXHIBITION", "castlevania": "EXHIBITION"})
    assert [e.ledger for e in entries] == ["EXHIBITION", "EXHIBITION"]
    with pytest.raises(ValueError, match="castlevania"):
        load_show_roster(r, labels={"smb": "EXHIBITION"})
