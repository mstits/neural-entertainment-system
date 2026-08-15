"""Unit tests for scripts/soak_harness.py — all backends stubbed.

No emulator is touched anywhere in this file: the point is to prove the
rotation, receipt-trail, intervention-log, and UNSCORABLE plumbing
before any real segment runner exists. The real integration point
(UnwiredBackend) is tested for exactly one behavior: refusing loudly.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.soak_harness import (
    NULL_AUDIO,
    OUTCOME_BUDGET,
    OUTCOME_CLEAR,
    OUTCOME_CRASH,
    OUTCOME_STALL,
    OUTCOME_UNSCORABLE,
    IntegrationPointNotWired,
    Roster,
    RosterEntry,
    SegmentBackend,
    SegmentResult,
    SelfCheckStubBackend,
    SoakHarness,
    UnwiredBackend,
    load_roster,
    verify_receipt_trail,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class ScriptedBackend(SegmentBackend):
    """Returns a scripted sequence of results; records call order."""

    scoreable = False

    def __init__(self, script):
        self.script = list(script)
        self.calls = []  # entry names in order

    def preflight(self):
        return None

    def run_segment(self, entry, seg_dir):
        self.calls.append(entry.name)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make_roster(tmp_path, names=("alpha", "beta", "gamma")):
    entries = []
    for n in names:
        cfg = tmp_path / f"{n}.yaml"
        cfg.write_text(f"# profile stub for {n}\n")
        entries.append(RosterEntry(name=n, config=str(cfg), budget_s=1.0))
    return Roster(
        path=tmp_path / "roster.yaml",
        sha256="f" * 64,
        audio_sink=NULL_AUDIO,
        entries=tuple(entries),
    )


def run_harness(tmp_path, backend, n_segments, roster=None):
    roster = roster or make_roster(tmp_path)
    out = tmp_path / "soak_out"
    h = SoakHarness(
        roster, out, backend, duration_s=10_000.0, max_segments=n_segments
    )
    summary = h.run()
    return h, out, summary


def read_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines()]


# ---------------------------------------------------------------------------
# rotation advance
# ---------------------------------------------------------------------------


def test_rotation_round_robin_and_advance_on_all_outcomes(tmp_path):
    """Rotation advances on clear, stall, and budget alike — 7 segments
    over a 3-game roster must visit games in strict round-robin order."""
    script = [
        SegmentResult(OUTCOME_CLEAR),
        SegmentResult(OUTCOME_STALL),
        SegmentResult(OUTCOME_BUDGET),
        SegmentResult(OUTCOME_STALL),
        SegmentResult(OUTCOME_CLEAR),
        SegmentResult(OUTCOME_BUDGET),
        SegmentResult(OUTCOME_STALL),
    ]
    backend = ScriptedBackend(script)
    _, out, summary = run_harness(tmp_path, backend, n_segments=7)
    assert backend.calls == [
        "alpha", "beta", "gamma", "alpha", "beta", "gamma", "alpha"
    ]
    assert summary["segments"] == 7
    assert summary["outcomes"][OUTCOME_CLEAR] == 2
    assert summary["outcomes"][OUTCOME_STALL] == 3
    assert summary["outcomes"][OUTCOME_BUDGET] == 2
    assert summary["interventions"] == 0
    assert summary["status"] == "completed"


def test_duration_budget_stops_rotation(tmp_path):
    """A fake clock advancing 100s per look must stop a 250s soak after
    the segments that fit, not run forever."""
    ticks = iter(range(0, 100_000, 100))
    roster = make_roster(tmp_path)
    backend = ScriptedBackend([SegmentResult(OUTCOME_BUDGET)] * 50)
    out = tmp_path / "soak_out"
    h = SoakHarness(roster, out, backend, duration_s=250.0,
                    clock=lambda: float(next(ticks)))
    summary = h.run()
    assert 0 < summary["segments"] < 50
    assert summary["status"] == "completed"


# ---------------------------------------------------------------------------
# receipt trail
# ---------------------------------------------------------------------------


def test_receipt_emission_fields_and_chain(tmp_path):
    backend = ScriptedBackend([SegmentResult(OUTCOME_CLEAR),
                               SegmentResult(OUTCOME_STALL),
                               SegmentResult(OUTCOME_BUDGET)])
    _, out, _ = run_harness(tmp_path, backend, n_segments=3)
    seg_dirs = sorted((out / "segments").iterdir())
    assert [d.name for d in seg_dirs] == [
        "seg_0001_alpha", "seg_0002_beta", "seg_0003_gamma"
    ]
    for d in seg_dirs:
        receipt = json.loads((d / "receipt.json").read_text())
        for key in ("kind", "segment_index", "name", "config",
                    "config_sha256", "outcome", "backend",
                    "backend_scoreable", "started_at", "ended_at",
                    "prev_sha256", "receipt_sha256"):
            assert key in receipt, f"{d.name} missing {key}"
        assert receipt["kind"] == "segment_receipt"
        assert receipt["config_sha256"], "config hash must be recorded"
        assert receipt["backend_scoreable"] is False
    assert verify_receipt_trail(out) == []


def test_receipt_trail_detects_tampering(tmp_path):
    backend = ScriptedBackend([SegmentResult(OUTCOME_CLEAR)] * 3)
    _, out, _ = run_harness(tmp_path, backend, n_segments=3)
    rp = out / "segments" / "seg_0002_beta" / "receipt.json"
    receipt = json.loads(rp.read_text())
    receipt["outcome"] = OUTCOME_STALL  # falsify one outcome
    rp.write_text(json.dumps(receipt, sort_keys=True, indent=1))
    problems = verify_receipt_trail(out)
    assert problems, "edited receipt must break the trail"
    assert any("seg_0002_beta" in p for p in problems)


def test_receipt_trail_detects_deleted_receipt(tmp_path):
    backend = ScriptedBackend([SegmentResult(OUTCOME_CLEAR)] * 3)
    _, out, _ = run_harness(tmp_path, backend, n_segments=3)
    (out / "segments" / "seg_0002_beta" / "receipt.json").unlink()
    problems = verify_receipt_trail(out)
    assert any("seg_0002_beta" in p for p in problems)


# ---------------------------------------------------------------------------
# intervention log
# ---------------------------------------------------------------------------


def test_segment_crash_logs_intervention_with_bundle_and_continues(tmp_path):
    backend = ScriptedBackend([
        SegmentResult(OUTCOME_CLEAR),
        RuntimeError("worker pool wedged"),
        SegmentResult(OUTCOME_STALL),
    ])
    _, out, summary = run_harness(tmp_path, backend, n_segments=3)
    # rotation continued past the crash
    assert backend.calls == ["alpha", "beta", "gamma"]
    assert summary["outcomes"][OUTCOME_CRASH] == 1
    assert summary["interventions"] == 1
    assert summary["passed_zero_interventions"] is False
    recs = read_jsonl(out / "interventions.jsonl")
    assert len(recs) == 1
    rec = recs[0]
    assert rec["counted_as"] == "failure"
    assert "worker pool wedged" in rec["reason"]
    bundle = Path(rec["bundle"])
    assert bundle.is_dir()
    context = json.loads((bundle / "context.json").read_text())
    assert "worker pool wedged" in context["traceback"]
    assert context["segment"]["name"] == "beta"
    # the crash still produced a receipt, chain intact
    assert verify_receipt_trail(out) == []
    crash_receipt = json.loads(
        (out / "segments" / "seg_0002_beta" / "receipt.json").read_text())
    assert crash_receipt["outcome"] == OUTCOME_CRASH


def test_zero_intervention_summary_flag(tmp_path):
    backend = ScriptedBackend([SegmentResult(OUTCOME_STALL)] * 2)
    _, _, summary = run_harness(tmp_path, backend, n_segments=2)
    assert summary["interventions"] == 0
    assert summary["passed_zero_interventions"] is True


# ---------------------------------------------------------------------------
# UNSCORABLE queue
# ---------------------------------------------------------------------------


def test_unscorable_segment_is_queued_not_counted(tmp_path):
    backend = ScriptedBackend([
        SegmentResult(OUTCOME_UNSCORABLE,
                      detail={"why": "ambiguous terminal event"}),
        SegmentResult(OUTCOME_CLEAR),
    ])
    _, out, summary = run_harness(tmp_path, backend, n_segments=2)
    q = read_jsonl(out / "unscorable.jsonl")
    assert len(q) == 1
    assert q[0]["disposition"] == "queued_for_adjudication_not_counted"
    assert q[0]["segment"]["name"] == "alpha"
    assert summary["unscorable"] == 1
    # the ambiguous segment is not a clear and not silently dropped
    assert summary["outcomes"][OUTCOME_UNSCORABLE] == 1
    assert summary["outcomes"][OUTCOME_CLEAR] == 1


def test_unscorable_events_within_scored_segment_are_queued(tmp_path):
    backend = ScriptedBackend([
        SegmentResult(OUTCOME_CLEAR,
                      unscorable_events=[{"frame": 1234,
                                          "why": "detector/verifier split"}]),
    ])
    _, out, summary = run_harness(tmp_path, backend, n_segments=1)
    q = read_jsonl(out / "unscorable.jsonl")
    assert len(q) == 1
    assert q[0]["event"]["frame"] == 1234
    assert summary["unscorable"] == 1


# ---------------------------------------------------------------------------
# integration points fail loudly
# ---------------------------------------------------------------------------


def test_unwired_backend_refuses_at_preflight(tmp_path):
    roster = make_roster(tmp_path)
    h = SoakHarness(roster, tmp_path / "out", UnwiredBackend(),
                    duration_s=1.0)
    with pytest.raises(IntegrationPointNotWired, match="not wired"):
        h.run()
    # refusal happens before anything is written
    assert not (tmp_path / "out").exists()


def test_unwired_backend_refuses_run_segment(tmp_path):
    with pytest.raises(IntegrationPointNotWired):
        UnwiredBackend().run_segment(
            RosterEntry("x", "configs/none.yaml", 1.0), tmp_path)


def test_unknown_outcome_from_backend_is_contained_as_crash(tmp_path):
    backend = ScriptedBackend([SegmentResult("TOTALLY_FINE")])
    _, out, summary = run_harness(tmp_path, backend, n_segments=1)
    assert summary["outcomes"][OUTCOME_CRASH] == 1
    assert summary["interventions"] == 1


# ---------------------------------------------------------------------------
# audio + roster guards
# ---------------------------------------------------------------------------


def test_non_null_audio_sink_refused_at_harness_level(tmp_path):
    roster = make_roster(tmp_path)
    loud = Roster(path=roster.path, sha256=roster.sha256,
                  audio_sink="coreaudio", entries=roster.entries)
    h = SoakHarness(loud, tmp_path / "out", SelfCheckStubBackend(),
                    duration_s=1.0, max_segments=1)
    with pytest.raises(SystemExit, match="null"):
        h.run()


def test_load_roster_valid(tmp_path):
    cfg_a = tmp_path / "a.yaml"
    cfg_a.write_text("x: 1\n")
    roster_p = tmp_path / "roster.yaml"
    roster_p.write_text(
        "audio_sink: 'null'\n"
        "games:\n"
        f"  - {{name: a, config: {cfg_a}, budget_s: 120}}\n"
    )
    roster = load_roster(roster_p)
    assert roster.audio_sink == NULL_AUDIO
    assert len(roster.entries) == 1
    assert roster.entries[0].budget_s == 120.0
    assert len(roster.sha256) == 64


@pytest.mark.parametrize(
    "body,err",
    [
        ("games: []\n", ValueError),
        ("games:\n  - {name: a}\n", ValueError),
        ("just_a_string\n", ValueError),
    ],
)
def test_load_roster_rejects_malformed(tmp_path, body, err):
    p = tmp_path / "roster.yaml"
    p.write_text(body)
    with pytest.raises(err):
        load_roster(p)


def test_load_roster_rejects_duplicate_names_and_missing_config(tmp_path):
    cfg = tmp_path / "a.yaml"
    cfg.write_text("x: 1\n")
    p = tmp_path / "roster.yaml"
    p.write_text(
        "games:\n"
        f"  - {{name: a, config: {cfg}}}\n"
        f"  - {{name: a, config: {cfg}}}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_roster(p)
    p.write_text("games:\n  - {name: b, config: /nonexistent/b.yaml}\n")
    with pytest.raises(FileNotFoundError):
        load_roster(p)


# ---------------------------------------------------------------------------
# selfcheck stub is honestly labeled
# ---------------------------------------------------------------------------


def test_selfcheck_receipts_marked_non_scoreable(tmp_path):
    roster = make_roster(tmp_path, names=("s1", "s2"))
    out = tmp_path / "out"
    h = SoakHarness(roster, out, SelfCheckStubBackend(), duration_s=100.0,
                    max_segments=2, selfcheck=True)
    summary = h.run()
    assert summary["selfcheck"] is True
    assert summary["scoreable_backend"] is False
    manifest = json.loads((out / "soak_manifest.json").read_text())
    assert manifest["selfcheck"] is True
    assert manifest["backend"] == "SelfCheckStubBackend"
    assert manifest["backend_scoreable"] is False
    for d in (out / "segments").iterdir():
        receipt = json.loads((d / "receipt.json").read_text())
        assert receipt["backend"] == "SelfCheckStubBackend"
        assert receipt["backend_scoreable"] is False
