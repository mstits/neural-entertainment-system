"""Corpus gate + extraction-plan tests for scripts/extract_detector_corpus.py.

The gate's job: make a flattering detector score impossible to obtain by
corpus omission or label editing. These tests prove the gate logic on
synthetic fixtures; the real corpus check at the bottom runs only once
the corpus has actually been extracted (that needs emulator replay and
is deliberately not runnable here).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.extract_detector_corpus import (
    DEATH_NONCLEAR,
    FALSE_CLEAR_COMBAT_BLIP,
    FALSE_CLEAR_STATE_ARTIFACT,
    LABEL_CLASSES,
    ROOM_TRANSITION_NONCLEAR,
    ROOM_TRANSITION_TRUE_CLEAR,
    SCHEMA_VERSION,
    TRUE_CLEAR,
    IntegrationPointNotWired,
    ReplayDensifier,
    build_plan,
    check_corpus_gate,
    classify_event,
    freeze_manifest,
    parse_solver_log,
    validate_manifest,
)

REPO = Path(__file__).resolve().parent.parent
REAL_CORPUS = REPO / "tests" / "detector_corpus"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def make_window(i, game, label):
    return {
        "id": f"w_{game}_{label.lower()}_{i:04d}",
        "game": game,
        "label": label,
        "source_run": f"runs/detector_gate_20260810/{game}",
        "source_log": f"runs/detector_gate_20260810/{game}.log",
        "source_log_line": 10 + i,
        "event_json": {"ok": False, "verdict": "no_clear"},
        "replay_cmd": f"python scripts/extract_detector_corpus.py "
                      f"--extract  # window {i}",
        "rationale": "fixture",
        "window_blob": None,
        "sha256": None,
    }


def full_manifest():
    """A manifest satisfying every class and mandatory member."""
    windows = [
        make_window(0, "smb", TRUE_CLEAR),
        make_window(1, "double_dragon", FALSE_CLEAR_COMBAT_BLIP),
        make_window(2, "double_dragon", FALSE_CLEAR_STATE_ARTIFACT),
        make_window(3, "kirby", ROOM_TRANSITION_NONCLEAR),
        make_window(4, "kirby", ROOM_TRANSITION_TRUE_CLEAR),
        make_window(5, "gradius", DEATH_NONCLEAR),
    ]
    return {"schema_version": SCHEMA_VERSION, "windows": windows}


def freeze_into(tmp_path, manifest, name="corpus"):
    out = tmp_path / name
    freeze_manifest(manifest, out)
    return out


# ---------------------------------------------------------------------------
# schema + freeze
# ---------------------------------------------------------------------------

def test_validate_manifest_accepts_full_fixture():
    assert validate_manifest(full_manifest()) == []


def test_validate_manifest_rejects_missing_fields_and_bad_labels():
    m = full_manifest()
    del m["windows"][0]["source_log_line"]
    m["windows"][1]["label"] = "PROBABLY_FINE"
    problems = validate_manifest(m)
    assert any("source_log_line" in p for p in problems)
    assert any("PROBABLY_FINE" in p for p in problems)


def test_validate_manifest_rejects_duplicate_ids():
    m = full_manifest()
    m["windows"][1]["id"] = m["windows"][0]["id"]
    assert any("duplicate" in p for p in validate_manifest(m))


def test_freeze_writes_sidecar_and_refuses_overwrite(tmp_path):
    out = freeze_into(tmp_path, full_manifest())
    assert (out / "windows.json").exists()
    assert (out / "windows.json.sha256").exists()
    frozen = json.loads((out / "windows.json").read_text())
    assert frozen["frozen_at"]
    with pytest.raises(FileExistsError, match="frozen at creation"):
        freeze_manifest(full_manifest(), out)


def test_freeze_refuses_invalid_manifest(tmp_path):
    m = full_manifest()
    m["windows"] = []
    with pytest.raises(ValueError, match="invalid manifest"):
        freeze_manifest(m, tmp_path / "bad")


def test_freeze_drops_write_bits(tmp_path):
    out = freeze_into(tmp_path, full_manifest())
    for name in ("windows.json", "windows.json.sha256"):
        mode = (out / name).stat().st_mode & 0o777
        assert mode == 0o444, f"{name} mode {oct(mode)} still writable"
    with pytest.raises(PermissionError):
        (out / "windows.json").write_text("tampered")


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------

def test_gate_passes_on_complete_frozen_corpus(tmp_path):
    out = freeze_into(tmp_path, full_manifest())
    assert check_corpus_gate(out) == []


@pytest.mark.parametrize("dropped", list(LABEL_CLASSES))
def test_gate_fails_when_any_label_class_is_missing(tmp_path, dropped):
    m = full_manifest()
    m["windows"] = [w for w in m["windows"] if w["label"] != dropped]
    out = freeze_into(tmp_path, m, name=f"drop_{dropped}")
    problems = check_corpus_gate(out)
    assert any(dropped in p for p in problems), (
        f"gate must name the missing class {dropped}")


def test_gate_fails_without_mandatory_double_dragon_case(tmp_path):
    """100% by omission must be unreachable: swap DD's combat-blip
    window for another game carrying the same label."""
    m = full_manifest()
    for w in m["windows"]:
        if w["game"] == "double_dragon" and w["label"] == FALSE_CLEAR_COMBAT_BLIP:
            w["game"] = "some_other_brawler"
    out = freeze_into(tmp_path, m)
    problems = check_corpus_gate(out)
    assert any("double_dragon" in p and "mandatory" in p for p in problems)


def test_gate_fails_without_mandatory_kirby_case(tmp_path):
    m = full_manifest()
    for w in m["windows"]:
        if w["game"] == "kirby":
            w["game"] = "some_other_room_game"
    out = freeze_into(tmp_path, m)
    problems = check_corpus_gate(out)
    assert any("kirby" in p and "mandatory" in p for p in problems)


def test_gate_detects_post_freeze_label_edit(tmp_path):
    out = freeze_into(tmp_path, full_manifest())
    mp = out / "windows.json"
    mp.chmod(0o644)  # attacker restores write bits; the gate must still catch
    frozen = json.loads(mp.read_text())
    frozen["windows"][1]["label"] = TRUE_CLEAR  # flip a false clear
    mp.write_text(json.dumps(frozen, sort_keys=True, indent=1))
    problems = check_corpus_gate(out)
    assert any("edited after freezing" in p for p in problems)


def test_gate_requires_freeze_receipt(tmp_path):
    out = freeze_into(tmp_path, full_manifest())
    (out / "windows.json.sha256").unlink()
    problems = check_corpus_gate(out)
    assert any("freeze receipt" in p for p in problems)


def test_gate_on_empty_dir_reports_no_manifest(tmp_path):
    problems = check_corpus_gate(tmp_path)
    assert problems and "no frozen manifest" in problems[0]


# ---------------------------------------------------------------------------
# solver-log parsing (formats copied verbatim from banked logs)
# ---------------------------------------------------------------------------

FIXTURE_LOG = """\
[go_explore_solve] *** CLEAR REJECTED (replay verification) *** root=entrance 21 actions did NOT reproduce: {"ok": false, "verdict": "no_clear", "at": null, "n_actions": 21, "margin": 20, "elapsed_s": 0.164} - NOTHING banked.
[go_explore_solve] CLEAR REJECTED {"ok": false, "verdict": "no_clear", "at": null, "n_actions": 21, "margin": 20, "elapsed_s": 0.164}
[go_explore_solve] counterfactual probe {"ok": false, "verdict": "state_artifact", "agree": 0, "k": 8, "agreement": 0.0, "reason": "root_pivot"}
[go_explore_solve] counterfactual probe {"ok": true, "verdict": "commits", "agree": 7, "k": 8, "agreement": 0.875}
[go_explore_solve] done: {"cells": 677}, 1 solutions -> runs/x
"""


def test_parse_solver_log_extracts_machine_lines_only():
    events = parse_solver_log(FIXTURE_LOG)
    assert [e["kind"] for e in events] == [
        "replay_rejected", "counterfactual", "counterfactual"]
    assert events[0]["line_no"] == 2  # narration line 1 is ignored
    assert events[0]["json"]["n_actions"] == 21
    assert events[1]["json"]["verdict"] == "state_artifact"
    assert events[2]["json"]["agreement"] == 0.875


def test_classify_event_labels():
    events = parse_solver_log(FIXTURE_LOG)
    assert classify_event(events[0], "double_dragon") == FALSE_CLEAR_COMBAT_BLIP
    assert classify_event(events[0], "kirby") is None, (
        "replay-rejection outside the brawler must not borrow the "
        "combat-blip label")
    assert classify_event(events[1], "double_dragon") == FALSE_CLEAR_STATE_ARTIFACT
    assert classify_event(events[2], "double_dragon") == TRUE_CLEAR


def test_build_plan_from_fixture_tree(tmp_path):
    root = tmp_path / "runs"
    (root / "detector_gate_20260810").mkdir(parents=True)
    (root / "detector_gate_20260810" / "double_dragon.log").write_text(
        FIXTURE_LOG)
    (root / "detector_gate_20260810" / "kirby").mkdir()
    sources = {
        "double_dragon": {"logs": ["detector_gate_20260810/double_dragon.log"]},
        "kirby": {
            "logs": ["detector_gate_20260810/missing_kirby.log"],
            "trace_windows": [
                {"label": ROOM_TRANSITION_TRUE_CLEAR,
                 "source_run": "detector_gate_20260810/kirby",
                 "rationale": "fixture"},
            ],
        },
    }
    plan = build_plan(root, sources)
    labels = [c["label"] for c in plan["candidates"]]
    assert labels.count(FALSE_CLEAR_COMBAT_BLIP) == 1
    assert labels.count(FALSE_CLEAR_STATE_ARTIFACT) == 1
    assert labels.count(TRUE_CLEAR) == 1
    # provenance is carried per candidate
    dd = plan["candidates"][0]
    assert dd["source_log_line"] == 2
    assert dd["event_json"]["verdict"] == "no_clear"
    # trace windows queue for replay; missing logs are reported, not skipped
    assert len(plan["pending_replay"]) == 1
    assert plan["pending_replay"][0]["requires_replay"] is True
    assert any("missing_kirby" in m for m in plan["missing_sources"])


# ---------------------------------------------------------------------------
# emulator integration point fails loudly
# ---------------------------------------------------------------------------

def test_replay_densifier_is_not_wired(tmp_path):
    with pytest.raises(IntegrationPointNotWired, match="not wired"):
        ReplayDensifier().densify({"source_run": "x"}, tmp_path / "w.npz")


# ---------------------------------------------------------------------------
# the real corpus (only once extracted - needs a compute window)
# ---------------------------------------------------------------------------

def test_real_corpus_gate_if_extracted():
    if not (REAL_CORPUS / "windows.json").exists():
        pytest.skip(
            "corpus not extracted yet (extraction replays banked tapes "
            "and needs the emulator); gate logic is proven on fixtures "
            "above and this test arms itself the moment windows.json "
            "lands in tests/detector_corpus/")
    problems = check_corpus_gate(REAL_CORPUS)
    assert problems == [], f"real corpus fails its gate: {problems}"
