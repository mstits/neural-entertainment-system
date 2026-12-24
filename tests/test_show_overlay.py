"""Tests for scripts/show_overlay.py - the overlay state builder.

All stub: no emulator, no rendering, no network. Properties covered: a
state without a valid segment label cannot be built, FORGE is refused
as a segment label, banned vocabulary cannot enter overlay strings
(including via the game/title field or via unicode normalization
evasions), and narration tolerates a missing stream file, torn lines,
and lines that trip the vocabulary filter.
"""
from __future__ import annotations

import json

import pytest

from scripts.show_overlay import (
    OVERLAY_STATE_VERSION,
    ClaimVocabularyError,
    LedgerError,
    build_overlay_state,
    check_claim_text,
    narrate_t1_events,
    validate_ledger,
)
from scripts.t1_events import SCHEMA_VERSION, append_event

# ---------------------------------------------------------------------------
# ledger label
# ---------------------------------------------------------------------------


def test_ledger_is_required_keyword():
    with pytest.raises(TypeError):
        build_overlay_state(game="smb")  # no ledger: impossible by construction


def test_ledger_invalid_values_rejected():
    for bad in (None, "", "learned", "exhibition", "GOLD", 1, ["EXHIBITION"]):
        with pytest.raises(LedgerError):
            build_overlay_state(game="smb", ledger=bad)


def test_forge_is_not_a_segment_label():
    with pytest.raises(LedgerError, match="FORGE"):
        validate_ledger("FORGE")
    with pytest.raises(LedgerError, match="machinery"):
        build_overlay_state(game="smb", ledger="FORGE")


def test_valid_states_build_and_serialize():
    for ledger in ("EXHIBITION", "LEARNED"):
        st = build_overlay_state(
            game="smb", ledger=ledger,
            headline="stage 1-2 attempt in progress",
            facts=["mechanism-class coverage: 7 of 10 classes"],
            now=123.0)
        assert st["v"] == OVERLAY_STATE_VERSION == "overlay_state/1"
        assert st["ledger"] == ledger
        assert st["game"] == "smb"
        assert st["t"] == 123.0
        round_trip = json.loads(json.dumps(st))
        assert round_trip == st


# ---------------------------------------------------------------------------
# claim vocabulary
# ---------------------------------------------------------------------------

UNIVERSAL_CLAIMS = [
    "This AI plays any game",
    "it beats every NES game",
    "solves all games it is given",
    "the agent learns any game",
    "one system that masters every single game",
    "generalizes to any game",
]

# Rephrasings of the same banned meaning that the original single-template
# filter missed; kept as a regression corpus.
REPHRASED_UNIVERSAL_CLAIMS = [
    "this one AI beats them all, live",
    "one system, every NES title, no human help",
    "plays all 794 NES games",
    "beats the entire NES library",
    "no game it cannot beat",
    "master of all games",
    "plays anything you throw at it",
    "solves all of them cold",
    "the only AI that finishes every cartridge",
    "generalises to any game",
]

# Evasions defeated by normalization (NFKC, zero-width strip,
# lookalike fold) rather than by more regex alternatives.
UNICODE_EVASION_CLAIMS = [
    "plays аny game",       # Cyrillic a in "any"
    "pl​ays any game",      # zero-width space inside "plays"
    "plays any ｇame",       # fullwidth g in "game"
]

ALLOWED_TEXTS = [
    "mechanism-class coverage: 7 of 10 classes",
    "the search system solved 1-2 (EXHIBITION)",
    "any game on the roster gets a 480 s slot",  # no capability verb
]


def test_universal_claims_rejected():
    for text in UNIVERSAL_CLAIMS:
        with pytest.raises(ClaimVocabularyError, match="universal"):
            check_claim_text(text)


def test_rephrased_universal_claims_rejected():
    for text in REPHRASED_UNIVERSAL_CLAIMS:
        with pytest.raises(ClaimVocabularyError, match="universal"):
            check_claim_text(text)


def test_unicode_evasions_rejected():
    for text in UNICODE_EVASION_CLAIMS:
        with pytest.raises(ClaimVocabularyError, match="universal"):
            check_claim_text(text)


def test_allowed_texts_pass():
    for text in ALLOWED_TEXTS:
        assert check_claim_text(text) == text


def test_forge_context_bans_learn_verbs():
    for text in ("the system learned to climb",
                 "it is learning the hall",
                 "a self-taught search arm",
                 "the arm learns from telemetry"):
        with pytest.raises(ClaimVocabularyError, match="FORGE"):
            check_claim_text(text, forge=True)


def test_forge_context_bans_learn_verb_variants():
    # prefixed / irregular-past / spaced variants of the same verbs
    for text in ("the arm re-learnt the hall",
                 "a self  taught search arm",
                 "it relearned the route"):
        with pytest.raises(ClaimVocabularyError, match="FORGE"):
            check_claim_text(text, forge=True)


def test_forge_context_allows_approved_verbs():
    for text in ("the system diagnosed its own wall and forged a new search arm",
                 "it built a new selection rule from its own telemetry",
                 "the pipeline extended itself with an orthogonal arm"):
        assert check_claim_text(text, forge=True) == text


def test_learned_ledger_claims_stay_legal_outside_forge_context():
    # "learned" is legitimate for Learned-ledger results.
    assert check_claim_text("the agent learned 1-1 by playing") \
        == "the agent learned 1-1 by playing"


def test_build_guards_headline_and_facts():
    with pytest.raises(ClaimVocabularyError):
        build_overlay_state(game="smb", ledger="EXHIBITION",
                            headline="this AI plays any game")
    with pytest.raises(ClaimVocabularyError):
        build_overlay_state(game="smb", ledger="LEARNED",
                            facts=["beats every game"])


def test_build_guards_game_field():
    # the title field is display text like any other and is filtered
    with pytest.raises(ClaimVocabularyError):
        build_overlay_state(game="the AI that plays any game",
                            ledger="EXHIBITION")


def test_build_guards_narration_in_forge_context():
    bad = [{"ts": 1.0, "run_id": "r", "game": "smb", "event": "armed",
            "rung": 1, "text": "the system learned to climb"}]
    with pytest.raises(ClaimVocabularyError):
        build_overlay_state(game="smb", ledger="EXHIBITION", narration=bad)


# ---------------------------------------------------------------------------
# T1 narration
# ---------------------------------------------------------------------------


def _event(**over):
    rec = {
        "v": SCHEMA_VERSION,
        "ts": 1786800000.0,
        "run_id": "r1",
        "game": "castlevania",
        "event": "escalated",
        "rung": 1,
    }
    rec.update(over)
    return rec


def _write_incident_stream(path):
    events = [
        _event(event="stall_detected", rung=0,
               sys_load={"loadavg1": 3.2}, evidence={"flat_windows": 3}),
        _event(event="classified", wall_class="momentum",
               evidence={"pin_s": 210, "frontier_gx": 767}),
        _event(event="armed", arm="inversion",
               flags=["--inversion-pin-secs=120"]),
        _event(event="relaunched"),
        _event(event="recovered", rung=0),
    ]
    for rec in events:
        append_event(str(path), rec)
    return events


def test_narration_covers_the_incident_lifecycle(tmp_path):
    path = tmp_path / "t1_events.jsonl"
    _write_incident_stream(path)
    entries = narrate_t1_events(str(path))
    assert [e["event"] for e in entries] == [
        "stall_detected", "classified", "armed", "relaunched", "recovered"]
    texts = [e["text"] for e in entries]
    assert "stalled" in texts[0] and "3.2" in texts[0]
    assert "momentum" in texts[1]
    assert "inversion" in texts[2] and "--inversion-pin-secs=120" in texts[2]
    assert "relaunched" in texts[3]
    assert "incident closed" in texts[4]
    # FORGE vocabulary holds for every generated line.
    for text in texts:
        assert check_claim_text(text, forge=True) == text
    # entries carry provenance fields a renderer needs
    for e in entries:
        assert e["run_id"] == "r1" and e["game"] == "castlevania"


def test_narration_survives_torn_writes(tmp_path):
    path = tmp_path / "t1_events.jsonl"
    _write_incident_stream(path)
    with path.open("a") as fh:
        fh.write('{"v": 1, "ts": 17868')  # torn tail, no newline
    entries = narrate_t1_events(str(path))
    assert len(entries) == 5  # display mode skips the torn line


def test_narration_limit_keeps_latest(tmp_path):
    path = tmp_path / "t1_events.jsonl"
    _write_incident_stream(path)
    entries = narrate_t1_events(str(path), limit=2)
    assert [e["event"] for e in entries] == ["relaunched", "recovered"]


def test_narration_missing_stream_file_is_empty(tmp_path):
    # the stream is created lazily by its writer; absence is a normal state
    entries = narrate_t1_events(str(tmp_path / "t1_events.jsonl"))
    assert entries == []


def test_narration_skips_filter_tripping_line_keeps_the_rest(tmp_path):
    path = tmp_path / "t1_events.jsonl"
    append_event(str(path), _event(event="relaunched",
                                   game="the AI that plays any game"))
    _write_incident_stream(path)
    entries = narrate_t1_events(str(path))  # must not raise
    assert [e["event"] for e in entries] == [
        "stall_detected", "classified", "armed", "relaunched", "recovered"]
    for e in entries:
        assert "plays any game" not in e["text"]


def test_narrated_stream_embeds_in_overlay_state(tmp_path):
    path = tmp_path / "t1_events.jsonl"
    _write_incident_stream(path)
    st = build_overlay_state(
        game="castlevania", ledger="EXHIBITION",
        narration=narrate_t1_events(str(path)))
    assert len(st["narration"]) == 5
    json.dumps(st)  # renderer contract: plain JSON
