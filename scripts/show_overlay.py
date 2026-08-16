"""Overlay state builder (data layer, no rendering).

Produces a versioned, JSON-serializable state dict ("overlay_state/1")
for an external renderer to consume. Enforced at build time rather than
at render time:

  * every state carries a segment label: ``ledger`` must be
    "EXHIBITION" or "LEARNED", supplied explicitly by the caller from
    the segment's roster entry. There is no default, and "FORGE" (a
    label for machinery, not for segments) is rejected by name.
  * a vocabulary filter rejects banned phrasings in every free-text
    field, including the game/title field. Text is normalized before
    matching (NFKC, zero-width-character removal, Latin-lookalike fold,
    casefold). The filter is a tripwire, not a proof: it is deny-list
    based and cannot be exhaustive, so upstream review of display text
    remains the primary control.
  * narration renders a t1_events.jsonl stream (schema v1) into short
    text entries. A missing stream file yields an empty narration (the
    file is created lazily by its writer); lines that cannot be decoded,
    cannot be narrated, or fail the vocabulary filter are skipped so a
    single bad line cannot abort a render pass.
"""
from __future__ import annotations

import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Canonical `scripts.` import path (see show_rotation.py for why).
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts import t1_events  # noqa: E402

OVERLAY_STATE_VERSION = "overlay_state/1"

#: The only two labels a segment may carry.
SEGMENT_LEDGERS = frozenset({"EXHIBITION", "LEARNED"})


class LedgerError(ValueError):
    """A segment label was missing or invalid."""


class ClaimVocabularyError(ValueError):
    """An overlay string used banned vocabulary."""


def validate_ledger(ledger: Any) -> str:
    """Return the segment label or raise LedgerError. No default, ever."""
    if ledger == "FORGE":
        raise LedgerError(
            "FORGE labels machinery, not segments: segments are EXHIBITION "
            "or LEARNED; cite FORGE-class mechanisms in narration text "
            "instead")
    if not isinstance(ledger, str) or ledger not in SEGMENT_LEDGERS:
        raise LedgerError(
            f"segment ledger must be one of {sorted(SEGMENT_LEDGERS)}, got "
            f"{ledger!r} — there is no default")
    return ledger


# ---------------------------------------------------------------------------
# text normalization + banned-vocabulary filter
# ---------------------------------------------------------------------------

# Zero-width code points are stripped before matching so they cannot
# split a word: ZWSP, ZWNJ, ZWJ, WORD JOINER, BOM.
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"))

# Common Cyrillic/Greek codepoints that render like Latin letters, folded
# to their Latin lookalikes (applied after casefold, so lowercase only).
_LOOKALIKES = str.maketrans({
    "а": "a",  # cyrillic a
    "е": "e",  # cyrillic ie
    "о": "o",  # cyrillic o
    "р": "p",  # cyrillic er
    "с": "c",  # cyrillic es
    "у": "y",  # cyrillic u
    "х": "x",  # cyrillic ha
    "ѕ": "s",  # cyrillic dze
    "і": "i",  # cyrillic byelorussian-ukrainian i
    "ј": "j",  # cyrillic je
    "ԁ": "d",  # cyrillic komi de
    "ɡ": "g",  # latin script g
    "α": "a",  # greek alpha
    "ε": "e",  # greek epsilon
    "ο": "o",  # greek omicron
})


def _normalize_for_match(text: str) -> str:
    """Normalize display text for filter matching only.

    NFKC folds fullwidth/compatibility forms and NBSP; zero-width
    characters are removed; the result is casefolded and lookalike
    codepoints are mapped onto Latin.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH)
    return text.casefold().translate(_LOOKALIKES)


# Capability verbs (present + past forms) used by the coverage patterns.
_VERBS = (
    r"(?:plays?|played|playing|beats?|beating|solves?|solved|solving"
    r"|masters?|mastered|mastering|clears?|cleared|clearing"
    r"|learns?|learned|learnt|learning|handles?|handled|handling"
    r"|conquers?|conquered|conquering|finishes?|finished|finishing"
    r"|completes?|completed|completing|wins?|won|winning"
    r"|crushes?|crushed|crushing|dominates?|dominated|dominating"
    r"|generali[sz]es?\s+to|generali[sz]ed\s+to|works?\s+on|worked\s+on)")

# Collection nouns that stand for "the set of games".
_GAME_NOUNS = r"(?:games?|titles?|cartridges?|roms?)"

# Universal-coverage claim patterns, matched against normalized text.
# Deny-list based: these pin known phrasings and their close variants;
# they are not an exhaustive model of the banned meaning.
_UNIVERSAL_CLAIMS = tuple(re.compile(p) for p in (
    # verb + universal quantifier + up to three qualifier words + noun
    rf"\b{_VERBS}\s+(?:any|all|every)\s+(?:[\w'-]+\s+){{0,3}}{_GAME_NOUNS}\b",
    # verb + bare universal object
    rf"\b{_VERBS}\s+(?:anything|everything|them\s+all|all\s+of\s+them)\b",
    # verb + the entire/whole collection
    rf"\b{_VERBS}\s+the\s+(?:entire|whole|complete|full)\s+"
    rf"(?:[\w'-]+\s+){{0,2}}(?:library|catalog|catalogue|collection"
    rf"|{_GAME_NOUNS})\b",
    # universal quantifier + collection nouns that only appear in
    # coverage claims (bare "any game" without a verb stays legal)
    r"\b(?:any|all|every)\s+(?:[\w'-]+\s+){0,2}(?:titles?|cartridges?"
    r"|roms?)\b",
    # negated-universal ("no game it cannot beat")
    r"\bno\s+games?\s+(?:[\w'-]+\s+){0,3}(?:cannot|can\W{0,2}t"
    r"|won\W{0,2}t)\b",
    # capability noun + of + universal
    r"\b(?:masters?|conquerors?|champions?)\s+of\s+(?:any|all|every"
    r"|them\s+all)\b",
))

# Verbs banned in forge context (approved alternatives: diagnosed,
# forged, built, extended itself). Prefixed and irregular-past forms
# included; matched against normalized text.
_FORGE_BANNED = re.compile(
    r"\b(?:(?:re-?|un-?)?learn(?:s|ed|t|ing)?|self[\s-]+taught)\b")


def check_claim_text(text: str, *, forge: bool = False) -> str:
    """Validate one display string against the banned-vocabulary filter.

    Matching runs over normalized text (see ``_normalize_for_match``).
    Raises ClaimVocabularyError on a universal-coverage claim, or —
    with ``forge=True`` — on learn-verbs applied to FORGE-class
    content. Returns the original text unchanged. The filter is a
    tripwire, not a proof of compliance.
    """
    if not isinstance(text, str):
        raise ClaimVocabularyError(
            f"overlay text must be a string, got {type(text).__name__}")
    normalized = _normalize_for_match(text)
    for pattern in _UNIVERSAL_CLAIMS:
        m = pattern.search(normalized)
        if m:
            raise ClaimVocabularyError(
                f"banned universal-coverage claim {m.group(0)!r} in "
                f"{text!r}")
    if forge:
        m = _FORGE_BANNED.search(normalized)
        if m:
            raise ClaimVocabularyError(
                f"banned verb {m.group(0)!r} for FORGE-class content "
                "(approved: diagnosed / forged / built / extended itself)")
    return text


# ---------------------------------------------------------------------------
# T1 narration (forge context: the diagnosis loop is machinery)
# ---------------------------------------------------------------------------

def _evidence_summary(evidence: Dict[str, Any], max_items: int = 3) -> str:
    parts = [f"{k}={evidence[k]}" for k in sorted(evidence)[:max_items]]
    return ", ".join(parts)


def _narrate_one(rec: Dict[str, Any]) -> str:
    game = rec["game"]
    event = rec["event"]
    if event == "stall_detected":
        load = rec["sys_load"]["loadavg1"]
        return (f"watchdog: progress stalled in {game} "
                f"(sys load {load}); diagnosing")
    if event == "probe_result":
        return f"probe complete in {game}: {_evidence_summary(rec['evidence'])}"
    if event == "classified":
        return (f"wall diagnosed in {game}: {rec['wall_class']} "
                f"({_evidence_summary(rec['evidence'])})")
    if event == "armed":
        text = f"the system armed its {rec['arm']} mechanism"
        flags = rec.get("flags")
        if flags:
            text += f" [{' '.join(flags)}]"
        return text
    if event == "relaunched":
        return f"{game} relaunched with the armed configuration"
    if event == "escalated":
        return f"escalated to rung {rec['rung']} in {game}"
    if event == "recovered":
        return f"progress re-verified in {game} — incident closed"
    if event == "yielded":
        return f"{game} yielded its slot to the next rotation entry"
    # iter_events only yields validated records, so this is unreachable
    # unless the event vocabulary grows; refuse to invent narration.
    raise ClaimVocabularyError(f"no narration template for event {event!r}")


def narrate_t1_events(path: str, *, limit: Optional[int] = None) -> List[dict]:
    """Render a t1_events.jsonl into narration entries (display mode).

    A missing file yields ``[]``: the stream is created lazily by its
    writer, so absence is a normal state. Undecodable lines are skipped
    by the reader (on_error="skip"); lines that cannot be narrated or
    that fail the vocabulary filter are skipped per-entry, so one bad
    line never aborts the whole pass.
    """
    entries: List[dict] = []
    try:
        for rec in t1_events.iter_events(path, on_error="skip"):
            try:
                text = check_claim_text(_narrate_one(rec), forge=True)
            except (ClaimVocabularyError, KeyError, TypeError, ValueError):
                continue  # isolate the bad entry; keep rendering
            entries.append({
                "ts": rec["ts"],
                "run_id": rec["run_id"],
                "game": rec["game"],
                "event": rec["event"],
                "rung": rec["rung"],
                "text": text,
            })
    except FileNotFoundError:
        return []
    if limit is not None:
        entries = entries[-limit:]
    return entries


# ---------------------------------------------------------------------------
# Overlay state
# ---------------------------------------------------------------------------

def build_overlay_state(
    *,
    game: str,
    ledger: str,
    headline: Optional[str] = None,
    facts: Optional[Iterable[str]] = None,
    narration: Optional[Iterable[dict]] = None,
    now: Optional[float] = None,
) -> dict:
    """Build one versioned overlay state for a segment.

    ``ledger`` is keyword-only and has no default: omitting it is a
    TypeError, and anything but EXHIBITION/LEARNED raises LedgerError.
    Every free-text string — including the game/title field — passes
    the vocabulary filter; narration texts are re-checked in forge
    context.
    """
    validate_ledger(ledger)
    state: dict = {
        "v": OVERLAY_STATE_VERSION,
        "t": time.time() if now is None else float(now),
        "game": check_claim_text(str(game)),
        "ledger": ledger,
    }
    if headline is not None:
        state["headline"] = check_claim_text(headline)
    if facts is not None:
        state["facts"] = [check_claim_text(f) for f in facts]
    if narration is not None:
        checked = []
        for entry in narration:
            check_claim_text(entry["text"], forge=True)
            checked.append(dict(entry))
        state["narration"] = checked
    return state
