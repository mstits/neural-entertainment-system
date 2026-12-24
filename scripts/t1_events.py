"""Append-only JSONL event stream for the T1 diagnosis loop.

One writer (the stall watchdog / escalation controller) appends events;
readers (rotation status, on-screen narration) consume them. The schema
is versioned so readers can refuse records they do not understand.

Event vocabulary (schema v1):

  stall_detected   telemetry tripwire fired; requires ``sys_load`` so CPU
                   contention can be excluded before a wall is called real
  probe_result     an active probe ran; evidence carries the verdict
  classified       wall class assigned from telemetry; requires wall_class
  armed            a mechanism was armed; requires arm (and usually flags)
  relaunched       run relaunched with the armed configuration
  escalated        moved up one rung of the escalation ladder
  recovered        progress/agency re-verified; closes the incident
  yielded          slot surrendered to the next rotation entry
  degraded         the controller could not complete a step (unusable
                   probe verdict, I/O failure); it held instead of acting

Rungs are ordinal (0 = passive monitoring). Destructive rungs are the
caller's policy; this module only records what happened.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator

SCHEMA_VERSION = 1

EVENT_TYPES = frozenset(
    {
        "stall_detected",
        "probe_result",
        "classified",
        "armed",
        "relaunched",
        "escalated",
        "recovered",
        "yielded",
        "degraded",
    }
)

# Per-event required fields, beyond the base set.
_BASE_REQUIRED = ("v", "ts", "run_id", "game", "event", "rung")
_EVENT_REQUIRED = {
    "stall_detected": ("sys_load", "evidence"),
    "probe_result": ("evidence",),
    "classified": ("wall_class", "evidence"),
    "armed": ("arm",),
    "relaunched": (),
    "escalated": (),
    "recovered": (),
    "yielded": (),
    "degraded": ("evidence",),
}


class EventError(ValueError):
    """A record does not conform to the t1_events schema."""


def validate_event(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one event record; returns it unchanged or raises EventError."""
    if not isinstance(rec, dict):
        raise EventError(f"record must be an object, got {type(rec).__name__}")
    for field in _BASE_REQUIRED:
        if field not in rec:
            raise EventError(f"missing required field {field!r}")
    if rec["v"] != SCHEMA_VERSION:
        raise EventError(f"unsupported schema version {rec['v']!r}")
    event = rec["event"]
    if event not in EVENT_TYPES:
        raise EventError(f"unknown event type {event!r}")
    if not isinstance(rec["ts"], (int, float)) or isinstance(rec["ts"], bool):
        raise EventError("ts must be numeric (unix seconds)")
    # bool is a subclass of int, so True would otherwise validate as
    # rung 1 and read downstream as the tripwire rung.
    if (not isinstance(rec["rung"], int) or isinstance(rec["rung"], bool)
            or rec["rung"] < 0):
        raise EventError("rung must be a non-negative integer")
    for field in _EVENT_REQUIRED[event]:
        if field not in rec or rec[field] in (None, {}):
            raise EventError(f"event {event!r} requires non-empty {field!r}")
    if "sys_load" in rec and rec["sys_load"] is not None:
        sl = rec["sys_load"]
        if not isinstance(sl, dict) or "loadavg1" not in sl:
            raise EventError("sys_load must be an object with loadavg1")
    return rec


def append_event(path: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and append one event as a single JSONL line (fsync'd).

    Serialization is strict RFC 8259 (allow_nan=False): a NaN/Inf value
    anywhere in the record raises rather than writing a bare token that
    non-Python consumers cannot parse."""
    validate_event(rec)
    line = json.dumps(rec, separators=(",", ":"), sort_keys=True,
                      allow_nan=False)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return rec


def iter_events(path: str, on_error: str = "raise") -> Iterator[Dict[str, Any]]:
    """Yield validated events from a JSONL file.

    on_error="raise" propagates the first bad line (audit mode);
    on_error="skip" silently drops undecodable or invalid lines so a
    long-lived reader survives a torn write (display mode).
    """
    if on_error not in ("raise", "skip"):
        raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = validate_event(json.loads(line))
            except (json.JSONDecodeError, EventError) as exc:
                if on_error == "raise":
                    raise EventError(f"{path}:{lineno}: {exc}") from exc
                continue
            yield rec
