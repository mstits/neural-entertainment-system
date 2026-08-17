import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from t1_events import (  # noqa: E402
    SCHEMA_VERSION,
    EventError,
    append_event,
    iter_events,
    validate_event,
)


def _event(**over):
    rec = {
        "v": SCHEMA_VERSION,
        "ts": 1786800000.0,
        "run_id": "r1",
        "game": "smb",
        "event": "escalated",
        "rung": 1,
    }
    rec.update(over)
    return rec


def test_round_trip(tmp_path):
    path = str(tmp_path / "events.jsonl")
    written = [
        _event(
            event="stall_detected",
            rung=0,
            sys_load={"loadavg1": 3.2},
            evidence={"flat_windows": 2},
        ),
        _event(event="classified", wall_class="momentum", evidence={"pin_s": 200}),
        _event(event="armed", arm="inversion", flags=["--inversion-pin-secs=120"]),
        _event(event="recovered", rung=0),
    ]
    for rec in written:
        append_event(path, rec)
    assert list(iter_events(path)) == written


def test_missing_base_field_rejected():
    rec = _event()
    del rec["run_id"]
    with pytest.raises(EventError, match="run_id"):
        validate_event(rec)


def test_unknown_event_type_rejected():
    with pytest.raises(EventError, match="unknown event"):
        validate_event(_event(event="banked"))


def test_wrong_version_rejected():
    with pytest.raises(EventError, match="version"):
        validate_event(_event(v=2))


def test_stall_requires_sys_load():
    rec = _event(event="stall_detected", evidence={"flat_windows": 2})
    with pytest.raises(EventError, match="sys_load"):
        validate_event(rec)
    rec["sys_load"] = {}
    with pytest.raises(EventError, match="sys_load"):
        validate_event(rec)
    rec["sys_load"] = {"cpu": 9.0}
    with pytest.raises(EventError, match="loadavg1"):
        validate_event(rec)


def test_classified_requires_wall_class():
    with pytest.raises(EventError, match="wall_class"):
        validate_event(_event(event="classified", evidence={"pin_s": 10}))


def test_armed_requires_arm():
    with pytest.raises(EventError, match="arm"):
        validate_event(_event(event="armed"))


def test_negative_rung_rejected():
    with pytest.raises(EventError, match="rung"):
        validate_event(_event(rung=-1))


def test_append_rejects_invalid_and_writes_nothing(tmp_path):
    path = tmp_path / "events.jsonl"
    with pytest.raises(EventError):
        append_event(str(path), _event(event="armed"))
    assert not path.exists()


def test_bool_is_not_an_ordinal_rung_or_a_timestamp():
    # bool subclasses int, so True slipped through the ordinal check and
    # would read downstream as rung 1 — the tripwire rung.
    for bad in (True, False):
        with pytest.raises(EventError, match="rung"):
            validate_event(_event(rung=bad))
        with pytest.raises(EventError, match="ts"):
            validate_event(_event(ts=bad))


def test_append_refuses_nan_payloads_and_writes_nothing(tmp_path):
    # Strict RFC 8259: a bare NaN/Infinity token would break every
    # non-Python consumer of the versioned stream.
    path = tmp_path / "events.jsonl"
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            append_event(str(path), _event(evidence={"gx_delta": bad}))
    assert not path.exists()


def test_iter_skip_mode_survives_torn_and_invalid_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    good = _event()
    lines = [
        json.dumps(good),
        '{"v": 1, "ts": 178',  # torn write
        json.dumps(_event(event="nonsense")),
        "",
        json.dumps(good),
    ]
    path.write_text("\n".join(lines) + "\n")
    assert list(iter_events(str(path), on_error="skip")) == [good, good]
    with pytest.raises(EventError, match="events.jsonl:2"):
        list(iter_events(str(path)))


def test_iter_bad_on_error_value(tmp_path):
    path = tmp_path / "e.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="on_error"):
        list(iter_events(str(path), on_error="ignore"))
