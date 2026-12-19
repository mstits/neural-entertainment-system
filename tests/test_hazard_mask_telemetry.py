"""Pins for the per-generation hazard-mask telemetry emission.

AUTHORED STATICALLY 2026-12-18 — run before merge.

`Trainer._emit_metrics` (src/training/trainer.py) is the site that, on
every per-generation telemetry cadence, logs the armed hazard mask's
cumulative counters:

    [hazard-mask] gen N: {'steps': .., 'actions_vetoed': .., ...}

That line is what scripts/check_mechanism_receipt.py keys FIRED on for
the hazard_mask mechanism (activity_log
`\\[hazard-mask\\] gen \\d+: .*'actions_vetoed': (\\d+)`, single-quote
dict-repr key match) — but nothing pinned the emission itself. Before
2026-12-17 nothing read HazardMask.stats at all: an armed run printed
"[hazard-mask] ARMED" and then never reported a single veto, and the
mechanism row reported UNAUDITABLE ("a veto you cannot audit is a veto
you cannot trust").

The emission site is a light method — it forwards **metrics to the
metrics sink, then reads getattr(self, "_hazard_mask", None) — so it
is exercised here through a duck-typed shell (the repo's MethodType
pattern, tests/test_room_router.py) carrying a REAL HazardMask, with
the INFO record captured via caplog (the fixture style of
tests/test_hazard_mask.py). The full trainer loop is NOT booted: the
sink-forwarding half is a recording stub, which is also why this file
pins the emission's SHAPE (marker, generation, single-quoted counter
keys), not the cadence.

Also pinned: the quiet side — no mask object, or a disabled mask,
emits no [hazard-mask] line at all.
"""

from __future__ import annotations

import logging
from types import MethodType, SimpleNamespace

from src.training.hazard_mask import HazardMask
from src.training.hazard_model import HazardMLP
from src.training.trainer import Trainer


class _Sink:
    """Stand-in for the trainer's metrics sink: records, never logs."""

    def __init__(self) -> None:
        self.calls: list = []

    def emit(self, **metrics) -> None:
        self.calls.append(metrics)


def _armed_mask() -> HazardMask:
    """A REAL HazardMask (so the emitted dict is the real
    MaskStats.as_dict, single-quoted dict repr and all) with its
    counters seeded directly — the veto path itself is pinned by
    tests/test_hazard_mask.py; the telemetry only formats them."""
    m = HazardMask(HazardMLP(), enabled=True)
    m.stats.steps = 40
    m.stats.actions_vetoed = 7
    m.stats.n_fully_vetoed = 2
    return m


def _shell(mask) -> SimpleNamespace:
    sh = SimpleNamespace(_metrics_sink=_Sink(), _hazard_mask=mask)
    sh._emit_metrics = MethodType(Trainer._emit_metrics, sh)
    return sh


def test_armed_mask_emits_the_gen_line_with_the_counters(caplog) -> None:
    sh = _shell(_armed_mask())
    with caplog.at_level(
            logging.INFO, logger="src.training.trainer"):
        sh._emit_metrics(generation=7)
    # The metrics themselves still reach the sink — the hazard line is
    # ADDITIVE telemetry, never a replacement for the sink.
    assert sh._metrics_sink.calls == [{"generation": 7}]
    text = caplog.text
    assert "[hazard-mask] gen 7:" in text
    # Single-quoted dict-repr key match: the receipt regex
    # (check_mechanism_receipt.py) parses 'actions_vetoed': N exactly.
    assert "'actions_vetoed': 7" in text
    assert "'steps': 40" in text
    assert "'n_fully_vetoed': 2" in text


def test_no_mask_object_emits_no_hazard_line(caplog) -> None:
    """An unmasked run (the control arm, `_hazard_mask` never set) must
    not print the marker line — the receipt keys ARMED first."""
    sh = _shell(None)
    with caplog.at_level(
            logging.INFO, logger="src.training.trainer"):
        sh._emit_metrics(generation=1)
    assert sh._metrics_sink.calls == [{"generation": 1}]
    assert "hazard-mask" not in caplog.text


def test_disabled_mask_emits_no_hazard_line(caplog) -> None:
    """A DISABLED mask is the bit-exact control arm
    (tests/test_hazard_mask.py): telemetry included — no line."""
    sh = _shell(HazardMask(HazardMLP(), enabled=False))
    with caplog.at_level(
            logging.INFO, logger="src.training.trainer"):
        sh._emit_metrics(generation=3)
    assert sh._metrics_sink.calls == [{"generation": 3}]
    assert "hazard-mask" not in caplog.text
