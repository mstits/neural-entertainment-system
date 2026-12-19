"""NESpyEnvironment boundary pins -- no emulator boot required.

Two API-edge contracts from the 2026-12 audit:

1. `start_state_path` must be REFUSED at construction: nes-py's
   NESEnv always cold-boots, so silently ignoring the kwarg meant the
   Play window recorded demos of the title screen / wrong level and
   the S-key wrote a legacy action tape of the wrong content. The
   refusal mirrors rust_pool_adapter's fail-loud convention and fires
   BEFORE `nes_py.NESEnv` is built, so these pins need no ROM.

2. `get_ram_range` must bounds-check exactly like nes_core's
   `python.rs::get_ram_range` (`end <= start || end > 0x0800` →
   ValueError) instead of silently truncating via numpy slicing.

The module import itself pulls in nes_py, hence the skip guard.
"""

from __future__ import annotations

import numpy as np
import pytest

nespy_adapter = pytest.importorskip(
    "src.emulation.nespy_adapter", reason="nes_py not installed",
)


def test_start_state_path_refused_at_construction() -> None:
    """A nes-py env built with start_state_path must fail loud instead
    of silently cold-booting (wrong-content demos / tapes)."""
    with pytest.raises(ValueError, match="start_state_path"):
        nespy_adapter.NESpyEnvironment(
            rom_path="unused.nes", start_state_path="warm.state.bin",
        )


def test_get_ram_range_bounds_match_nes_core() -> None:
    """Out-of-range windows raise ValueError with nes_core's message --
    both backends agree at the API edge. Built via __new__ so the pin
    never needs a real ROM."""
    env = object.__new__(nespy_adapter.NESpyEnvironment)
    ram = np.arange(0x800, dtype=np.uint8)
    env._env = type("_FakeNESEnv", (), {"ram": ram})()

    # In-range passthrough still works.
    np.testing.assert_array_equal(env.get_ram_range(0, 8), ram[0:8])
    np.testing.assert_array_equal(env.get_ram_range(0x7F0, 0x800), ram[0x7F0:0x800])

    # end past the 2KB mirror, empty range, reversed range.
    with pytest.raises(ValueError, match="out of bounds"):
        env.get_ram_range(0, 0x801)
    with pytest.raises(ValueError, match="out of bounds"):
        env.get_ram_range(5, 5)
    with pytest.raises(ValueError, match="out of bounds"):
        env.get_ram_range(7, 3)


def _step_env(records: list[tuple], results: list[tuple]):
    """A bare NESpyEnvironment (no emulator boot) stepping through the
    canned `results` list, recording each action."""
    env = object.__new__(nespy_adapter.NESpyEnvironment)
    frame = np.zeros((240, 256, 3), dtype=np.uint8)

    class _FakeNESEnv:
        def step(self, action: int):
            records.append(action)
            return (frame, *results[len(records) - 1][1:])

    env._env = _FakeNESEnv()
    env._frame_skip = 4
    env._last_frame = None
    return env


def test_step_5tuple_or_truncated_into_done() -> None:
    """L2 (2026-12-17): the 5-tuple gym API must be detected by LENGTH
    and `truncated` ORed into done. The old branch kept r[2]
    (terminated) and silently DROPPED truncated, so a time-limit
    truncation never ended the episode."""
    records: list[tuple] = []
    env = _step_env(records, results=[
        (None, 0.0, False, False, {}),   # live sub-frame
        (None, 0.0, False, True, {}),    # TRUNCATED on sub-frame 2
    ])
    _, done = env.step(0x80)
    assert done is True, "truncated (5-tuple) must register as done"
    assert len(records) == 2, "must break out of the frame_skip loop at truncation"


def test_step_4tuple_still_maps_done() -> None:
    """Old nes-py 4-tuple (obs, reward, done, info) keeps working."""
    env = _step_env([], results=[
        (None, 0.0, False, {}),
        (None, 0.0, True, {}),
    ])
    _, done = env.step(0x01)
    assert done is True


def test_close_forwards_to_nes_py_env() -> None:
    """L4 (2026-12-17): the adapter must expose close() so the Play
    window's teardown stops swallowing AttributeErrors on every
    close."""
    closed: list[bool] = []
    env = object.__new__(nespy_adapter.NESpyEnvironment)
    env._env = type("_FakeNESEnv", (), {"close": lambda self: closed.append(True)})()
    env.close()
    assert closed == [True]

    # An env object without close (version drift) stays a silent no-op.
    env2 = object.__new__(nespy_adapter.NESpyEnvironment)
    env2._env = object()
    env2.close()  # must not raise
