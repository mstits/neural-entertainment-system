"""H3 pin (2026-12-17): BC replay must use the threaded start state.

A Play-window tape recorded warm-started (e.g. at the 1-4 entrance)
used to be replayed from COLD BOOT by the trainer's BC path — the
tape's opening bytes got paired against title-screen frames. Two pins,
both static (the emulator env is a fake; no ROM, no nes_core boot):

1. build_dataset forwards its `start_state_path` into the replay env.
2. build_dataset refuses a tape whose provenance sidecar names a
   different warm start — BEFORE any env is constructed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.training import behavior_cloning as bc
from src.training import tape_provenance as tp


class _FakeEnv:
    """Records construction kwargs; behaves like a 1-frame env."""

    instances: list["_FakeEnv"] = []

    def __init__(self, rom_path, frame_skip=1, start_state_path=None):
        self.rom_path = rom_path
        self.frame_skip = frame_skip
        self.start_state_path = start_state_path
        self._FakeEnv.instances.append(self)

    def reset(self) -> np.ndarray:
        return np.zeros((240, 256, 3), dtype=np.uint8)

    def step(self, action: int):
        return np.zeros((240, 256, 3), dtype=np.uint8), False

    def get_frame(self) -> np.ndarray:
        return np.zeros((240, 256, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _fake_env(monkeypatch):
    _FakeEnv.instances.clear()
    monkeypatch.setattr(bc, "NESEnvironment", _FakeEnv)
    tp._legacy_note_shown = False
    yield
    tp._legacy_note_shown = False


def _demo(tmp_path: Path, warm_start) -> Path:
    tape = tmp_path / "demo.bc_demo.state.bin"
    tape.write_bytes(b"\x80" * 12)  # 12 frames -> 3 pairs at frame_skip=4
    tp.write_provenance(
        tape, kind="bc_tape", backend=tp.BACKEND_NES_CORE,
        rom_path=tape, warm_start=warm_start, frame_count=12,
    )
    return tape


def test_build_dataset_replays_under_threaded_start_state(tmp_path: Path) -> None:
    warm = tmp_path / "stage_1_4.state.bin"
    warm.write_bytes(b"NCST-fake")
    demo = _demo(tmp_path, warm_start=str(warm))

    states, actions, rewards, boundaries = bc.build_dataset(
        rom_path="unused.nes",
        demo_path=demo,
        action_space=[[]],
        frame_skip=4,
        start_state_path=str(warm),
    )
    # The replay env MUST have been constructed warm-started — this is
    # the exact regression that made 1-4 demos pair against title
    # screens.
    assert len(_FakeEnv.instances) == 1
    assert _FakeEnv.instances[0].start_state_path == str(warm)
    assert states.shape[0] == 3


def test_build_dataset_refuses_warm_start_mismatch_before_any_env(
    tmp_path: Path,
) -> None:
    warm = tmp_path / "stage_1_4.state.bin"
    demo = _demo(tmp_path, warm_start=str(warm))

    with pytest.raises(ValueError, match="provenance mismatch"):
        bc.build_dataset(
            rom_path="unused.nes",
            demo_path=demo,
            action_space=[[]],
            frame_skip=4,
            start_state_path=None,  # cold boot — the H3 bug shape
        )
    # Refusal fires BEFORE the emulator is constructed: nothing to leak.
    assert _FakeEnv.instances == []
