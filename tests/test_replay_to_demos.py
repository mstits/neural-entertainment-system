"""Tests for scripts/replay_to_demos.py's --cold-boot and --masks modes.

Same pattern as tests/test_tape_replay.py:34-60: a stub pool that
records every controller byte and state load in order, driven directly
through the extracted `_run_replay` sequencing function so the SEQUENCE
of wire writes / state loads can be asserted without a real ROM.
"""
from __future__ import annotations

import numpy as np
import pytest

import scripts.replay_to_demos as m
from src.emulation.frame_utils import TileFeatureStacker

RAM_SIZE = 8


class StubPool:
    """Records every controller byte and state load in order."""

    def __init__(self):
        self.masks: list[int] = []
        self.loads: list[bytes] = []
        self.reset_calls = 0
        self.frame = 0

    def reset_all(self):
        self.reset_calls += 1
        self.frame = 0
        ram = np.zeros(RAM_SIZE, dtype=np.uint8)
        ram[0] = 0x2A  # sentinel: distinguishes "obs from reset" from
        #                "obs from a step" (a step always writes frame%256).
        return [(None, None, ram.tobytes(), False)]

    def step_all(self, buf):
        self.masks.append(int(buf[0]))
        self.frame += 1
        ram = np.zeros(RAM_SIZE, dtype=np.uint8)
        ram[0] = self.frame % 256
        ram[1] = int(buf[0])
        return [(None, None, ram.tobytes(), False)]

    def load_worker_state(self, idx, blob):
        self.loads.append(bytes(blob))


class _FirstByteExtractor:
    """Minimal stand-in for resolve_encoder()'s extractor: one feature,
    the RAM's first byte, so obs contents trace directly to which RAM
    a call was seeded from without needing a real encoder."""

    def extract(self, ram_bytes):
        return np.array([ram_bytes[0]], dtype=np.int8)


def _stacker() -> TileFeatureStacker:
    return TileFeatureStacker(stack_size=1, feature_dim=1)


# Matches configs/smb_4_4_micro.yaml's actual 11-way table (order as
# emitted by action_space_to_bitmasks): mask 8 (START) has no entry.
ELEVEN_WAY = (0, 128, 129, 130, 131, 1, 64, 65, 32, 160, 96)


def test_masks_mode_feeds_raw_bytes_and_labels_by_table_index():
    pool = StubPool()
    actions = np.array([128, 8, 131], dtype=np.int64)
    rows, ram, unlabelled = m._run_replay(
        pool, ELEVEN_WAY, _FirstByteExtractor(), _stacker(), actions,
        start_state_bytes=None, cold_boot=True, masks_mode=True,
    )
    # Raw bytes go on the wire unchanged, including the untabled one.
    assert pool.masks == [128, 8, 131]
    # Only the two tabled masks are emitted, labelled by table position.
    assert [a for _, a in rows] == [1, 4]
    assert unlabelled == {"8": 1}


def test_cold_boot_never_loads_a_state_or_injects_a_noop():
    pool = StubPool()
    bitmasks = (0, 128, 64)
    actions = np.array([1, 2], dtype=np.int64)  # -> masks [128, 64]
    rows, ram, unlabelled = m._run_replay(
        pool, bitmasks, _FirstByteExtractor(), _stacker(), actions,
        start_state_bytes=None, cold_boot=True, masks_mode=False,
    )
    assert pool.loads == []
    # No injected NOOP: the first byte on the wire is the tape's own
    # first mask (128), never a synthesized 0x00.
    assert pool.masks == [128, 64]
    assert unlabelled == {}
    assert [a for _, a in rows] == [1, 2]


def test_start_state_mode_is_byte_identical_to_before():
    pool = StubPool()
    bitmasks = (0, 128)
    actions = np.array([1], dtype=np.int64)
    rows, ram, unlabelled = m._run_replay(
        pool, bitmasks, _FirstByteExtractor(), _stacker(), actions,
        start_state_bytes=b"root-blob", cold_boot=False, masks_mode=False,
    )
    assert pool.loads == [b"root-blob"]
    # One NOOP to materialize RAM, then the indexed masks, unchanged.
    assert pool.masks == [0, 128]
    assert [a for _, a in rows] == [1]

    # Still raises on an out-of-range index, same as before.
    pool2 = StubPool()
    bad_actions = np.array([5], dtype=np.int64)
    with pytest.raises(IndexError):
        m._run_replay(
            pool2, bitmasks, _FirstByteExtractor(), _stacker(), bad_actions,
            start_state_bytes=b"root-blob", cold_boot=False, masks_mode=False,
        )
