"""Guard the live policy input boundary, temporal alignment and milestone checks."""

import numpy as np
import pytest
import torch

pytest.importorskip("nes_core")

from scripts import zelda_live_ablation as live
from scripts import verify_zelda_live as verify


def test_starts_are_disjoint():
    assert len(set(live.TEST)) == 24
    assert not set(live.TEST).intersection(live.TRAIN + live.DEV)


def test_history_is_causal_and_replicates_initial_observation():
    x = torch.arange(6).reshape(1, 6, 1, 1, 1).expand(1, 6, 5, 1, 1)
    history = live.channels(x, "stack")
    assert history[0, :, :, 0, 0].tolist() == [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 2],
        [0, 1, 2, 3],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
    ]


def test_only_palette_model_receives_engineered_channel():
    x = torch.zeros(1, 4, 5, 44, 64)
    changed = x.clone()
    changed[:, :, 4] = 1
    for mode in live.MODES:
        assert torch.equal(live.channels(x, mode), live.channels(changed, mode)) == (
            mode != "palette"
        )


def test_hud_pixels_cannot_change_observation_or_grade():
    f = np.zeros((240, 256, 3), dtype=np.uint8)
    obs = live.features(f)
    mask = live.trees(f)
    f[:64] = [184, 168, 1]
    assert np.array_equal(obs, live.features(f))
    assert np.array_equal(mask, live.trees(f))


def test_replay_requires_three_consecutive_observations_in_order(monkeypatch):
    frames = [np.full((240, 256, 3), i, np.uint8) for i in range(3)]

    class Stub:
        i = -1

        def step(self, b):
            self.i += 1

        def get_frame(self):
            order = [2, 2, 2, 1, 1, 0, 1, 1, 1, 2, 2, 2]
            return frames[order[min(self.i, len(order) - 1)]]

    monkeypatch.setattr(verify, "start", lambda *args: Stub())
    monkeypatch.setattr(verify, "scene", lambda f, m: int(f[0, 0, 0]))
    record = dict(
        start=[0, 0], inputs=bytes([live.UP] * live.LIMIT).hex(), north=9, east=12
    )
    refs = (None, [f[64:].astype(np.int16) for f in frames])
    assert verify.replay(None, refs, record) == 0
    with pytest.raises(ValueError, match="Milestone mismatch"):
        verify.replay(None, refs, dict(record, east=3))
    with pytest.raises(ValueError, match="controller tape"):
        verify.replay(None, refs, dict(record, inputs="ff" * live.LIMIT))


def test_push_changes_only_the_specified_random_controller_steps(monkeypatch):
    class Env:
        def get_frame(self):
            return np.zeros((240, 256, 3), np.uint8)

        def step(self, button):
            pass

    monkeypatch.setattr(live, "start", lambda *args: Env())
    monkeypatch.setattr(live, "scene", lambda f, refs: 0)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:

        def run(perturb):
            return live.evaluate(
                None, None, pool, "random", 0, starts=[(0, 0), (0, 1)], perturb=perturb
            )

        for j, (before, after) in enumerate(zip(run(False), run(True))):
            tape = bytes.fromhex(before["inputs"])
            assert (
                bytes.fromhex(after["inputs"])
                == tape[:8]
                + bytes([live.LEFT if j == 0 else live.RIGHT] * 5)
                + tape[13:]
            )


def test_automatic_color_key_ignores_stationary_and_transient_pixels():
    frames = np.zeros((3, 240, 256, 3), dtype=np.uint8)
    frames[:, 70, 1] = [255, 0, 0]
    frames[0, 80, 2] = [10, 20, 30]
    for j, f in enumerate(frames):
        f[80 + j, 30] = [1, 2, 3]
    colors = live.moving_colors(frames)
    assert colors == [0x010203]
    for f in frames:
        assert np.count_nonzero(live.features(f, colors)[:, :, 4]) == 1


def test_receipts_cover_every_seed_and_start():
    import json
    from pathlib import Path

    root = Path("docs/receipts/zelda_live")
    for folder in (root, root / "auto"):
        normal, pushed = [
            json.loads((folder / name).read_text())
            for name in ("results.json", "perturbed.json")
        ]
        verify.validate(normal, False)
        verify.validate(pushed, True)
        assert normal.get("colors") == pushed.get("colors")
        assert len(normal["demos"]) == 32
        for t, u in zip(normal["trials"], pushed["trials"]):
            for a, b in zip(t["runs"], u["runs"]):
                assert a["inputs"][:16] == b["inputs"][:16]
