"""Compare static and motion inputs on fixed Zelda trajectories. Run from repo root."""

import hashlib
import json
import time
from pathlib import Path

import nes_core
import numpy as np
import torch
import yaml
from PIL import Image

from src.models.policy_network import PolicyNetwork
from src.training.profile_utils import action_space_to_bitmasks


def collect(c, buttons, tape):
    """Predict the next action using only frames rendered before it."""
    e = nes_core.NESEnvironment(c["rom_path"], frame_skip=c["frame_skip"])
    e.load_state(Path(c["start_state_path"]).read_bytes())
    frames = []
    for b in tape[:-1]:
        e.step(b)
        frames.append(
            np.asarray(Image.fromarray(e.get_frame()).convert("L").resize((84, 84)))
        )
    frames = np.stack([frames[0]] * 3 + frames)
    x = np.stack([frames[i : i + 4] for i in range(len(tape) - 1)])
    return torch.tensor(x, device="mps", dtype=torch.float32) / 255, torch.tensor(
        [buttons.index(b) for b in tape[1:]], device="mps"
    )


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit("This benchmark requires PyTorch MPS on Apple Silicon.")
    torch.set_num_threads(4)
    c = yaml.safe_load(Path("configs/zelda_adventure.yaml").read_text())
    buttons = list(action_space_to_bitmasks(c["action_space"]))
    route = json.loads(Path("docs/receipts/zelda_adventure/route.json").read_text())
    train_tape = bytes.fromhex(route["masks_hex"])
    control = Path("docs/receipts/zelda_pixel_pilot/control.bin").read_bytes()
    for label, data, expected in [
        ("ROM", Path(c["rom_path"]).read_bytes(), route["rom_sha256"]),
        ("save", Path(c["start_state_path"]).read_bytes(), route["root_sha256"]),
        ("training tape", train_tape, route["tape_sha256"]),
        (
            "control tape",
            control,
            "af2c525528ac1013e5f35e99b0b4e3f83c7225f319883993b566174b95cf7444",
        ),
    ]:
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Unexpected {label} digest")
    x, y = collect(c, buttons, train_tape)
    v, z = collect(c, buttons, control)
    prev = torch.cat([torch.zeros_like(z[:1]), z[:-1]])
    change = prev != z

    def scores(a):
        return [
            round(float(t.float().mean()) * 100, 2) for t in (a == z, (a == z)[change])
        ]

    print(
        len(y),
        len(z),
        change.sum().item(),
        "repeat",
        scores(prev),
        "majority",
        scores(y.cpu().mode().values.to("mps").expand_as(z)),
    )
    for seed in range(3):
        for mode in ["static", "motion"]:
            torch.manual_seed(seed)
            u, w = (
                (x, v)
                if mode == "motion"
                else tuple(t[:, -1:].repeat(1, 4, 1, 1) for t in (x, v))
            )
            model = PolicyNetwork(len(buttons)).to("mps")
            opt = torch.optim.Adam(model.parameters(), lr=0.0003)
            torch.mps.synchronize()
            start = time.perf_counter()
            for epoch in range(16):
                for idx in torch.randperm(len(y)).split(64):
                    opt.zero_grad()
                    loss = torch.nn.functional.cross_entropy(model(u[idx]), y[idx])
                    loss.backward()
                    opt.step()
            torch.mps.synchronize()
            dur = time.perf_counter() - start
            with torch.no_grad():
                train = (model(u).argmax(1) == y).float().mean().item()
                test = scores(model(w).argmax(1))
                times = []
                for i in range(110):
                    t = time.perf_counter()
                    model(w[i : i + 1]).argmax(1).item()
                    times.append((time.perf_counter() - t) * 1000)
                print(
                    seed,
                    mode,
                    "fit seconds",
                    round(dur, 2),
                    "training",
                    round(train * 100, 2),
                    "test",
                    test,
                    "ms",
                    round(np.median(times[10:]), 3),
                )


if __name__ == "__main__":
    main()
