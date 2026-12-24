"""Closed-loop Zelda navigation from a fixed save. Pixels in, D-pad out."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nes_core
import numpy as np
import torch
from PIL import Image
from torch import nn
import yaml

UP, DOWN, LEFT, RIGHT = BUTTONS = (16, 32, 64, 128)
LIMIT = 125
OUT = Path("runs/zelda_live")
CONFIG = Path("configs/zelda_adventure.yaml")
# Setup offsets are held directions in four-frame steps. No agent sees the setup.
TRAIN = [(x, y) for x in range(-10, 26, 2) for y in (-3, 4)]
DEV = [(x, y) for x in (-9, -5, -1, 3, 7, 11, 15, 19, 23) for y in (-5, 2)]
TEST = [(x, y) for x in range(-9, 25, 3) for y in (-1, 6)]
MODES = ("gray", "stack", "rgb", "gru", "residual", "palette")


def config():
    c = yaml.safe_load(CONFIG.read_text())
    r = json.loads(Path("docs/receipts/zelda_adventure/route.json").read_text())
    for k, key in [("rom_path", "rom_sha256"), ("start_state_path", "root_sha256")]:
        if hashlib.sha256(Path(c[k]).read_bytes()).hexdigest() != r[key]:
            raise ValueError(k)
    return c["rom_path"], Path(c["start_state_path"]).read_bytes()


def start(cfg, offset):
    rom, root = cfg
    e = nes_core.NESEnvironment(rom, frame_skip=4)
    e.load_state(root)
    x, y = offset
    for a in (
        [0] + [LEFT if x < 0 else RIGHT] * abs(x) + [UP if y < 0 else DOWN] * abs(y)
    ):
        e.step(a)
    return e


def trees(frame):
    # Saturated green landscape below the HUD.
    return frame[64:, :, 1] == 168


def landmarks(cfg):
    e = start(cfg, (7, 0))
    refs = [trees(e.get_frame())]
    for b, n in [(UP, 48), (RIGHT, 58)]:
        for _ in range(n):
            e.step(b)
        refs.append(trees(e.get_frame()))
    return refs


def scene(f, refs):
    t = trees(f)
    for i, ref in enumerate(refs):
        if np.count_nonzero(ref != t) < 300:
            return i
    return -1


def sprite(f):
    return f[64:, :, 0] == 184


def packed_rgb(frame):
    rgb = frame[64:].astype(np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def moving_colors(frames):
    """Infer colors that occur in every start but never at a fixed pixel."""
    stack = np.stack([packed_rgb(frame) for frame in frames])
    fixed = np.all(stack == stack[0], axis=0)
    always = set.intersection(*(set(np.unique(frame)) for frame in stack))
    colors = sorted(always - set(stack[0][fixed]))
    if not colors:
        raise ValueError("No moving colors found")
    return [int(v) for v in colors]


def features(f, colors=None):
    a = Image.fromarray(f[64:]).resize((64, 44), Image.Resampling.BOX)
    mask = sprite(f) if colors is None else np.isin(packed_rgb(f), colors)
    key = mask.reshape(44, 4, 64, 4).max((1, 3)).astype(np.uint8) * 255
    return np.dstack([np.asarray(a), np.asarray(a.convert("L")), key])


def teacher(cfg, refs, offset, colors=None):
    e = start(cfg, offset)
    xs = []
    ys = []
    last = UP
    for _ in range(LIMIT):
        f = e.get_frame()
        room = scene(f, refs)
        if room == 2:
            return xs, ys
        y, x = np.where(sprite(f))
        if room == 0 and len(x):
            last = RIGHT if x.mean() < 124 else LEFT if x.mean() > 131 else UP
        elif room == 1 and len(x):
            last = UP if y.mean() + 64 > 166 else RIGHT
        xs.append(features(f, colors))
        ys.append(BUTTONS.index(last))
        e.step(last)
    return None


def collect(cfg, refs, pool, colors=None):
    demos = list(pool.map(lambda o: teacher(cfg, refs, o, colors), TRAIN))
    print(
        "successful demonstrations",
        sum(bool(d) for d in demos),
        "/",
        len(TRAIN),
        flush=True,
    )
    good = [d for d in demos if d]
    if not good:
        raise RuntimeError("No successful demos")
    x = np.zeros((len(good), LIMIT, 44, 64, 5), dtype=np.uint8)
    y = np.full((len(good), LIMIT), -100, dtype=np.int64)
    for i, (frames, acts) in enumerate(good):
        x[i, : len(acts)] = frames
        y[i, : len(acts)] = acts
    return (
        torch.from_numpy(x).permute(0, 1, 4, 2, 3),
        torch.from_numpy(y),
        [o for o, d in zip(TRAIN, demos) if d],
    )


def channels(x, mode):
    if mode == "stack":
        g = x[:, :, 3]
        padded = torch.cat([g[:, :1].expand(-1, 3, -1, -1), g], dim=1)
        return torch.stack([padded[:, i : i + g.size(1)] for i in range(4)], dim=2)
    if mode == "gray":
        return x[:, :, 3:4]
    if mode == "palette":
        return torch.cat([x[:, :, :3], x[:, :, 4:]], 2)
    return x[:, :, :3]


class Agent(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "residual":
            self.register_buffer("background", torch.zeros(1, 3, 44, 64))
        self.enc = nn.Sequential(
            nn.Conv2d(
                dict(gray=1, stack=4, palette=4, residual=4).get(mode, 3), 16, 5, 2, 2
            ),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 8, 96),
            nn.ReLU(),
        )
        self.memory = nn.GRU(96, 96, batch_first=True) if mode == "gru" else None
        self.head = nn.Linear(96, 4)

    def forward(self, x, h=None):
        b, t = x.shape[:2]
        frames = x.flatten(0, 1)
        if self.mode == "residual":
            diff = (frames - self.background).abs().sum(1, keepdim=True).clamp(max=1)
            frames = torch.cat([frames, diff], 1)
        z = self.enc(frames).reshape(b, t, -1)
        if self.memory is not None:
            z, h = self.memory(z, h)
        return self.head(z), h


def fit(mode, seed, x, y):
    torch.manual_seed(seed)
    model = Agent(mode).to("mps")
    data = channels(x, mode).contiguous().to("mps").float() / 255
    if mode == "residual":
        model.background.copy_(data[:, 0].mean(0, keepdim=True))
    labels = y.to("mps")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    weights = (y[y >= 0].bincount(minlength=4).clamp(min=1).float() ** (-0.5)).to("mps")
    for _ in range(28):
        for ids in torch.randperm(len(x)).split(6):
            logits, _ = model(data[ids])
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), labels[ids].flatten(), weight=weights
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.mps.synchronize()
    return model.eval().cpu()


def advance(pair):
    env, button = pair
    env.step(int(button))
    return env.get_frame()


@torch.no_grad()
def evaluate(
    cfg, refs, pool, mode, seed, model=None, starts=TEST, *, perturb=False, colors=None
):
    envs = list(pool.map(lambda o: start(cfg, o), starts))
    frames = [e.get_frame() for e in envs]
    rng = np.random.default_rng(seed)
    records = [dict(start=o, north=None, east=None) for o in starts]
    h = window = None
    actions = []
    streak = np.zeros(len(starts), dtype=int)
    for i in range(LIMIT):
        if mode == "fixed":
            acts = np.full(len(starts), RIGHT if i < 7 or i >= 55 else UP)
        elif mode == "random":
            if i % 6 == 0:
                held = rng.choice(BUTTONS, len(starts))
            acts = held
        else:
            now = torch.from_numpy(
                np.stack([features(f, colors) for f in frames])
            ).permute(0, 3, 1, 2)
            window = [now] * 4 if window is None else window[1:] + [now]
            obs = (
                channels(torch.stack(window, 1), mode)[:, -1:].contiguous().float()
                / 255
            )
            logits, h = model(obs, h)
            acts = np.array(BUTTONS)[logits[:, 0].argmax(1).numpy()]
        # Override decisions 9-13 with a lateral push. Only the resulting
        # screen is visible to the policy, exactly as during normal play.
        if perturb and 8 <= i < 13:
            acts = [LEFT if j % 2 == 0 else RIGHT for j in range(len(starts))]
        actions.append(list(map(int, acts)))
        frames = list(pool.map(advance, zip(envs, acts)))
        for j, (f, r) in enumerate(zip(frames, records)):
            goal = "north" if r["north"] is None else "east"
            if r[goal] is not None:
                continue
            target = 1 if goal == "north" else 2
            streak[j] = streak[j] + 1 if scene(f, refs) == target else 0
            if streak[j] == 3:
                r[goal] = i + 1
                streak[j] = 0
    for r, tape in zip(records, zip(*actions)):
        r["inputs"] = bytes(tape).hex()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--smoke", action="store_true", help="One seed on development offsets only"
    )
    group.add_argument(
        "--perturb",
        action="store_true",
        help="Retest the saved weights with a 20-frame disturbance",
    )
    parser.add_argument(
        "--auto-colors",
        action="store_true",
        help="Only run the follow-up with colors inferred from training starts",
    )
    args = parser.parse_args()
    if args.auto_colors:
        args.out = args.out / "auto"
    if args.smoke:
        args.out = args.out / "smoke"
    torch.set_num_threads(2)
    cfg = config()
    refs = landmarks(cfg)
    args.out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(10) as pool:
        colors = None
        if args.auto_colors:
            colors = moving_colors(pool.map(lambda o: start(cfg, o).get_frame(), TRAIN))
            print("inferred colors", colors, flush=True)
        if args.perturb:
            saved = json.loads((args.out / "results.json").read_text())
            if (
                len(saved["trials"]) != (3 if args.auto_colors else 4 + 3 * len(MODES))
                or saved.get("colors") != colors
            ):
                raise ValueError("Expected a completed full run")
        else:
            x, y, used = collect(cfg, refs, pool, colors)

        def fingerprint(o):
            return hashlib.sha256(start(cfg, o).get_frame()).digest()

        held = set(pool.map(fingerprint, TEST))
        if len(held) != len(TEST) or held.intersection(
            pool.map(fingerprint, TRAIN + DEV)
        ):
            raise ValueError("Repeated test start frame")
        if args.perturb:
            results = dict(trials=[])
            output = args.out / "perturbed.json"
        else:
            results = dict(demos=used, examples=int((y >= 0).sum()), trials=[])
            output = args.out / "results.json"
        if args.auto_colors:
            results["colors"] = colors
        for mode in ("palette",) if args.auto_colors else ("fixed", "random", *MODES):
            for seed in range(1 if mode == "fixed" or args.smoke else 3):
                t = time.monotonic()
                model = None
                if mode in MODES:
                    checkpoint = args.out / f"{mode}-{seed}.pt"
                    if args.perturb:
                        model = Agent(mode).eval()
                        model.load_state_dict(
                            torch.load(
                                checkpoint, map_location="cpu", weights_only=True
                            )
                        )
                    else:
                        model = fit(mode, seed, x, y)
                        torch.save(model.state_dict(), checkpoint)
                runs = evaluate(
                    cfg,
                    refs,
                    pool,
                    mode,
                    seed,
                    model,
                    DEV if args.smoke else TEST,
                    perturb=args.perturb,
                    colors=colors,
                )
                results["trials"].append(
                    dict(
                        mode="auto" if args.auto_colors else mode, seed=seed, runs=runs
                    )
                )
                print(
                    mode,
                    seed,
                    [sum(r[k] is not None for r in runs) for k in ("north", "east")],
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
                output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
