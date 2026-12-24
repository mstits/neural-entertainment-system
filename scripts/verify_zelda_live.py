"""Recheck the ordered navigation milestones from controller-only receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from scripts.zelda_live_ablation import (
    BUTTONS,
    LIMIT,
    MODES,
    TEST,
    UP,
    RIGHT,
    LEFT,
    config,
    start,
    scene,
    trees,
)


def references(cfg):
    e = start(cfg, (7, 0))
    frames = [e.get_frame()]
    for mask, count in ((UP, 48), (RIGHT, 58)):
        for _ in range(count):
            e.step(mask)
        frames.append(e.get_frame())
    return [trees(f) for f in frames], [f[64:].astype(np.int16) for f in frames]


def replay(cfg, refs, record):
    masks, images = refs
    env = start(cfg, record["start"])
    tape = bytes.fromhex(record["inputs"])
    if len(tape) != LIMIT or set(tape) - set(BUTTONS):
        raise ValueError("Invalid controller tape")
    found = []
    streak = 0
    errors = []
    for i, b in enumerate(tape, 1):
        env.step(b)
        f = env.get_frame()
        goal = len(found) + 1
        streak = streak + 1 if scene(f, masks) == goal else 0
        if streak == 3:
            # Cross-check with every color in the playfield, ignoring the HUD.
            errors.append(float(np.abs(images[goal] - f[64:]).mean()))
            found.append(i)
            if goal == 2:
                break
            streak = 0
    if found != [record[k] for k in ("north", "east") if record[k] is not None]:
        raise ValueError(f"Milestone mismatch at {record['start']}: {found}")
    if record["east"] is not None and record["north"] is None:
        raise ValueError("East without north")
    return max(errors, default=0)


def validate(data, perturb):
    expected = [
        (m, s)
        for m in ("fixed", "random", *MODES)
        for s in range(1 if m == "fixed" else 3)
    ]
    if "colors" in data:
        expected = [("auto", s) for s in range(3)]
    if [(t["mode"], t["seed"]) for t in data["trials"]] != expected:
        raise ValueError("Missing or duplicate trial")
    for t in data["trials"]:
        if [tuple(r["start"]) for r in t["runs"]] != TEST:
            raise ValueError("Incorrect starting conditions")
        for j, r in enumerate(t["runs"]):
            if perturb and bytes.fromhex(r["inputs"])[8:13] != bytes(
                [LEFT if j % 2 == 0 else RIGHT] * 5
            ):
                raise ValueError("Missing disturbance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    cfg = config()
    refs = references(cfg)
    data = json.loads(args.receipt.read_text())
    validate(data, args.receipt.name == "perturbed.json")
    records = [r for t in data["trials"] for r in t["runs"]]
    with ThreadPoolExecutor(10) as pool:
        errors = list(pool.map(lambda r: replay(cfg, refs, r), records))
    print(
        f"Verified {len(records)} routes. Maximum milestone RGB mean absolute error {max(errors):.3f}/255."
    )
    if max(errors) > 15:
        raise SystemExit("Check milestone RGB mismatch")


if __name__ == "__main__":
    main()
