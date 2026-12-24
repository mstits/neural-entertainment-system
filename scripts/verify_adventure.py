"""Replay a plain controller receipt from one local save, without restores."""

import argparse
import hashlib
import json
from pathlib import Path

import nes_core
import yaml


def digest(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def replay(profile, receipt):
    rom = Path(profile["rom_path"])
    state = Path(profile["start_state_path"]).read_bytes()
    tape = bytes.fromhex(receipt["masks_hex"])
    for name, data in (("rom", rom.read_bytes()), ("root", state), ("tape", tape)):
        if digest(data) != receipt[name + "_sha256"]:
            raise ValueError(f"{name} digest mismatch")
    if len(tape) != receipt["steps"] or profile["frame_skip"] != receipt["frame_skip"]:
        raise ValueError("step count or frame skip mismatch")
    env = nes_core.NESEnvironment(str(rom), frame_skip=profile["frame_skip"])
    env.set_odometer_enabled(True)
    env.load_state(state)
    for mask in tape:
        env.step(mask)
    return {
        "ram": digest(env.get_ram_range(0, 2048)),
        "nametables": digest(env.peek_nametables()),
        "rgb": digest(env.get_frame()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path("configs/zelda_adventure.yaml"))
    parser.add_argument("--receipt", type=Path,
                        default=Path("docs/receipts/zelda_adventure/route.json"))
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    actual = replay(yaml.safe_load(args.profile.read_text()), receipt)
    for name, value in actual.items():
        if receipt["endpoint"][name] != value:
            raise SystemExit(f"{name} mismatch: got {value}")
    print(f"Verified {receipt['steps']} inputs from one save. RAM, nametables and RGB match.")


if __name__ == "__main__":
    main()
