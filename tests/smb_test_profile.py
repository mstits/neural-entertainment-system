"""Create a consistent entrance and synthetic tape without a live-show run."""

from pathlib import Path

import yaml


def smoke_profile(source: Path, scratch: Path) -> dict:
    """Prefer the recorded entrance. Otherwise replay the live show's boot inputs."""
    profile = yaml.safe_load(source.read_text())
    repo = source.parents[1]
    if (repo / profile["start_state_path"]).is_file():
        return profile

    # Both the trainer and the synthetic ladder must start from the same
    # state. Keep this temporary boot separate from historical receipts.
    from nes_core import NESEnvironment

    entrance = scratch / "smoke_entrance.state"
    if not entrance.exists():
        env = NESEnvironment(str(repo / profile["rom_path"]))
        env.reset()
        for mask in [0] * 244 + [0x08] * 12 + [0] * 148:
            env.step(mask)
        ram = bytes(env.get_ram_range(0, 2048))
        assert ram[0x770] == 1 and ram[0x75F] == ram[0x75C] == 0, "expected 1-1"
        entrance.write_bytes(bytes(env.save_state()))
    profile["start_state_path"] = str(entrance)
    return profile
