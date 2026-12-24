"""Continuous replay checks. Only the end-to-end test needs local game files."""

import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("nes_core")
from scripts.verify_adventure import digest, replay


def test_corrupt_input_rejected_before_emulation(tmp_path):
    rom = tmp_path / "rom"
    root = tmp_path / "root"
    rom.write_bytes(b"test")
    root.write_bytes(b"save")
    profile = {"rom_path": rom, "start_state_path": root}
    receipt = {"rom_sha256": digest(b"test"), "root_sha256": digest(b"save"),
               "masks_hex": "01", "tape_sha256": digest(b"\x00")}
    with pytest.raises(ValueError, match="tape digest mismatch"):
        replay(profile, receipt)


def test_continuous_route():
    profile = yaml.safe_load(Path("configs/zelda_adventure.yaml").read_text())
    assert not profile["solve"]["room_fp"].get("one_way_door")
    assert profile["solve"]["level_key"] == []
    receipt = json.loads(Path("docs/receipts/zelda_adventure/route.json").read_text())
    for key in ("rom_path", "start_state_path"):
        if not Path(profile[key]).is_file():
            pytest.skip(f"missing local {key}")
    assert replay(profile, receipt) == receipt["endpoint"]
