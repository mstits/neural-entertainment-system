"""The frame-level dungeon test, reproducible from this repo alone.

Replays the three committed tapes from the committed root state and prints
the numbers that separate a DUNGEON room from a CAVE and from the overworld
screen the walk stepped off. No RAM byte enters the test.

    python docs/receipts/zelda_l1/door/frame_test.py

Writes frame_test.json beside itself.
"""
import sys, json, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import numpy as np, yaml, nes_core                                   # noqa: E402
import go_explore_solve as G                                         # noqa: E402

CFG = yaml.safe_load((REPO / "configs/zelda_l1_roomgraph.yaml").read_text())
RF = CFG["solve"]["room_fp"]
IDM = G.room_identity_mask(RF)
KEEP = G.room_fp_keep_mask(RF["hud"])
FS = int(CFG["frame_skip"])
ROM = REPO / "roms/Legend of Zelda, The (USA) (Rev A).nes"
ROOT = REPO / "roms/zelda_start.state.bin"

#: the HUD map-panel tiles, the same 50 the 2026-09-03 mint receipts read
MAP_PANEL = [32 * r + c for r in range(2, 7) for c in range(2, 12)]
#: the status bar's label row, where a dungeon prints LEVEL-n
LABEL_ROW = [32 * 2 + c for c in range(32)]

TAPES = [("dungeon_entry", "zelda_l1_entrance.tape.bin", 0),
         ("overworld_screen_0x37", "zelda_l1_before.tape.bin", 2),
         ("sword_cave_control", "zelda_l1_cave_control.tape.bin", 2)]


def text(bs):
    """Zelda's text tiles: 0x00-0x09 are '0'-'9', 0x0A-0x23 are 'A'-'Z'."""
    out = []
    for b in bs:
        if b <= 0x09:
            out.append(chr(0x30 + b))
        elif 0x0A <= b <= 0x23:
            out.append(chr(ord("A") + b - 0x0A))
        elif b == 0x24:
            out.append(" ")
        else:
            out.append(".")
    return "".join(out).strip()


def replay(tape, extra):
    e = nes_core.NESEnvironment(str(ROM), frame_skip=FS)
    e.set_odometer_enabled(True)
    e.load_state(ROOT.read_bytes())
    for m in tape:
        e.step(int(m))
    for _ in range(extra):
        e.step(0)
    return e


def report(path, extra):
    tape = (HERE / path).read_bytes()
    e = replay(tape, extra)
    nt = bytes(e.peek_nametables())
    f = e.get_frame()
    play = f[64:64 + 176].astype(np.int32)
    near_black = (play.sum(axis=2) < 40).reshape(11, 16, 16, 16).mean(axis=(1, 3))
    blocks = [[int(bc), int(br)] for br in range(11) for bc in range(16)
              if near_black[br, bc] > 0.85]
    return {
        "tape": path,
        "tape_steps_at_frame_skip_4": len(tape),
        "tape_sha256": hashlib.sha256(tape).hexdigest(),
        "state_sha256": hashlib.sha256(bytes(e.save_state())).hexdigest(),
        "frame_raw_rgb_sha256": hashlib.sha256(f.tobytes()).hexdigest(),
        "room_identity": "%016x" % G.nt_fingerprint(nt, IDM),
        "hud_overlay_byte": int(G.hud_signature(nt, KEEP)),
        "map_panel_sig": hashlib.blake2b(
            bytes(nt[i] for i in MAP_PANEL), digest_size=2).hexdigest(),
        "map_panel_nonblank_tiles": sum(1 for i in MAP_PANEL if nt[i] != 0x24),
        "status_label_row": text(bytes(nt[i] for i in LABEL_ROW)),
        "near_black_block_count": len(blocks),
        "near_black_blocks": blocks if len(blocks) <= 8 else blocks[:8] + ["..."],
    }


def main():
    out = {"room_fp_config_sha": G.room_fp_config_sha(RF),
           "frame_skip": FS, "settle": int(RF["settle"]),
           "rom_sha256": hashlib.sha256(ROM.read_bytes()).hexdigest(),
           "root_state_sha256": hashlib.sha256(ROOT.read_bytes()).hexdigest()}
    for name, path, extra in TAPES:
        out[name] = report(path, extra)
    (HERE / "frame_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
