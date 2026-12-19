"""Generate `configs/auto/<rom>.yaml` stubs for every ROM in the
`advances` bucket of `playability_sweep_v3.json`.

Each stub carries the metadata that's mechanical to extract — MD5
hash, mapper number, iNES vs NES 2.0 flag, battery flag — plus a
default `generic_exploration` reward profile. Hand-tuned reward
profiles for specific games (mario, zelda, contra, megaman,
castlevania, metroid) live in `configs/` directly and take precedence
when the ROM filename matches one of those titles.

Output is one YAML per ROM in `configs/auto/`. Designed as starting
points for hand-tuning, not as production training profiles.

A stub that has been hand-tuned is kept, not rewritten. The script keeps
no record of what it wrote beyond the file itself, so the mark of a
hand edit is the content: a target whose text differs from the stub a
fresh run would produce for the same ROM is left alone and named in the
output. `--force` overwrites those too.

Usage:
    python scripts/gen_auto_configs.py [--out-dir configs/auto]
                                       [--sweep playability_sweep_v3.json]
                                       [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROMS_DIR = REPO / "roms"

# Names that already have hand-crafted reward profiles in configs/.
# We skip generating auto-stubs for these so they don't shadow the
# real config.
HAND_CRAFTED = {"mario", "zelda", "contra", "megaman", "castlevania", "metroid"}


def parse_header(rom_path: Path) -> dict:
    """Return iNES/NES 2.0 metadata for a single ROM."""
    data = rom_path.read_bytes()
    if len(data) < 16:
        return {"error": "header too short"}
    if data[:4] != b"NES\x1a":
        return {"error": "bad magic"}
    flags6 = data[6]
    flags7 = data[7]
    flags8 = data[8]
    flags10 = data[10]
    is_nes20 = (flags7 & 0x0C) == 0x08
    if is_nes20:
        mapper = ((flags8 & 0x0F) << 8) | (flags7 & 0xF0) | (flags6 >> 4)
    else:
        mapper = ((flags7 & 0xF0) | (flags6 >> 4))
    battery = bool(flags6 & 0x02)
    md5 = hashlib.md5(data).hexdigest()
    return {
        "md5": md5,
        "mapper": mapper,
        "is_nes20": is_nes20,
        "battery": battery,
        "prg_size_kb": data[4] * 16,
        "chr_size_kb": data[5] * 8,
    }


def slugify(name: str) -> str:
    """Filename-safe slug derived from ROM name."""
    keep = "abcdefghijklmnopqrstuvwxyz0123456789_-"
    s = name.lower().replace(".nes", "").replace(" ", "_")
    return "".join(c if c in keep else "_" for c in s)


def is_hand_crafted(rom_name: str) -> bool:
    low = rom_name.lower()
    return any(tag in low for tag in HAND_CRAFTED)


def is_hand_tuned(out: Path, fresh: str) -> bool:
    """True when `out` exists and no longer reads as the stub this script
    would write for it now.

    A fresh stub and an untouched old stub compare equal, so rewriting
    the latter changes nothing. Any other difference is an edit this
    script did not make, and the caller must not erase it unasked.
    """
    return out.exists() and out.read_text() != fresh


def display_path(path: Path) -> str:
    """Repo-relative form of `path` when it lives under the repo, else absolute."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def gen_yaml_text(rom_name: str, header: dict) -> str:
    """Return YAML text for one ROM's auto-stub."""
    title_clean = rom_name.replace('"', "'").rstrip(".nes").rstrip(".NES")
    nes20_str = "true" if header["is_nes20"] else "false"
    battery_str = "true" if header["battery"] else "false"
    return f"""# AUTO-GENERATED — playability-sweep-derived stub.
# Hand-tune the reward_weights + ram_mapping for productive training.
# Hand-crafted profiles in configs/ (mario, zelda, contra, megaman,
# castlevania, metroid) take precedence over auto-stubs of the same
# game.
name: "{title_clean}"
rom_filename: "{rom_name}"
rom_hashes:
  - "{header['md5']}"

cartridge:
  mapper: {header['mapper']}
  nes20: {nes20_str}
  battery: {battery_str}
  prg_kb: {header['prg_size_kb']}
  chr_kb: {header['chr_size_kb']}

description: >
  Auto-generated training profile from the playability sweep. Uses the
  GenericReward signals (motion proxy via RAM-byte churn, survival
  bonus, time penalty, and auto-detected score-candidate addresses
  during the warmup window). For best results, replace `reward_weights`
  with game-specific signals derived from the ROM's RAM map.

reward_weights:
  # Generic exploration profile. The Rust GenericReward auto-detects
  # which RAM bytes look like score counters (monotonically increasing
  # during a warmup window) and rewards positive deltas on those.
  # 2026-12-18 (pool/FFI audit F2): keys renamed to the generic arm's
  # fail-closed vocabulary names (motion→motion_weight,
  # survival→survival_weight, score→score_weight) and
  # activity_timeout_steps dropped (zelda-only, no generic mapping);
  # values unchanged. The old names were silently inert under
  # GenericReward and are now rejected by the vocabulary gate.
  motion_weight: 0.05
  survival_weight: 0.01
  time_penalty: -0.001
  score_weight: 1.0
  stuck_steps: 240
  warmup_steps: 600

# Default action space — covers all 8 buttons + common combos.
# Trim per-game once you know what controls matter.
action_space:
  - []
  - ["right"]
  - ["left"]
  - ["up"]
  - ["down"]
  - ["A"]
  - ["B"]
  - ["right", "A"]
  - ["right", "B"]
  - ["left", "A"]
  - ["start"]
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sweep", type=Path, default=REPO / "playability_sweep_v3.json",
        help="playability sweep JSON to derive the ROM list from",
    )
    p.add_argument(
        "--out-dir", type=Path, default=REPO / "configs" / "auto",
        help="destination directory for stub YAML files",
    )
    p.add_argument(
        "--bucket", default="advances",
        help="only generate stubs for ROMs in this playability bucket",
    )
    p.add_argument(
        "--force", action="store_true",
        help="overwrite targets that differ from a fresh stub (hand-tuned files)",
    )
    args = p.parse_args()

    if not args.sweep.exists():
        print(f"sweep file missing: {args.sweep}", file=sys.stderr)
        return 1

    sweep = json.loads(args.sweep.read_text())
    target_roms = [r for r in sweep if r.get("bucket") == args.bucket]
    print(f"found {len(target_roms)} ROMs in bucket={args.bucket}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_handcrafted = 0
    skipped_missing = 0
    errored = 0
    kept_hand_tuned: list[Path] = []
    for entry in target_roms:
        rom_name = entry["rom"]
        rom_path = ROMS_DIR / rom_name
        if not rom_path.exists():
            skipped_missing += 1
            continue
        if is_hand_crafted(rom_name):
            skipped_handcrafted += 1
            continue
        try:
            header = parse_header(rom_path)
            if "error" in header:
                errored += 1
                print(f"  skip {rom_name}: header {header['error']}", flush=True)
                continue
        except Exception as exc:
            errored += 1
            print(f"  err  {rom_name}: {exc!s}", flush=True)
            continue

        out = args.out_dir / f"{slugify(rom_name)}.yaml"
        text = gen_yaml_text(rom_name, header)
        if is_hand_tuned(out, text) and not args.force:
            kept_hand_tuned.append(out)
            print(
                f"  keep {rom_name}: {display_path(out)} differs from a fresh "
                f"stub (hand-tuned); pass --force to overwrite",
                flush=True,
            )
            continue
        out.write_text(text)
        written += 1

    print(
        f"\n  wrote   {written:>4d} stubs to {display_path(args.out_dir)}/\n"
        f"  skipped {skipped_handcrafted:>4d} (hand-crafted profile in configs/)\n"
        f"  skipped {skipped_missing:>4d} (ROM file missing)\n"
        f"  kept    {len(kept_hand_tuned):>4d} (hand-tuned, differ from a fresh stub; --force overwrites)\n"
        f"  errored {errored:>4d} (header parse)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
