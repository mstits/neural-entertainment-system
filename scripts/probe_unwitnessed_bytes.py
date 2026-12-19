#!/usr/bin/env python3
"""Re-measure the bytes that `nes_core/src/rewards.rs` asserts win/boss
semantics for, on ROMs where this repo has never witnessed the event.

Every annotation added by the 2026-08-27 Rust provenance pass that cites a
"MEASURED NULL" cites the receipt this script writes. The point is that the
annotation rests on an observation anybody can reproduce here rather than on
a claim about the game.

No game knowledge is used: the driver is uniform random actions (plus a NOOP
arm) from the repo's own shipped start state, and the script reports the
distinct values each address took. It cannot and does not decide what a byte
MEANS — only whether it ever moved.

Exit status (2026-12-18): the script IS the gate behind `make probe-purity`,
so it exits nonzero when its own measurements show the nulls it exists to
reproduce no longer hold -- see the EXIT GATE comment in `main()` for the
exact criterion.

Provenance caveat (2026-12-18, OPEN ITEM): the banked receipt
`docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json` predates the
hash pin below and carries no `rom_sha256`/`start_state_sha256`, while the
Makefile's probe-purity comment claims "DO-10 hash-pinned". The pin applies
to receipts this script writes from 2026-08-27 onward only; the banked file
is identified by filename and seed alone. Re-banking it under the current
code (a fresh run written to the same path, reconciled against the
rewards.rs annotations) is the fix; the Makefile comment is left as-is and
this note is the record of the discrepancy.

    .venv/bin/python scripts/probe_unwitnessed_bytes.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils import box_lock  # noqa: E402

# The receipt the rewards.rs "MEASURED NULL" annotations cite. Read for the
# exit-gate cross-check BEFORE a fresh run (whose default --out is this same
# path) overwrites it.
BANKED_RECEIPT = (REPO / "docs/receipts/purity/"
                  "rust_unwitnessed_probe_2026-08-27.json")

# (label, rom, start-state, {name: addr}, noop_steps, random_steps)
PROBES = [
    (
        "castlevania",
        "roms/Castlevania (USA).nes",
        "roms/Castlevania (USA)_start.state.bin",
        {
            "0x0044_player_health": 0x0044,
            "0x0045_contested": 0x0045,
            "0x0071_hearts": 0x0071,
            "0x01A9_boss_health": 0x01A9,
            "0x0028_stage": 0x0028,
        },
        0,
        20_000,
    ),
    (
        "kid_icarus",
        "roms/Kid Icarus (USA, Europe).nes",
        "roms/Kid Icarus (USA, Europe)_start.state.bin",
        {"0x0130_stage": 0x0130, "0x006B_boss": 0x006B},
        0,
        15_000,
    ),
    (
        "metroid",
        "roms/Metroid (USA).nes",
        "roms/Metroid (USA)_start.state.bin",
        {
            "0x0098_mb_state": 0x0098,
            "0x0099_mb_hits": 0x0099,
            "0x007A_ending_msg": 0x007A,
            "0x007B_credits": 0x007B,
        },
        0,
        15_000,
    ),
    (
        "zelda",
        "roms/Legend of Zelda, The (USA) (Rev A).nes",
        "roms/zelda_start_ctrl.state.bin",
        {"0x0609_song": 0x0609, "0x0672_ganon_defeated": 0x0672},
        600,
        60_000,
    ),
    (
        "kung_fu",
        "roms/Kung Fu (Japan, USA).nes",
        "roms/Kung Fu (Japan, USA)_start.state.bin",
        {"0x0058_floor": 0x0058},
        0,
        15_000,
    ),
    (
        "punch_out",
        "roms/Mike Tyson's Punch-Out!! (Japan, USA) (Rev A).nes",
        "roms/Mike Tyson's Punch-Out!! (Japan, USA) (Rev A)_start.state.bin",
        {"0x0001_match_id": 0x0001, "0x000A_losses": 0x000A,
         "0x0398_opp_hp": 0x0398},
        0,
        15_000,
    ),
    (
        "mega_man",
        "roms/Mega Man 2 (USA).nes",
        "roms/Mega Man 2 (USA)_start.state.bin",
        {"0x06C1_boss_health": 0x06C1, "0x06C0_player_health": 0x06C0,
         "0x00A8_lives": 0x00A8},
        0,
        15_000,
    ),
]


def _run(env, addrs: dict[str, int], steps: int, rng, noop: bool):
    seen = {k: set() for k in addrs}
    for _ in range(steps):
        env.step(0 if noop else rng.randrange(0, 256))
        for name, addr in addrs.items():
            seen[name].add(env.get_ram(addr))
    return seen


def probe_one(label, rom, state, addrs, noop_steps, random_steps, seed):
    from nes_core import NESEnvironment

    rom_p, state_p = REPO / rom, REPO / state
    if not rom_p.exists() or not state_p.exists():
        return {"label": label, "status": "SKIPPED_MISSING_FILE",
                "rom": rom, "state": state}

    # Hash-pin: every receipt says exactly which ROM and start-state
    # bytes produced it, mirroring transition_witness.py:557-560. A
    # probe result is a claim about *these* bytes, not about "the game"
    # by name -- a swapped ROM with the same filename must not be able
    # to stand in for this receipt.
    #
    # 2026-12-18 TOCTOU fix: the bytes are read from disk exactly ONCE
    # below, hashed as read, and the loader is handed THOSE bytes (via a
    # temp file, since NESEnvironment takes paths). Previously the hashes
    # came from one read and NESEnvironment re-read the same paths, so a
    # file swapped in between the two reads was hashed as one thing and
    # simulated as another.
    rom_bytes = rom_p.read_bytes()
    state_bytes = state_p.read_bytes()
    rom_sha256 = hashlib.sha256(rom_bytes).hexdigest()
    start_state_sha256 = hashlib.sha256(state_bytes).hexdigest()

    with tempfile.TemporaryDirectory(prefix="unwitnessed_probe_") as td:
        tdp = Path(td)
        rom_run = tdp / "probe.nes"
        state_run = tdp / "probe.state.bin"
        rom_run.write_bytes(rom_bytes)
        state_run.write_bytes(state_bytes)

        env = NESEnvironment(str(rom_run), 1, str(state_run))
        start = {n: env.get_ram(a) for n, a in addrs.items()}
        rng = random.Random(seed)

        noop_seen = _run(env, addrs, noop_steps, rng, noop=True) if noop_steps else {}

        env = NESEnvironment(str(rom_run), 1, str(state_run))
        rand_seen = _run(env, addrs, random_steps, random.Random(seed), noop=False)

    out = {}
    for name in addrs:
        vals = sorted(rand_seen[name] | set(noop_seen.get(name, ())))
        out[name] = {
            "start_value": start[name],
            "distinct_values": len(vals),
            "values": vals if len(vals) <= 24 else
                      [vals[0], "...", vals[-1]],
            "min": vals[0],
            "max": vals[-1],
            "moved": len(vals) > 1,
        }
    return {
        "label": label, "status": "OK", "rom": rom, "start_state": state,
        "rom_sha256": rom_sha256, "start_state_sha256": start_state_sha256,
        "seed": seed, "noop_steps": noop_steps, "random_steps": random_steps,
        "addresses": out,
    }


def main() -> int:
    box_lock.guard("probe_unwitnessed_bytes")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--out", default="docs/receipts/purity/"
                                     "rust_unwitnessed_probe_2026-08-27.json")
    ap.add_argument("--only", default=None,
                    help="comma-separated labels to run")
    args = ap.parse_args()

    only = set(args.only.split(",")) if args.only else None
    results = []
    for spec in PROBES:
        if only and spec[0] not in only:
            continue
        print(f"[probe] {spec[0]} ...", flush=True)
        r = probe_one(*spec, seed=args.seed)
        results.append(r)
        print(json.dumps(r, indent=2), flush=True)

    # 2026-12-18 EXIT GATE (was: unconditional `return 0`, so `make
    # probe-purity` could never fail). The script's documented job is to
    # reproduce the MEASURED NULLs the rewards.rs provenance annotations
    # cite, so the gate is exactly that and nothing more:
    #   1. A probe that could not run (SKIPPED_MISSING_FILE) fails -- a
    #      gate that silently measures nothing attests nothing.
    #   2. An address the banked receipt recorded as never moving
    #      ("moved": false) must still never move. A null that has started
    #      moving under the same driver and seed falsifies the null the
    #      annotation rests on; that is the receipt's own recorded
    #      criterion, so no threshold is invented here.
    # Deliberately NOT gated: addresses the bank already shows moving
    # (castlevania $0044/$0045/$0071/$0028, punch_out $0398) -- those are
    # live bytes/controls and a changed value distribution is a
    # measurement, not a violation.
    # The bank is read before the fresh run overwrites it (the default
    # --out IS the banked path). A full run (no --only) with the bank
    # missing or unreadable also fails: the cross-check is the gate. An
    # --only run is a manual/dev probe and warns instead. On a violation,
    # reconcile the affected rewards.rs annotation before re-running with
    # the default --out, or the moved byte becomes the new baseline and
    # the gate goes green.
    bank_moved: dict[str, dict[str, bool]] = {}
    bank_ok = False
    if BANKED_RECEIPT.exists():
        try:
            banked = json.loads(BANKED_RECEIPT.read_text())
            for r in banked.get("results", []):
                if r.get("status") == "OK":
                    bank_moved[r["label"]] = {
                        n: a["moved"] for n, a in r.get("addresses", {}).items()}
            bank_ok = True
        except (OSError, ValueError, KeyError, TypeError):
            bank_ok = False
    if not bank_ok:
        msg = (f"[gate] banked receipt unreadable or absent: {BANKED_RECEIPT}"
               " -- null cross-check cannot run")
        if only:
            print(f"[gate] WARNING: {msg} (--only run; not gating on it)")
        else:
            print(f"[gate] FAIL: {msg}")
            _write_receipt(args, results)
            return 1

    failures: list[str] = []
    for r in results:
        if r.get("status") != "OK":
            failures.append(f"{r['label']}: status {r.get('status')}")
            continue
        prev = bank_moved.get(r["label"], {})
        for name, a in r["addresses"].items():
            if a["moved"] and prev.get(name) is False:
                failures.append(
                    f"{r['label']} {name}: banked as never moving, "
                    "now moved under the same driver")
    if failures:
        print("[gate] FAIL: measured nulls no longer hold:")
        for f in failures:
            print(f"  - {f}")
    else:
        print(f"[gate] OK: {len(results)} probe(s), "
              "every banked null still holds")

    _write_receipt(args, results)
    return 1 if failures else 0


def _write_receipt(args, results: list[dict]) -> None:
    doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproduce the nulls the 2026-08-27 rewards.rs provenance "
                   "annotations cite. Uniform-random driving from the shipped "
                   "start states; no game knowledge used.",
        "driver": "uniform random action bitmask 0..255 (plus a NOOP arm "
                  "where noop_steps > 0)",
        "results": results,
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
