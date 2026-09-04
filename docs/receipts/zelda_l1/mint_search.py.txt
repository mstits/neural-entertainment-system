"""Directed overworld screen-graph search for the Level 1 entrance.

Hand-driven-equivalent minting aid: RAM $00EB (overworld screen index),
$0606 (current level) and $0010 (game mode) are read ONLY to steer the
walk and to stop it. They enter no profile, no cell key and no claim.
The entrance itself is witnessed on the frame (see mint receipt).
"""
from __future__ import annotations
import sys, os, time, json, hashlib, heapq
from pathlib import Path
import multiprocessing as mp

REPO = Path("/Users/stits/Documents/macos-emulation-and-training")
OUT = Path("/Volumes/backup 2026/agent-scratch/resolve-2026-09-03/zelda-l1-run")
sys.path.insert(0, str(REPO))
ROM = str(REPO / "roms/Legend of Zelda, The (USA) (Rev A).nes")

BTN = {"a":0x01,"b":0x02,"select":0x04,"start":0x08,
       "up":0x10,"down":0x20,"left":0x40,"right":0x80,"noop":0x00}
DIRS = ["up","down","left","right"]
PERP = {"up":["left","right"],"down":["left","right"],
        "left":["up","down"],"right":["up","down"]}

def macros():
    out = []
    # coarse: cross a screen edge
    for d in DIRS:
        for p in PERP[d]:
            for j in (0,24,48,72,96,120,144,168):
                out.append(((p,j),(d,320)))
    # fine: dense cave/dungeon-mouth sweep. Slide laterally in 8-frame
    # steps, then push straight in. A dungeon mouth is a one-tile-wide
    # opening the coarse set steps over.
    for lat in ("left","right"):
        for k in range(0, 208, 8):
            for d in ("up","down"):
                out.append(((lat,k),(d,220)))
    return out
MACROS = macros()

_env = None
def _init():
    global _env, OW_SIG
    import nes_core
    _env = nes_core.NESEnvironment(ROM, frame_skip=1)
    OW_SIG = os.environ.get("OW_SIG")

import hashlib as _h
MINIMAP = [32*r + c for r in range(2, 7) for c in range(2, 12)]
OW_SIG = None  # set in _init from the committed overworld root

def hud_sig(env):
    """2-byte digest of the HUD map-panel tiles (nametable 0, tile rows
    2..6, cols 2..11). A hardware surface, not RAM. The overworld grey
    minimap and a dungeon map panel are different tiles, so this
    separates 'in a dungeon' from 'on the overworld or in a cave'
    without reading a single system-RAM byte."""
    nt = bytes(env.peek_nametables())
    return _h.blake2b(bytes(nt[i] for i in MINIMAP), digest_size=2).hexdigest()

def key_of(ram, env):
    return (hud_sig(env), int(ram[0xEB]), int(ram[0x10]))

def run_macro(args):
    """(node_id, state_bytes, macro_idx) -> (node_id, macro_idx, finds)
    finds = [(key, state_bytes, actions_bytes, ram_probe)]"""
    node_id, state, mi = args
    global _env
    _env.load_state(state)
    seq = MACROS[mi]
    acts = bytearray()
    finds = []
    seen_local = set()
    r = _env.get_ram_range(0, 0x800)
    seen_local.add(key_of(r, _env))
    for name, n in seq:
        m = BTN[name]
        for i in range(n):
            _env.step(m); acts.append(m)
            if (i & 3) == 3:
                r = _env.get_ram_range(0, 0x800)
                k = key_of(r, _env)
                if k not in seen_local:
                    seen_local.add(k)
                    # settle 24 frames so the state is a stable arrival
                    for _ in range(24):
                        _env.step(0); acts.append(0)
                    r2 = _env.get_ram_range(0, 0x800)
                    k2 = key_of(r2, _env)
                    seen_local.add(k2)
                    finds.append((k2, bytes(_env.save_state()), bytes(acts),
                                  {"lvl": int(r2[0x606]), "eb": int(r2[0xEB]),
                                   "mode": int(r2[0x10]), "hearts": int(r2[0x66F]),
                                   "x": int(r2[0x70]), "y": int(r2[0x84])}))
                    if k2[0] != OW_SIG:
                        return (node_id, mi, finds)
    return (node_id, mi, finds)

GOAL = (3, 7)  # row, col of the screen Level 1 is believed to sit on (0x37)
def prio(eb):
    row, col = eb >> 4, eb & 0xF
    return abs(row - GOAL[0]) + abs(col - GOAL[1])

def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 900.0
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    root_name = "zelda_start.state.bin"
    root = (REPO / "roms" / root_name).read_bytes()
    t0 = time.time()
    nodes = {}          # key -> dict(state, acts, parent)
    import nes_core
    e0 = nes_core.NESEnvironment(ROM, frame_skip=1); e0.load_state(root)
    for _ in range(8): e0.step(0)
    r0 = e0.get_ram_range(0, 0x800); k0 = key_of(r0, e0)
    globals()["OW_SIG"] = k0[0]
    os.environ["OW_SIG"] = k0[0]
    nodes[k0] = {"state": bytes(e0.save_state()), "acts": b"\x00"*8, "parent": None}
    pq = [(prio(k0[1]), 0, k0)]
    ctr = 1
    win = None
    done_pairs = set()
    pool = mp.Pool(nw, initializer=_init)
    log = open(OUT / "logs" / "mint_search.log", "w", buffering=1)
    try:
        while pq and time.time() - t0 < budget and win is None:
            batch = []
            picked = []
            while pq and len(picked) < max(1, nw // 2):
                picked.append(heapq.heappop(pq)[2])
            for k in picked:
                for mi in range(len(MACROS)):
                    if (k, mi) in done_pairs: continue
                    done_pairs.add((k, mi))
                    batch.append((k, nodes[k]["state"], mi))
            if not batch: break
            for node_id, mi, finds in pool.imap_unordered(run_macro, batch, chunksize=2):
                for k2, st, acts, probe in finds:
                    if k2 in nodes: continue
                    nodes[k2] = {"state": st,
                                 "acts": nodes[node_id]["acts"] + acts,
                                 "parent": node_id}
                    heapq.heappush(pq, (prio(k2[1]), ctr, k2)); ctr += 1
                    log.write(f"{time.time()-t0:7.1f}s new {k2} probe={probe} "
                              f"tape={len(nodes[k2]['acts'])}\n")
                    if k2[0] != OW_SIG:
                        win = k2
                if win: break
            log.write(f"{time.time()-t0:7.1f}s nodes={len(nodes)} "
                      f"screens={len({k[1] for k in nodes if k[0]==k0[0]})} pq={len(pq)}\n")
    finally:
        pool.terminate(); pool.join()
    res = {"ow_sig": k0[0], "elapsed_s": round(time.time()-t0,1), "nodes": len(nodes),
           "root_state": root_name,
           "root_sha256": hashlib.sha256(root).hexdigest(),
           "rom_sha256": hashlib.sha256(Path(ROM).read_bytes()).hexdigest(),
           "distinct_overworld_screens": sorted({k[1] for k in nodes if k[0]==k0[0]}),
           "win": list(win) if win else None}
    if win:
        n = nodes[win]
        (OUT/"state"/"zelda_l1_entrance.state.bin").write_bytes(n["state"])
        (OUT/"state"/"zelda_l1_entrance.tape.bin").write_bytes(n["acts"])
        res["entrance_state_sha256"] = hashlib.sha256(n["state"]).hexdigest()
        res["entrance_tape_sha256"] = hashlib.sha256(n["acts"]).hexdigest()
        res["entrance_tape_frames"] = len(n["acts"])
        # chain of keys back to root
        chain = []; c = win
        while c is not None:
            chain.append(list(c)); c = nodes[c]["parent"]
        res["chain"] = list(reversed(chain))
    else:
        # deepest = the node closest to GOAL
        best = min(nodes, key=lambda k: prio(k[1]))
        res["screens_at_goal"] = [f"0x{k[1]:02x}" for k in nodes if prio(k[1]) == 0]
        res["closest_screen"] = f"0x{best[1]:02x}"
        res["closest_prio"] = prio(best[1])
    (OUT/"mint_search.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k:v for k,v in res.items() if k!="chain"}, indent=2))
    log.close()

if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
