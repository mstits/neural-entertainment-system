"""Pass 3: position-controlled dungeon-mouth sweep.

Phase A rebuilds the overworld screen graph with the coarse macro set.
Phase B, on every screen found, drives Link to each x column in 8px
steps using $0070 as closed-loop feedback and pushes straight in.
$0070/$0084 are the two coordinates this project re-derived by its own
differential (docs/receipts/rediscovery/zelda_coordinates_2026-08-26.json);
they steer the walk and nothing else. The dungeon test is frame-derived:
the HUD map-panel tiles of nametable 0 stop matching the overworld
signature. No RAM byte enters the test.
"""
from __future__ import annotations
import sys, os, time, json, hashlib, heapq
from pathlib import Path
import multiprocessing as mp

REPO = Path("/Users/stits/Documents/macos-emulation-and-training")
OUT = Path("/Volumes/backup 2026/agent-scratch/resolve-2026-09-03/zelda-l1-run")
sys.path.insert(0, str(REPO))
ROM = str(REPO / "roms/Legend of Zelda, The (USA) (Rev A).nes")
BTN = {"up":0x10,"down":0x20,"left":0x40,"right":0x80,"noop":0x00}
MINIMAP = [32*r + c for r in range(2, 7) for c in range(2, 12)]
DIRS = ["up","down","left","right"]
PERP = {"up":["left","right"],"down":["left","right"],
        "left":["up","down"],"right":["up","down"]}
COARSE = [((p,j),(d,320)) for d in DIRS for p in PERP[d]
          for j in (0,24,48,72,96,120,144,168)]
TARGETS = list(range(24, 240, 8))

_env = None; OW = None
# Measured, not assumed: the death / CONTINUE-SAVE-RETRY menu also stops
# matching the overworld HUD signature. It is not a dungeon, and pass 3
# banked it once before this line existed. Frame witness caught it.
DEATH_SIGS = {"5007"}
def _init():
    global _env, OW
    import nes_core
    _env = nes_core.NESEnvironment(ROM, frame_skip=1)
    OW = os.environ["OW_SIG"]

def hud(env):
    nt = bytes(env.peek_nametables())
    return hashlib.blake2b(bytes(nt[i] for i in MINIMAP), digest_size=2).hexdigest()

def keyof(env):
    r = env.get_ram_range(0, 0x800)
    return (hud(env), int(r[0xEB]), int(r[0x10])), r

def _finish(acts, seen):
    global _env
    for _ in range(24):
        _env.step(0); acts.append(0)
    k, r = keyof(_env)
    seen.add(k)
    return (k, bytes(_env.save_state()), bytes(acts),
            {"eb": int(r[0xEB]), "mode": int(r[0x10]), "hearts": int(r[0x66F]),
             "x": int(r[0x70]), "y": int(r[0x84])})

def coarse(args):
    node_id, state, mi = args
    global _env
    _env.load_state(state); acts = bytearray(); finds = []
    k0, _ = keyof(_env); seen = {k0}
    for name, n in COARSE[mi]:
        m = BTN[name]
        for i in range(n):
            _env.step(m); acts.append(m)
            if (i & 3) == 3:
                k, _ = keyof(_env)
                if k not in seen:
                    seen.add(k)
                    f = _finish(acts, seen); finds.append(f)
                    if f[0][0] != OW and f[0][0] not in DEATH_SIGS: return (node_id, mi, finds)
    return (node_id, mi, finds)

def sweep(args):
    """Drive to a target x column, then push in. One (node, target, dir)."""
    node_id, state, ti, di = args
    global _env
    tx = TARGETS[ti]; push = ("up","down")[di]
    _env.load_state(state); acts = bytearray(); finds = []
    k0, _ = keyof(_env); seen = {k0}
    for i in range(260):                      # closed-loop lateral drive
        r = _env.get_ram_range(0, 0x800)
        x = int(r[0x70])
        if abs(x - tx) <= 3: break
        m = BTN["right"] if x < tx else BTN["left"]
        _env.step(m); acts.append(m)
        if (i & 3) == 3:
            k, _ = keyof(_env)
            if k not in seen:
                seen.add(k); f = _finish(acts, seen); finds.append(f)
                if f[0][0] != OW and f[0][0] not in DEATH_SIGS:
                    return (node_id, ti, di, finds)
                return (node_id, ti, di, finds)   # left the screen; abandon
    m = BTN[push]
    for i in range(260):
        _env.step(m); acts.append(m)
        if (i & 3) == 3:
            k, _ = keyof(_env)
            if k not in seen:
                seen.add(k); f = _finish(acts, seen); finds.append(f)
                if f[0][0] != OW and f[0][0] not in DEATH_SIGS:
                    return (node_id, ti, di, finds)
                break
    return (node_id, ti, di, finds)

def main():
    a_budget = float(sys.argv[1]); b_budget = float(sys.argv[2]); nw = int(sys.argv[3])
    root = (REPO / "roms/zelda_start.state.bin").read_bytes()
    import nes_core
    e0 = nes_core.NESEnvironment(ROM, frame_skip=1); e0.load_state(root)
    for _ in range(8): e0.step(0)
    k0, _ = keyof(e0)
    os.environ["OW_SIG"] = k0[0]
    globals()["OW"] = k0[0]
    nodes = {k0: {"state": bytes(e0.save_state()), "acts": b"\x00"*8, "parent": None}}
    log = open(OUT / "logs" / "mint_sweep.log", "w", buffering=1)
    pool = mp.Pool(nw, initializer=_init)
    t0 = time.time(); win = None
    def absorb(finds, node_id):
        nonlocal win
        for k2, st, acts, probe in finds:
            if k2 in nodes: continue
            nodes[k2] = {"state": st, "acts": nodes[node_id]["acts"] + acts,
                         "parent": node_id}
            log.write(f"{time.time()-t0:7.1f}s new {k2} {probe} tape={len(nodes[k2]['acts'])}\n")
            if k2[0] != OW and k2[0] not in DEATH_SIGS: win = k2
    try:
        # ---- phase A
        pq = [(0, 0, k0)]; ctr = 1; done = set()
        while pq and time.time() - t0 < a_budget and win is None:
            picked = [heapq.heappop(pq)[2] for _ in range(min(len(pq), max(1, nw//2)))]
            batch = [(k, nodes[k]["state"], mi) for k in picked
                     for mi in range(len(COARSE)) if (k, mi) not in done
                     and not done.add((k, mi))]
            if not batch: continue
            before = set(nodes)
            for node_id, mi, finds in pool.imap_unordered(coarse, batch, chunksize=2):
                absorb(finds, node_id)
                if win: break
            for k in set(nodes) - before:
                heapq.heappush(pq, (0, ctr, k)); ctr += 1
            log.write(f"{time.time()-t0:7.1f}s phaseA nodes={len(nodes)} pq={len(pq)}\n")
        log.write(f"{time.time()-t0:7.1f}s PHASE A DONE nodes={len(nodes)}\n")
        # ---- phase B
        swept = set()
        while win is None and time.time() - t0 < a_budget + b_budget:
            todo = [(k, nodes[k]["state"], ti, di) for k in list(nodes)
                    if k not in swept and k[0] not in DEATH_SIGS
                    for ti in range(len(TARGETS)) for di in (0, 1)]
            if not todo: break
            for k in list(nodes): swept.add(k)
            log.write(f"{time.time()-t0:7.1f}s phaseB tasks={len(todo)}\n")
            for node_id, ti, di, finds in pool.imap_unordered(sweep, todo, chunksize=4):
                absorb(finds, node_id)
                if win: break
                if time.time() - t0 > a_budget + b_budget: break
    finally:
        pool.terminate(); pool.join()
    res = {"ow_sig": k0[0], "elapsed_s": round(time.time()-t0, 1),
           "nodes": len(nodes),
           "root_state": "zelda_start.state.bin",
           "root_sha256": hashlib.sha256(root).hexdigest(),
           "rom_sha256": hashlib.sha256(Path(ROM).read_bytes()).hexdigest(),
           "distinct_overworld_screens": sorted({f"0x{k[1]:02x}" for k in nodes if k[0] == k0[0]}),
           "death_nodes": len([k for k in nodes if k[0] in DEATH_SIGS]),
           "win": list(win) if win else None}
    if win:
        n = nodes[win]
        (OUT/"state"/"zelda_l1_entrance.state.bin").write_bytes(n["state"])
        (OUT/"state"/"zelda_l1_entrance.tape.bin").write_bytes(n["acts"])
        res["entrance_state_sha256"] = hashlib.sha256(n["state"]).hexdigest()
        res["entrance_tape_sha256"] = hashlib.sha256(n["acts"]).hexdigest()
        res["entrance_tape_frames"] = len(n["acts"])
        chain = []; c = win
        while c is not None:
            chain.append([c[0], f"0x{c[1]:02x}", c[2]]); c = nodes[c]["parent"]
        res["chain"] = list(reversed(chain))
    (OUT/"mint_sweep.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "chain"}, indent=2))
    log.close()

if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
