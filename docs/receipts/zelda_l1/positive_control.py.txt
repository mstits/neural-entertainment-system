"""Positive control for the mint sweep: can the walker enter a cave it is
KNOWN to be standing at? Drives Link across the start screen's x columns
and pushes up, checking the FULL nametable hash (not just the HUD band)
for any screen change. If this cannot enter the sword cave, the sweep's
'no dungeon found' is uninformative."""
import sys, hashlib, json
from pathlib import Path
REPO=Path("/Users/stits/Documents/macos-emulation-and-training"); sys.path.insert(0,str(REPO))
import nes_core
OUT=Path("/Volumes/backup 2026/agent-scratch/resolve-2026-09-03/zelda-l1-run")
ROM=str(REPO/"roms/Legend of Zelda, The (USA) (Rev A).nes")
root=(REPO/"roms/zelda_start.state.bin").read_bytes()
MINIMAP=[32*r+c for r in range(2,7) for c in range(2,12)]
def full(e): return hashlib.blake2b(bytes(e.peek_nametables()),digest_size=4).hexdigest()
def hud(e):
    nt=bytes(e.peek_nametables())
    return hashlib.blake2b(bytes(nt[i] for i in MINIMAP),digest_size=2).hexdigest()
e0=nes_core.NESEnvironment(ROM,frame_skip=1); e0.load_state(root)
for _ in range(24): e0.step(0)
base_full, base_hud = full(e0), hud(e0)
hits=[]
for tx in range(24,240,4):
    e=nes_core.NESEnvironment(ROM,frame_skip=1); e.load_state(root)
    for i in range(300):
        x=int(e.get_ram_range(0,0x800)[0x70])
        if abs(x-tx)<=2: break
        e.step(0x80 if x<tx else 0x40)
    for i in range(300):
        e.step(0x10)
    for _ in range(24): e.step(0)
    r=e.get_ram_range(0,0x800)
    f,h=full(e),hud(e)
    if f!=base_full:
        hits.append({"target_x":tx,"final_x":int(r[0x70]),"final_y":int(r[0x84]),
                     "eb":f"0x{r[0xEB]:02x}","full_nt":f,"hud_sig":h,
                     "hud_changed":h!=base_hud})
res={"base_full_nt":base_full,"base_hud_sig":base_hud,
     "columns_tried":len(range(24,240,4)),
     "columns_that_changed_the_screen":len(hits),
     "distinct_new_screens":sorted({d["full_nt"] for d in hits}),
     "any_hud_change":any(d["hud_changed"] for d in hits),
     "hits":hits[:40]}
(OUT/"positive_control.json").write_text(json.dumps(res,indent=2))
print(json.dumps({k:v for k,v in res.items() if k!="hits"},indent=2))
