"""Read the grant's verdict off the landed forge_gate.

Independent path first: S is recomputed for every block from that block's
own committed progress.jsonl (17 rows, mean of `cells`), never from the
receipt's own S field or its S_grid, then checked against both.
"""
import json
import statistics
import sys
from pathlib import Path

REPO = Path("/Users/stits/Documents/macos-emulation-and-training")
sys.path.insert(0, str(REPO))

from src.forge.loop import forge_gate                      # noqa: E402
from src.forge.interval import pooled_sigma, student_t_quantile  # noqa: E402
from src.forge import registry as reg                      # noqa: E402

G2 = REPO / "docs/receipts/forge/cv_hall_g2"
blocks = sorted(p for p in G2.iterdir()
                if p.is_dir() and p.name.startswith("g2_block"))

rows = []
for d in blocks:
    prog = [json.loads(l) for l in
            (d / "pilot_0/progress.jsonl").read_text().splitlines() if l.strip()]
    cells = [r["cells"] for r in prog]
    s_indep = round(sum(cells) / len(cells), 4)

    receipt = json.loads((d / "cycle_receipt.json").read_text())
    pilot = receipt["proposals"][0]["receipt"]
    s_receipt = pilot["S"]
    grid = pilot["S_grid"]
    s_grid = round(sum(g["cells"] for g in grid) / len(grid), 4)

    readme = (d / "README.md").read_text()
    s_readme = float([l for l in readme.splitlines()
                      if l.startswith("- S ")][0].split(":")[-1].strip())

    rows.append({
        "block_id": d.name,
        "arm": pilot["arm_id"],
        "n_rows": len(prog),
        "S_from_progress_jsonl": s_indep,
        "S_from_receipt_S_grid": s_grid,
        "S_declared_in_receipt": s_receipt,
        "S_declared_in_README": s_readme,
        "agree": (s_indep == s_grid == round(s_receipt, 4) == round(s_readme, 4)),
        "grid_elapsed": [g["elapsed_s"] for g in grid],
        "prog_elapsed": [r["elapsed_s"] for r in prog],
        "commit": receipt["commit"],
        "grant_entry": receipt["grant_entry"],
        "grant_allowed": pilot["grant_ceiling"]["allowed"],
        "root_before": pilot["root_state_sha256_before"],
        "root_after": pilot["root_state_sha256_after"],
        "aborted": pilot["aborted"],
        "watchdog_trips": pilot["watchdog_trips"],
        "pc_caught": receipt["positive_control_block"]["positive_control"]["caught"],
        "pc_trips": receipt["positive_control_watchdog_trips"],
        "run_lock_hours_cycle": receipt["run_lock_hours"],
        "stop": pilot["stop"],
        "cycle_verdict": receipt["cycle_verdict"],
        "stop_reason": receipt["stop_reason"],
        "frozen_sha": pilot["proposal_frozen_sha256"],
        "ratio_reason": receipt["ratio_reason"],
    })

print("== per-block independent re-derivation of S ==")
bad = [r for r in rows if not r["agree"]]
for r in rows:
    print(f"{r['block_id']:44s} {r['arm']:8s} rows={r['n_rows']:3d} "
          f"S_progress={r['S_from_progress_jsonl']:10.4f} "
          f"S_grid={r['S_from_receipt_S_grid']:10.4f} "
          f"S_receipt={r['S_declared_in_receipt']:10.4f} "
          f"S_README={r['S_declared_in_README']:10.4f} agree={r['agree']}")
print(f"disagreements: {len(bad)}")

grid_shapes = {tuple(r["grid_elapsed"]) for r in rows}
prog_shapes = {tuple(r["prog_elapsed"]) for r in rows}
print(f"distinct grid shapes: {len(grid_shapes)} -> {sorted(grid_shapes)[0]}")
print(f"grid == progress elapsed for every block: "
      f"{all(r['grid_elapsed'] == r['prog_elapsed'] for r in rows)}")

print("\n== invariants across the 20 blocks ==")
for key in ("commit", "grant_entry", "grant_allowed", "root_before",
            "root_after", "aborted", "watchdog_trips", "pc_caught",
            "pc_trips", "stop", "cycle_verdict", "stop_reason",
            "ratio_reason"):
    vals = sorted({str(r[key]) for r in rows})
    print(f"{key:22s}: {vals}")
print("frozen sha per arm:")
for arm in ("baseline", "ortho"):
    print(f"  {arm:9s}: {sorted({r['frozen_sha'] for r in rows if r['arm']==arm})}")

arms = {}
for r in rows:
    arms.setdefault(r["arm"], []).append(r["S_from_progress_jsonl"])
print("\n== arm samples (independent S, in block order) ==")
for a, v in arms.items():
    print(f"{a:9s} m={len(v):2d} mean={statistics.mean(v):.4f} "
          f"sd={statistics.stdev(v):.4f}")
    print(f"          {v}")

print("\n== primary: argmax ranking on S ==")
rank = sorted(arms.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True)
for i, (a, v) in enumerate(rank, 1):
    print(f"  {i}. {a:9s} mean(S) = {statistics.mean(v):.4f}")
best = rank[0][0]
print(f"  argmax A_n+1 = {best}")

REF = "baseline"
DELTA_MIN = 179.1
pool = pooled_sigma([arms[a] for a in sorted(arms)])
print(f"\n== sigma_pool over every arm in the grant ==")
print(f"  sigma_pool = {pool['sigma']:.4f} cells on df = {pool['df']} "
      f"(n_blocks {pool['n_blocks']}, k_arms {pool['k_arms']})")
print(f"  t(0.975, {pool['df']}) = {student_t_quantile(0.975, pool['df']):.6f}")

ref_mean = statistics.mean(arms[REF])
print(f"\n== secondary: interval rule vs the reference arm, delta_min = "
      f"{DELTA_MIN} cells ==")
print(f"  reference arm {REF} mean(S) = {ref_mean:.4f}; "
      f"delta_min as a share of it = {100*DELTA_MIN/ref_mean:.4f} percent")

proposal = {"gate": {"stage2": {"rule": reg.GATE_RULE_INTERVAL,
                                "delta_min": DELTA_MIN}}}
pooled_readings = [{"n_obs": len(arms[a]), "block_values": arms[a]}
                   for a in sorted(arms)]

out = {"rows": rows, "arms": arms, "pool": pool, "best": best,
       "verdicts": {}}
for a in sorted(arms):
    if a == REF:
        continue
    gate = forge_gate(
        proposal,
        {"n_obs": len(arms[a]), "block_values": arms[a], "stage3_true": False},
        {"n_obs": len(arms[REF]), "block_values": arms[REF],
         "stage3_true": False},
        auditable=True,
        pooled_readings=pooled_readings,
    )
    iv = gate["stage2_interval"]
    print(f"\n  {a} vs {REF}")
    print(f"    D          = {iv['d']:.4f} cells "
          f"({100*iv['d']/ref_mean:+.4f} percent of the reference mean)")
    print(f"    sigma_pool = {iv['sigma_pool']:.4f} on df {iv['df']} "
          f"(k_arms {iv['k_arms']}, n_blocks {iv['n_blocks']})")
    print(f"    SE         = {iv['se']:.4f}  "
          f"(= sigma_pool * sqrt(1/{iv['m_pilot']} + 1/{iv['m_control']}))")
    print(f"    t_crit     = {iv['t_crit']:.6f}   half_width = "
          f"{iv['half_width']:.4f}")
    print(f"    95% CI     = [{iv['ci_low']:.4f}, {iv['ci_high']:.4f}] cells")
    print(f"               = [{100*iv['ci_low']/ref_mean:+.4f}, "
          f"{100*iv['ci_high']/ref_mean:+.4f}] percent")
    print(f"    delta_min  = {iv['delta_min']}")
    print(f"    stage1={gate['stage1']} stage2={gate['stage2']} "
          f"stage3={gate['stage3']}")
    print(f"    VERDICT    = {gate['verdict']}")
    out["verdicts"][a] = {"gate": gate, "interval": iv}

# the k = 2 gap the argmax names, in the grant's own units
gap = statistics.mean(arms[best]) - ref_mean
print(f"\n== gap the argmax names ==")
print(f"  {best} over {REF}: {gap:.4f} cells = "
       f"{100*gap/ref_mean:.4f} percent of the reference arm's "
       f"time-averaged coverage")
print(f"  grant's k=2 argmax resolving power at delta=0.05: 6.18 percent")
print(f"  grant's k=2 interval 80 percent power points: VALIDATED above "
       f"13.07 percent, FAIL below -1.78 percent")

(Path(__file__).parent / "analysis.json").write_text(
    json.dumps(out, indent=2, sort_keys=True, default=str))
print("\nwrote analysis.json")
