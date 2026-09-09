"""Re-derive this receipt's table from run/progress.jsonl alone.

    python3 derive_series.py run/progress.jsonl

Nothing here reads the emulator, the archive, or CLAIMS.md. The only
input is the 17 progress rows the smoke block wrote. `band_growth_ok`
is recomputed here by re-implementing `band_growth_stalled` from
scripts/go_explore_solve.py, so the "stall?" column is this file's own
arithmetic over the committed band_cells series and not a value the
solver reported: the solver reports gate_armed, which is the whole
conjunction, and never publishes the conjuncts separately.
"""
import json
import sys


def band_growth_stalled(history, need=3, tol=0.05):
    """Verbatim re-implementation of go_explore_solve.py:3663-3679."""
    hist = [float(h) for h in history]
    if len(hist) < need + 1:
        return False
    peak = max(hist)
    if peak <= 0:
        return False
    window = hist[-(need + 1):]
    return all((b - a) < tol * peak for a, b in zip(window, window[1:]))


def main(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"rows: {len(rows)}")
    head = (f"{'row':>3} {'elapsed_s':>9} {'max_gx':>6} {'cells':>6} "
            f"{'band':>6} {'gain':>6} {'5%peak':>7} {'stall?':>6} "
            f"{'armed':>6} {'armed_s':>7} {'sweeps':>6} {'cand':>5} "
            f"{'admitted':>8}")
    print(head)
    hist, peak, prev = [], 0, None
    for i, d in enumerate(rows, 1):
        band = d["band_cells"]
        hist.append(band)
        peak = max(peak, band)
        gain = "" if prev is None else band - prev
        print(f"{i:>3} {d['elapsed_s']:>9} {d['max_gx_in_max_area']:>6} "
              f"{d['cells']:>6} {band:>6} {str(gain):>6} "
              f"{peak * 0.05:>7.1f} {str(band_growth_stalled(hist)):>6} "
              f"{str(d['gate_armed']):>6} {d['gate_armed_secs']:>7} "
              f"{d['gate_sweeps']:>6} {d['gate_candidates']:>5} "
              f"{d['gate_admitted']:>8}")
        prev = band
    print()
    print("gate_armed true in any row :",
          any(r["gate_armed"] for r in rows))
    print("max gate_armed_secs        :",
          max(r["gate_armed_secs"] for r in rows))
    print("max gate_admitted          :",
          max(r["gate_admitted"] for r in rows))
    print("max gate_sweeps            :",
          max(r["gate_sweeps"] for r in rows))
    print("max gate_candidates        :",
          max(r["gate_candidates"] for r in rows))
    print("distinct max_gx_in_max_area:",
          sorted({r["max_gx_in_max_area"] for r in rows}))
    first_stall = next(
        (i for i in range(1, len(rows) + 1)
         if band_growth_stalled([r["band_cells"] for r in rows[:i]])), None)
    print("first row with band growth stalled:", first_stall,
          "" if first_stall is None
          else f"(elapsed_s {rows[first_stall - 1]['elapsed_s']})")
    adv = [rows[i]["elapsed_s"] for i in range(1, len(rows))
           if rows[i]["max_gx_in_max_area"]
           != rows[i - 1]["max_gx_in_max_area"]]
    print("rows where max_gx_in_max_area changed (elapsed_s):", adv)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run/progress.jsonl")
