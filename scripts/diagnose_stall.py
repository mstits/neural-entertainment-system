#!/usr/bin/env python3
"""Turn a stalled run's diagnosis bundle into an agent-ready brief.

The T1 loop's last leg (docs/proposals/DIAGNOSIS_DISPATCH_T1_2026-12-17.md):
the solver's stall watchdog writes a bundle JSON via
``src.training.diagnosis_bundle``; this script reads it -- or builds it on
the spot from a run directory -- and prints the brief a deciding reader
(human or agent) acts on. It dispatches to a reader; it does not run
one, and it arms nothing.

    python scripts/diagnose_stall.py --run runs/cv_hall_ortho_ctrl
    python scripts/diagnose_stall.py --bundle runs/cv_hall_ortho_ctrl/diagnosis/bundle_e001200_a1b2c3d4.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.training.diagnosis_bundle import (  # noqa: E402
    build_bundle,
    REQUIRED_RECEIPTS,
)


def _fmt_evidence(ev: dict) -> list[str]:
    out = []
    for key in ("cells", "solutions", "max_area", "max_gx_in_max_area",
                "max_sect", "stall_flat_windows", "elapsed_s"):
        if ev.get(key) is not None:
            out.append(f"  {key}: {ev[key]}")
    for key in ("cells_first_last", "sps_first_last"):
        if ev.get(key):
            out.append(f"  {key}: {ev[key][0]} -> {ev[key][1]}")
    if ev.get("c_local") is not None:
        out.append(f"  c_local: {ev['c_local']} (band {ev.get('c_local_band')},"
                   f" delta {ev.get('c_local_delta')})")
    if not out:
        out.append("  (no progress telemetry -- the run died before its "
                   "first flush; the discriminator below is the only "
                   "instrument that applies)")
    return out


def format_brief(bundle: dict) -> str:
    """The markdown brief: verdict, evidence, arms, receipts, questions."""
    L: list[str] = []
    L.append("# Diagnosis brief -- stalled solver run")
    L.append("")
    L.append(f"Run: `{bundle['run_dir']}` "
             f"(built {bundle.get('built_at')}, schema "
             f"v{bundle.get('schema_version')})")
    L.append("")
    L.append("## What the run's own telemetry says")
    L.append("```")
    L.extend(_fmt_evidence(bundle.get("stall_evidence", {})))
    L.append("```")
    L.append("")
    tax = bundle.get("taxonomy")
    if tax:
        L.append(f"## Wall taxonomy verdict -- `{tax['wall_class']}`"
                 + (f" ({tax['descriptor']})" if tax.get("descriptor") else ""))
        L.append(f"Calibration: `{tax.get('calibration')}`; degraded: "
                 f"{tax.get('degraded')}; missing: {tax.get('missing')}")
        for r in tax.get("reasons", ()):
            L.append(f"- {r}")
        if tax.get("remedy"):
            L.append(f"Remedy (advisory): {tax['remedy']}")
        L.append("")
    elif bundle.get("taxonomy_error"):
        L.append("## Wall taxonomy verdict -- UNAVAILABLE")
        L.append(f"The classifier failed: `{bundle['taxonomy_error']}`. "
                 "Do not infer a verdict from its absence.")
        L.append("")
    else:
        L.append("## Wall taxonomy verdict -- none (no telemetry)")
        L.append("")
    arms = bundle.get("candidate_arms", [])
    if arms:
        L.append("## Candidate arms (advisory -- this table arms nothing)")
        L.append("")
        L.append("| arm | flags | self-arming | status |")
        L.append("|---|---|---|---|")
        for a in arms:
            L.append(f"| {a['name']} | `{', '.join(a['flags'])}` | "
                     f"{'yes' if a['self_arming'] else 'no'} | "
                     f"{a['status']} |")
        L.append("")
        L.append("`UNMEASURED` means this bundle has no reading for that "
                 "arm's precondition -- it is not `NOT MET`, and a run that "
                 "never measured a signal has no opinion about the arm.")
        L.append("")
    if bundle.get("discriminator_cmd"):
        L.append("## The measurement to run next")
        L.append("```bash")
        L.append(f"cd {REPO} && {bundle['discriminator_cmd']}")
        L.append("```")
        L.append("DYING needs a hazard signal; SURVIVING-AND-STUCK needs a "
                 "progress metric or a coverage recipe; they take OPPOSITE "
                 "fixes and look identical from outside (the Ninja Gaiden / "
                 "Kung Fu lesson in stall_discriminator.py's header).")
        L.append("")
    L.append("## Required reading before acting on any arm row")
    for r in REQUIRED_RECEIPTS:
        L.append(f"- `{r}`")
    L.append("")
    L.append("## The two questions this brief exists to answer")
    L.append("1. Is this run DYING or SURVIVING-AND-STUCK (or MIXED)? -- "
             "run the discriminator above; do not guess from the "
             "progress line.")
    L.append("2. Does any arm row's precondition hold on measured "
             "telemetry -- and if the answer is UNMEASURED, what is the "
             "cheapest instrument that measures it? A verdict of "
             "`indeterminate` is the taxonomy being honest, not an "
             "invitation to pick the arm that sounds best.")
    L.append("")
    L.append("Standing rules: agents consume only self-measured "
             "telemetry, never game internals; every result is labeled "
             "with its ledger; never declare a stall without rendering "
             "the frame (the invisible-ending lesson).")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="Run directory; builds the bundle on "
                                   "the spot.")
    src.add_argument("--bundle", help="An already-written bundle JSON.")
    ap.add_argument("--out", help="Also write the brief markdown here "
                                  "(combinable with --run or --bundle).")
    args = ap.parse_args(argv)

    if args.bundle:
        # A torn or hand-edited bundle must not traceback: the brief is
        # what an agent on the stall rota reads, and a raw JSONDecodeError
        # gives it no next step. Name the file, say what is wrong, name
        # the fallback (--run rebuilds from telemetry).
        try:
            bundle = json.loads(Path(args.bundle).read_text())
        except (ValueError, OSError) as exc:
            print(f"[diagnose_stall] cannot read bundle {args.bundle}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            print("[diagnose_stall] rebuild it from the run's telemetry "
                  "instead: diagnose_stall.py --run <run_dir>",
                  file=sys.stderr)
            return 2
    else:
        bundle = build_bundle(Path(args.run))
    brief = format_brief(bundle)
    print(brief)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(brief + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
