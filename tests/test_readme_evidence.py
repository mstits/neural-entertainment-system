"""Keep the overview synchronized with controller receipts and native evidence."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
LIVE = ROOT / "docs" / "receipts" / "zelda_live"


def section(title):
    return README.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_readme_witness_groups_match_rust():
    core = pytest.importorskip("nes_core")
    listed = []
    for row in section("Game readiness").splitlines():
        if row.startswith("| ") and "`" in row:
            status = row.split()[1].lower()
            listed.extend((game, status) for game in re.findall(r"`(\w+)`", row))
    assert sorted(listed) == sorted(
        (row[0], row[1]) for row in core.win_witness_ledger()
    )


def test_readme_navigation_rates_match_both_receipts():
    rows = {
        "palette": "RGB plus hand-selected color mask",
        "auto": "RGB plus automatically inferred colors, exploratory follow-up",
        "residual": "RGB plus background subtraction",
        "gru": "RGB with recurrent memory",
        "rgb": "RGB",
        "stack": "Four grayscale frames",
        "gray": "One grayscale frame",
    }
    total = 0
    text = section("Zelda from pixels")
    for folder in (LIVE, LIVE / "auto"):
        scores = {}
        for filename in ("results.json", "perturbed.json"):
            trials = json.loads((folder / filename).read_text())["trials"]
            total += sum(len(t["runs"]) for t in trials)
            for mode in {t["mode"] for t in trials} & rows.keys():
                runs = [r for t in trials if t["mode"] == mode for r in t["runs"]]
                wins = sum(r["east"] is not None for r in runs)
                scores.setdefault(mode, []).append(f"{wins}/{len(runs)}")
        for mode, values in scores.items():
            assert f"| {rows.pop(mode)} | {' | '.join(values)} |" in text
    assert not rows
    assert f"{total:,} episodes" in text
