"""Pin scripts/eval_game.py's CLI exit contract.

AUTHORED STATICALLY 2026-12-18 — run before merge.

2026-12-17 audit (S4): `main()` used to return success on every eval,
failed or not — the exit code is for shell/CI chains, and the contract
is now `0 if result.get("status") == "ok" else 1` (matching
eval_composite.py's convention). In-repo consumers parse the stdout
JSON first; the exit code is the machine-facing half of the contract,
and nothing pinned it.

Drives the REAL `main()` — argparse + the pre-eval gates + the final
return statement — with `--profile` / `--rom` pointing at throwaway
files so the early gates pass, and `eval_one_game` stubbed to return a
canned result dict. The `no_rom` early exit runs for real against a
nonexistent `--rom` path. No subprocess, no ROM, no emulator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
# eval_game.py lives under scripts/ and is imported by module name (it is
# not a package). Mirrors tests/test_eval_parallel.py.
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import eval_game  # noqa: E402


def _argv(tmp_path: Path, rom: Path) -> list:
    """Minimal argv whose pre-eval gates all pass: an explicit
    --profile that exists (resolve_profile_path returns it as-is) and a
    --rom that exists (so the no_rom gate doesn't fire)."""
    profile = tmp_path / "profile.yaml"
    profile.write_text("name: exit-code pin\n")
    return [
        "eval_game.py", "--game", "mario",
        "--profile", str(profile), "--rom", str(rom),
    ]


def test_ok_status_exits_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    rom = tmp_path / "rom.nes"
    rom.write_bytes(b"ROM")
    monkeypatch.setattr(
        eval_game, "eval_one_game",
        lambda *a, **k: {"status": "ok", "clear_rate": 1.0})
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, rom))
    rc = eval_game.main()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"


def test_non_ok_status_exits_one(tmp_path: Path, monkeypatch, capsys) -> None:
    """`no_checkpoint` is one of eval_one_game's real early-exit
    statuses (eval_game.py:832): the JSON line still lands on stdout
    for the JSON-first consumers, but the exit code must say FAILED."""
    rom = tmp_path / "rom.nes"
    rom.write_bytes(b"ROM")
    monkeypatch.setattr(
        eval_game, "eval_one_game",
        lambda *a, **k: {"status": "no_checkpoint",
                         "checkpoint_dir": "/nowhere"})
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, rom))
    rc = eval_game.main()
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "no_checkpoint"


def test_no_rom_exits_one_without_running_eval(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    """The no_rom gate fires before any eval: exit 1, the single-JSON-
    line stdout contract, and eval_one_game must never run."""
    missing_rom = tmp_path / "nope.nes"

    def _boom(*a, **k):
        raise AssertionError("eval_one_game ran without a ROM")

    monkeypatch.setattr(eval_game, "eval_one_game", _boom)
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, missing_rom))
    rc = eval_game.main()
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "no_rom"
    assert out["rom_path"] == str(missing_rom)
