"""Tests for `scripts/gen_auto_configs.py`'s guard on hand-tuned stubs.

The generated file's own header tells the operator to hand-tune it, and
the generator used to rewrite every target unconditionally, so following
that instruction and then re-running the script for any reason (a new
ROM in the sweep, a header-parsing fix) silently reverted the edit. The
guard compares the target with the stub a fresh run would write; a
difference is a hand edit and the file is kept and named. `--force` is
the revert of the guard, so the same setup shows the clobber the guard
prevents.

No real ROM is needed: a 16-byte iNES header is enough for
`parse_header`, and the ROM directory is pointed at `tmp_path`.
"""
from __future__ import annotations

import json
import sys

import pytest

from scripts import gen_auto_configs as gac

ROM_NAME = "Fake Game (USA).nes"
STUB_NAME = "fake_game__usa_.yaml"
HAND_EDIT = "motion_weight: 0.5  # tuned by hand\n"


def _fake_rom_bytes() -> bytes:
    # 2 PRG banks, 1 CHR bank, mapper 1, NES 2.0 flag set, no battery.
    return b"NES\x1a" + bytes([2, 1, 0x10, 0x08, 0, 0, 0, 0, 0, 0, 0, 0])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    roms = tmp_path / "roms"
    roms.mkdir()
    (roms / ROM_NAME).write_bytes(_fake_rom_bytes())
    sweep = tmp_path / "sweep.json"
    sweep.write_text(json.dumps([{"rom": ROM_NAME, "bucket": "advances"}]))
    out_dir = tmp_path / "auto"
    monkeypatch.setattr(gac, "ROMS_DIR", roms)
    return sweep, out_dir


def _run(monkeypatch, sweep, out_dir, *extra: str) -> int:
    argv = ["gen_auto_configs.py", "--sweep", str(sweep),
            "--out-dir", str(out_dir), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return gac.main()


def _hand_edit(out_dir) -> str:
    target = out_dir / STUB_NAME
    edited = target.read_text().replace("motion_weight: 0.05\n", HAND_EDIT)
    assert edited != target.read_text(), "the edit must change the file"
    target.write_text(edited)
    return edited


def test_first_run_writes_the_stub(workspace, monkeypatch, capsys):
    sweep, out_dir = workspace
    assert _run(monkeypatch, sweep, out_dir) == 0
    target = out_dir / STUB_NAME
    assert target.exists()
    assert "motion_weight: 0.05" in target.read_text()
    assert "  wrote      1 stubs" in capsys.readouterr().out


def test_hand_edited_stub_is_left_alone_and_named(workspace, monkeypatch, capsys):
    sweep, out_dir = workspace
    _run(monkeypatch, sweep, out_dir)
    capsys.readouterr()
    edited = _hand_edit(out_dir)

    assert _run(monkeypatch, sweep, out_dir) == 0

    target = out_dir / STUB_NAME
    assert target.read_text() == edited, "the hand edit was reverted"
    out = capsys.readouterr().out
    assert f"keep {ROM_NAME}: {target} differs from a fresh stub" in out
    assert "  kept       1 (hand-tuned" in out
    assert "  wrote      0 stubs" in out


def test_untouched_stub_is_rewritten_not_kept(workspace, monkeypatch, capsys):
    """An old stub identical to a fresh one is not a hand edit; rewriting
    it is a no-op and it must not show up in the kept count."""
    sweep, out_dir = workspace
    _run(monkeypatch, sweep, out_dir)
    before = (out_dir / STUB_NAME).read_text()
    capsys.readouterr()

    _run(monkeypatch, sweep, out_dir)

    assert (out_dir / STUB_NAME).read_text() == before
    out = capsys.readouterr().out
    assert "  kept       0 (hand-tuned" in out
    assert "  wrote      1 stubs" in out


def test_force_reverts_the_hand_edit(workspace, monkeypatch, capsys):
    """The revert-verified failure: with the guard switched off by
    `--force`, the same re-run clobbers the edit. The guard is what
    keeps it."""
    sweep, out_dir = workspace
    _run(monkeypatch, sweep, out_dir)
    _hand_edit(out_dir)
    capsys.readouterr()

    _run(monkeypatch, sweep, out_dir, "--force")

    text = (out_dir / STUB_NAME).read_text()
    assert HAND_EDIT not in text
    assert "motion_weight: 0.05\n" in text
    out = capsys.readouterr().out
    assert "  kept       0 (hand-tuned" in out
    assert "  wrote      1 stubs" in out


def test_is_hand_tuned_predicate(tmp_path):
    target = tmp_path / "x.yaml"
    assert not gac.is_hand_tuned(target, "a\n"), "a missing target is free to write"
    target.write_text("a\n")
    assert not gac.is_hand_tuned(target, "a\n"), "an identical target is untouched"
    target.write_text("a\nb\n")
    assert gac.is_hand_tuned(target, "a\n"), "any difference is a hand edit"
