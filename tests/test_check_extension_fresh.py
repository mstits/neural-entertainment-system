"""BL-46: `make test` refuses a nes_core extension older than its source.

scripts/check_extension_fresh.py compares the installed .so's mtime
against every file maturin compiles into it. Every case here builds a
crate-shaped tree under tmp_path and sets the mtimes by hand, so the
positive control (a source newer than the .so) and the negative
controls (the .so newer than everything; an edit under tests/, which
the .so is not built from) are each one `os.utime` apart.

The last test reads the extension actually installed in this
interpreter and holds the checker's build id equal to the one
src/training/run_manifest.py writes into run manifests, so the .so the
gate names is the one a manifest would have recorded.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_extension_fresh as cef  # noqa: E402

T0 = 1_700_000_000.0


def _crate(tmp_path: Path) -> Path:
    crate = tmp_path / "nes_core"
    (crate / "src" / "mappers").mkdir(parents=True)
    (crate / "tests").mkdir()
    for rel in ("src/lib.rs", "src/pool.rs", "src/mappers/mmc3.rs",
                "Cargo.toml", "Cargo.lock", "pyproject.toml",
                "tests/asm_vs_slow.rs"):
        (crate / rel).write_text(f"// {rel}\n")
    _touch_all(crate, T0)
    return crate


def _so(tmp_path: Path, mtime: float) -> Path:
    so = tmp_path / "site-packages" / "nes_core" / cef.SO_NAME
    so.parent.mkdir(parents=True)
    so.write_bytes(b"\xcf\xfa\xed\xfe not really mach-o")
    os.utime(so, (mtime, mtime))
    return so


def _touch_all(crate: Path, mtime: float) -> None:
    for p in crate.rglob("*"):
        if p.is_file():
            os.utime(p, (mtime, mtime))


def _run(so: Path, crate: Path, capsys) -> tuple[int, str, str]:
    rc = cef.main(["--so", str(so), "--crate", str(crate)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_source_files_are_what_maturin_compiles(tmp_path):
    crate = _crate(tmp_path)
    names = sorted(p.relative_to(crate).as_posix() for p in cef.source_files(crate))
    assert names == ["Cargo.lock", "Cargo.toml", "pyproject.toml",
                     "src/lib.rs", "src/mappers/mmc3.rs", "src/pool.rs"]


def test_a_source_newer_than_the_so_is_stale_and_named(tmp_path, capsys):
    """The gate sentence: a source change without a rebuild fails,
    naming the stale .so."""
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    edited = crate / "src" / "pool.rs"
    os.utime(edited, (T0 + 200, T0 + 200))

    f = cef.check(so, crate)
    assert f.stale is True
    assert f.newest == edited

    rc, out, err = _run(so, crate, capsys)
    assert rc == 1
    assert out == ""
    assert err.startswith("STALE nes_core extension: " + str(so))
    assert str(edited) in err
    assert f.build["sha256_16"] in err
    assert cef.BUILD_TARGET in err


def test_a_nested_source_counts(tmp_path):
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    nested = crate / "src" / "mappers" / "mmc3.rs"
    os.utime(nested, (T0 + 200, T0 + 200))
    assert cef.check(so, crate).newest == nested
    assert cef.check(so, crate).stale is True


def test_a_manifest_edit_counts(tmp_path):
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    os.utime(crate / "Cargo.toml", (T0 + 200, T0 + 200))
    assert cef.check(so, crate).stale is True


def test_a_so_newer_than_every_source_is_fresh(tmp_path, capsys):
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    f = cef.check(so, crate)
    assert f.stale is False
    rc, out, err = _run(so, crate, capsys)
    assert rc == 0
    assert err == ""
    assert f.build["sha256_16"] in out
    assert "newer than" in out


def test_an_edit_under_tests_does_not_stale_the_so(tmp_path, capsys):
    """Negative control on scope: nes_core/tests is not compiled into
    the extension, so an edit there is not a reason to rebuild."""
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    os.utime(crate / "tests" / "asm_vs_slow.rs", (T0 + 200, T0 + 200))
    assert cef.check(so, crate).stale is False
    rc, _, _ = _run(so, crate, capsys)
    assert rc == 0


def test_equal_mtimes_read_as_fresh(tmp_path):
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0)
    assert cef.check(so, crate).stale is False


def test_a_missing_so_fails_and_names_the_build_target(tmp_path, capsys):
    crate = _crate(tmp_path)
    missing = tmp_path / "nowhere" / cef.SO_NAME
    rc, out, err = _run(missing, crate, capsys)
    assert rc == 1
    assert err.startswith("MISSING nes_core extension: ")
    assert str(missing) in err
    assert cef.BUILD_TARGET in err


def test_a_crate_with_no_sources_is_an_error_not_a_verdict(tmp_path, capsys):
    so = _so(tmp_path, T0)
    empty = tmp_path / "empty_crate"
    empty.mkdir()
    rc, _, err = _run(so, empty, capsys)
    assert rc == 2
    assert "no nes_core sources" in err


def test_json_output_carries_the_verdict_and_the_build_id(tmp_path, capsys):
    import json
    crate = _crate(tmp_path)
    so = _so(tmp_path, T0 + 100)
    os.utime(crate / "src" / "lib.rs", (T0 + 200, T0 + 200))
    rc = cef.main(["--so", str(so), "--crate", str(crate), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert doc["stale"] is True
    assert doc["newest_source"] == str(crate / "src" / "lib.rs")
    assert doc["build"] == cef.build_id(so)


def test_build_id_is_the_one_run_manifests_record():
    """The .so this gate names is identified the way run manifests
    identify it: same file, same sixteen hex digits."""
    pytest.importorskip("nes_core")
    sys.path.insert(0, str(ROOT))
    from src.training import run_manifest

    so = cef.installed_extension()
    assert so is not None and so.is_file(), so
    ours = cef.build_id(so)
    theirs = run_manifest._nes_core_build_id()
    assert theirs["sha256_16"] != "unknown"
    assert ours["sha256_16"] == theirs["sha256_16"]
    assert ours["module"] == theirs["module"]
