"""Tests for scripts/promote_profile.py.

Every test runs the script as a subprocess against a configs directory
under tmp_path, so nothing here reads or writes the repo's own configs/.
Each docstring names the corruption of the script it catches; make that
change and the test fails. The exec'd command is always this interpreter
writing a sentinel file, never a solver.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "promote_profile.py"

PROFILE_TEXT = "solve:\n  room_bias: 0.25\n  state_sig: []\n"


def _run(*args: str, cwd: Path | None = None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, cwd=str(cwd or REPO_ROOT),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scratch(tmp_path: Path):
    """A scratch profile and an empty configs dir, both under tmp_path."""
    src = tmp_path / "scratch" / "candidate.yaml"
    src.parent.mkdir()
    src.write_text(PROFILE_TEXT, encoding="utf-8")
    configs = tmp_path / "configs"
    configs.mkdir()
    return src, configs


def _promoted(tmp_path: Path):
    """Promote the scratch profile once and return (target, pin, hash)."""
    src, configs = _scratch(tmp_path)
    proc = _run("promote", str(src), "--name", "zelda_l1_run8",
                "--configs-dir", str(configs))
    assert proc.returncode == 0, proc.stderr
    target = configs / "zelda_l1_run8.yaml"
    pin = configs / "zelda_l1_run8.yaml.sha256"
    return target, pin, _sha256(target)


def _sentinel_command(sentinel: Path, profile: Path) -> list[str]:
    """A command that records it ran, carrying the --profile token a
    solver launch would carry."""
    return [sys.executable, "-c",
            "import sys, pathlib; "
            "pathlib.Path(sys.argv[-1]).write_text('ran')",
            "--profile", str(profile), str(sentinel)]


# ---------------------------------------------------------------------------
# promote
# ---------------------------------------------------------------------------

def test_promote_copies_bytes_and_pins_the_hash_of_the_copy(tmp_path):
    """Catches: the pin recording the source's hash instead of the
    target's, or the copy diverging from the source."""
    src, configs = _scratch(tmp_path)
    proc = _run("promote", str(src), "--name", "zelda_l1_run8",
                "--configs-dir", str(configs))
    assert proc.returncode == 0, proc.stderr
    target = configs / "zelda_l1_run8.yaml"
    pin = configs / "zelda_l1_run8.yaml.sha256"
    assert target.read_bytes() == src.read_bytes()
    want = _sha256(target)
    assert pin.read_text(encoding="utf-8") == want + "  zelda_l1_run8.yaml\n"
    assert "profile_sha256 " + want in proc.stdout


def test_promote_writes_only_the_named_target_and_its_pin(tmp_path):
    """Catches: a promote that leaves anything else under configs/ (a
    backup, a log, a second copy) or writes outside it."""
    src, configs = _scratch(tmp_path)
    before = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
    proc = _run("promote", str(src), "--name", "zelda_l1_run8",
                "--configs-dir", str(configs))
    assert proc.returncode == 0, proc.stderr
    after = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
    assert after - before == {
        Path("configs/zelda_l1_run8.yaml"),
        Path("configs/zelda_l1_run8.yaml.sha256"),
    }


def test_promote_refuses_to_overwrite_without_force(tmp_path):
    """Catches: the existence check dropped, so a second promote silently
    replaces a registered profile and its pin."""
    target, pin, first = _promoted(tmp_path)
    src = tmp_path / "scratch" / "candidate.yaml"
    src.write_text(PROFILE_TEXT + "  workers: 8\n", encoding="utf-8")
    proc = _run("promote", str(src), "--name", "zelda_l1_run8",
                "--configs-dir", str(target.parent))
    assert proc.returncode == 2
    assert "exists" in proc.stderr and "--force" in proc.stderr
    assert _sha256(target) == first
    assert pin.read_text(encoding="utf-8").split()[0] == first


def test_promote_force_replaces_target_and_pin_together(tmp_path):
    """Catches: --force replacing the yaml but leaving the old pin, which
    would make every later launch refuse a profile that was promoted on
    purpose."""
    target, pin, first = _promoted(tmp_path)
    src = tmp_path / "scratch" / "candidate.yaml"
    src.write_text(PROFILE_TEXT + "  workers: 8\n", encoding="utf-8")
    proc = _run("promote", str(src), "--name", "zelda_l1_run8",
                "--configs-dir", str(target.parent), "--force")
    assert proc.returncode == 0, proc.stderr
    second = _sha256(target)
    assert second != first
    assert target.read_bytes() == src.read_bytes()
    assert pin.read_text(encoding="utf-8").split()[0] == second


def test_promote_refuses_a_name_that_escapes_configs(tmp_path):
    """Catches: --name joined onto configs/ without the bare-name check,
    so `../x` writes a profile beside configs/ instead of inside it."""
    src, configs = _scratch(tmp_path)
    proc = _run("promote", str(src), "--name", "../escape",
                "--configs-dir", str(configs))
    assert proc.returncode == 2
    assert "refused" in proc.stderr
    assert not (tmp_path / "escape.yaml").exists()
    assert list(configs.iterdir()) == []


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------

def test_launch_line_cites_the_pinned_hash_and_execs_the_command(tmp_path):
    """The gate: a registered run's launch line cites the pinned hash.
    Catches: the launch line printing the measured hash under a different
    key, omitting it, or the exec never happening."""
    target, pin, want = _promoted(tmp_path)
    sentinel = tmp_path / "ran.txt"
    proc = _run("launch", "--profile", str(target), "--",
                *_sentinel_command(sentinel, target))
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert "profile_sha256_expected " + want in lines
    assert "profile_sha256_measured " + want in lines
    assert "profile_match true" in lines
    launch_lines = [l for l in lines if l.startswith("launch ")]
    assert len(launch_lines) == 1
    assert launch_lines[0].startswith("launch profile_sha256=" + want + " argv=")
    assert "--profile " + str(target) in launch_lines[0]
    assert sentinel.read_text() == "ran"


def test_launch_refuses_on_mismatch_and_runs_nothing(tmp_path):
    """The revert-verify drill from the lens finding: one byte of the
    promoted profile is changed after the pin was recorded. Catches: the
    comparison reading the pin's hash back as the measured one, or the
    exec happening before the compare."""
    target, pin, want = _promoted(tmp_path)
    original = target.read_bytes()
    target.write_bytes(original.replace(b"0.25", b"0.35"))
    got = _sha256(target)
    assert got != want
    sentinel = tmp_path / "ran.txt"
    proc = _run("launch", "--profile", str(target), "--",
                *_sentinel_command(sentinel, target))
    assert proc.returncode == 3
    assert "PROFILE MISMATCH, ABORT" in proc.stderr
    assert "profile_sha256_expected " + want in proc.stdout
    assert "profile_sha256_measured " + got in proc.stdout
    assert "profile_match false" in proc.stdout
    assert not any(l.startswith("launch ") for l in proc.stdout.splitlines())
    assert not sentinel.exists()

    target.write_bytes(original)
    proc = _run("launch", "--profile", str(target), "--",
                *_sentinel_command(sentinel, target))
    assert proc.returncode == 0, proc.stderr
    assert sentinel.read_text() == "ran"


def test_launch_takes_an_explicit_sha256_over_the_sidecar(tmp_path):
    """Catches: --sha256 ignored in favour of the sidecar, so a launcher
    quoting the registration's hash could not refuse a re-pinned file."""
    target, pin, want = _promoted(tmp_path)
    other = "0" * 64
    proc = _run("launch", "--profile", str(target), "--sha256", other)
    assert proc.returncode == 3
    assert "profile_sha256_expected " + other in proc.stdout
    proc = _run("launch", "--profile", str(target), "--sha256", want)
    assert proc.returncode == 0, proc.stderr
    assert "profile_match true" in proc.stdout


def test_launch_without_a_command_verifies_and_prints_no_launch_line(tmp_path):
    """Catches: a bare verify printing a launch line for a run that never
    launched, which a record would then cite as a launch."""
    target, pin, want = _promoted(tmp_path)
    proc = _run("launch", "--profile", str(target))
    assert proc.returncode == 0, proc.stderr
    assert "profile_match true" in proc.stdout
    assert not any(l.startswith("launch ") for l in proc.stdout.splitlines())


def test_launch_refuses_a_command_whose_profile_is_not_the_verified_one(tmp_path):
    """Catches: the hash of one file vouching for a solver that reads
    another, the one-mechanism property the finding asks for."""
    target, pin, want = _promoted(tmp_path)
    other = tmp_path / "configs" / "other.yaml"
    other.write_text(PROFILE_TEXT, encoding="utf-8")
    sentinel = tmp_path / "ran.txt"
    proc = _run("launch", "--profile", str(target), "--",
                *_sentinel_command(sentinel, other))
    assert proc.returncode == 2
    assert "not the verified profile" in proc.stderr
    assert not sentinel.exists()


def test_launch_without_a_pin_or_sha256_is_a_usage_error(tmp_path):
    """Catches: a missing pin treated as a match, so an unpinned profile
    launches as if it were registered."""
    src, configs = _scratch(tmp_path)
    proc = _run("launch", "--profile", str(src))
    assert proc.returncode == 2
    assert "no pin" in proc.stderr
