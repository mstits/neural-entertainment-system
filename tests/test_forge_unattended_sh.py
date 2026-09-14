"""scripts/forge_unattended.sh and scripts/forge_unattended_close.sh.

These two scripts are the only things standing between a five-day
unattended grant run and the three ways MISTAKES.md already records that
such a run dies: the engine's LaunchAgent re-arming and starting a full
pytest on the box, a heavy workflow loading the machine while a
registered block is measured, and a long-lived process that nothing
named and nobody stopped.

Every test here drives the real scripts against a SHIM PATH. Fake
`launchctl`, `pmset`, `defaults`, `pgrep`, `caffeinate`, `ps`, `sudo`
and `python` sit ahead of the real ones, record their argv into one log,
and return whatever the test put in a fixture file. Nothing in this file
reads or writes the real launchd domain, the real power settings, the
real SoftwareUpdate defaults, or the real repository: the scripts run
against a throwaway tree under tmp_path. The one real interpreter is
/usr/bin/python3, which both scripts call by ABSOLUTE path (so the shim
cannot stand in for it) to write and read their JSON records; it runs
stdlib code only.

The launch is never actually performed: the fake `python` stands in for
`scripts/detach.py`, records the argv it was handed and writes the pid
file detach.py would have written, so the launch-to-close handoff is
exercised end to end without a process ever being started.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LAUNCH_SRC = ROOT / "scripts" / "forge_unattended.sh"
CLOSE_SRC = ROOT / "scripts" / "forge_unattended_close.sh"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import box_lock  # noqa: E402
from src.utils import proc_shape  # noqa: E402

# The two modules step 1 runs. They are copied into the throwaway tree
# by _make_repo, because the scripts resolve them under their own repo
# root and that root is the fake one here.
BOX_MODULES = ("box_lock.py", "proc_shape.py", "run_lock.py")

LABEL = "com.stits.nes-engine"
SUDO_OFF = (
    "sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate "
    "AutomaticallyInstallMacOSUpdates -bool false"
)
SUDO_ON = (
    "sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate "
    "AutomaticallyInstallMacOSUpdates -bool true"
)

# Every flag the launch script assumes scripts/forge_grant_driver.py
# takes. The stub driver mentions all of them so the script's grep gate
# passes; one test removes one of them on purpose.
# The driver's real flags, read off scripts/forge_grant_driver.py's
# build_parser() rather than guessed. The launch script's own --wall and
# --blocks do not map onto driver flags: the wall is a module constant it
# checks instead, and --blocks becomes --max-blocks.
DRIVER_FLAGS = ["--grant", "--out", "--stop-file", "--max-blocks"]

# The anchor form every reader of the grant uses. The ceiling counts
# cycle receipts by exact string match, so this is not cosmetic.
GRANT_ANCHOR = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"

# Two `ps -o lstart=` answers, the shape macOS prints. The first is what
# the driver pid reports while the launch records it; the second is what
# a process that took the pid over later would report.
DRIVER_START = "Fri Sep 12 22:04:17 2026"
LATER_START = "Sun Sep 14 03:51:02 2026"

# Every key forge_unattended_close.sh reads back out of run_record.json.
# If the launch script stops writing one of these, close either guesses or
# trips over an empty variable five days later, so the set is pinned here.
RECORD_KEYS = [
    "schema", "run_id", "run_dir", "repo", "head", "mode", "status",
    "started_at", "uid", "auto_resume_after_reboot",
    "engine_label", "engine_plist", "engine_was_loaded",
    "engine_disable_override_before", "engine_disable_override_line",
    "automatic_install_macos_updates", "software_update_defaults_file",
    "pmset_g_file", "pmset_custom_file",
    "caffeinate_bin", "busy_kinds", "box_holder", "preflight_matches",
    "driver_script", "driver_log", "driver_pid_file", "driver_stop_file",
    "driver_summary_file", "driver_argv_file", "processes_file",
    "driver_pid", "driver_pid_start",
    "sudo_line", "sudo_line_run_by_script",
]


# --------------------------------------------------------------- shims

SHIM_SOURCES = {
    "launchctl": r"""#!/bin/bash
printf 'launchctl %s\n' "$*" >> "$SHIM_LOG"
case "${1:-}" in
  list)
    [ -f "$SHIM_DIR/launchctl_list.out" ] && cat "$SHIM_DIR/launchctl_list.out"
    exit 0 ;;
  print-disabled)
    [ -f "$SHIM_DIR/launchctl_print_disabled.out" ] && \
        cat "$SHIM_DIR/launchctl_print_disabled.out"
    exit 0 ;;
  bootout|disable|enable|bootstrap)
    exit "$(cat "$SHIM_DIR/rc_$1" 2>/dev/null || echo 0)" ;;
esac
exit 0
""",
    "pgrep": r"""#!/bin/bash
printf 'pgrep %s\n' "$*" >> "$SHIM_LOG"
pat=""
for a in "$@"; do
  case "$a" in -*) ;; *) pat="$a" ;; esac
done
table="$SHIM_DIR/pgrep_table"
[ -f "$table" ] || exit 1
out="$(awk -F'|' -v p="$pat" '$1 == p { print $2 }' "$table")"
[ -n "$out" ] || exit 1
printf '%s\n' "$out"
exit 0
""",
    # `pmset` is the launch script's step 2, which is to say a point
    # part way through the window between step 0b reading the live-run
    # marker and step 4 writing it. A test that needs something to
    # happen INSIDE that window drops an executable `hook_pmset` in the
    # shim directory; every other test leaves it absent and the shim is
    # what it always was. The hook runs before any output, so what it
    # does is in place for the rest of the launch.
    "pmset": r"""#!/bin/bash
printf 'pmset %s\n' "$*" >> "$SHIM_LOG"
[ -x "$SHIM_DIR/hook_pmset" ] && "$SHIM_DIR/hook_pmset"
if [ "${2:-}" = "custom" ]; then
  [ -f "$SHIM_DIR/pmset_custom.out" ] && cat "$SHIM_DIR/pmset_custom.out"
else
  [ -f "$SHIM_DIR/pmset_g.out" ] && cat "$SHIM_DIR/pmset_g.out"
fi
exit 0
""",
    "defaults": r"""#!/bin/bash
printf 'defaults %s\n' "$*" >> "$SHIM_LOG"
if [ "${1:-}" = "read" ]; then
  if [ "$#" -ge 3 ]; then f="$SHIM_DIR/defaults_key.out";
  else f="$SHIM_DIR/defaults_dump.out"; fi
  if [ -f "$f" ]; then cat "$f"; exit 0; fi
  echo "does not exist" >&2
  exit 1
fi
exit 0
""",
    "caffeinate": r"""#!/bin/bash
printf 'caffeinate %s\n' "$*" >> "$SHIM_LOG"
exit 0
""",
    "sudo": r"""#!/bin/bash
printf 'sudo %s\n' "$*" >> "$SHIM_LOG"
exit 0
""",
    # Two shapes are asked of `ps` here. The close script asks for one
    # pid (`ps -p PID -o command=`); src/utils/proc_shape.py asks for the
    # whole table (`ps -axo pid=,command=`). The fixture file is one
    # `pid|command` row per line, the command is everything after the
    # FIRST bar (so a command may contain bars, as a shell running a
    # pipeline does), and the two-character sequence \n inside a command
    # becomes a real newline. A real macOS ps does NOT print that shape:
    # it escapes an embedded newline as \012 and keeps the process on
    # one line. The fixture exercises proc_shape's portability rejoin
    # against a listing that prints newlines raw, which is what
    # `pgrep -fl` did in the 2026-09-08 record.
    #
    # `ps -o lstart= -p PID`, which src/utils/run_lock.py runs to
    # fingerprint a pid, is served from a second table, `ps_lstart`, one
    # `pid|start time` row per line. A pid with no row prints nothing,
    # which run_lock reads as "unknown", the same as a real ps that
    # cannot resolve the pid. A test changes the row between launch and
    # close to stand in for a pid the kernel has reissued.
    "ps": r"""#!/bin/bash
printf 'ps %s\n' "$*" >> "$SHIM_LOG"
pid=""
prev=""
want_lstart=false
for a in "$@"; do
  if [ "$prev" = "-p" ]; then pid="$a"; fi
  if [ "$a" = "lstart=" ]; then want_lstart=true; fi
  prev="$a"
done
if [ "$want_lstart" = "true" ]; then
  table="$SHIM_DIR/ps_lstart"
  [ -f "$table" ] || exit 1
  awk -F'|' -v want="$pid" '$1 == want { print $2 }' "$table"
  exit 0
fi
table="$SHIM_DIR/ps_table"
[ -f "$table" ] || exit 1
awk -v want="$pid" '
{
  bar = index($0, "|")
  if (bar == 0) next
  rowpid = substr($0, 1, bar - 1)
  cmd = substr($0, bar + 1)
  gsub(/\\n/, "\n", cmd)
  if (want == "") { printf "%5s %s\n", rowpid, cmd }
  else if (rowpid == want) { print cmd }
}' "$table"
exit 0
""",
    # Stands in for the venv interpreter, i.e. for scripts/detach.py. It
    # records the whole argv and writes the pid file detach.py writes, so
    # the close script has a pid to wait on. It starts nothing.
    "python": r"""#!/bin/bash
printf 'python %s\n' "$*" >> "$SHIM_LOG"
printf '%s\n' "$@" > "$SHIM_DIR/python_argv.txt"
log=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--log" ]; then log="$a"; fi
  prev="$a"
done
if [ -n "$log" ]; then
  mkdir -p "$(dirname "$log")"
  printf 'fake detach, nothing was started\n' >> "$log"
  printf '%s\n' "${FAKE_DRIVER_PID:-4242}" > "$log.pid"
fi
exit "${FAKE_LAUNCH_RC:-0}"
""",
}


def _write(path: Path, text: str, executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)
    return path


def _make_shims(tmp_path: Path) -> Path:
    shim = tmp_path / "shim"
    shim.mkdir(parents=True, exist_ok=True)
    for name, source in SHIM_SOURCES.items():
        _write(shim / name, source, executable=True)
    (shim / "shim.log").write_text("")
    # Defaults that make the box look like the charter's reading of it.
    _write(shim / "defaults_key.out", "1\n")
    _write(
        shim / "defaults_dump.out",
        '{\n    AutomaticDownload = 1;\n'
        '    AutomaticallyInstallMacOSUpdates = 1;\n'
        '    LastUpdatesAvailable = 1;\n}\n',
    )
    _write(shim / "pmset_g.out", "System-wide power settings:\n"
                                 " displaysleep         55\n"
                                 " sleep                0\n")
    _write(shim / "pmset_custom.out", "AC Power:\n sleep 0\n"
                                      "Battery Power:\n sleep 1\n")
    _write(shim / "launchctl_list.out", "")
    _write(shim / "launchctl_print_disabled.out", "")
    # A quiet box by default. Every test that wants a busy one writes its
    # own table over this; the two rows here classify as nothing at all.
    _write(shim / "ps_table",
           "101|/bin/zsh -l\n"
           "102|/usr/sbin/cfprefsd\n")
    return shim


def _make_repo(tmp_path: Path, driver_flags=None, with_driver=True,
               driver_wall="cv_hall") -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "forge").mkdir(parents=True, exist_ok=True)
    _write(repo / "CLAIMS.md", "# claims (stub)\n")
    _write(repo / "src" / "forge" / "loop.py", "# stub\n")
    shutil.copy(LAUNCH_SRC, repo / "scripts" / "forge_unattended.sh")
    shutil.copy(CLOSE_SRC, repo / "scripts" / "forge_unattended_close.sh")
    _write(repo / "scripts" / "detach.py", "# stub for detach.py\n")
    (repo / "src" / "utils").mkdir(parents=True, exist_ok=True)
    _write(repo / "src" / "__init__.py", "")
    _write(repo / "src" / "utils" / "__init__.py", "")
    for name in BOX_MODULES:
        shutil.copy(ROOT / "src" / "utils" / name,
                    repo / "src" / "utils" / name)
    if with_driver:
        flags = DRIVER_FLAGS if driver_flags is None else driver_flags
        wall_line = ("" if driver_wall is None
                     else 'WALL = "%s"\n' % driver_wall)
        _write(
            repo / "scripts" / "forge_grant_driver.py",
            '"""stub for the grant driver; the launch script greps it."""\n'
            + wall_line
            + "".join('ap.add_argument("%s")\n' % f for f in flags),
        )
    return repo


def _env(repo: Path, shim: Path, tmp_path: Path, **extra) -> dict:
    """The environment the scripts see: shims first, nothing inherited
    that the scripts read.

    Every FORGE_UNATTENDED_* variable is dropped from the inherited
    environment and set here, so a value in the developer's own shell
    cannot change what these tests measure. HOME points at a throwaway
    directory so the default LaunchAgents path can never be the real one.
    """
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("FORGE_UNATTENDED_")}
    env.update({
        "PATH": "%s:/usr/bin:/bin:/usr/sbin:/sbin" % shim,
        "HOME": str(home),
        "SHIM_DIR": str(shim),
        "SHIM_LOG": str(shim / "shim.log"),
        "FORGE_UNATTENDED_PYTHON": str(shim / "python"),
        "FORGE_UNATTENDED_ROOT": str(tmp_path / "runs"),
        "FORGE_UNATTENDED_UID": "501",
        "FORGE_UNATTENDED_PLIST": str(
            home / "Library" / "LaunchAgents" / ("%s.plist" % LABEL)),
        "LANG": "C",
    })
    env.update(extra)
    return env


def _run(script: Path, env: dict, *args: str) -> subprocess.CompletedProcess:
    """Run one of the scripts with the throwaway tree as its cwd.

    /bin/bash rather than the shebang's `env bash`, so the scripts are
    exercised against the stock macOS bash 3.2 rather than whichever
    newer one happens to be first on a developer's PATH. The cwd is the
    fake repo so that nothing here can reach the real one.
    """
    return subprocess.run(
        ["/bin/bash", str(script), *args],
        env=env, cwd=str(script.parent.parent),
        capture_output=True, text=True, timeout=120,
    )


def _spawn(script: Path, env: dict, *args: str) -> subprocess.Popen:
    """The same launch, started and not waited on.

    The returned Popen's `pid` IS the launched shell's `$$`, because the
    script is run as an argument to /bin/bash rather than through a
    wrapper, so a test can assert that the other launch's refusal names
    this exact process.
    """
    return subprocess.Popen(
        ["/bin/bash", str(script), *args],
        env=env, cwd=str(script.parent.parent),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _log(shim: Path) -> str:
    return (shim / "shim.log").read_text()


def _all_output(res: subprocess.CompletedProcess) -> str:
    return res.stdout + res.stderr


def _launched_lines(shim: Path) -> list:
    return [ln for ln in _log(shim).splitlines() if ln.startswith("python ")]


def _run_dir(tmp_path: Path) -> Path:
    """The one run directory the launch created under the runs root."""
    root = tmp_path / "runs"
    dirs = [p for p in root.iterdir() if p.is_dir()]
    assert len(dirs) == 1, "expected one run directory, found %s" % dirs
    return dirs[0]


def _record(tmp_path: Path) -> dict:
    return json.loads((_run_dir(tmp_path) / "run_record.json").read_text())


def _lstart(shim: Path, pid: int, start: str) -> None:
    """What `ps -o lstart= -p PID` answers for this pid from now on."""
    _write(shim / "ps_lstart", "%d|%s\n" % (pid, start))


def _reap(pid: int) -> None:
    """Stop a helper process the test started, gone or not."""
    try:
        os.kill(pid, 9)
    except ProcessLookupError:
        pass


def _orphan(seconds: float) -> int:
    """A process reparented to init, so its exit is not a zombie.

    A child of the test process stays a zombie until the test reaps it,
    and `kill -0` on a zombie succeeds, which would make the close
    script's wait loop read a finished driver as a live one.
    """
    out = subprocess.run(
        ["/bin/sh", "-c", "sleep %s >/dev/null 2>&1 & echo $!" % seconds],
        capture_output=True, text=True, check=True,
    )
    return int(out.stdout.strip())


# ------------------------------------------------- launch: the refusals


def test_launch_refuses_when_a_solver_is_in_the_process_table(tmp_path):
    """Catches a launch onto a box that already holds a solver.

    scripts/go_explore_solve.py takes runs/.locks/emulator-pool.lock and
    refuses the second solver about two seconds after it starts;
    run_block reads that early exit as `stop: complete`, so the grant
    spends a block on a run that never ran.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "ps_table",
           "31337|.venv/bin/python scripts/go_explore_solve.py "
           "--wall cv_hall\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 3, out
    assert "31337" in out
    # From ps, not from pgrep -l, which prints only `python3.11`.
    assert "go_explore_solve.py --wall cv_hall" in out
    assert "launchctl bootout" not in _log(shim)
    assert _launched_lines(shim) == []


def test_launch_refuses_when_pytest_is_in_the_process_table(tmp_path):
    """Catches a launch while a full suite is running on the box.

    The engine's recurring suite_check is exactly this process, and the
    2026-09-02 entry records it starting nine minutes into an unattended
    wave. A block measured beside it is a biased throughput statistic.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "ps_table",
           "68247|.venv/bin/python -m pytest tests/ -q --timeout=180\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 3, out
    assert "68247" in out and "pytest tests/ -q --timeout=180" in out
    assert _launched_lines(shim) == []


def test_launch_refuses_when_cargo_is_in_the_process_table(tmp_path):
    """Catches a launch during a cargo build.

    The 2026-09-08 entry measured a cargo build and two pytest runs
    against a registered cell at 62,824 lost steps, 1.14 percent of the
    hour, with load peaks of 12.37 and 13.43 against 8 to 9 for the
    solver alone. The old rule protected a solver only from another
    solver.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "ps_table", "9110|cargo build --release -p nes_core\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 3, out
    assert "9110" in out and "cargo build --release -p nes_core" in out


def test_launch_names_the_kind_the_pid_and_the_whole_command(tmp_path):
    """Catches a refusal that names a pid and nothing else.

    Corruption this test distinguishes: dropping the command from step
    1's refusal loop and printing the kind and the pid alone. A refusal
    that says "1 process is live" cannot be acted on: the reader cannot
    tell a trainer of theirs from a stray one, and the pid is gone by
    the time anybody looks.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "ps_table",
           "5150|.venv/bin/python scripts/train_game.py --wall cv_hall\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 3, out
    assert "trainer" in out and "5150" in out
    assert "scripts/train_game.py --wall cv_hall" in out


def test_launch_refuses_when_the_driver_script_is_missing(tmp_path):
    """Catches a launch before scripts/forge_grant_driver.py has landed.

    Without the refusal the engine agent is booted out and disabled and
    then nothing starts, which is the worst of both: the box does no
    Forge work and no engine work until someone looks.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path, with_driver=False)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "forge_grant_driver.py" in out
    assert "launchctl bootout" not in _log(shim)


def test_launch_refuses_a_flag_the_driver_does_not_mention(tmp_path):
    """Catches an interface drift between this script and piece A.

    If the driver's flag names differ, argparse rejects the argv and the
    driver exits in a fraction of a second. Unattended that reads as
    nothing at all: the box idles until Wednesday with the engine
    disabled and no receipt anywhere saying why.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path,
                      driver_flags=[f for f in DRIVER_FLAGS
                                    if f != "--stop-file"])
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "--stop-file" in out
    assert "launchctl bootout" not in _log(shim)
    assert _launched_lines(shim) == []


def test_launch_refuses_a_second_run_while_one_is_live(tmp_path):
    """Catches the post-reboot relaunch that spends a block past the ceiling.

    A block killed by a reboot writes no receipt and no blocks.jsonl row,
    so the grant ceiling cannot see it; a second driver started on top
    would run a 22nd block under a 21-block registration.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path)
    first = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert first.returncode == 0, _all_output(first)
    first_dir = _run_dir(tmp_path)

    second = _run(repo / "scripts" / "forge_unattended.sh", env)
    out = _all_output(second)
    assert second.returncode == 4, out
    assert str(first_dir) in out
    assert "forge_unattended_close.sh" in out
    assert _log(shim).count("launchctl bootout") == 1
    assert len(_launched_lines(shim)) == 1


def test_launch_refuses_a_launch_started_inside_another_launchs_window(
        tmp_path):
    """Catches two launches going through at once.

    The refusal above is the marker one, and the marker is not written
    until step 4. Everything between step 0b reading it and step 4
    writing it was, until 2026-09-09, guarded by nothing: measured on
    82dcef0, 5 of 5 concurrent pairs exited 0 and 0 with two detach
    launches into one shared run directory, and widening the window
    gave two run directories both recorded as launched with CURRENT
    naming only one. The other run is then invisible to the close
    script, which is the state the E3 entry is about.

    The window is widened here rather than raced for: launch A sleeps
    four seconds inside step 2, launch B starts one second later. Under
    the corruption (the launch claim removed, or moved to after the run
    directory is named) B gets all the way through, and the assertions
    below see two run directories, two bootouts and two launches.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "hook_pmset", """#!/bin/bash
[ -f "$SHIM_DIR/slept" ] && exit 0
touch "$SHIM_DIR/slept"
/bin/sleep 4
exit 0
""", executable=True)
    env = _env(repo, shim, tmp_path)
    script = repo / "scripts" / "forge_unattended.sh"

    first = _spawn(script, env)
    try:
        # Long enough that A is inside the widened window, short enough
        # that it is still there when B arrives.
        deadline = time.time() + 15
        while not (shim / "slept").exists() and time.time() < deadline:
            time.sleep(0.05)
        assert (shim / "slept").exists(), "launch A never reached step 2"
        second = _spawn(script, env)
        out_b, err_b = second.communicate(timeout=60)
    finally:
        out_a, err_a = first.communicate(timeout=60)

    both = out_a + err_a + out_b + err_b
    assert sorted([first.returncode, second.returncode]) == [0, 4], both
    assert second.returncode == 4, out_b + err_b
    assert "launch.lock" in err_b
    # The refusal names the shell that holds it, and Popen.pid is that
    # shell's $$.
    assert str(first.pid) in err_b, err_b

    run_dir = _run_dir(tmp_path)
    assert _log(shim).count("launchctl bootout") == 1, _log(shim)
    assert len(_launched_lines(shim)) == 1, _log(shim)
    marker = tmp_path / "runs" / "CURRENT"
    assert marker.read_text().strip() == str(run_dir)
    assert _record(tmp_path)["status"] == "launched"
    # The refused launch created no run directory of its own and left
    # nothing behind but the lock the other one still held.
    assert not (tmp_path / "runs" / "launch.lock").exists()


def test_launch_refuses_to_clobber_a_marker_that_appeared_mid_launch(
        tmp_path):
    """Catches a live run being overwritten by a launch that started
    before it.

    Step 0b reads the marker and step 4 writes it, and the write was a
    plain `>`: whatever the marker said at that moment was replaced. A
    run that went live in between (a hand, a close script that had not
    finished, a launch under a different runs root that shares this
    one's marker path) is then a live driver with no marker at all, and
    the close script finds only the run that clobbered it.

    The hook writes the marker during step 2, which is inside the
    window and before anything has been booted out. Under the
    corruption (`set -o noclobber` removed from the marker write) the
    launch exits 0, the marker names its own run, and the engine agent
    is booted out on top of a run that was already live.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "hook_pmset", """#!/bin/bash
[ -f "$SHIM_DIR/hooked" ] && exit 0
touch "$SHIM_DIR/hooked"
mkdir -p "$FORGE_UNATTENDED_ROOT"
printf '%s\n' "$FORGE_UNATTENDED_ROOT/somebody-elses-run" \
    > "$FORGE_UNATTENDED_ROOT/CURRENT"
exit 0
""", executable=True)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)

    assert res.returncode == 4, out
    marker = tmp_path / "runs" / "CURRENT"
    assert marker.read_text().strip() == str(
        tmp_path / "runs" / "somebody-elses-run"), (
        "the marker of a run that was already live must be left alone"
    )
    assert "launchctl bootout" not in _log(shim), _log(shim)
    assert "launchctl disable" not in _log(shim), _log(shim)
    assert _launched_lines(shim) == [], _log(shim)
    assert str(marker) in out
    record = _record(tmp_path)
    assert record["status"] == "refused"
    assert record["exit_code"] == 4


# ------------------------------------------- launch: the recorded fields


def test_launch_records_every_field_the_close_script_reads(tmp_path):
    """Catches a run record that the close script cannot restore from.

    Five days later the only description of the machine before the run is
    this file. A key dropped from it becomes an empty shell variable in
    the close script and an agent left in the wrong state.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    record = _record(tmp_path)
    missing = [k for k in RECORD_KEYS if k not in record]
    assert missing == [], "run_record.json is missing %s" % missing
    assert record["status"] == "launched"
    assert record["schema"] == "forge_unattended_run_record/1"


def test_launch_records_the_engine_state_before_it_changes_it(tmp_path):
    """Catches recording the agent state after booting it out.

    Read afterwards, `launchctl list` and `print-disabled` describe the
    state this script imposed, not the one it must restore, and the close
    script would leave the engine off for good.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "launchctl_list.out", "-\t0\t%s\n" % LABEL)
    _write(shim / "launchctl_print_disabled.out",
           '\t"%s" => false\n' % LABEL)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)

    record = _record(tmp_path)
    assert record["engine_was_loaded"] is True
    assert record["engine_disable_override_before"] == "enabled"

    log = _log(shim).splitlines()
    read_at = max(i for i, ln in enumerate(log)
                  if ln.startswith("launchctl list")
                  or ln.startswith("launchctl print-disabled"))
    change_at = min(i for i, ln in enumerate(log)
                    if ln.startswith("launchctl bootout")
                    or ln.startswith("launchctl disable"))
    assert read_at < change_at, log


def test_launch_records_an_absent_disable_override_as_absent(tmp_path):
    """Catches reading "no override row" as "the agent was disabled".

    The charter's reading of this box is exactly that: `print-disabled`
    lists nothing for the label. Recorded as `disabled`, the close script
    would leave the engine off; recorded as `absent`, it re-enables and
    says plainly that the row it writes did not exist before.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "launchctl_print_disabled.out",
           '\t"com.apple.something.else" => false\n')
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    record = _record(tmp_path)
    assert record["engine_disable_override_before"] == "absent"
    assert record["engine_was_loaded"] is False


def test_launch_records_pmset_and_the_auto_update_default(tmp_path):
    """Catches a run record with no power or auto-update evidence.

    A run that stops on Sunday night with no record of the sleep profile
    or of AutomaticallyInstallMacOSUpdates cannot be attributed to an
    update reboot rather than to a Forge bug, and the whole window is
    then unexplainable.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    run_dir = _run_dir(tmp_path)
    record = _record(tmp_path)

    assert record["automatic_install_macos_updates"] == "1"
    assert "displaysleep" in (run_dir / "pmset_g.txt").read_text()
    assert "Battery Power" in (run_dir / "pmset_custom.txt").read_text()
    assert "AutomaticallyInstallMacOSUpdates" in (
        run_dir / "softwareupdate_defaults.txt").read_text()
    log = _log(shim)
    assert "pmset -g" in log
    assert "pmset -g custom" in log


def test_launch_records_the_auto_update_default_as_unset_when_absent(tmp_path):
    """Catches an empty `defaults read` becoming a confident value.

    If the key is missing the shim exits non-zero with an empty stdout.
    Recorded as "" or as 0, the close script would print a revert line
    that sets a key that never existed.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    (shim / "defaults_key.out").unlink()
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    assert _record(tmp_path)["automatic_install_macos_updates"] == "unset"


# --------------------------------------------- launch: the sudo boundary


def test_launch_prints_the_sudo_line_and_never_runs_it(tmp_path):
    """Catches the script taking the privileged change on itself.

    Writing that key is Matthew's to make and to revert. A script that
    runs sudo unattended either prompts and hangs forever, or changes a
    system-wide setting nobody recorded consenting to.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 0, out
    assert SUDO_OFF in out
    assert "reboot" in out.lower()

    log = _log(shim)
    assert "sudo " not in log
    assert "defaults write" not in log
    assert _record(tmp_path)["sudo_line_run_by_script"] is False


# ------------------------------------------------ launch: what it starts


def test_launch_boots_out_and_disables_the_engine_agent(tmp_path):
    """Catches leaving the engine armed for the window.

    `RunAtLoad` true plus `StartInterval` 600 means a bootout alone is
    undone by the next login, and `engine_driver.py::plan` offers a full
    `suite_check` and an emulator action in every gap between blocks.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    log = _log(shim)
    assert "launchctl bootout gui/501/%s" % LABEL in log
    assert "launchctl disable gui/501/%s" % LABEL in log


def test_launch_refuses_when_disable_fails(tmp_path):
    """Catches continuing after the agent could not be disabled.

    A bootout without a disable leaves the agent one login away from
    starting a full pytest on the box mid-block, which is the 2026-09-02
    failure exactly.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "rc_disable", "1\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "forge_unattended_close.sh" in out
    assert _launched_lines(shim) == []
    assert _record(tmp_path)["engine_disabled_by_this_run"] is False


def test_launch_starts_the_driver_under_caffeinate_through_detach(tmp_path):
    """Catches a launch that drops detach.py or drops caffeinate.

    Without detach.py the driver stays in the launching shell's process
    group and dies with it, which is what cost the 2-1 campaign at 12.07M
    steps. Without caffeinate the box sleeps one minute after going onto
    battery (pmset -g custom, battery sleep 1). caffeinate must be INSIDE
    detach, not outside it: detach.py returns immediately, so an outer
    caffeinate would hold its assertion for a few milliseconds.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    argv = (_run_dir(tmp_path) / "launch_argv.txt").read_text().splitlines()

    assert argv[0] == str(shim / "python")
    assert argv[1].endswith("scripts/detach.py")
    sep = argv.index("--")
    assert "--log" in argv[:sep] and "--cwd" in argv[:sep]
    assert argv[sep + 1] == str(shim / "caffeinate")
    assert argv[sep + 2] == "-i"
    assert argv[sep + 3] == str(shim / "python")
    assert argv[sep + 4].endswith("scripts/forge_grant_driver.py")
    assert _record(tmp_path)["caffeinate_bin"] == str(shim / "caffeinate")
    # Resolved and recorded, but never invoked BY THIS SHELL: an assertion
    # held by our own process would die with our own process. It appears
    # in the launch argv, which is why this checks the head of each log
    # line rather than the whole log.
    assert not any(ln.startswith("caffeinate ")
                   for ln in _log(shim).splitlines())


def test_launch_passes_the_grant_arguments_the_charter_names(tmp_path):
    """Catches a driver launched without its grant, ceiling or stop file.

    `--blocks 21` is the signed ceiling and reaches the driver as
    `--max-blocks`; a driver started without it spends machine time
    outside the registration. The charter's three flag names are this
    script's, not the driver's, and the mapping between them is the
    thing that has to hold.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path),
               "--blocks", "21", "--wall", "cv_hall",
               "--grant-entry", "FORGE-GRANT-cv_hall-2026-09-08")
    assert res.returncode == 0, _all_output(res)
    argv = (_run_dir(tmp_path) / "launch_argv.txt").read_text().splitlines()
    run_dir = _run_dir(tmp_path)
    pairs = dict(zip(argv, argv[1:]))
    # The bare anchor on the command line reaches the driver in the form
    # the receipts and the ceiling use.
    assert pairs["--grant"] == GRANT_ANCHOR
    assert pairs["--max-blocks"] == "21"
    assert pairs["--out"] == str(run_dir)
    assert pairs["--stop-file"] == str(run_dir / "STOP")
    # Flags this script does not pass, because the driver has none.
    assert "--wall" not in argv
    assert "--blocks" not in argv
    assert "--grant-entry" not in argv
    record = _record(tmp_path)
    assert record["grant_anchor"] == GRANT_ANCHOR
    assert record["driver_wall"] == "cv_hall"


def test_the_launch_argv_is_accepted_by_the_real_driver(tmp_path):
    """Catches this script and scripts/forge_grant_driver.py drifting.

    Every other test here runs against a stub driver whose flags come
    from this file's own DRIVER_FLAGS, so the two could agree with each
    other and with nothing real. This one takes the argv the script
    actually wrote and hands it to the driver's own `build_parser()`.
    A name argparse rejects is a driver that exits in a fraction of a
    second, unattended, with the engine agent already disabled and
    nothing on the box until Wednesday.

    Skipped while the driver is not landed, so the ops piece can land
    ahead of it; once it is landed this is the test that pins the pair.
    """
    driver_src = ROOT / "scripts" / "forge_grant_driver.py"
    if not driver_src.exists():
        pytest.skip("scripts/forge_grant_driver.py is not landed yet")
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path), "--check",
               "--blocks", "21", "--wall", "cv_hall",
               "--grant-entry", "FORGE-GRANT-cv_hall-2026-09-08")
    assert res.returncode == 0, _all_output(res)
    run_dir = _run_dir(tmp_path)
    argv = (run_dir / "launch_argv.txt").read_text().splitlines()
    cut = max(i for i, tok in enumerate(argv)
              if tok.endswith("forge_grant_driver.py"))
    driver_args = argv[cut + 1:]

    sys.path.insert(0, str(ROOT))
    try:
        spec = importlib.util.spec_from_file_location(
            "forge_grant_driver_under_test", driver_src)
        driver_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver_mod)
    finally:
        sys.path.remove(str(ROOT))

    args = driver_mod.build_parser().parse_args(driver_args)
    assert args.grant == GRANT_ANCHOR == driver_mod.GRANT
    assert args.max_blocks == 21
    assert args.out == str(run_dir)
    assert args.stop_file == str(run_dir / "STOP")
    assert args.dry_run is False
    assert driver_mod.WALL == "cv_hall"


def test_launch_refuses_a_driver_that_runs_a_different_wall(tmp_path):
    """Catches a --wall that can only be wrong silently.

    The driver takes no wall argument: its wall is a module constant.
    Passing --wall to a script that cannot forward it would run five
    days of cv_hall blocks under a flag that said something else, so
    the constant is read out of the driver and a mismatch refuses
    before the engine agent is touched.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path, driver_wall="contra_wall")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path), "--wall", "cv_hall")
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "contra_wall" in out
    assert "launchctl bootout" not in _log(shim)
    assert _launched_lines(shim) == []


def test_launch_writes_a_processes_row_naming_pid_purpose_and_expiry(tmp_path):
    """Catches a five-day process that no register row names.

    The 2026-09-03 entry is a kill loop that ran a whole wave with
    nothing naming it and was still armed at closeout, found by an `ls`
    rather than by any report. The row must end up carrying the real pid,
    not the placeholder written before the launch.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path, FAKE_DRIVER_PID="4242"))
    assert res.returncode == 0, _all_output(res)
    run_dir = _run_dir(tmp_path)
    row = (run_dir / "PROCESSES.md").read_text()

    assert "4242" in row
    assert "pending" not in row
    assert str(run_dir) in row
    assert "forge_grant_driver" in row
    assert str(run_dir / "STOP") in row
    assert "forge_unattended_close.sh" in row
    assert "reboot" in row


def test_launch_records_the_driver_pids_start_time(tmp_path):
    """Catches a record that names the driver by pid alone.

    The close script tells the driver from a stranger wearing its pid by
    the start time src/utils/run_lock.py fingerprints a pid with, so the
    launch has to read it the same way and write it next to the pid.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _lstart(shim, 4242, DRIVER_START)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    assert res.returncode == 0, _all_output(res)
    record = _record(tmp_path)
    assert record["driver_pid"] == 4242
    assert record["driver_pid_start"] == DRIVER_START
    assert "ps -o lstart= -p 4242" in _log(shim)


def test_launch_records_that_it_will_not_resume_after_a_reboot(tmp_path):
    """Catches an ops script that quietly arranges its own restart.

    Reboot survival here means launchd, and a LaunchAgent that relaunches
    a Forge driver would restart the grant, not the block: the killed
    block left no receipt, so the ceiling would let the run spend past
    the signed 21.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert res.returncode == 0, _all_output(res)

    assert _record(tmp_path)["auto_resume_after_reboot"] is False
    assert "does not resume" in _all_output(res)
    assert not (Path(env["HOME"]) / "Library" / "LaunchAgents").exists()
    assert "launchctl bootstrap" not in _log(shim)
    assert "launchctl load" not in _log(shim)


# ------------------------------------------- launch: the box and the shape


def test_launch_refuses_when_the_box_lock_is_held_and_names_the_owner(
        tmp_path):
    """Catches a launch onto a box a registered cell already holds.

    Corruption this test distinguishes: the `box_lock.py require-free`
    call removed from step 1. The box lock is the one thing a load
    average and a process table cannot see. A registered cell between
    two solver launches shows an idle table and a low load for a few
    seconds, and the 2026-09-08 entry is three heavy workflows landing
    in exactly that window. Without the call the launch below exits 0,
    boots the engine agent out and starts the driver on somebody else's
    hour; with it the launch exits 3, names the owner, and nothing on
    the machine has been touched.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    lock = tmp_path / "box.lock"
    child = subprocess.Popen(["/bin/sleep", "30"])
    try:
        refused = box_lock.hold(owner="R7-3", kind="registered-run",
                                reason="registered run 7 cell 3",
                                minutes=75, path=lock, pid=child.pid)
        assert refused is None, box_lock.describe(refused)
        res = _run(repo / "scripts" / "forge_unattended.sh",
                   _env(repo, shim, tmp_path, NES_BOX_LOCK=str(lock)))
    finally:
        _reap(child.pid)
        child.wait()

    out = _all_output(res)
    assert res.returncode == 3, out
    assert "R7-3" in out and "registered run 7 cell 3" in out
    record = _record(tmp_path)
    assert "R7-3" in record["box_holder"]
    assert record["status"] == "refused"
    assert "launchctl bootout" not in _log(shim)
    assert _launched_lines(shim) == []


def test_launch_ignores_a_shell_whose_argv_quotes_the_solver_word(tmp_path):
    """Catches a refusal on another shell's argument list.

    Corruption this test distinguishes: substring matching over the
    process table in place of the shape test. The single zsh row below
    is the one from the 2026-09-08 record: it names go_explore_solve,
    pytest and cargo inside a quoted `eval`, and its argument list spans
    three lines. Under a substring match over a line-by-line parse it
    reads as three busy processes, `preflight_matches` records 3 and the
    launch exits 3 on a box that is quiet. Under the shape test it is
    one shell, `preflight_matches` reads 0 and the launch proceeds.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    _write(shim / "ps_table",
           "38013|/bin/zsh -c source /x/snapshot-zsh.sh; eval 'sleep 590; "
           "ps | grep go_explore_solve\\nexport CARGO_HOME=/x/cargo\\n"
           "try: import pytest'\n"
           "101|/bin/zsh -l\n")
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 0, out
    record = _record(tmp_path)
    assert record["preflight_matches"] == 0
    # Derived, not spelled out: the script asks proc_shape which kinds own
    # the machine instead of carrying its own list. A literal here would
    # freeze the same drift the list did, and would go on passing on the
    # day a new heavy script stopped being checked for.
    assert record["busy_kinds"] == ",".join(proc_shape.HEAVY)
    assert "bench" in record["busy_kinds"]
    assert "38013" not in out


def test_launch_creates_the_marker_directory_from_an_empty_root(tmp_path):
    """Catches the CURRENT marker being written into a directory that
    does not exist.

    Corruption this test distinguishes: the `mkdir -p` before the marker
    write removed. With --run-dir the run lives wherever the operator
    put it, so nothing has created the runs root, and the 2026-09-08
    launch wrote `runs/forge/unattended/CURRENT: No such file or
    directory` to its log and carried on. That leaves a live run with no
    marker: the close script finds nothing to close, and the next launch
    is not refused by step 0. Under the corruption the marker below is
    absent and the message is in the output.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "run"
    root = tmp_path / "runs"
    assert not root.exists()

    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path), "--run-dir", str(elsewhere))
    out = _all_output(res)
    assert res.returncode == 0, out
    assert "No such file or directory" not in out

    marker = root / "CURRENT"
    assert marker.exists(), out
    assert marker.read_text().strip() == str(elsewhere)


# ------------------------------------------------------- launch: --check


def test_check_mode_records_and_starts_nothing(tmp_path):
    """Catches a rehearsal mode that is not a rehearsal.

    `--check` is meant to be run against the live launchd and pmset state
    during verification. If it boots out the agent or starts a driver,
    every rehearsal is a real run.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended.sh",
               _env(repo, shim, tmp_path), "--check")
    out = _all_output(res)
    assert res.returncode == 0, out

    log = _log(shim)
    assert "launchctl bootout" not in log
    assert "launchctl disable" not in log
    assert _launched_lines(shim) == []
    assert not (tmp_path / "runs" / "CURRENT").exists()

    record = _record(tmp_path)
    assert record["status"] == "checked"
    assert record["mode"] == "check"
    # It still reads and prints everything the real launch would.
    assert record["automatic_install_macos_updates"] == "1"
    assert SUDO_OFF in out
    assert (_run_dir(tmp_path) / "launch_argv.txt").exists()


# ---------------------------------------------------------------- close


def _launched(tmp_path, driver_start=None, **env_extra):
    """A completed launch, ready for the close script to take back.

    `driver_start` is what the ps shim reports as the driver pid's start
    time while the launch records it; None leaves the pid without a
    fingerprint, which is what an old record looks like.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path, **env_extra)
    if driver_start is not None:
        _lstart(shim, int(env["FAKE_DRIVER_PID"]), driver_start)
    res = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert res.returncode == 0, _all_output(res)
    (shim / "shim.log").write_text("")
    return repo, shim, env, _run_dir(tmp_path)


def _summary(run_dir: Path, payload: dict) -> None:
    _write(run_dir / "driver_summary.json", json.dumps(payload))


def test_close_refuses_when_no_run_is_live(tmp_path):
    """Catches a close that invents a run to restore.

    With no marker and no record there is nothing saying what the machine
    looked like beforehand, and a close that guesses can only guess wrong.
    """
    shim = _make_shims(tmp_path)
    repo = _make_repo(tmp_path)
    res = _run(repo / "scripts" / "forge_unattended_close.sh",
               _env(repo, shim, tmp_path))
    out = _all_output(res)
    assert res.returncode == 3, out
    assert "launchctl enable" not in _log(shim)


def test_close_writes_the_stop_file_and_lets_the_driver_finish(tmp_path):
    """Catches a close that kills the driver instead of asking it to stop.

    src/forge/block.py writes the block receipt and the blocks.jsonl row
    at the END of a block. A driver killed mid-block burns machine time
    that leaves no receipt, so the grant ceiling, which counts receipts,
    cannot see the spend.
    """
    pid = _orphan(4)
    repo, shim, env, run_dir = _launched(tmp_path, driver_start=DRIVER_START,
                                         FAKE_DRIVER_PID=str(pid))
    _summary(run_dir, {"blocks_run": 3, "wall_hours": 1.35, "voids": 0})

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env,
               "--poll-secs", "1", "--wait-secs", "60")
    out = _all_output(res)
    assert res.returncode == 0, out
    assert (run_dir / "STOP").exists()
    assert "the driver is gone" in out
    assert "recycled pid" not in out
    assert "blocks: 3" in out


def test_close_refuses_to_re_enable_while_the_driver_is_still_alive(tmp_path):
    """Catches re-arming the engine on top of a running block.

    The agent's 10-minute tick offers a full `suite_check` whenever no
    solver is visible, and it would land inside the block the driver is
    still finishing. The wait loop also has to say out loud that it is
    waiting; a silent close reads as a hang.
    """
    pid = _orphan(60)
    try:
        repo, shim, env, run_dir = _launched(tmp_path,
                                             driver_start=DRIVER_START,
                                             FAKE_DRIVER_PID=str(pid))
        res = _run(repo / "scripts" / "forge_unattended_close.sh", env,
                   "--poll-secs", "1", "--wait-secs", "3")
        out = _all_output(res)
        assert res.returncode == 4, out
        assert (run_dir / "STOP").exists()
        assert "waiting for the driver" in out
        log = _log(shim)
        assert "ps -o lstart= -p %d" % pid in log
        assert "launchctl enable" not in log
        assert "launchctl bootstrap" not in log
        assert (tmp_path / "runs" / "CURRENT").exists()
    finally:
        _reap(pid)


def test_close_reads_a_recycled_pid_as_a_finished_driver(tmp_path):
    """Catches the pid, or the pid plus its command line, deciding
    whether the driver is alive.

    Over 110 hours a pid recycles. A stranger's process wearing the
    driver's old pid would hold the close script at its deadline and
    leave the engine agent disabled with nothing running. The stranger
    here is the worst case for a command-column check: its command line
    says `forge_grant_driver`, as a shell recalling the launch line or a
    second manual driver would. Only the start time tells them apart, and
    the record carries the original's, so the reused pid reads as dead.
    """
    pid = _orphan(60)
    try:
        repo, shim, env, run_dir = _launched(tmp_path,
                                             driver_start=DRIVER_START,
                                             FAKE_DRIVER_PID=str(pid))
        assert _record(tmp_path)["driver_pid_start"] == DRIVER_START
        _lstart(shim, pid, LATER_START)
        _write(shim / "ps_table",
               "%d|caffeinate -i python scripts/forge_grant_driver.py\n" % pid)
        _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 1})
        res = _run(repo / "scripts" / "forge_unattended_close.sh", env,
                   "--poll-secs", "1", "--wait-secs", "5")
        out = _all_output(res)
        assert res.returncode == 0, out
        assert "recycled pid" in out
        assert LATER_START in out and DRIVER_START in out
        assert "the driver is gone (waited 0s)" in out
        log = _log(shim)
        assert "ps -o lstart= -p %d" % pid in log
        assert "command=" not in log
        assert "launchctl enable" in log
    finally:
        _reap(pid)


def test_close_reads_a_pid_with_no_recorded_start_by_the_pid_alone(tmp_path):
    """Catches the new check refusing to close a run an older launch
    recorded.

    A record written before the start time was kept has a pid and nothing
    else. run_lock reads an unknown fingerprint as live, never as a
    different process, so the close says the pid alone decides and waits
    for it to go, exactly as it did before.
    """
    pid = _orphan(3)
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID=str(pid))
    assert _record(tmp_path)["driver_pid_start"] == ""
    _summary(run_dir, {"blocks_run": 1, "wall_hours": 0.4, "voids": 0})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env,
               "--poll-secs", "1", "--wait-secs", "60")
    out = _all_output(res)
    assert res.returncode == 0, out
    assert "no start time for pid %d" % pid in out
    assert "the driver is gone" in out


def test_close_re_enables_and_bootstraps_an_agent_that_was_loaded(tmp_path):
    """Catches a close that leaves the engine off after the run.

    The agent was running the tree's recurring work before Friday; a
    close that only clears the marker hands back a machine that has
    silently stopped doing it.
    """
    shim = _make_shims(tmp_path)
    _write(shim / "launchctl_list.out", "-\t0\t%s\n" % LABEL)
    _write(shim / "launchctl_print_disabled.out", '\t"%s" => false\n' % LABEL)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path, FAKE_DRIVER_PID="0")
    launch = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert launch.returncode == 0, _all_output(launch)
    (shim / "shim.log").write_text("")
    run_dir = _run_dir(tmp_path)
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0})

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    log = _log(shim)
    assert "launchctl enable gui/501/%s" % LABEL in log
    assert "launchctl bootstrap gui/501 %s" % env[
        "FORGE_UNATTENDED_PLIST"] in log


def test_close_does_not_bootstrap_an_agent_that_was_not_loaded(tmp_path):
    """Catches a close that turns the engine ON because the run ended.

    On this box `launchctl list | grep com.stits` returns nothing:
    restoring that state means leaving it unloaded. Bootstrapping it
    would hand the box to the engine's emulator actions the moment the
    Forge stops.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    log = _log(shim)
    assert "launchctl bootstrap" not in log
    assert "launchctl enable gui/501/%s" % LABEL in log
    assert "NOT loaded before this run" in out


def test_close_leaves_a_pre_existing_disable_override_in_place(tmp_path):
    """Catches a close that enables an agent someone had deliberately off.

    "Exactly as it was recorded" cuts both ways: if the override was set
    before Friday, clearing it on Wednesday is a change nobody asked for.
    """
    shim = _make_shims(tmp_path)
    _write(shim / "launchctl_print_disabled.out", '\t"%s" => true\n' % LABEL)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path, FAKE_DRIVER_PID="0")
    launch = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert launch.returncode == 0, _all_output(launch)
    assert _record(tmp_path)["engine_disable_override_before"] == "disabled"
    (shim / "shim.log").write_text("")
    _summary(_run_dir(tmp_path), {"blocks_run": 21, "wall_hours": 9.5,
                                  "voids": 0})

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    assert "launchctl enable" not in _log(shim)
    assert "already disabled before the run" in out


def test_close_refuses_to_guess_at_an_unparsed_override_line(tmp_path):
    """Catches a close that picks a state when it cannot read the record.

    `print-disabled` has changed its wording between macOS releases. A
    line this script cannot read is a state it must not overwrite, and
    the refusal has to name the line and both repair commands.
    """
    shim = _make_shims(tmp_path)
    _write(shim / "launchctl_print_disabled.out",
           '\t"%s" => something-new\n' % LABEL)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path, FAKE_DRIVER_PID="0")
    launch = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert launch.returncode == 0, _all_output(launch)
    assert _record(tmp_path)["engine_disable_override_before"] == "unparsed"
    (shim / "shim.log").write_text("")

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "something-new" in out
    assert "launchctl enable gui/501/%s" % LABEL in out
    assert "launchctl disable gui/501/%s" % LABEL in out
    log = _log(shim)
    assert "launchctl enable" not in log
    assert "launchctl bootstrap" not in log


def test_close_prints_blocks_hours_and_voids_from_the_summary(tmp_path):
    """Catches a close that ends without saying what the five days did.

    The whole point of walking away is the number that comes back. If it
    is not on the terminal at close, it is 21 receipt directories nobody
    has counted.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 2})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    assert "blocks: 21" in out
    assert "hours:  9.48" in out
    assert "VOIDs:  2" in out


def test_close_prints_unknown_and_the_file_when_the_keys_are_unfamiliar(
        tmp_path):
    """Catches a key-name mismatch with the driver turning into a zero.

    forge_grant_driver.py is authored separately; this script guesses at
    its summary schema. A guess that misses must say `unknown` and print
    the file, never print a confident zero for a five-day run.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"n_blocks": 21, "machine_h": 6.2})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    # Pinned to the three digest lines rather than to a count of the
    # word anywhere in the output: pytest names this test's tmp_path
    # after the test, so every path the close script prints already
    # carries "unknown" and a bare count of 3 passes even when pick()
    # returns a confident 0.
    assert "blocks: unknown" in out
    assert "hours:  unknown" in out
    assert "VOIDs:  unknown" in out
    assert '"n_blocks": 21' in out
    assert '"machine_h": 6.2' in out


def test_close_prints_the_summary_verbatim_even_when_the_keys_match(tmp_path):
    """Catches a digest that replaces the file instead of leading it.

    The three numbers are a convenience; the driver's own file is the
    receipt, and a close that only prints the digest hides every other
    field the driver recorded.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0,
                       "halt_reason": "grant_blocks_exhausted"})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    assert '"halt_reason": "grant_blocks_exhausted"' in out


def test_close_says_so_and_still_restores_when_there_is_no_summary(tmp_path):
    """Catches a silent close after a driver that died without a summary.

    Exit 0 with nothing printed reads as a clean run. It has to read as
    what it is, and the engine agent still has to go back: an unreadable
    run is not a reason to leave the machine in the run's state.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    (run_dir / "driver.log").write_text("line one\nline two\n")
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 6, out
    assert "NO SUMMARY" in out
    assert "line two" in out
    assert "launchctl enable gui/501/%s" % LABEL in _log(shim)


def test_close_survives_a_summary_that_is_not_json(tmp_path):
    """Catches a truncated summary crashing the close.

    A driver killed while writing its summary leaves half a file. The
    close still has to restore the agent and show what is there.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _write(run_dir / "driver_summary.json", '{"blocks_run": 21, "wall_h')
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    assert "not JSON" in out
    assert '{"blocks_run": 21, "wall_h' in out
    assert "launchctl enable gui/501/%s" % LABEL in _log(shim)


def test_close_prints_the_sudo_revert_line_and_never_runs_it(tmp_path):
    """Catches the close taking the privileged change on itself.

    The setting was turned off by hand for the window; turning it back on
    is the same privileged act and belongs to the same hand.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0})
    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 0, out
    assert SUDO_ON in out
    log = _log(shim)
    assert "sudo " not in log
    assert "defaults write" not in log


def test_close_clears_the_live_marker_so_the_next_launch_is_allowed(tmp_path):
    """Catches a close that leaves the run looking live.

    The marker is what makes a post-reboot relaunch a refusal. Left
    behind, it turns into a permanent refusal and the next window cannot
    start; cleared without the driver being gone, it stops protecting
    anything.
    """
    repo, shim, env, run_dir = _launched(tmp_path, FAKE_DRIVER_PID="0")
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0})
    marker = tmp_path / "runs" / "CURRENT"
    assert marker.exists()

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    assert res.returncode == 0, _all_output(res)
    assert not marker.exists()
    close_record = json.loads((run_dir / "close_record.json").read_text())
    assert close_record["driver_summary_present"] is True
    assert close_record["sudo_line_run_by_script"] is False

    again = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert again.returncode == 0, _all_output(again)


def test_close_refuses_when_bootstrap_fails(tmp_path):
    """Catches a close that reports a restored agent it did not load.

    The enable half of the restoration was already a refusal on a
    non-zero rc; the bootstrap half printed its rc and exited 0. A plist
    that moved during a five-day window would then read as "bootstrapped
    (rc 1)" in a close that said it succeeded, with the marker cleared
    and the engine's recurring work silently stopped.
    """
    shim = _make_shims(tmp_path)
    _write(shim / "launchctl_list.out", "-\t0\t%s\n" % LABEL)
    _write(shim / "launchctl_print_disabled.out", '\t"%s" => false\n' % LABEL)
    repo = _make_repo(tmp_path)
    env = _env(repo, shim, tmp_path, FAKE_DRIVER_PID="0")
    launch = _run(repo / "scripts" / "forge_unattended.sh", env)
    assert launch.returncode == 0, _all_output(launch)
    (shim / "shim.log").write_text("")
    run_dir = _run_dir(tmp_path)
    _summary(run_dir, {"blocks_run": 21, "wall_hours": 9.48, "voids": 0})
    _write(shim / "rc_bootstrap", "1\n")

    res = _run(repo / "scripts" / "forge_unattended_close.sh", env)
    out = _all_output(res)
    assert res.returncode == 5, out
    assert "launchctl bootstrap gui/501" in out
    assert "rc 1" in out
    assert str(run_dir / "launchctl_bootstrap.txt") in out
    log = _log(shim)
    assert "launchctl enable gui/501/%s" % LABEL in log
    assert "launchctl bootstrap gui/501 %s" % env[
        "FORGE_UNATTENDED_PLIST"] in log
    # Nothing downstream of the refusal ran: no close record, no history
    # row, and the marker still says the run is live.
    assert not (run_dir / "close_record.json").exists()
    assert not (run_dir / "close_records.jsonl").exists()
    assert (tmp_path / "runs" / "CURRENT").exists()


def test_a_second_close_keeps_the_first_closes_record(tmp_path):
    """Catches a second close overwriting what the first one recorded.

    The live marker is gone after the first close, so a second close of
    the same run is an explicit --run-dir, which is the script's own
    re-entry path. Before this, step 8 rewrote close_record.json and the
    first close's waited_secs and closed_at were lost. The first close
    here waits on a real process; the second waits for nothing, so the
    two rows are told apart by the value the overwrite used to destroy.
    """
    pid = _orphan(3)
    repo, shim, env, run_dir = _launched(tmp_path,
                                         FAKE_DRIVER_PID=str(pid))
    _write(shim / "ps_table",
           "%d|caffeinate -i python scripts/forge_grant_driver.py\n" % pid)
    _summary(run_dir, {"blocks_run": 3, "wall_hours": 1.35, "voids": 0})

    first = _run(repo / "scripts" / "forge_unattended_close.sh", env,
                 "--poll-secs", "1", "--wait-secs", "60")
    assert first.returncode == 0, _all_output(first)
    assert not (tmp_path / "runs" / "CURRENT").exists()
    first_record = json.loads((run_dir / "close_record.json").read_text())
    assert first_record["waited_secs"] >= 1

    second = _run(repo / "scripts" / "forge_unattended_close.sh", env,
                  "--run-dir", str(run_dir))
    out = _all_output(second)
    assert second.returncode == 0, out

    rows = [json.loads(ln) for ln in
            (run_dir / "close_records.jsonl").read_text().splitlines()]
    assert len(rows) == 2, rows
    assert rows[0]["waited_secs"] == first_record["waited_secs"]
    assert rows[0]["closed_at"] == first_record["closed_at"]
    assert rows[1]["waited_secs"] == 0
    assert all(r["run_id"] == first_record["run_id"] for r in rows)
    assert all(r["schema"] == "forge_unattended_close_record/1" for r in rows)
    latest = json.loads((run_dir / "close_record.json").read_text())
    assert latest == rows[1]
    assert "2 close(s)" in out


@pytest.mark.parametrize("script", ["forge_unattended.sh",
                                    "forge_unattended_close.sh"])
def test_neither_script_ever_runs_sudo_or_signals_the_driver(script):
    """Catches either script growing a sudo or a kill later.

    The two things this pair must never do are take the privileged change
    on itself and stop the driver by signal. Both are one careless line
    away and neither would show up in a green run, so this is a source
    guard: no statement may START with sudo, and no signal-sending verb
    may appear at all. `kill -0`, which only asks whether a pid exists,
    is the one form allowed and is spelled out here so a later reader
    does not widen it by accident.
    """
    text = (ROOT / "scripts" / script).read_text()
    lines = [ln.strip() for ln in text.splitlines()]
    body = [ln for ln in lines if not ln.startswith("#")]

    for line in body:
        assert not line.startswith("sudo "), \
            "%s runs sudo: %s" % (script, line)
        assert not line.startswith("$SUDO_LINE"), \
            "%s runs its own sudo line: %s" % (script, line)
    for banned in ["kill -9", "kill -KILL", "kill -TERM", "kill -s ",
                   "pkill", "killall"]:
        assert banned not in text, "%s contains %s" % (script, banned)
    for kill_use in [ln for ln in body if "kill " in ln]:
        assert "kill -0" in kill_use, \
            "%s uses kill for something other than -0: %s" % (
                script, kill_use)
