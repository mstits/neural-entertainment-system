#!/usr/bin/env bash
#
# Hand this machine to the Forge for one unattended grant run, and record
# every piece of machine state the run depends on BEFORE it changes any
# of it.
#
# WHY THIS EXISTS
# ---------------
# Every block of grant 1 was launched by a person: five invocations of a
# hand-written driver, one per commit. Nothing in the tree launches the
# next block after the last one finished, and nothing protects the box
# while one runs. Three separate ways that costs a run are already in
# MISTAKES.md, and this script is those three draft rules made mechanical:
#
#   * 2026-09-02 (MISTAKES.md, the day-wave entry). The
#     com.stits.nes-engine LaunchAgent (RunAtLoad true, StartInterval 600,
#     scripts/engine_driver.py --once) fired its recurring suite_check
#     nine minutes into an unattended wave and started a full pytest on
#     the box. Its draft rule: unload the agent before the wave, re-arm
#     it at closeout, both in the receipts. Step 4 below, and
#     scripts/forge_unattended_close.sh.
#   * 2026-09-08 (the run 6 cell entry). Three heavy workflows ran during
#     a registered cell and cost it 62,824 steps, 1.14 percent of the
#     hour, with load peaks of 12.37 and 13.43 against 8 to 9 for the
#     solver alone. Every launch rule protected a solver from another
#     solver, and nothing protected a registered block from a cargo
#     build. Step 1 below is that rule enforced on the machine rather
#     than on people.
#   * 2026-09-03 (the watchdog entry). A process meant to outlive its own
#     tool call ran for a whole wave with nothing naming it, and was
#     still armed at closeout. Its draft rule: write a register row
#     (path, pid, pattern or purpose, expiry) BEFORE starting it. Step 5.
#
# WHAT IT DOES, IN ORDER
# ----------------------
#   0a. Claims a launch lock (src/utils/run_lock.py, O_CREAT|O_EXCL,
#      recorded under this shell's pid) and holds it until the script
#      exits, so a second launch started inside this one's window
#      refuses here instead of sharing its run directory and booting
#      the engine agent out a second time. The lock file and the runs
#      root that holds it are the only things created before 0b passes.
#   0b. Refuses if a run is already live, which is the no-auto-resume
#      rule: nothing else is created before this passes.
#   1. Refuses if a solver, a pytest or a cargo is already in the process
#      table, and NAMES what it found (pattern, pid, full command line).
#      No machine state is changed before this passes.
#   2. Records, into the run directory and into run_record.json: whether
#      the engine agent is loaded, whether it carries a disable override,
#      `pmset -g` and `pmset -g custom`, and the SoftwareUpdate
#      AutomaticallyInstallMacOSUpdates default. The close script restores
#      the agent from these fields, so they are written before step 4.
#   3. Prints the single sudo line that stops macOS installing an update
#      and rebooting the machine inside the window. It PRINTS it. It does
#      not run it, and it never invokes sudo at all. --check stops here.
#   4. `launchctl bootout` and `launchctl disable` the engine agent, so
#      neither its 10-minute tick nor a login can re-arm it mid-run.
#   5. Writes the PROCESSES.md register row, then starts the driver.
#
# WHAT IT DOES NOT DO
# -------------------
#   * It never runs sudo, and never writes any `defaults` key. The one
#     privileged change in this window is Matthew's to make and revert.
#   * It never installs a LaunchAgent and never arranges a restart. A
#     reboot is a STOP, not a resume: a block killed mid-run writes no
#     receipt and no block-index row (src/forge/block.py writes both at
#     the end), so it is not a block under the grant, and relaunching
#     would silently spend a 22nd. The live-run marker under the runs
#     root makes an accidental relaunch a refusal rather than a spend.
#   * It never runs a Forge block itself. It starts one process and exits.
#
# THE DRIVER INTERFACE, AND WHY THERE IS A GREP GATE
# --------------------------------------------------
# scripts/forge_grant_driver.py is authored separately, and the flag
# names here were this script's assumption until they were read against
# that file's own parser on 2026-09-08. They did not agree: this script
# guessed --wall, --grant-entry and --blocks; the driver takes --grant,
# --out, --stop-file, --max-blocks and --dry-run. The mapping below is
# the reconciled one, and
# tests/test_forge_unattended_sh.py::test_the_launch_argv_is_accepted_by_the_real_driver
# runs the argv this script writes through `build_parser()` itself, so
# the next drift fails a test rather than a five-day window.
#
# Two of this script's own flags do not map onto a driver flag:
#
#   --wall    The driver's wall is a module constant, not an argument.
#             A --wall this script cannot pass is a --wall that can only
#             be wrong silently, so the constant is read out of the
#             driver and a mismatch is a refusal.
#   --blocks  The signed ceiling. The driver derives its own ceiling
#             from the registry pool size and refuses past it either
#             way; --max-blocks caps THIS invocation, which is what
#             --blocks means here, and it can only lower the bound.
#
# The grant anchor is normalised: the driver, the receipts and the
# ceiling all carry `CLAIMS.md#FORGE-GRANT-...`, and the ceiling counts
# receipts by exact string, so a bare `FORGE-GRANT-...` would read every
# spent block as belonging to some other grant. A value with no `#` is
# prefixed rather than refused, because the bare form is what the
# charter and the entry heading use.
#
# An argparse rejection fails in the worst possible way unattended: the
# driver exits in a fraction of a second and the box sits idle until
# Wednesday with the engine disabled and nothing running. So before
# launching, this script also greps the driver's source for every flag
# it is about to pass and refuses if one is absent. That is a text
# check, not an argparse check: it proves the flag name appears in the
# file, not that it means what we think.
#
# USAGE
# -----
#   bash scripts/forge_unattended.sh [--check]
#        [--run-dir DIR] [--blocks N] [--wall NAME] [--grant-entry ID]
#        [--label LABEL] [--driver-arg ARG]...
#
#   --check   Do steps 0 to 3, write the run record and the planned
#             launch argv, change nothing and start nothing. This is the
#             mode to run against the live launchd and pmset state during
#             verification.
#   --driver-arg  Repeatable. If given at least once, it REPLACES the
#             whole assumed driver argument list (the grep gate still
#             applies to any --flag among them).
#
# ENVIRONMENT OVERRIDES (for tests and for an unusual box)
#   FORGE_UNATTENDED_PYTHON       interpreter for detach.py and the driver
#   FORGE_UNATTENDED_SYS_PYTHON   interpreter that writes the JSON record
#   FORGE_UNATTENDED_ROOT         runs root (default $REPO/runs/forge/unattended)
#   FORGE_UNATTENDED_UID          launchd domain uid (default `id -u`)
#   FORGE_UNATTENDED_PLIST        agent plist path
#   FORGE_UNATTENDED_BUSY_KINDS   comma separated process kinds, the
#                                 names src/utils/proc_shape.py classifies
#                                 (default: its `kinds --heavy` list)
#   NES_BOX_LOCK                  the box lock file src/utils/box_lock.py uses
#
# EXIT CODES
#   0  launched, or --check completed
#   2  usage
#   3  refused: the box is not quiet, and the offender is named
#   4  refused: a run is already live, or another launch of this script
#      holds the launch lock, or one went live inside this launch's
#      window (this is the no-auto-resume rule)
#   5  refused: a prerequisite is missing, or the launch lock could not
#      be claimed for a reason other than a live holder, or the driver
#      does not accept a flag this script would pass, or launchctl
#      disable failed
#   6  the launch itself failed, or a box check could not be run
#
set -uo pipefail

# ---------------------------------------------------------------- setup

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$REPO/CLAIMS.md" ] || [ ! -f "$REPO/src/forge/loop.py" ]; then
    echo "forge_unattended.sh: $REPO does not look like the repo root" >&2
    exit 2
fi

LABEL="com.stits.nes-engine"
WALL="cv_hall"
GRANT_ENTRY="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"
BLOCKS="21"
RUN_DIR=""
MODE="launch"
DRIVER_ARGS_OVERRIDE=()
HAVE_OVERRIDE=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --check)        MODE="check"; shift ;;
        --run-dir)      RUN_DIR="${2:-}"; shift 2 ;;
        --blocks)       BLOCKS="${2:-}"; shift 2 ;;
        --wall)         WALL="${2:-}"; shift 2 ;;
        --grant-entry)  GRANT_ENTRY="${2:-}"; shift 2 ;;
        --label)        LABEL="${2:-}"; shift 2 ;;
        --driver-arg)   DRIVER_ARGS_OVERRIDE+=("${2:-}")
                        HAVE_OVERRIDE=1; shift 2 ;;
        -h|--help)      sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)              echo "forge_unattended.sh: unknown flag $1" >&2
                        exit 2 ;;
    esac
done

# The ceiling counts cycle receipts by exact `grant_entry` string, so
# the anchor this run writes has to be the one every reader uses.
case "$GRANT_ENTRY" in
    *"#"*) GRANT_ANCHOR="$GRANT_ENTRY" ;;
    *)     GRANT_ANCHOR="CLAIMS.md#$GRANT_ENTRY" ;;
esac

PYTHON_BIN="${FORGE_UNATTENDED_PYTHON:-$REPO/.venv/bin/python}"
SYS_PYTHON="${FORGE_UNATTENDED_SYS_PYTHON:-/usr/bin/python3}"
RUNS_ROOT="${FORGE_UNATTENDED_ROOT:-$REPO/runs/forge/unattended}"
UID_NUM="${FORGE_UNATTENDED_UID:-$(id -u)}"
PLIST="${FORGE_UNATTENDED_PLIST:-$HOME/Library/LaunchAgents/$LABEL.plist}"
DRIVER="$REPO/scripts/forge_grant_driver.py"
DETACH="$REPO/scripts/detach.py"
CURRENT="$RUNS_ROOT/CURRENT"

BOX_LOCK="$REPO/src/utils/box_lock.py"
PROC_SHAPE="$REPO/src/utils/proc_shape.py"

# Checked here, before the first refusal path: every refusal below writes
# its receipt with this interpreter, and a refusal that claims a receipt
# it could not write is worse than a bare message.
if [ ! -x "$SYS_PYTHON" ]; then
    echo "REFUSED (exit 5): no interpreter at $SYS_PYTHON, so no run" >&2
    echo "  record can be written. Set FORGE_UNATTENDED_SYS_PYTHON." >&2
    exit 5
fi

# The kinds are KINDS and not substrings: src/utils/proc_shape.py reads
# argv[0] and the script path it runs, so a shell whose argument list
# quotes the word go_explore_solve is a shell and nothing else. The
# 2026-09-08 false alarm (MISTAKES.md, the E3 entry) was this script
# reading one such shell as twelve live solvers on a box that was quiet.
#
# The list is asked for, not written down here. proc_shape owns the table
# that maps a launch to a kind, and `kinds --heavy` names every kind that
# owns the machine, so a script added to that table arrives in this
# preflight without a second copy of the list being edited. The copy that
# used to sit here said solver,trainer,suite,build, which passed a box
# running `make bench-hot`, `make show` or a campaign as quiet.
if [ -n "${FORGE_UNATTENDED_BUSY_KINDS:-}" ]; then
    BUSY_KINDS="$FORGE_UNATTENDED_BUSY_KINDS"
else
    # stderr is left on the terminal on purpose: the refusal below says
    # that the list could not be read, and the interpreter's own message
    # is the only thing that says why.
    BUSY_KINDS="$("$SYS_PYTHON" "$PROC_SHAPE" kinds --heavy)"
    if [ -z "$BUSY_KINDS" ]; then
        echo "REFUSED (exit 6): $PROC_SHAPE could not name the heavy" >&2
        echo "  kinds, so this preflight has nothing to check the process" >&2
        echo "  table against. Nothing is changed and nothing is started." >&2
        exit 6
    fi
fi

# -------------------------- step 0a: claim the launch, one at a time
#
# Step 0b below reads the live-run marker and step 4 writes it, and
# until 2026-09-09 the span between the two was guarded by nothing at
# all. Two launches started inside that window both read no marker, both
# built the same run directory name out of the same second, both
# `mkdir -p`'d it (which succeeds on a directory that already exists),
# and both booted out the engine agent and started a driver. Measured on
# 82dcef0: 5 of 5 concurrent pairs exited 0 and 0 with two detach
# launches into one shared run directory, and widening the window left
# two run directories both recorded as launched with CURRENT naming only
# one, so the close script could not find the other. The check-to-act
# window measured 0.801 s.
#
# The grant ceiling itself did not depend on this: the driver takes the
# real box lock one layer down (scripts/forge_grant_driver.py, _hold_the_box)
# before it resolves a pool, so the second driver would refuse there. What
# was unprotected is everything this script owns, which is the engine
# agent's state, the run directory, the register row and the marker the
# close script reads.
#
# The claim is src/utils/run_lock.py's O_CREAT|O_EXCL acquire, taken
# under THIS shell's pid, so a launch killed mid-span leaves a lock whose
# recorded pid is dead and the next launch reclaims it rather than
# finding the box wedged until somebody notices. It is released from an
# EXIT trap on every path, including every refusal below.
#
# The lock file, and the runs root that holds it, are the only things
# created before step 0b passes.

RUN_LOCK="$REPO/src/utils/run_lock.py"
LAUNCH_LOCK="$RUNS_ROOT/launch.lock"

if [ ! -f "$RUN_LOCK" ]; then
    echo "REFUSED (exit 5): $RUN_LOCK does not exist, so two launches" >&2
    echo "  cannot be kept out of each other's window. Nothing is" >&2
    echo "  changed and nothing is started." >&2
    exit 5
fi

if ! mkdir -p "$RUNS_ROOT"; then
    echo "REFUSED (exit 6): the runs root $RUNS_ROOT could not be" >&2
    echo "  created, so the launch lock has nowhere to live. Nothing is" >&2
    echo "  changed and nothing is started." >&2
    exit 6
fi

CLAIM_OUT="$("$SYS_PYTHON" "$RUN_LOCK" --claim "$LAUNCH_LOCK" --pid $$ \
    --extra "forge_unattended.sh, pid $$, started $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    2>&1)"
CLAIM_RC=$?
if [ "$CLAIM_RC" -eq 75 ]; then
    cat >&2 <<EOF

REFUSED (exit 4): another launch of this script is inside its own launch
  window and holds
  $LAUNCH_LOCK

$CLAIM_OUT

  Two launches that both get through here boot the engine agent out
  twice, share one run directory, and leave the marker naming only one
  of the two runs. Wait for that launch to finish and read what it did;
  if its pid above is gone, the lock is stale and the next run of this
  script reclaims it by itself.
EOF
    exit 4
elif [ "$CLAIM_RC" -ne 0 ]; then
    cat >&2 <<EOF

REFUSED (exit 5): the launch lock could not be claimed (rc $CLAIM_RC).
$CLAIM_OUT

  Nothing is changed and nothing is started. Without this claim two
  launches can run each other's window, so a launch that cannot take it
  does not proceed.
EOF
    exit 5
fi

trap '"$SYS_PYTHON" "$RUN_LOCK" --release "$LAUNCH_LOCK" >/dev/null 2>&1' EXIT

# ---------------------------------- step 0b: is a run already live?
#
# First, before a directory or a receipt exists, because this is the
# no-auto-resume rule and it has to hold on a machine that just came back
# up. After a reboot a relaunch (a login item, a helpful hand, a shell
# history recall) would start a second driver whose blocks spend past the
# signed ceiling: the interrupted block wrote no receipt and no
# blocks.jsonl row, so the ceiling, which counts receipts, cannot see the
# machine time it already burned. The marker survives the reboot, and
# only scripts/forge_unattended_close.sh removes it.

if [ -e "$CURRENT" ]; then
    LIVE_DIR="$(cat "$CURRENT")"
    cat >&2 <<EOF
REFUSED (exit 4): a run is already live in
  $LIVE_DIR
  (marker $CURRENT). This script never resumes a run and never starts a
  second one. If the machine rebooted, that run is over: its interrupted
  block wrote no receipt and no block-index row, so it did not spend a
  grant block, and starting again here would spend one past the ceiling.
  Run

      bash scripts/forge_unattended_close.sh --run-dir $LIVE_DIR

  which stops anything still going, restores the engine agent and clears
  the marker. Then decide, with a clear head, whether to launch again.
EOF
    exit 4
fi

if [ -z "$RUN_DIR" ]; then
    # A second launch inside the same second must not land in the first
    # one's directory and truncate its record. The name is claimed by
    # the `mkdir` that CREATES it, not by an `[ -e ]` test another
    # process can win between: plain `mkdir` fails when the directory
    # already exists, while the `mkdir -p` this replaces succeeds, which
    # is how two launches came to share one run directory and one
    # run_record.tsv that each of them truncated.
    #
    # `mkdir` without -p also needs the parent to be there already. Step
    # 0a made it, and this repeats that rather than depending on it, so
    # moving the claim cannot quietly turn every launch into an exit 6.
    mkdir -p "$RUNS_ROOT" || exit 6
    RUN_BASE="$RUNS_ROOT/$(date -u +%Y%m%dT%H%M%S)"
    RUN_DIR="$RUN_BASE"
    RUN_N=0
    until mkdir "$RUN_DIR" 2>/dev/null; do
        if [ ! -e "$RUN_DIR" ] || [ "$RUN_N" -ge 64 ]; then
            echo "REFUSED (exit 6): no run directory could be created" >&2
            echo "  under $RUNS_ROOT (last tried $RUN_DIR). Nothing is" >&2
            echo "  changed and nothing is started." >&2
            exit 6
        fi
        RUN_N=$((RUN_N + 1))
        RUN_DIR="${RUN_BASE}_$RUN_N"
    done
else
    if [ -f "$RUN_DIR/run_record.json" ] \
            && [ ! -f "$RUN_DIR/close_record.json" ]; then
        echo "REFUSED (exit 4): $RUN_DIR already holds a run record and no" >&2
        echo "  close record, so whatever ran there was never closed out." >&2
        echo "  Close it first, or point --run-dir somewhere new." >&2
        exit 4
    fi
    # The operator named this directory, so an existing one is the
    # instruction and not a collision.
    mkdir -p "$RUN_DIR" || exit 6
fi
RUN_ID="$(basename "$RUN_DIR")"

REC_FILE="$RUN_DIR/run_record.tsv"
: > "$REC_FILE"

DRIVER_LOG="$RUN_DIR/driver.log"
PID_FILE="$DRIVER_LOG.pid"
STOP_FILE="$RUN_DIR/STOP"
SUMMARY_FILE="$RUN_DIR/driver_summary.json"
PROCESSES_FILE="$RUN_DIR/PROCESSES.md"

SUDO_LINE="sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticallyInstallMacOSUpdates -bool false"

# --------------------------------------------------------- record helpers
#
# Values are written as tab separated key/type/value rows and turned into
# JSON by the SYSTEM python, not the venv one: the venv is a thing this
# run can break, and a receipt that cannot be written when the run went
# wrong is not a receipt. Tabs and newlines are squeezed out of values
# because the row format is tab delimited.

rec_s() {
    printf '%s\ts\t%s\n' "$1" "$(printf '%s' "$2" | tr '\n\t' '  ')" \
        >> "$REC_FILE"
}
rec_b() { printf '%s\tb\t%s\n' "$1" "$2" >> "$REC_FILE"; }
rec_i() { printf '%s\ti\t%s\n' "$1" "$2" >> "$REC_FILE"; }

write_record() {
    "$SYS_PYTHON" - "$REC_FILE" "$RUN_DIR/run_record.json" <<'PY'
import json
import sys

rec = {}
with open(sys.argv[1]) as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        key, kind, value = line.split("\t", 2)
        if kind == "b":
            rec[key] = value == "true"
        elif kind == "i":
            rec[key] = int(value)
        else:
            rec[key] = value
with open(sys.argv[2], "w") as fh:
    json.dump(rec, fh, indent=2, sort_keys=True)
    fh.write("\n")
PY
}

die() {
    local code="$1"; shift
    echo "" >&2
    echo "REFUSED (exit $code): $*" >&2
    rec_s status "refused"
    rec_s refusal "$*"
    rec_i exit_code "$code"
    write_record
    echo "  the run record is $RUN_DIR/run_record.json" >&2
    exit "$code"
}

rec_s schema "forge_unattended_run_record/1"
rec_s run_id "$RUN_ID"
rec_s run_dir "$RUN_DIR"
rec_s repo "$REPO"
rec_s mode "$MODE"
rec_s started_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
rec_i uid "$UID_NUM"
rec_b auto_resume_after_reboot false
rec_s engine_label "$LABEL"
rec_s engine_plist "$PLIST"
rec_s driver_script "$DRIVER"
rec_s driver_log "$DRIVER_LOG"
rec_s driver_pid_file "$PID_FILE"
rec_s driver_stop_file "$STOP_FILE"
rec_s driver_summary_file "$SUMMARY_FILE"
rec_s driver_argv_file "$RUN_DIR/launch_argv.txt"
rec_s processes_file "$PROCESSES_FILE"
rec_s busy_kinds "$BUSY_KINDS"
rec_s sudo_line "$SUDO_LINE"
rec_b sudo_line_run_by_script false

git -C "$REPO" rev-parse HEAD > "$RUN_DIR/head.txt" \
    2> "$RUN_DIR/head_stderr.txt"
if [ -s "$RUN_DIR/head.txt" ]; then
    rec_s head "$(cat "$RUN_DIR/head.txt")"
else
    rec_s head "unknown"
fi

echo "Forge unattended launch, run $RUN_ID"
echo "  repo      $REPO"
echo "  run dir   $RUN_DIR"
echo "  mode      $MODE"

# ---------------------------------- step 1: is the box actually quiet?
#
# Two questions, each answered by a module and not by a substring match
# written out here. 1a: does anybody hold the box? The lock file lives
# outside every checkout, so a registered cell holding it is visible
# from the live tree and from any clone. 1b: is anything heavy running?
# proc_shape classifies a process by the shape of a real launch (an
# interpreter followed by a script path, a pytest, a cargo), which is
# the first of the two defects the 2026-09-08 false alarm had: a bare
# substring match, `pgrep -fl go_explore_solve`, hitting a shell that
# only quoted the word. The second defect was this script's own parse
# of that `pgrep -fl` output, `pid="${line%% *}"` taken line by line,
# which split one zsh's multi-line argv into twelve rows. Asking `ps`
# for the whole table at once removes it, because macOS ps escapes an
# embedded newline as \012 rather than printing it.

for path in "$BOX_LOCK" "$PROC_SHAPE"; do
    if [ ! -f "$path" ]; then
        die 5 "$path does not exist, so the box cannot be checked.
  Nothing is changed and nothing is started."
    fi
done

if ! "$SYS_PYTHON" "$BOX_LOCK" require-free --me forge_unattended \
        > "$RUN_DIR/box_lock.txt" 2>&1; then
    rec_s box_holder "$(cat "$RUN_DIR/box_lock.txt")"
    die 3 "$(cat "$RUN_DIR/box_lock.txt")
  A grant block measured beside somebody else's registered work is a
  biased throughput statistic. Wait for the holder to finish, or clear
  the lock if it is stale, then run this again."
fi
rec_s box_holder none

"$SYS_PYTHON" "$PROC_SHAPE" busy --kinds "$BUSY_KINDS" \
    --exclude-pid $$ --exclude-pid $PPID \
    > "$RUN_DIR/preflight_processes.txt" \
    2> "$RUN_DIR/proc_shape_stderr.txt"
SHAPE_RC=$?
BUSY_COUNT=0
case "$SHAPE_RC" in
    0)
        BUSY_COUNT=0
        ;;
    3)
        BUSY_COUNT="$(wc -l < "$RUN_DIR/preflight_processes.txt" \
            | tr -d ' ')"
        # Exit 3 with no rows is the other refusal proc_shape owns: the
        # process table could not be read at all. Unknown is busy, never
        # free, so this is a refusal and not a shrug.
        if [ "$BUSY_COUNT" -eq 0 ]; then
            rec_i preflight_matches 0
            die 3 "the process table could not be read
  ($(tr '\n' ' ' < "$RUN_DIR/proc_shape_stderr.txt")). A launch onto a
  box whose processes cannot be listed is a launch onto an unknown box."
        fi
        ;;
    *)
        die 6 "$PROC_SHAPE exited $SHAPE_RC, which is neither quiet (0)
  nor busy (3). Its stderr is in $RUN_DIR/proc_shape_stderr.txt.
  Nothing is changed and nothing is started."
        ;;
esac
rec_i preflight_matches "$BUSY_COUNT"

if [ "$BUSY_COUNT" -ne 0 ]; then
    echo "" >&2
    echo "  the process table is not quiet:" >&2
    while IFS=$'\t' read -r pid kind full; do
        echo "    $kind pid $pid: $full" >&2
    done < "$RUN_DIR/preflight_processes.txt"
    die 3 "$BUSY_COUNT process(es) of kind {$BUSY_KINDS} are live,
  named above and in $RUN_DIR/preflight_processes.txt. A grant block on a
  loaded box is a biased throughput statistic, and a second solver is
  refused by the pool lock two seconds after launch, which reads as a
  completed block. Wait for them, then run this again."
fi
echo "  process table quiet against: $BUSY_KINDS"

# ------------------------- step 1b: are the prerequisites really there?

for path in "$DETACH" "$DRIVER"; do
    if [ ! -f "$path" ]; then
        die 5 "$path does not exist. Nothing is changed and nothing is
  started; the engine agent is untouched."
    fi
done
if [ ! -x "$PYTHON_BIN" ] && ! command -v "$PYTHON_BIN" > /dev/null; then
    die 5 "no interpreter at $PYTHON_BIN (set FORGE_UNATTENDED_PYTHON)."
fi
CAFFEINATE_BIN="$(command -v caffeinate)"
if [ -z "$CAFFEINATE_BIN" ]; then
    die 5 "no caffeinate on PATH. On battery this box sleeps after one
  minute (pmset -g custom, battery sleep 1) and the run stops there."
fi
rec_s caffeinate_bin "$CAFFEINATE_BIN"

# ------------------ step 2: record the machine state before touching it

launchctl list > "$RUN_DIR/launchctl_list.txt" 2>&1
launchctl print-disabled "gui/$UID_NUM" \
    > "$RUN_DIR/launchctl_print_disabled.txt" 2>&1
pmset -g > "$RUN_DIR/pmset_g.txt" 2>&1
pmset -g custom > "$RUN_DIR/pmset_custom.txt" 2>&1
defaults read /Library/Preferences/com.apple.SoftwareUpdate \
    > "$RUN_DIR/softwareupdate_defaults.txt" 2>&1

AUTO_INSTALL="$(defaults read /Library/Preferences/com.apple.SoftwareUpdate \
    AutomaticallyInstallMacOSUpdates \
    2> "$RUN_DIR/softwareupdate_key_stderr.txt")"
if [ -z "$AUTO_INSTALL" ]; then
    AUTO_INSTALL="unset"
fi

ENGINE_LOADED=false
if grep -qF -- "$LABEL" "$RUN_DIR/launchctl_list.txt"; then
    ENGINE_LOADED=true
fi

# `launchctl print-disabled` prints `"label" => true` on current macOS and
# `"label" => disabled` on older ones. Three states matter to the close
# script, and a fourth, unparsed, is a refusal there rather than a guess:
# an override we cannot read is an override we must not overwrite.
OVERRIDE_LINE="$(grep -F -- "$LABEL" \
    "$RUN_DIR/launchctl_print_disabled.txt" | head -1)"
case "$OVERRIDE_LINE" in
    "")             ENGINE_OVERRIDE="absent" ;;
    *"=> true"*)    ENGINE_OVERRIDE="disabled" ;;
    *"=> false"*)   ENGINE_OVERRIDE="enabled" ;;
    *disabled*)     ENGINE_OVERRIDE="disabled" ;;
    *enabled*)      ENGINE_OVERRIDE="enabled" ;;
    *)              ENGINE_OVERRIDE="unparsed" ;;
esac

rec_b engine_was_loaded "$ENGINE_LOADED"
rec_s engine_disable_override_before "$ENGINE_OVERRIDE"
rec_s engine_disable_override_line "$OVERRIDE_LINE"
rec_s automatic_install_macos_updates "$AUTO_INSTALL"
rec_s software_update_defaults_file "$RUN_DIR/softwareupdate_defaults.txt"
rec_s pmset_g_file "$RUN_DIR/pmset_g.txt"
rec_s pmset_custom_file "$RUN_DIR/pmset_custom.txt"
rec_s launchctl_list_file "$RUN_DIR/launchctl_list.txt"
rec_s launchctl_print_disabled_file \
    "$RUN_DIR/launchctl_print_disabled.txt"

echo "  engine agent $LABEL: loaded=$ENGINE_LOADED override=$ENGINE_OVERRIDE"
echo "  AutomaticallyInstallMacOSUpdates=$AUTO_INSTALL"

# --------------------------------- step 2b: build the driver's argument
#                                   list and prove the driver accepts it

# The driver takes no --wall: its wall is a module constant. Read it
# out of the file and refuse a mismatch, because the alternative is
# running cv_hall for five days on a --wall that said something else.
DRIVER_WALL="$(sed -n 's/^WALL = "\(.*\)"$/\1/p' "$DRIVER" | head -1)"
if [ -z "$DRIVER_WALL" ]; then
    die 5 "$DRIVER has no top-level WALL constant to check --wall
  against. Either the driver changed shape or this is not the driver."
fi
if [ "$DRIVER_WALL" != "$WALL" ]; then
    die 5 "--wall says $WALL and $DRIVER runs $DRIVER_WALL. The driver
  takes no wall argument, so this cannot be fixed by passing one:
  change --wall, or change the driver's WALL constant."
fi
rec_s driver_wall "$DRIVER_WALL"
rec_s grant_anchor "$GRANT_ANCHOR"

if [ "$HAVE_OVERRIDE" -eq 1 ]; then
    DRIVER_ARGS=("${DRIVER_ARGS_OVERRIDE[@]}")
else
    DRIVER_ARGS=(
        --grant "$GRANT_ANCHOR"
        --out "$RUN_DIR"
        --stop-file "$STOP_FILE"
        --max-blocks "$BLOCKS"
    )
fi

MISSING=""
for arg in "${DRIVER_ARGS[@]}"; do
    case "$arg" in
        --*)
            if ! grep -qF -- "$arg" "$DRIVER"; then
                MISSING="$MISSING $arg"
            fi
            ;;
    esac
done
if [ -n "$MISSING" ]; then
    die 5 "$DRIVER does not mention the flag(s)$MISSING that this script
  would pass it. Unattended, argparse would reject them, the driver would
  exit in under a second, and the box would sit idle until Wednesday with
  the engine disabled. Fix the flag names here or there, or pass the real
  ones with --driver-arg, and run --check again."
fi

LAUNCH_ARGV=(
    "$PYTHON_BIN" "$DETACH" --log "$DRIVER_LOG" --cwd "$REPO"
    -- "$CAFFEINATE_BIN" -i
    "$PYTHON_BIN" "$DRIVER" "${DRIVER_ARGS[@]}"
)
printf '%s\n' "${LAUNCH_ARGV[@]}" > "$RUN_DIR/launch_argv.txt"

# --------------------------------- step 3: the one line that is not ours

cat <<EOF

  ONE MANUAL LINE, FOR MATTHEW, NOT FOR THIS SCRIPT
  -------------------------------------------------
  AutomaticallyInstallMacOSUpdates currently reads: $AUTO_INSTALL
  Minor updates installed unattended on 2026-08-07 and 2026-08-18. While
  that default reads 1, macOS may install another one and reboot this
  machine inside the window. A reboot kills the driver and this run does
  NOT resume, so the window ends there.

  Run this yourself, before you walk away:

EOF
# Echoed rather than sitting inside the heredoc so that no line of this
# script begins with the sudo command or with the variable holding it.
echo "      $SUDO_LINE"
cat <<EOF

  This script never runs sudo and never writes a defaults key. The close
  script prints the line that puts the setting back.

EOF

if [ "$MODE" = "check" ]; then
    rec_s status "checked"
    rec_i exit_code 0
    write_record
    echo "  --check: nothing was booted out, disabled or started."
    echo "  the launch this would run, one token per line:"
    sed 's/^/      /' "$RUN_DIR/launch_argv.txt"
    echo ""
    echo "  run record $RUN_DIR/run_record.json"
    exit 0
fi

# --------------------- step 4: take the engine agent out of the picture
#
# The marker goes down FIRST, so that every refusal from here on leaves a
# run the close script can find and restore.

# The marker's directory is not always the run directory's parent: with
# --run-dir the run lives wherever the operator put it and the runs root
# may never have been created. The 2026-09-08 launch wrote its marker
# into a directory that did not exist and carried on, leaving a live run
# no close script could find (MISTAKES.md, the E3 entry, line 557).
mkdir -p "$(dirname "$CURRENT")" || exit 6

# `set -o noclobber` makes this `>` an O_EXCL create, so the marker is
# WRITTEN rather than overwritten: step 0b read it as absent, and if it
# is present now then something put a live run there while this launch
# was in step 2 or 3, and clobbering it would leave that run with no
# marker and no close script able to find it. The subshell keeps
# noclobber out of the rest of the script. Nothing has been booted out
# yet at this line, which is why the check sits here and not after.
if ! (set -o noclobber; printf '%s\n' "$RUN_DIR" > "$CURRENT") 2>/dev/null
then
    if [ -e "$CURRENT" ]; then
        die 4 "the live-run marker
  $CURRENT
  was absent at step 0b and names $(cat "$CURRENT" 2>/dev/null) now, so
  another run went live inside this launch's window. Nothing has been
  booted out, disabled or started here, and that run's marker is left
  exactly as it was. Read what it is, close it with
      bash scripts/forge_unattended_close.sh
  and launch again when the box is yours."
    fi
    die 6 "the live-run marker $CURRENT could not be written, so a run
  started here would be invisible to the close script. Nothing has been
  booted out, disabled or started."
fi

launchctl bootout "gui/$UID_NUM/$LABEL" \
    > "$RUN_DIR/launchctl_bootout.txt" 2>&1
BOOTOUT_RC=$?
rec_i engine_bootout_rc "$BOOTOUT_RC"
rec_b engine_booted_out_by_this_run true
# A non-zero bootout is the normal reading when the agent is not loaded
# (launchctl returns 113, "Could not find specified service"), which is
# what `launchctl list | grep com.stits` returning nothing already said.
# It is recorded, not treated as a failure.

launchctl disable "gui/$UID_NUM/$LABEL" \
    > "$RUN_DIR/launchctl_disable.txt" 2>&1
DISABLE_RC=$?
rec_i engine_disable_rc "$DISABLE_RC"
if [ "$DISABLE_RC" -ne 0 ]; then
    rec_b engine_disabled_by_this_run false
    die 5 "launchctl disable gui/$UID_NUM/$LABEL failed (rc $DISABLE_RC,
  output in $RUN_DIR/launchctl_disable.txt). Without it, a login re-arms
  the agent and it starts a full pytest on the box mid-run, which is the
  2026-09-02 failure exactly. Nothing was launched. The bootout above did
  run, so put the agent back with
      bash scripts/forge_unattended_close.sh --run-dir $RUN_DIR"
fi
rec_b engine_disabled_by_this_run true
echo "  engine agent booted out (rc $BOOTOUT_RC) and disabled (rc 0)"

# ------------------------------- step 5: register the process, then run

write_processes_file() {
    local pid="$1"
    cat > "$PROCESSES_FILE" <<EOF
# Processes this run starts that outlive the shell that started them

Written before the launch, per the 2026-09-03 rule in MISTAKES.md: a
process meant to outlive its own tool call gets a row here first, and the
closeout reads this file and \`ps\` for anything still matching.

| started (UTC) | run dir | pid | pattern or purpose | expiry |
|---|---|---|---|---|
| $(date -u +%Y-%m-%dT%H:%M:%SZ) | $RUN_DIR | $pid | \`caffeinate -i $PYTHON_BIN $DRIVER ${DRIVER_ARGS[*]}\`, detached into its own session by scripts/detach.py, so the pid is also the process-group leader. It runs the signed grant blocks on wall $WALL and nothing else. | Ends by itself when the grant ceiling refuses the next block, or when \`$STOP_FILE\` appears. \`bash scripts/forge_unattended_close.sh\` writes that file and waits. No timer, no launchd job, and no restart after a reboot. |

Closeout pattern: \`pgrep -fl forge_grant_driver\`
Engine agent: booted out and disabled for this run; the close script puts
it back from \`run_record.json\`.
EOF
}

# The rule says the row is written first, and a pid does not exist yet, so
# the row goes down reading `pending` and is rewritten with the real pid
# immediately after. A crash between the two leaves a row that names the
# run directory, the pattern and the expiry, which is what the rule is for.
write_processes_file "pending"

"${LAUNCH_ARGV[@]}" > "$RUN_DIR/launch_stdout.txt" 2>&1
LAUNCH_RC=$?
rec_i launch_rc "$LAUNCH_RC"

if [ "$LAUNCH_RC" -ne 0 ]; then
    rec_s status "launch_failed"
    rec_i exit_code 6
    write_record
    echo "" >&2
    cat "$RUN_DIR/launch_stdout.txt" >&2
    echo "REFUSED (exit 6): the launch failed (rc $LAUNCH_RC). The engine" >&2
    echo "  agent is still booted out and disabled; put it back with" >&2
    echo "  bash scripts/forge_unattended_close.sh --run-dir $RUN_DIR" >&2
    exit 6
fi

DRIVER_PID=""
if [ -f "$PID_FILE" ]; then
    DRIVER_PID="$(tr -d '[:space:]' < "$PID_FILE")"
fi
if [ -z "$DRIVER_PID" ]; then
    DRIVER_PID="0"
fi
rec_i driver_pid "$DRIVER_PID"

# The pid alone is not identity: over five days it recycles, and the close
# script has to tell the driver from a stranger wearing its number. The
# start-time fingerprint is the one src/utils/run_lock.py keeps for its
# own lockfiles, read through the same function so both sides agree on
# its shape. Empty means the pid could not be fingerprinted; the close
# script reads that as "the pid alone decides", never as "a different
# process".
DRIVER_PID_START=""
if [ "$DRIVER_PID" != "0" ]; then
    DRIVER_PID_START="$("$SYS_PYTHON" - "$REPO" "$DRIVER_PID" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from src.utils.run_lock import pid_start_time

print(pid_start_time(int(sys.argv[2])) or "")
PY
)"
fi
rec_s driver_pid_start "$DRIVER_PID_START"
write_processes_file "$DRIVER_PID"

rec_s status "launched"
rec_i exit_code 0
write_record

cat <<EOF
  driver pid $DRIVER_PID (leads its own session, so our teardown cannot
    reach it), log $DRIVER_LOG
  register    $PROCESSES_FILE
  run record  $RUN_DIR/run_record.json
  live marker $CURRENT

  This run does not resume after a reboot, by design. If the machine
  reboots, the window is over: run the close script, read what landed.

  To take the box back:
      bash scripts/forge_unattended_close.sh --run-dir $RUN_DIR
EOF
exit 0
