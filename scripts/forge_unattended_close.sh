#!/usr/bin/env bash
#
# Take the box back from the Forge: ask the driver to stop, wait for it to
# exit on its own, put the engine agent back exactly as it was recorded,
# and print what the run actually did.
#
# WHY IT ASKS RATHER THAN KILLS
# -----------------------------
# src/forge/block.py writes a block's receipt and its blocks.jsonl row at
# the END of the block. A driver killed mid-block therefore loses that
# block: it produced machine time and no receipt, and the grant ceiling,
# which counts receipts, cannot see the spend. So this script writes the
# driver's stop file and waits. The driver finishes the block it is in,
# writes its receipt, and exits. Only then is the engine agent put back,
# because re-arming it while a solver still holds the box is the
# 2026-09-02 failure over again (its 10-minute tick starts a full pytest).
#
# WHAT IT DOES, IN ORDER
# ----------------------
#   1. Finds the live run: --run-dir, or the CURRENT marker the launch
#      script wrote under the runs root.
#   2. Creates the driver's stop file.
#   3. Waits for the launched pid to be gone, confirming with `ps` that
#      the pid is still the driver and not a recycled one. Over a
#      five-day window a bare `kill -0` on a stale pid is a coin flip.
#   4. If it is still alive at the deadline, REFUSES and restores nothing.
#   5. Restores the engine agent from run_record.json, exactly as
#      recorded: a pre-existing disable override is left alone, an
#      unparsed one is a refusal rather than a guess, and an agent that
#      was not loaded before the run is not bootstrapped now. A
#      `launchctl enable` or `launchctl bootstrap` that returns non-zero
#      is a refusal: the script must not report a restored machine it
#      did not restore.
#   6. Prints blocks, hours and VOIDs from the driver's own summary file,
#      and then that file verbatim, so a key name this script does not
#      know cannot turn into a confident wrong number.
#   7. Prints the sudo line that puts AutomaticallyInstallMacOSUpdates
#      back to its recorded value. Prints it. Never runs it.
#   8. Writes the close record and clears the live marker, so the next
#      launch is allowed. Every close appends its record as one row to
#      close_records.jsonl; close_record.json holds the latest close. A
#      second close of the same run therefore adds a row and loses
#      nothing of the first.
#
# USAGE
#   bash scripts/forge_unattended_close.sh [--run-dir DIR]
#        [--wait-secs N] [--poll-secs N]
#
#   --wait-secs  how long to wait for the driver to finish its block and
#                exit. Default 2400, which is 40 minutes: grant 1's blocks
#                ran 27.096 minutes end to end, plus margin.
#
# EXIT CODES
#   0  closed: the driver is gone, the agent is restored, the run is
#      summarised
#   2  usage
#   3  no live run found
#   4  the driver was still alive at the deadline; nothing was restored
#   5  the agent could not be restored from the record, or launchctl
#      refused the enable or the bootstrap
#   6  the driver left no summary file (the agent IS restored first)
#
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUN_DIR=""
WAIT_SECS=2400
POLL_SECS=10

while [ "$#" -gt 0 ]; do
    case "$1" in
        --run-dir)    RUN_DIR="${2:-}"; shift 2 ;;
        --wait-secs)  WAIT_SECS="${2:-}"; shift 2 ;;
        --poll-secs)  POLL_SECS="${2:-}"; shift 2 ;;
        -h|--help)    sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)            echo "forge_unattended_close.sh: unknown flag $1" >&2
                      exit 2 ;;
    esac
done

SYS_PYTHON="${FORGE_UNATTENDED_SYS_PYTHON:-/usr/bin/python3}"
RUNS_ROOT="${FORGE_UNATTENDED_ROOT:-$REPO/runs/forge/unattended}"
UID_NUM="${FORGE_UNATTENDED_UID:-$(id -u)}"
CURRENT="$RUNS_ROOT/CURRENT"

if [ ! -x "$SYS_PYTHON" ]; then
    echo "forge_unattended_close.sh: no interpreter at $SYS_PYTHON" >&2
    exit 2
fi

# ------------------------------------------- step 1: find the live run

if [ -z "$RUN_DIR" ]; then
    if [ ! -e "$CURRENT" ]; then
        echo "REFUSED (exit 3): no live run. $CURRENT does not exist and" >&2
        echo "  no --run-dir was given. If a run really is going, its" >&2
        echo "  directory is under $RUNS_ROOT; pass it explicitly." >&2
        exit 3
    fi
    RUN_DIR="$(cat "$CURRENT")"
fi

RECORD="$RUN_DIR/run_record.json"
if [ ! -f "$RECORD" ]; then
    echo "REFUSED (exit 3): $RECORD does not exist, so there is nothing" >&2
    echo "  saying what the machine looked like before the run and this" >&2
    echo "  script will not guess at restoring it." >&2
    exit 3
fi

# One interpreter call, quoted by shlex on the way out, so a path with a
# space in it survives and nothing in the record can run as shell.
REC_ENV="$("$SYS_PYTHON" - "$RECORD" <<'PY'
import json
import shlex
import sys

KEYS = [
    "run_id", "run_dir", "repo", "status", "mode",
    "engine_label", "engine_plist", "engine_was_loaded",
    "engine_disable_override_before", "engine_disable_override_line",
    "engine_disabled_by_this_run",
    "automatic_install_macos_updates",
    "driver_pid", "driver_pid_start", "driver_log", "driver_stop_file",
    "driver_summary_file",
    "processes_file", "uid",
]
with open(sys.argv[1]) as fh:
    rec = json.load(fh)
for key in KEYS:
    value = rec.get(key, "")
    if isinstance(value, bool):
        value = "true" if value else "false"
    print("REC_%s=%s" % (key.upper(), shlex.quote(str(value))))
PY
)"
if [ -z "$REC_ENV" ]; then
    echo "REFUSED (exit 3): $RECORD could not be read as JSON." >&2
    exit 3
fi
eval "$REC_ENV"

if [ -n "$REC_UID" ]; then
    UID_NUM="$REC_UID"
fi
LABEL="$REC_ENGINE_LABEL"

echo "Forge unattended close, run $REC_RUN_ID"
echo "  run dir  $RUN_DIR"
echo "  status at launch: $REC_STATUS"
echo "  driver pid $REC_DRIVER_PID"

# ---------------------------------------- step 2: ask the driver to stop

if [ -n "$REC_DRIVER_STOP_FILE" ]; then
    printf 'stop requested by forge_unattended_close.sh at %s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$REC_DRIVER_STOP_FILE"
    echo "  wrote the stop file $REC_DRIVER_STOP_FILE"
else
    echo "  the record names no stop file; nothing to write." >&2
fi

# ------------------------------------- step 3: wait for it to go away
#
# `kill -0` alone is not enough after five days: pids recycle, and a
# recycled one reads alive. The launch wrote the driver's start time
# next to its pid, and src/utils/run_lock.py compares the two the way
# it does for its own lockfiles: same pid and same start time is the
# driver, same pid and a different start time is a stranger wearing its
# number, which is to say the driver is gone. The command column is not
# consulted: a shell recalling the launch line, or a second manual
# driver, carries the same words and would read as the original. A
# record with no start time says so once, and the pid alone decides,
# which run_lock reads as live until the pid is gone.

if [ -z "$REC_DRIVER_PID_START" ]; then
    echo "  the record carries no start time for pid $REC_DRIVER_PID," >&2
    echo "  so a recycled pid cannot be told from the driver; the pid" >&2
    echo "  alone decides." >&2
fi

driver_alive() {
    local pid="$1"
    if [ -z "$pid" ] || [ "$pid" = "0" ]; then
        return 1
    fi
    "$SYS_PYTHON" - "$REPO" "$pid" "$REC_DRIVER_PID_START" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from src.utils.run_lock import lock_pid_is_live, pid_start_time

pid = int(sys.argv[2])
recorded = sys.argv[3]
if lock_pid_is_live(pid, recorded):
    sys.exit(0)
now = pid_start_time(pid)
if recorded and now is not None and now != recorded:
    print("  pid %d is alive but started at %s, and the driver started"
          % (pid, now), file=sys.stderr)
    print("  at %s. Reading it as a recycled pid, i.e. the driver is gone."
          % recorded, file=sys.stderr)
sys.exit(1)
PY
}

WAITED=0
STILL_ALIVE=false
while :; do
    if ! driver_alive "$REC_DRIVER_PID"; then
        STILL_ALIVE=false
        break
    fi
    STILL_ALIVE=true
    if [ "$WAITED" -ge "$WAIT_SECS" ]; then
        break
    fi
    sleep "$POLL_SECS"
    WAITED=$((WAITED + POLL_SECS))
    echo "  waiting for the driver to finish its block: ${WAITED}s"
done

# ------------- step 4: still alive at the deadline is a refusal, and the
#               engine agent stays exactly where the launch left it

if [ "$STILL_ALIVE" = "true" ]; then
    echo "" >&2
    echo "REFUSED (exit 4): pid $REC_DRIVER_PID is still running after" >&2
    echo "  ${WAITED}s. The engine agent is deliberately NOT restored:" >&2
    echo "  re-arming it now would start a full pytest on a box that" >&2
    echo "  still has a solver on it. The stop file is written, so the" >&2
    echo "  driver will stop at the end of the block it is in. Either" >&2
    echo "  wait and run this again, or run it with a longer" >&2
    echo "  --wait-secs. Signalling the driver is not the fix: a block" >&2
    echo "  that dies mid-run writes no receipt, so the machine time it" >&2
    echo "  already burned is invisible to the grant ceiling." >&2
    exit 4
fi
echo "  the driver is gone (waited ${WAITED}s)"

# --------------------------------------- step 5: put the agent back

RESTORE_NOTE=""
case "$REC_ENGINE_DISABLE_OVERRIDE_BEFORE" in
    disabled)
        RESTORE_NOTE="the disable override was already set before this run,
    so it is left set. The agent stays off, as it was."
        echo "  engine agent: was already disabled before the run; left as is"
        ;;
    enabled|absent)
        launchctl enable "gui/$UID_NUM/$LABEL" \
            > "$RUN_DIR/launchctl_enable.txt" 2>&1
        ENABLE_RC=$?
        if [ "$ENABLE_RC" -ne 0 ]; then
            echo "REFUSED (exit 5): launchctl enable gui/$UID_NUM/$LABEL" >&2
            echo "  failed (rc $ENABLE_RC); see" >&2
            echo "  $RUN_DIR/launchctl_enable.txt. The agent is still" >&2
            echo "  disabled and will not run until it is enabled." >&2
            exit 5
        fi
        if [ "$REC_ENGINE_DISABLE_OVERRIDE_BEFORE" = "absent" ]; then
            RESTORE_NOTE="before the run there was NO override row for this
    label at all; \`launchctl enable\` writes one that reads enabled. The
    effective state matches what it was. The override database does not,
    and there is no launchctl verb that removes a row."
        else
            RESTORE_NOTE="the override read enabled before the run and reads
    enabled now."
        fi
        echo "  engine agent: enabled (rc 0)"
        ;;
    *)
        echo "REFUSED (exit 5): the launch recorded the disable state as" >&2
        echo "  '$REC_ENGINE_DISABLE_OVERRIDE_BEFORE' from the line" >&2
        echo "    $REC_ENGINE_DISABLE_OVERRIDE_LINE" >&2
        echo "  which this script cannot read, so it will not guess." >&2
        echo "  Read $RUN_DIR/launchctl_print_disabled.txt, then run" >&2
        echo "  the right one of:" >&2
        echo "    launchctl enable gui/$UID_NUM/$LABEL" >&2
        echo "    launchctl disable gui/$UID_NUM/$LABEL" >&2
        echo "  The driver has stopped; only the agent is unrestored." >&2
        exit 5
        ;;
esac

if [ "$REC_ENGINE_WAS_LOADED" = "true" ]; then
    launchctl bootstrap "gui/$UID_NUM" "$REC_ENGINE_PLIST" \
        > "$RUN_DIR/launchctl_bootstrap.txt" 2>&1
    BOOTSTRAP_RC=$?
    if [ "$BOOTSTRAP_RC" -ne 0 ]; then
        echo "REFUSED (exit 5): launchctl bootstrap gui/$UID_NUM" >&2
        echo "  $REC_ENGINE_PLIST failed (rc $BOOTSTRAP_RC); see" >&2
        echo "  $RUN_DIR/launchctl_bootstrap.txt. The agent is enabled" >&2
        echo "  but NOT loaded, so it will not run until it is" >&2
        echo "  bootstrapped. Fix the cause (the plist path or label the" >&2
        echo "  record names) and run this close again; the driver is" >&2
        echo "  already gone, so the second close waits for nothing." >&2
        exit 5
    fi
    echo "  engine agent: bootstrapped from $REC_ENGINE_PLIST (rc 0)"
else
    BOOTSTRAP_RC="skipped"
    echo "  engine agent: it was NOT loaded before this run, so it is not"
    echo "    bootstrapped now. Restoring it means leaving it as it was,"
    echo "    not turning it on."
fi

# ------------------------------------------ step 6: what actually ran

echo ""
echo "  WHAT RAN"
echo "  --------"
SUMMARY_OK=true
if [ -f "$REC_DRIVER_SUMMARY_FILE" ]; then
    "$SYS_PYTHON" - "$REC_DRIVER_SUMMARY_FILE" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path) as fh:
    raw = fh.read()
try:
    summary = json.loads(raw)
except ValueError as exc:
    print("  the summary file is not JSON (%s). Verbatim:" % exc)
    print(raw)
    raise SystemExit(0)
if not isinstance(summary, dict):
    print("  the summary file is JSON but not an object. Verbatim:")
    print(raw)
    raise SystemExit(0)


def pick(*names):
    """First key that is actually present, or the word unknown.

    The driver is authored separately. Guessing a key name and printing
    a zero for a key that is not there would be a confident lie about a
    five-day run, so a miss prints `unknown` and the whole file follows
    either way.
    """
    for name in names:
        if name in summary:
            return summary[name]
    return "unknown"


print("  blocks: %s" % pick("blocks_run", "blocks", "blocks_completed"))
print("  hours:  %s" % pick("wall_hours", "hours", "machine_hours"))
print("  VOIDs:  %s" % pick("voids", "void_cycles", "voided_blocks"))
print("")
print("  the driver's summary file, verbatim:")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
else
    SUMMARY_OK=false
    echo "  NO SUMMARY. $REC_DRIVER_SUMMARY_FILE does not exist, so this"
    echo "  script cannot say how many blocks ran. The last 40 lines of"
    echo "  the driver log follow; the receipts under runs/forge are the"
    echo "  ground truth either way."
    if [ -f "$REC_DRIVER_LOG" ]; then
        tail -40 "$REC_DRIVER_LOG" | sed 's/^/    /'
    else
        echo "    (and $REC_DRIVER_LOG does not exist either)"
    fi
fi

# ----------------------------------- step 7: the one line that is ours
#                                     to print and Matthew's to run

case "$REC_AUTOMATIC_INSTALL_MACOS_UPDATES" in
    1|true|TRUE) REVERT_BOOL="true" ;;
    0|false|FALSE) REVERT_BOOL="false" ;;
    *) REVERT_BOOL="" ;;
esac

echo ""
echo "  ONE MANUAL LINE, FOR MATTHEW, NOT FOR THIS SCRIPT"
echo "  -------------------------------------------------"
echo "  Before the run, AutomaticallyInstallMacOSUpdates read:" \
     "$REC_AUTOMATIC_INSTALL_MACOS_UPDATES"
if [ -n "$REVERT_BOOL" ]; then
    echo "  If you turned it off for the window, put it back with:"
    echo ""
    echo "      sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticallyInstallMacOSUpdates -bool $REVERT_BOOL"
    echo ""
else
    echo "  It was not set to a value this script can restate, so read"
    echo "  $RUN_DIR/softwareupdate_defaults.txt before changing it back."
fi
echo "  This script never runs sudo and never writes a defaults key."

# ------------------- step 8: write the close record, clear the marker
#
# A run can be closed more than once on purpose: a person checking the
# close, or finishing one that was interrupted. Each close appends one
# row to close_records.jsonl, so the first close's waited_secs and
# closed_at survive the second. close_record.json is the latest close;
# the launch script reads its existence to know the run was closed.

CLOSE_RECORD="$(cat <<EOF
{
  "schema": "forge_unattended_close_record/1",
  "run_id": "$REC_RUN_ID",
  "run_dir": "$RUN_DIR",
  "closed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "waited_secs": $WAITED,
  "driver_pid": "$REC_DRIVER_PID",
  "engine_disable_override_before": "$REC_ENGINE_DISABLE_OVERRIDE_BEFORE",
  "engine_bootstrap_rc": "$BOOTSTRAP_RC",
  "engine_restore_note": "$(printf '%s' "$RESTORE_NOTE" | tr '\n' ' ')",
  "driver_summary_present": $SUMMARY_OK,
  "sudo_line_run_by_script": false
}
EOF
)"
printf '%s\n' "$CLOSE_RECORD" > "$RUN_DIR/close_record.json"
"$SYS_PYTHON" - "$RUN_DIR/close_record.json" <<'PY' >> "$RUN_DIR/close_records.jsonl"
import json
import sys

with open(sys.argv[1]) as fh:
    print(json.dumps(json.load(fh), sort_keys=True))
PY

if [ -e "$CURRENT" ]; then
    MARKED="$(cat "$CURRENT")"
    if [ "$MARKED" = "$RUN_DIR" ]; then
        rm -f "$CURRENT"
        echo ""
        echo "  cleared the live marker $CURRENT; a new run may launch."
    else
        echo ""
        echo "  the live marker $CURRENT points at $MARKED, not at this" >&2
        echo "  run, so it is left alone." >&2
    fi
fi

echo "  close record $RUN_DIR/close_record.json"
echo "  close history $RUN_DIR/close_records.jsonl ($(wc -l < "$RUN_DIR/close_records.jsonl" | tr -d ' ') close(s))"
echo "  engine agent restore: $RESTORE_NOTE"

if [ "$SUMMARY_OK" != "true" ]; then
    exit 6
fi
exit 0
