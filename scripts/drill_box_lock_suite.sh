#!/usr/bin/env bash
#
# Replay the 2026-09-09 box lock refusal in a scratch clone, on purpose.
#
# WHAT IT REPLAYS
# ---------------
# On 2026-09-09 the mechanism-fix landing ran the full suite under
# `box_lock.py hold --owner mech-fix-landing`. The entry-point guards that
# landed in the same commit tested the lock's owner against the caller and
# nothing else, so every test that started eval_game or train_game as a
# subprocess got exit 3, "eval_game does not start while the box is held",
# and the landing was reverted (MISTAKES.md, 2026-09-09 [false-alarm], "The
# entry-point guards landed with the box lock refused the suite's own
# children"). The guard had been verified in scratch with the lock pointed
# at a scratch path and the box free, so its interaction with a held lock
# was first exercised by the live suite.
#
# This drill is that missing exercise: a scratch clone, a lock held the way
# the suite holds it, and the two starts that matter.
#
#   1. A stranger. A sleep holds the scratch lock as owner
#      mech-fix-landing; eval_game --help is started from outside the
#      holder. Expected: the held exit code and the refusal line naming the
#      holder. This is the lock working.
#   2. The suite's child. `box_lock.py hold` execs a python that starts
#      eval_game --help as a subprocess, which is how the suite starts every
#      script it tests. Expected: exit 0 and a usage line. This is the
#      2026-09-09 refusal replayed, and `started_by` in
#      src/utils/box_lock.py, the landed guard, is what lets it through.
#
# Both starts run in the scratch clone with NES_BOX_LOCK pointed at a lock
# under the scratch directory, so the real box lock is never read or
# written, and a real hold in the environment is invisible to them. The
# interpreter is the source checkout's .venv unless --python says
# otherwise, because a scratch clone has none and eval_game imports torch
# and nes_core before it reaches its guard. Nothing here waits on the
# process table: the one wait is for the lock file to appear, bounded.
#
# The clone is HEAD plus the working tree's tracked changes (`git diff
# HEAD`, applied), so the drill exercises what would land, not what did.
# An untracked file is not carried; `git add -N` it first.
#
# WHEN TO RUN IT
# --------------
# Before a change to src/utils/box_lock.py or a new wait loop lands, and
# the landing's receipt cites this drill's output. About a minute, no box
# needed: it never holds the real lock and starts nothing heavier than
# eval_game --help.
#
# USAGE
# -----
#   scripts/drill_box_lock_suite.sh [--dry-run] [--keep] [--scratch DIR]
#                                   [--python PATH]
#
#   --dry-run   print the plan (clone path, lock path, the two commands and
#               the exit code each must produce) and run nothing.
#   --keep      leave the scratch clone in place for inspection.
#   --scratch   where the scratch goes (default: a fresh mktemp -d).
#   --python    the interpreter to run the probes with (default:
#               <repo>/.venv/bin/python).
#
# Exit 0 when both starts behaved, 1 when either did not, 2 on usage or a
# preflight that could not run.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${REPO}/.venv/bin/python"
DRY_RUN=0
KEEP=0
SCRATCH=""
PROBE="scripts/eval_game.py"
OWNER="mech-fix-landing"
LOCK_WAIT_S=10

usage() {
    sed -n '/^# USAGE/,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --keep) KEEP=1 ;;
        --scratch)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            SCRATCH="$2"; shift ;;
        --python)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            PY="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [ ! -x "${PY}" ]; then
    printf 'no interpreter at %s; pass --python\n' "${PY}" >&2
    exit 2
fi
if [ ! -f "${REPO}/src/utils/box_lock.py" ]; then
    printf 'no src/utils/box_lock.py under %s\n' "${REPO}" >&2
    exit 2
fi

HEAD_SHA="$(git -C "${REPO}" rev-parse HEAD)"
# The held exit code is the module's, read once, so this drill's
# expectation moves with EXIT_HELD rather than beside it.
EXIT_HELD="$(cd "${REPO}" && "${PY}" -c 'from src.utils import box_lock; print(box_lock.EXIT_HELD)')"

if [ -z "${SCRATCH}" ]; then
    if [ "${DRY_RUN}" = "1" ]; then
        SCRATCH="${TMPDIR:-/tmp}/nes-drill-box-lock.XXXXXX (mktemp -d)"
    else
        SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/nes-drill-box-lock.XXXXXX")"
    fi
fi
CLONE="${SCRATCH}/clone"
LOCK="${SCRATCH}/box.lock"

# The suite's child, as one python program: start the probe as a
# subprocess and hand back its exit code, the first lines of what it
# printed, and the refusal line if there was one.
KIN_STARTER='import subprocess, sys
r = subprocess.run([sys.executable, "'"${PROBE}"'", "--help"], capture_output=True, text=True)
sys.stdout.write(r.stdout[:200])
sys.stderr.write(r.stderr[:500])
sys.exit(r.returncode)'

plan() {
    cat <<PLAN
drill: the 2026-09-09 box lock refusal, replayed in scratch
  source:   ${REPO} at ${HEAD_SHA}
  clone:    ${CLONE}
  lock:     ${LOCK} (NES_BOX_LOCK for every probe; the real lock is not touched)
  python:   ${PY}
  1. stranger: sleep holds the lock as ${OWNER} via
       box_lock.py hold --owner ${OWNER} --kind other --path ${LOCK} -- sleep 600
     then, with NES_BOX_HOLDER_PID unset, from the clone:
       ${PROBE} --help
     must exit ${EXIT_HELD} (box_lock.EXIT_HELD) with "eval_game does not start while the box is held" naming ${OWNER}
  2. kin: box_lock.py hold --owner ${OWNER} --kind other --path ${LOCK} -- python -c "<start ${PROBE} --help as a subprocess>"
     must exit 0 with a usage line: the suite's child starts under the suite's own hold
PLAN
}

if [ "${DRY_RUN}" = "1" ]; then
    plan
    echo "[dry-run] nothing was run, no clone was made, no lock was written."
    exit 0
fi

plan
STRANGER_PID=""
cleanup() {
    if [ -n "${STRANGER_PID}" ]; then
        kill "${STRANGER_PID}" 2>/dev/null || true
        wait "${STRANGER_PID}" 2>/dev/null || true
    fi
    if [ "${KEEP}" = "1" ]; then
        printf 'kept: %s\n' "${SCRATCH}"
    else
        rm -rf "${SCRATCH}"
    fi
}
trap cleanup EXIT

# Scratch clone: HEAD, plus the working tree's tracked changes.
git clone --quiet --shared --no-checkout "${REPO}" "${CLONE}"
git -C "${CLONE}" checkout --quiet "${HEAD_SHA}"
DIFF="${SCRATCH}/working-tree.diff"
git -C "${REPO}" diff HEAD --binary > "${DIFF}"
if [ -s "${DIFF}" ]; then
    git -C "${CLONE}" apply "${DIFF}"
    printf 'clone: %s plus %s changed lines from the working tree\n' \
        "${HEAD_SHA}" "$(grep -c '^[+-]' "${DIFF}")"
else
    printf 'clone: %s, working tree clean\n' "${HEAD_SHA}"
fi

# 1. The stranger.
env -u NES_BOX_HOLDER_PID NES_BOX_LOCK="${LOCK}" "${PY}" \
    "${CLONE}/src/utils/box_lock.py" hold --owner "${OWNER}" --kind other \
    --reason "the suite, replayed by drill_box_lock_suite.sh" \
    --path "${LOCK}" -- sleep 600 &
STRANGER_PID=$!
waited=0
until [ -s "${LOCK}" ]; do
    if [ "${waited}" -ge "${LOCK_WAIT_S}" ]; then
        printf 'FAIL: no lock at %s after %ss\n' "${LOCK}" "${LOCK_WAIT_S}" >&2
        exit 1
    fi
    sleep 1
    waited=$((waited + 1))
done

set +e
STRANGER_ERR="$(cd "${CLONE}" && env -u NES_BOX_HOLDER_PID NES_BOX_LOCK="${LOCK}" \
    "${PY}" "${PROBE}" --help 2>&1 >/dev/null)"
STRANGER_RC=$?
set -e
kill "${STRANGER_PID}" 2>/dev/null || true
wait "${STRANGER_PID}" 2>/dev/null || true
STRANGER_PID=""
env NES_BOX_LOCK="${LOCK}" "${PY}" "${CLONE}/src/utils/box_lock.py" \
    release --force --path "${LOCK}" >/dev/null 2>&1 || true

# 2. The suite's child.
set +e
KIN_OUT="$(cd "${CLONE}" && env -u NES_BOX_HOLDER_PID NES_BOX_LOCK="${LOCK}" \
    "${PY}" src/utils/box_lock.py hold --owner "${OWNER}" --kind other \
    --reason "the suite starting its scripts, replayed" --path "${LOCK}" \
    -- "${PY}" -c "${KIN_STARTER}" 2>"${SCRATCH}/kin.err")"
KIN_RC=$?
set -e
KIN_ERR="$(cat "${SCRATCH}/kin.err")"

FAILED=0
printf '1. stranger: exit %s' "${STRANGER_RC}"
if [ "${STRANGER_RC}" = "${EXIT_HELD}" ] \
    && printf '%s' "${STRANGER_ERR}" | grep -q "eval_game does not start while the box is held" \
    && printf '%s' "${STRANGER_ERR}" | grep -q "${OWNER}"; then
    printf ', refused and named the holder: PASS\n'
else
    printf ', expected %s with the refusal line: FAIL\n%s\n' "${EXIT_HELD}" "${STRANGER_ERR}"
    FAILED=1
fi
printf '2. kin: exit %s' "${KIN_RC}"
if [ "${KIN_RC}" = "0" ] && printf '%s' "${KIN_OUT}" | grep -q '^usage:'; then
    printf ', started under the holder: PASS\n'
else
    printf ', expected 0 with a usage line: FAIL\n%s\n%s\n' "${KIN_OUT}" "${KIN_ERR}"
    FAILED=1
fi

if [ "${FAILED}" = "1" ]; then
    echo "drill: FAIL, the 2026-09-09 shape is not held by this tree"
    exit 1
fi
echo "drill: PASS, a stranger is refused and the suite's child starts, at ${HEAD_SHA}"
