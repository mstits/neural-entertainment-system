"""The engine. Decides what to run next, runs it, judges it, repeats.

DESIGN BAR: the machine is left alone for three weeks and the software is
meaningfully better when its owner returns. That rules out three things
this project has previously shipped and called automation:

  * a status reporter (`engine_status.py`) — it describes, it does not act;
  * a fixed action list — four actions is one day, then silence;
  * anything that dies with the launching session.

So the next action is COMPUTED FROM STATE, never consumed from a list.
`plan()` looks at what exists on disk and returns the highest-priority
thing not yet done. That cannot run dry: finishing a level makes the next
level's onboarding the new top priority, and the SMB pipeline alone is
28 unbanked levels deep.

WHAT IT MAY DO. Only the action kinds enumerated in `plan()`, each with a
pre-registered gate in configs/engine_queue.yaml. It never invents a
command, never edits CLAIMS.md, a gate, or any banked artifact, and never
deletes anything. When it decides a run failed, it quarantines by
renaming and records why.

SAFETY, because three weeks unattended is a long time to be wrong:

  * ONE emulator job at a time (the physics budget), enforced by probing
    the process table, not by trusting our own state file;
  * a circuit breaker — CONSECUTIVE_FAILURE_LIMIT failures in a row and
    the engine halts and says so, rather than burning three weeks
    relaunching a broken step;
  * per-action attempt cap, so one poisoned action cannot monopolise the
    queue;
  * a disk floor, because a full disk corrupts checkpoints rather than
    failing cleanly;
  * a wall-clock cap per action, so a hung run is killed instead of
    holding the machine forever;
  * every decision appended to runs/engine/journal.jsonl BEFORE it is
    acted on, so a three-week-old trail explains itself.

Its own verdicts are advisory: banking a claim into CLAIMS.md stays a
human act. The engine writes runs/engine/proposed_claims.jsonl instead.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parent.parent

# Run as a script (`python scripts/engine_driver.py`) only `scripts/` is on
# sys.path, so the repo root goes on before the shared utilities import.
# launch() and one other site already do this lazily; these two are needed
# at module scope.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils import proc_shape  # noqa: E402

try:
    from src.utils import box_lock  # noqa: E402
except ImportError:
    # The box lock lands in its own commit. Absent, plan() cannot consult
    # it; test_the_engine_holds_every_action_while_the_box_is_held patches
    # box_lock.holder and fails here rather than letting the consult
    # become a silent no-op.
    box_lock = None  # type: ignore[assignment]

ENGINE_DIR = REPO / "runs" / "engine"
JOURNAL = ENGINE_DIR / "journal.jsonl"
STATE_PATH = ENGINE_DIR / "state.json"
PROPOSED = ENGINE_DIR / "proposed_claims.jsonl"
# Sibling of PROPOSED: the Forge's STALLED-verdict stream, appended by
# stall_check() below, default-off behind --forge, read by
# --stall-report (a stream with no reader is how receipts die).
STALL_RECEIPTS = ENGINE_DIR / "stall_receipts.jsonl"

CONSECUTIVE_FAILURE_LIMIT = 3
MAX_ATTEMPTS_PER_ACTION = 2
# A full suite is ~6 minutes; running one every tick is pure
# thrash. Recurring maintenance earns a slot a few times a day,
# not a hundred times.
RECURRING_COOLDOWN_H = 6.0
# The free-disk floor is shared with every launcher (train_game.py,
# run_online_campaign.py, night2_runner.py, go_explore_solve.py); this
# module carried its own 40.0 until 2026-09-13.
from src.utils.disk_floor import (  # noqa: E402
    DISK_FLOOR_GB, disk_free_gb as _shared_disk_free_gb,
)
# A benchmark measures the machine as much as the method, so it may only
# run on a quiet one. The 1-minute load average must sit below this, and
# the machine must have been quiet for QUIET_SETTLE_S, before any action
# whose verdict is a throughput number.
QUIET_LOAD_MAX = 3.0
QUIET_SETTLE_S = 900.0
DEFAULT_ACTION_TIMEOUT_H = 14.0

# The SMB ladder, in the order the pipeline has been onboarding them.
# Banked: 1-1 1-2 1-3 1-4. 2-1 in flight.
SMB_LEVELS = ["1-1", "1-2", "1-3", "1-4",
              "2-1", "2-2", "2-3", "2-4",
              "3-1", "3-2", "3-3", "3-4",
              "4-1", "4-2", "4-3", "4-4"]


@dataclass
class Action:
    id: str
    kind: str
    cmd: list[str]
    needs_emulator: bool
    gate: str
    timeout_h: float = DEFAULT_ACTION_TIMEOUT_H
    # True for actions whose result is a throughput measurement. Such an
    # action is deferred until the machine is demonstrably quiet.
    needs_quiet: bool = False
    meta: dict = field(default_factory=dict)
    # A path that exists if and only if this action succeeded. Without one
    # the reaper can only say "the process ended", which is not the same
    # as "the work is done".
    done_marker: Optional[str] = None
    # Recurring actions are meant to run again — they are never recorded
    # as completed and are exempt from the attempt cap. The suite check is
    # the archetype: capping it at two runs would silence exactly the
    # watchdog that caught a test red for three days.
    recurring: bool = False


# ---------------------------------------------------------------- state

def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except json.JSONDecodeError:
            # A truncated state file must not wedge the engine for three
            # weeks; start clean and say so in the journal.
            journal({"type": "state_corrupt_reset"})
    return {"attempts": {}, "consecutive_failures": 0, "halted": None,
            "running": None, "completed": {}}


def save_state(state: dict) -> None:
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(STATE_PATH)          # atomic; a torn state file is worse
                                     # than a stale one


def journal(row: dict) -> None:
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("t", time.time())
    with open(JOURNAL, "a") as f:
        f.write(json.dumps(row) + "\n")


# ------------------------------------------------------- machine checks

def emulator_busy() -> Optional[int]:
    """PID of a live emulator-heavy job, or None. Probes ps, not our state.

    Trusting the state file here would let one crash leave the engine
    convinced the machine is busy forever.
    """
    rows = proc_shape.ps_rows()
    if rows is None:
        # Unknown is treated as BUSY, never as free. proc_shape.ps_rows
        # returns None for every way `ps` can fail to be read, including
        # not being executable at all: an engine that dies on an
        # unreadable process table is an engine that does nothing for the
        # rest of the three weeks.
        return -1
    # EMULATOR is the group that holds the machine: solver, trainer,
    # campaign, show, bench. Naming the GROUP rather than listing its
    # kinds is what makes a script added to proc_shape's table reach this
    # check; the hand-written list here read `make bench-hot` and `make
    # show` as an idle box until 2026-09-09. `engine` is deliberately
    # outside the group, which is what the old `if "engine_driver" in
    # cmd: continue` did, and so is `suite`: a suite check is token
    # bound, not physics.
    hits = proc_shape.busy(rows, kinds=proc_shape.EMULATOR,
                           exclude_pids=(os.getpid(),))
    return hits[0][0] if hits else None


def disk_free_gb(path: Path = REPO) -> float:
    # The shared reader raises on a stat error; the scheduler treats
    # that as no headroom so guard_reasons() blocks rather than crashes.
    try:
        return _shared_disk_free_gb(path)
    except OSError:
        return 0.0


# --------------------------------------------------------- observations

def campaign_terminal(run_dir: Path) -> Optional[str]:
    """Terminal state of a campaign from its own log, post-last-resume."""
    log = run_dir / "campaign.jsonl"
    if not log.exists():
        return None
    rows = []
    for line in log.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not rows:
        return None
    last_start = max((i for i, r in enumerate(rows)
                      if r.get("type") == "campaign_start"), default=-1)
    for r in reversed(rows[last_start + 1:]):
        if r.get("type") in ("campaign_complete", "abort", "kill"):
            return str(r.get("type"))
    return "running"


def campaign_interrupted(run_dir: Path, repo: Path = REPO) -> Optional[int]:
    """Phase index of a campaign that stopped without recording an end.

    Returns None if the campaign is live, finished, or absent.

    This is the one place liveness may be inferred from the process
    table, and the distinction matters because inferring the OPPOSITE is
    what once cost a wrong ledger entry and a 30M-step re-run. That error
    read a missing process as "the run died" — an OUTCOME, which only the
    log can supply. Here nothing is concluded about the outcome: the log
    is still authoritative that no terminal row exists, and `ps` is
    authoritative that nothing is executing. Together those mean
    interrupted, which is a resumable state, not a verdict.

    Without this, any reboot, crash or stray kill strands a campaign
    forever: the log says running, no process is running, and the
    pipeline skips the level because a run directory exists.
    """
    log = run_dir / "campaign.jsonl"
    if not log.exists():
        return None
    rows = []
    for line in log.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not rows:
        return None
    last_start = max((i for i, r in enumerate(rows)
                      if r.get("type") == "campaign_start"), default=-1)
    live = rows[last_start + 1:]
    if any(r.get("type") in ("campaign_complete", "abort", "kill")
           for r in live):
        return None                      # it recorded how it ended
    if emulator_busy() is not None:
        return None                      # something is executing; leave it
    phases = [r.get("phase") for r in live if r.get("type") == "phase_start"]
    return int(phases[-1]) if phases and phases[-1] is not None else 0


def honest_eval_done(level: str, repo: Path = REPO) -> bool:
    """Has this level been scored under the honest protocol, on 2 seeds?

    Detected by CONTENT, not by path. Eval receipts do not live in a
    predictable directory — 1-2's and 1-4's sit under `runs/online_<tag>/`
    while 1-3's ended up in `runs/consol2_1_3_round2/` — so a path glob
    reports a banked level as unscored and the engine re-runs six hours of
    eval it already has. Each receipt names its own `game`, which is the
    fact worth matching on.

    Two distinct seeds are required because one seed is not the honest
    protocol, and a level scored once is not scored.
    """
    tag = level.replace("-", "_")
    want = f"mario_{tag}_"
    seeds: set[Any] = set()

    def consider(rec: Any) -> None:
        if not isinstance(rec, dict):
            return
        if str(rec.get("game", "")).startswith(want) and \
                int(rec.get("n_episodes") or 0) >= 50 and \
                float(rec.get("sticky_prob") or 0) > 0:
            seeds.add(rec.get("eval_seed"))

    for p in (repo / "runs").glob("**/*eval*seed*.json"):
        try:
            consider(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    # eval_game appends EVERY result to <ckpt_dir>/eval.jsonl, which is the
    # receipt an engine-launched eval actually leaves — the runbook's
    # `> final_eval_seedN.json` is a shell redirect no detached launch
    # performs. Reading only the redirected files made a completed eval
    # invisible, so the engine would have re-run it until the attempt cap.
    for p in (repo / "checkpoints").glob("**/eval.jsonl"):
        try:
            for line in p.read_text().splitlines():
                if line.strip():
                    consider(json.loads(line))
        except (OSError, json.JSONDecodeError):
            continue
    return len(seeds) >= 2


def honest_eval_current(level: str, repo: Path = REPO) -> bool:
    """Scored, AND scored against the policy as it stands now.

    `honest_eval_done` asks whether a level was ever scored. That is the
    wrong question after a re-consolidation: 1-4 was banked at 51%, its
    campaign was resumed and finished with a final probe at 0.633, and
    because an eval existed the engine refused to measure the improved
    policy at all. An eval is stale the moment a checkpoint newer than it
    appears.
    """
    if not honest_eval_done(level, repo):
        return False
    tag = level.replace("-", "_")
    ckpt_dir = repo / "checkpoints" / f"mario_{tag}_online_v1"
    ckpts = list(ckpt_dir.glob("*.pt"))
    if not ckpts:
        return True
    newest_ckpt = max(c.stat().st_mtime for c in ckpts)

    # The file's mtime is useless here: eval_game appends EVERY probe to
    # the same eval.jsonl, so a campaign's own 30-episode probes keep
    # refreshing it and a stale honest eval looks current. Compare against
    # the timestamp carried by the honest records themselves.
    newest_honest = 0.0
    log = ckpt_dir / "eval.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(rec.get("n_episodes") or 0) >= 50 and \
                    float(rec.get("sticky_prob") or 0) > 0:
                newest_honest = max(newest_honest,
                                    float(rec.get("timestamp") or 0.0))
    return newest_honest >= newest_ckpt


def level_has_campaign(level: str, repo: Path = REPO) -> bool:
    return (repo / "runs" / f"online_{level.replace('-', '_')}").exists()


def level_has_config(level: str, repo: Path = REPO) -> bool:
    return (repo / "configs" / f"campaign_{level.replace('-', '_')}.yaml").exists()


def level_has_tape(level: str, repo: Path = REPO) -> bool:
    tag = level.replace("-", "_")
    return any((repo / "runs").glob(f"ge_{tag}_solve/solutions/sol_*.json"))


def level_has_ladder(level: str, repo: Path = REPO) -> bool:
    tag = level.replace("-", "_")
    return (repo / "checkpoints" / f"online_{tag}"
            / "restart_states" / "index.json").exists()


# --------------------------------------------------- action validation

def script_flags(script: Path) -> tuple[set[str], set[str]]:
    """(declared, required) --flags, parsed from the script's own source.

    Parsed with `ast` rather than executed, because importing or running
    an unknown script to discover its interface is exactly the side
    effect an unattended engine must not have. Regex was the first
    version and could only see declarations.

    REQUIRED matters as much as declared, and missing it cost a real
    result: the hazard Phase-1 action passed only flags the script
    accepts, so validation said 'ok', and hazard_collect.py then exited
    immediately with "the following arguments are required: --states".
    Because that action declared no done_marker, the reaper recorded it
    as 'finished' — the exact "an exit is not an outcome" case the reaper
    documents — and the gate the whole research synthesis sits on was
    silently skipped.
    """
    import ast
    try:
        tree = ast.parse(script.read_text())
    except (OSError, SyntaxError):
        return set(), set()
    declared: set[str] = set()
    required: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        names = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)
                 and a.value.startswith("--")]
        if not names:
            continue
        declared.update(names)
        for kw in node.keywords:
            if kw.arg == "required" and isinstance(kw.value, ast.Constant) \
                    and kw.value.value is True:
                required.update(names)
    return declared, required


# Conditional-requirement phrasing this codebase already writes into
# `add_argument(..., help=...)` for flags argparse itself cannot mark
# `required=True` (because the requirement only holds sometimes). Matched
# in order from most to least specific so "required when --states is a
# .npy solution tape" is read as the suffix-qualified rule rather than
# the bare "required when --states" one.
_COND_WHEN_SUFFIX = re.compile(
    r"[Rr]equired when --([\w-]+) is an? \.([A-Za-z0-9]+)\b")
_COND_UNLESS = re.compile(r"[Rr]equired unless --([\w-]+)\b")
_COND_WHEN = re.compile(r"[Rr]equired when --([\w-]+)\b")


def conditional_requirements(script: Path) -> dict[str, tuple[str, str, Optional[str]]]:
    """Flags a script requires only sometimes, enforced by its own
    post-parse validation rather than argparse's `required=True`.

    `script_flags()` cannot see these at all -- they are ordinary Python
    in a `validate_args()`-style function, invisible to a scan for the
    `required=True` keyword. hazard_collect.py has two: `--root-state`
    is only required when `--states` is a `.npy` solution tape, and
    `--out` is only required unless `--benchmark` is set. Both scripts
    document the condition in the flag's own `help=` text, and this
    project already writes that text in one of a few fixed phrasings --
    the same convention read here, statically, with no import or
    execution of the script.

    Returns {flag: (kind, other_flag, ext)} where `kind` is
    "when_suffix" (required when `other_flag`'s value ends in `.ext`),
    "unless" (required unless `other_flag` is present), or "when"
    (required whenever `other_flag` is present).
    """
    import ast
    try:
        tree = ast.parse(script.read_text())
    except (OSError, SyntaxError):
        return {}
    out: dict[str, tuple[str, str, Optional[str]]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        names = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)
                 and a.value.startswith("--")]
        if not names:
            continue
        help_text = None
        for kw in node.keywords:
            if kw.arg == "help" and isinstance(kw.value, ast.Constant) \
                    and isinstance(kw.value.value, str):
                help_text = kw.value.value
        if not help_text:
            continue
        m = _COND_WHEN_SUFFIX.search(help_text)
        if m:
            for name in names:
                out[name] = ("when_suffix", m.group(1), m.group(2))
            continue
        m = _COND_UNLESS.search(help_text)
        if m:
            for name in names:
                out[name] = ("unless", m.group(1), None)
            continue
        m = _COND_WHEN.search(help_text)
        if m:
            for name in names:
                out[name] = ("when", m.group(1), None)
    return out


def validate_action(action: Action, repo: Path = REPO) -> tuple[bool, str]:
    """Could this action actually run? Checked BEFORE it is ever launched.

    This is the guard that separates an engine from a liability. A driver
    that emits a command whose script or flag does not exist fails, retries,
    trips the circuit breaker and then sits dead — which over a three-week
    absence is indistinguishable from having built nothing. Three of this
    planner's first seven action kinds named interfaces that did not exist
    (`eval_game --honest-suite`, `go_explore_solve --level`, and
    `make_campaign_config.py`, which was not a file at all).

    So an action is emittable only if its script exists, every flag it
    passes is declared by that script, and every path-shaped argument is
    present on disk. Anything failing is reported as needing a human and
    SKIPPED — the engine then does the work it can do, instead of halting.
    """
    if not action.cmd:
        return False, "empty command"
    if action.cmd[0] == "-m":
        mod = action.cmd[1].replace(".", "/") + ".py"
        if not (repo / mod).exists():
            return False, f"no such module: {action.cmd[1]}"
        return True, "ok (module)"
    script = repo / action.cmd[0]
    if not script.exists():
        return False, f"no such script: {action.cmd[0]}"
    declared, required = script_flags(script)
    for tok in action.cmd[1:]:
        if tok.startswith("--") and tok not in declared:
            return False, f"{script.name} does not accept {tok}"
    missing = sorted(required - set(action.cmd))
    if missing:
        return False, (f"{script.name} requires {', '.join(missing)}, "
                       f"not supplied")
    for flag, (kind, other, ext) in conditional_requirements(script).items():
        if flag in action.cmd:
            continue          # supplied — the condition doesn't matter
        other_flag = f"--{other}"
        other_present = other_flag in action.cmd
        if kind == "unless":
            triggered = not other_present
        elif kind == "when":
            triggered = other_present
        else:  # when_suffix
            triggered = False
            if other_present:
                idx = action.cmd.index(other_flag)
                val = action.cmd[idx + 1] if idx + 1 < len(action.cmd) else ""
                triggered = val.endswith(f".{ext}")
        if triggered:
            return False, (f"{script.name} requires {flag} "
                           f"(conditionally required, not supplied)")
    for tok in action.cmd[1:]:
        if tok.startswith("--") or tok.startswith("-"):
            continue
        # A glob is a pattern, not a path: it never exists as a file, so
        # checking it as one made replay_sweep_full permanently
        # un-runnable — validation rejected it every tick, silently, and
        # the corpus went unverified.
        if any(ch in tok for ch in "*?["):
            continue
        looks_like_path = ("/" in tok and not tok.startswith("runs/engine"))
        if looks_like_path and not (repo / tok).exists():
            # outputs are allowed not to exist; inputs are not
            if not any(o in action.cmd for o in ("--out", "-o")) or \
                    action.cmd[action.cmd.index(tok) - 1] not in ("--out", "-o"):
                return False, f"input path missing: {tok}"
    return True, "ok"


def rom_for(profile_path: Path, repo: Path = REPO) -> Optional[str]:
    try:
        import yaml
        prof = yaml.safe_load((repo / profile_path).read_text()) or {}
    except Exception:
        return None
    rom = prof.get("rom_path")
    return rom if rom and (repo / rom).exists() else None


def honest_eval_action(level: str, seed: int,
                       repo: Path = REPO) -> Optional[Action]:
    """The honest protocol, argv built from what is on disk.

    Protocol constants are the banked ones and are not parameters: cold
    entrance start, greedy argmax, sticky 0.25, jitter 16, strict clear
    predicate, 50 episodes per seed over two seeds. Changing any of them
    would make the result incomparable with every banked level.
    """
    tag = level.replace("-", "_")
    profile = Path(f"configs/mario_{tag}_online_v1.yaml")
    if not (repo / profile).exists():
        return None
    try:
        import yaml
        prof = yaml.safe_load((repo / profile).read_text()) or {}
    except Exception:
        return None
    rom = rom_for(profile, repo)
    start = prof.get("start_state_path")
    ckpts = sorted((repo / "checkpoints" / f"mario_{tag}_online_v1").glob("*.pt"))
    if not (rom and start and ckpts):
        return None
    return Action(
        id=f"honest_eval_{tag}_seed{seed}", kind="honest_eval",
        needs_emulator=True, timeout_h=6.0,
        cmd=["scripts/eval_game.py",
             "--game", f"mario_{tag}_online_v1",
             "--profile", str(profile),
             "--rom", rom,
             "--checkpoint", str(ckpts[-1].relative_to(repo)),
             "--episodes", "50", "--max-steps", "3000",
             "--sequential", "--level-clear",
             "--start-state", str(start),
             "--eval-seed", str(seed),
             "--sticky-prob", "0.25", "--start-jitter", "16",
             "--eval-workers", "5", "--eval-rng", "per-episode"],
        gate="Honest protocol, strict predicate, pooled over two seeds "
             "(>=100 episodes). Any non-zero pooled rate is a candidate "
             "claim; the human banks it, not the engine.",
        meta={"level": level, "seed": seed})


def onboarding_actions(level: str, repo: Path = REPO) -> list[Action]:
    """The runbook's W-chain for one level, as validated actions.

    Encodes docs/receipts/two_one_runbook_2026-08-17.md, which is the
    sequence 1-3, 1-4 and 2-1 were all onboarded by. Each step is offered
    only when its own output is missing, so the chain resumes wherever it
    stopped rather than redoing work.

    Two provenance assertions are passed explicitly rather than left to
    convention: `--expect-level` and `--expect-root` on the rung
    selection. Those flags already existed and were not used when 2-1 and
    1-4 were onboarded by hand, which is how both ended up consuming
    another level's ladder.

    Not included: capturing an entrance state. A brand-new level's
    entrance comes either from `capture_start_state.py` against a real
    boot or from the previous level's chain handoff, and choosing between
    those is a judgement about what the level's start legitimately IS —
    not something to guess unattended.
    """
    t = tag_of(level)
    prof = f"configs/mario_{t}_online_v1.yaml"
    entrance = f"checkpoints/ge_entrances/smb_{t}_entrance.state"
    rom = "roms/Super Mario Bros. (World).nes"
    ladder_raw = f"checkpoints/backward_states/{level}_online"
    rungs = f"checkpoints/online_{t}/restart_states"
    out: list[Action] = []

    if not (repo / prof).exists():
        out.append(Action(
            id=f"config_{t}", kind="config", needs_emulator=False,
            timeout_h=0.2,
            cmd=["scripts/make_campaign_config.py", "--level", level],
            gate="Both configs written by derivation with zero residual "
                 "references to the template level.",
            meta={"level": level}))
        return out          # everything downstream needs the profile

    if not (repo / ladder_raw).exists():
        out.append(Action(
            id=f"mint_{t}", kind="mint", needs_emulator=True, timeout_h=1.0,
            cmd=["scripts/mint_backward_states.py", "--level", level,
                 "--run", f"runs/ge_{t}_solve", "--profile", prof,
                 "--out", ladder_raw],
            gate="Aborts unless the tape replays to its banked clear — "
                 "the replay IS the verification.",
            meta={"level": level}))
    elif not (repo / rungs / "index.json").exists():
        out.append(Action(
            id=f"select_{t}", kind="select", needs_emulator=False,
            timeout_h=0.2,
            cmd=["scripts/select_restart_states.py", "--ladder", ladder_raw,
                 "--out", rungs, "--auto-targets", "6",
                 "--expect-level", level, "--expect-root", entrance],
            gate="6 rungs whose index names THIS level and THIS root; the "
                 "expect-* flags make a foreign ladder a hard failure.",
            meta={"level": level}))

    if not (repo / f"checkpoints/wavefront/mario_{t}_dmap.pkl").exists():
        tapes = sorted((repo / "runs" / f"ge_{t}_solve" / "solutions")
                       .glob("sol_*.actions.npy"))
        if tapes:
            out.append(Action(
                id=f"dmap_{t}", kind="dmap", needs_emulator=True,
                timeout_h=1.0,
                cmd=["-m", "src.utils.wavefront_reward", "--solutions"]
                    + [str(x.relative_to(repo)) for x in tapes]
                    + ["--root-state", entrance, "--profile", prof,
                       "--rom", rom, "--out",
                       f"checkpoints/wavefront/mario_{t}_dmap.pkl"],
                gate="D_start below the tape length (1-3 read 455 against "
                     "540; 1-4 read 456 against 490).",
                meta={"level": level}))

    anchor_ck = f"checkpoints/bc_{t}/anchor_h256/vanilla_ppo_iter_00000.pt"
    if not (repo / anchor_ck).exists():
        demo_dir = repo / f"checkpoints/bc_{t}/demos"
        if not any(demo_dir.glob("*.npz")):
            for tp in sorted((repo / "runs" / f"ge_{t}_solve" / "solutions")
                             .glob("sol_*.actions.npy")):
                idx = tp.name.split("_")[1].split(".")[0]
                out.append(Action(
                    id=f"demo_{t}_{idx}", kind="demo", needs_emulator=True,
                    timeout_h=0.5,
                    cmd=["scripts/replay_to_demos.py",
                         "--start-state", entrance,
                         "--actions", str(tp.relative_to(repo)),
                         "--profile", prof, "--root-id", "entrance",
                         "--out",
                         f"checkpoints/bc_{t}/demos/demos_{t}_sol_{idx}.npz"],
                    gate="Expect some tapes to fail; quarantine those and "
                         "train on the rest.",
                    meta={"level": level}))
        else:
            out.append(Action(
                id=f"anchor_{t}", kind="anchor", needs_emulator=False,
                timeout_h=1.0,
                cmd=["scripts/bc_distill.py", "--demos",
                     f"checkpoints/bc_{t}/demos/demos_{t}_sol_*.npz",
                     "--profile", prof, "--out",
                     f"checkpoints/bc_{t}/anchor_h256",
                     "--hidden-dim", "256", "--trunk-dim", "64",
                     "--epochs", "120", "--lr", "1e-3", "--seed", "0"],
                gate="An anchor the profile's net shape-infers, per the "
                     "campaign dry-run's KL-anchor check.",
                meta={"level": level}))
    return out


def tag_of(level: str) -> str:
    return level.replace("-", "_")


# ---------------------------------------------------------------- plan

def plan(state: dict, repo: Path = REPO,
         emulator_only: Optional[bool] = None) -> Optional[Action]:
    """The highest-priority undone thing. Pure w.r.t. the filesystem.

    Order is deliberate: finish and judge what is already started before
    starting anything new, then the cheap gated research step, then extend
    the level pipeline. Extending last is what keeps three weeks of work
    available without ever letting half-finished work rot.

    DECISION TABLE. Every tier below is one run of `candidates.append(...)`
    further down this function, in this exact order; `offer()` then
    returns the first candidate that is genuinely runnable (not already
    done, not quiet-gated, not past its recurring cooldown, and cleared
    by `validate_action`). The order is NOT a sort key over a uniform row
    shape -- each tier's guard is its own function of on-disk state, and
    several tiers exist ONLY because an earlier tier left an artifact
    behind. That is why this is a comment enumerating priority rather
    than a table literal the code consumes: flattening it into one would
    either fake an independence these tiers do not have, or wrap each
    guard in a closure that hides the same logic one layer deeper -- the
    exact failure mode this table exists to prevent.
    `test_plan_priority_order_is_pinned_to_the_documented_table` in
    tests/test_engine_driver.py drives one synthesized state through
    every tier boundary below, so reordering a tier here without an
    equal change there is a test failure, not a silent drift.

      1.  FINISH what already started. Any level whose campaign ended
          (complete/abort/kill) and has no CURRENT honest eval gets
          scored next, before anything new is considered. Judging a
          result outranks starting another one.

      2.  hazard_phase1 (benchmark, needs_quiet). The Phase-1 throughput
          gate three converged DR rounds sit downstream of. Guarded by
          `machine_quiet()` because this exact action once ran twelve
          minutes after a 13-hour campaign and measured 100.1 steps/s
          against a 1,000 kill threshold; the same command on a settled
          machine measured 2,318.6 -- a false KILL purely from timing.

      2b. hazard_collect_full, then hazard_phase2_train -- each offered
          ONLY once the step before it left its artifact on disk (log
          says "GATE: PASS" -> collect; hazard_labels.npz exists ->
          train), so the gate order is enforced by construction rather
          than by a priority number that could drift out of sync with
          which artifact actually exists. `--out` for train_hazard must
          be the directory, not a `.pt` path -- naming it wrong once
          recorded a C-index-0.917 PASS as a failure and armed the
          circuit breaker.

      2c. Shelf dispositions. Signals nearly left on the table (the
          interference joint checkpoint scored 0.52 on 1-1 vs the
          specialist's 0.43, filed under a negative headline) get their
          owed >=100-episode answer here. A missing profile self-reports
          into `skipped` before ever reaching `offer()` -- unlike every
          other tier, silence here would be indistinguishable from an
          owed answer quietly vanishing.

      3.  replay_sweep_full. Verify the banked exhibition corpus once.

      3b. Resume campaigns interrupted without recording an end -- but
          ONLY for levels not yet scored. An unscored level's
          interrupted campaign IS the next result; a scored level's is
          speculative re-consolidation, deferred to 4b. The split exists
          because 1-4, already banked at 51%, once held the machine four
          hours resuming ahead of the hazard gate and 2-2's pipeline
          under an undifferentiated rule -- and speculative resumption
          is not free of downside either: 2-1's own re-consolidation
          collapsed it (median 2596 -> 1171, ending 0/100).

      4.  Extend the pipeline: onboard a level that has a validated
          config but no campaign yet, or launch a level's campaign once
          ITS ladder, dmap and BC anchor -- not just a config -- exist on
          disk. `config_2_2` once produced both configs for a level with
          neither: offering that level's campaign aborted in preflight
          and burned an attempt for nothing, so "has a config" was
          demoted from "is ready."

      4b. Deferred resumes: the scored levels' interrupted campaigns
          from 3b, now that unscored work and fresh onboarding both had
          first claim. Deferred, never discarded -- re-consolidation is
          a real experiment; it is what raised 1-4 from 51% to 63.3%.

      5.  suite_check (recurring maintenance). LAST, always. It used to
          run first, which meant it outranked 2-1's honest eval the
          instant that campaign completed -- the engine choosing
          housekeeping over the result it exists to produce. Cheap,
          needs no emulator, and its recurring cooldown keeps it from
          crowding out everything above it once there is genuinely
          nothing else to do.
    """
    # Before anything is scheduled: does someone else own the machine?
    # A registered run holds a box lock outside every checkout. On
    # 2026-09-02 the launchd tick started a full-suite pytest nine
    # minutes into a wave that had the box; the engine could not see the
    # hold because the only thing it looked at was the process table, and
    # a wave between two of its own runs is a quiet process table.
    held = box_lock.holder() if box_lock is not None else None
    if held is not None and held.pid != os.getpid():
        journal({"type": "plan_deferred", "owner": held.owner,
                 "kind": held.kind, "reason": held.reason,
                 "pid": held.pid})
        return None

    done = state.get("completed", {})
    skipped: list[str] = []

    def offer(a: Optional[Action]) -> Optional[Action]:
        """Emit an action only if it is genuinely runnable."""
        if a is None or (a.id in done and not a.recurring):
            return None
        if a.needs_quiet:
            ok_q, why_q = machine_quiet(state)
            if not ok_q:
                skipped.append(f"{a.id}: deferred, machine not quiet ({why_q})")
                return None
        if a.recurring:
            last = float(state.get("last_run", {}).get(a.id, 0.0))
            if last and (time.time() - last) / 3600.0 < RECURRING_COOLDOWN_H:
                return None
        if emulator_only is False and a.needs_emulator:
            return None
        ok, why = validate_action(a, repo)
        if ok:
            return a
        skipped.append(f"{a.id}: {why}")
        return None

    candidates: list[Optional[Action]] = []

    # 1. Score finished campaigns before starting anything new.
    for level in SMB_LEVELS:
        tag = level.replace("-", "_")
        rd = repo / "runs" / f"online_{tag}"
        if rd.exists() and campaign_terminal(rd) in ("campaign_complete",
                                                     "abort", "kill"):
            if not honest_eval_current(level, repo):
                for seed in (7, 101):
                    candidates.append(honest_eval_action(level, seed, repo))

    # 2. The synthesis's Phase-1 gate: cheap, and everything the three
    #    converged DR rounds recommend sits downstream of it.
    candidates.append(Action(
        id="hazard_phase1", kind="benchmark", needs_emulator=True,
        timeout_h=2.0,
        cmd=["scripts/hazard_collect.py", "--benchmark",
             "--profile", "configs/mario_1_2_online_v2.yaml",
             "--rom", "roms/Super Mario Bros. (World).nes",
             # Restore points: the minted 1-2 rungs are real saved states
             # spread along a solved level, which is what micro-forking
             # wants — varied, reachable, and already provenance-checked.
             "--states", "checkpoints/online_1_2/restart_states"],
        done_marker=None,
        needs_quiet=True,
        gate=">=1000 worker-ticks/s and <1h projected for 100k labels; "
             "below that Phase 1 is KILLED per the synthesis and the "
             "fallback is observational deaths from rollout logs."))

    # 2b. Phase 1 proper, then Phase 2. Each is offered only once the
    #     step before it has left its artifact on disk, so the synthesis's
    #     gate order is enforced by construction rather than by intent.
    haz_npz = "runs/engine/hazard_labels.npz"
    bench = repo / "runs/engine/logs/hazard_phase1.log"
    if bench.exists() and "GATE: PASS" in bench.read_text()[-4000:] \
            and not (repo / haz_npz).exists():
        candidates.append(Action(
            id="hazard_collect_full", kind="collect", needs_emulator=True,
            timeout_h=4.0,
            # A TAPE, not the rung directory. The 1-2 ladder holds six
            # restore points, so 64 forks each caps at 384 labels — three
            # orders of magnitude short of the gate, and far too few to
            # fit a survival model without memorising it. Replaying the
            # 871-step tape yields a restore point per step, which is
            # what "100,000 cleanly labelled transitions" assumes.
            cmd=["scripts/hazard_collect.py",
                 "--profile", "configs/mario_1_2_online_v2.yaml",
                 "--rom", "roms/Super Mario Bros. (World).nes",
                 "--states", "runs/ge_1_2_div_s1/solutions/sol_000.actions.npy",
                 "--root-state",
                 "checkpoints/super_mario_bros_one_shot_tiles/smb_curriculum/stage_03.state",
                 "--forks-per-state", "120", "--out", haz_npz],
            done_marker=haz_npz,
            gate="100,000 cleanly labelled transitions; a worker alive at "
                 "horizon end is CENSORED, never a survivor-labelled zero."))
    if (repo / haz_npz).exists() and not (
            repo / "runs/engine/hazard/hazard_report.json").exists():
        candidates.append(Action(
            id="hazard_phase2_train", kind="train", needs_emulator=False,
            timeout_h=3.0,
            # --out is a DIRECTORY: train_hazard writes hazard_model.pt
            # and hazard_report.json inside it. Naming it "...pt" made the
            # marker path wrong, so a run that PASSED at C-index 0.917 was
            # recorded as failed and counted toward the circuit breaker.
            cmd=["scripts/train_hazard.py", "--data", haz_npz,
                 "--out", "runs/engine/hazard", "--gate", "0.85"],
            done_marker="runs/engine/hazard/hazard_report.json",
            gate="Uno IPCW C-index >= 0.85 on a held-out trajectory set, "
                 "split by source state. Below that the synthesis says the "
                 "13x13 tile observation lacks the resolution to see "
                 "threats: do not integrate."))

    # 2c. SHELF DISPOSITIONS (PROCESS_AUDIT_2026-08-23): signals we
    #     nearly left on the table, each owed its >=100-episode answer.
    #     The joint-policy follow-up is the big one — the interference
    #     falsifier's joint checkpoint scored 0.52 on 1-1 vs the
    #     specialist's 0.43 and the positive signal was filed under the
    #     experiment's negative headline. Argv mirrors the falsifier's
    #     own _eval_game_command settings so the numbers are comparable
    #     to the originals.
    _shelf = [
        ("shelf_joint_1_1", "runs/interference/joint.pt",
         "mario_1_1_backward", "configs/mario_1_1_backward.yaml",
         "runs/live_show/smb_4_4_micro/entrance_start.state"),
        ("shelf_joint_1_2", "runs/interference/joint.pt",
         "mario_1_2_consol2", "configs/mario_1_2_consol2.yaml",
         "checkpoints/super_bros_placeholder"),
        ("shelf_1_4_endpoint", None,
         "mario_1_4_online_v1", "configs/mario_1_4_online_v1.yaml",
         None),
    ]
    for sid, ck, game, prof_rel, start in _shelf:
        prof_p = repo / prof_rel
        if not prof_p.exists():
            # Unlike offer()'s rejections, this candidate never reaches
            # offer() at all — it must self-report into `skipped` or an
            # owed >=100-episode answer (e.g. shelf_joint_1_1) can vanish
            # from the plan with zero trace in journal.jsonl.
            skipped.append(f"{sid}: profile missing ({prof_rel})")
            continue
        try:
            import yaml as _yaml
            _prof = _yaml.safe_load(prof_p.read_text()) or {}
        except Exception as exc:
            skipped.append(f"{sid}: profile unreadable ({prof_rel}: {exc})")
            continue
        rom = _prof.get("rom_path")
        if start is None or "placeholder" in str(start):
            start = _prof.get("start_state_path")
        if ck is None:
            cks = sorted((repo / "checkpoints" / game).glob(
                "vanilla_ppo_iter_*.pt"))
            ck = str(cks[-1].relative_to(repo)) if cks else None
        if not (rom and start and ck):
            skipped.append(f"{sid}: missing rom/start-state/checkpoint")
            continue
        for seed in (7, 101):
            candidates.append(Action(
                id=f"{sid}_seed{seed}", kind="shelf_eval",
                needs_emulator=True, timeout_h=4.0,
                cmd=["scripts/eval_game.py", "--game", game,
                     "--profile", prof_rel, "--rom", str(rom),
                     "--checkpoint", str(ck),
                     "--episodes", "50", "--max-steps", "3000",
                     "--sequential", "--level-clear",
                     "--start-state", str(start),
                     "--eval-seed", str(seed),
                     "--sticky-prob", "0.25", "--start-jitter", "16",
                     "--eval-workers", "5", "--eval-rng", "per-episode"],
                gate="Honest protocol; the record lands in the checkpoint "
                     "dir's eval.jsonl. Joint gate: pooled 1-1 rate "
                     "meaningfully above the specialist's 0.43 revives "
                     "the shared-substrate line; at-or-below closes the "
                     "signal with receipts. 1-4 endpoint gate: pooled "
                     "rate vs the banked 0.51 decides whether "
                     "re-consolidation genuinely raised the level.",
                meta={"shelf": sid, "seed": seed}))

    # 3. Verify the banked EXHIBITION corpus once.
    candidates.append(Action(
        id="replay_sweep_full", kind="sweep", needs_emulator=True,
        timeout_h=8.0,
        cmd=["scripts/replay_sweep.py", "--glob",
             "runs/**/solutions/*.json", "--out",
             "runs/engine/replay_sweep_full.json"],
        done_marker="runs/engine/replay_sweep_full.json",
        gate="Zero genuine replay FAILUREs. ERRORs are unverifiable, "
             "reported separately, never counted as passes."))

    # 3b. Resume campaigns interrupted without recording an end, so a
    #     reboot or stray kill self-heals rather than stranding a run.
    #
    #     Split by whether the level has already been scored. "Resume
    #     interrupted work before starting new work" is right in general
    #     and wrong here: an ALREADY-SCORED level's interrupted campaign
    #     is worth less than an unscored level's first one. 1-4, banked at
    #     51%, held the machine for four hours on exactly this rule while
    #     the hazard Phase-1 gate and 2-2's pipeline waited. Consolidation
    #     on a banked level is a real experiment — it is what produced
    #     1-4's rate — but it can also collapse one, as 2-1 just did
    #     (median 2596 -> 1171, ending 0/100), so it is speculative work
    #     and ranks accordingly.
    deferred_resumes: list[Action] = []
    for level in SMB_LEVELS:
        t = tag_of(level)
        rd = repo / "runs" / f"online_{t}"
        phase = campaign_interrupted(rd, repo)
        if phase is None or not (repo / f"configs/campaign_{t}.yaml").exists():
            continue
        act = Action(
            id=f"resume_{t}_phase{phase}", kind="campaign",
            needs_emulator=True, timeout_h=14.0,
            cmd=["scripts/run_online_campaign.py", "--campaign-config",
                 f"configs/campaign_{t}.yaml", "--start-phase", str(phase)],
            gate="Resumes at the phase it was interrupted in; earned gates "
                 "are not re-litigated, which is why the phase index is "
                 "carried rather than restarting at 0.",
            meta={"level": level, "resumed_from_phase": phase})
        if honest_eval_done(level, repo):
            deferred_resumes.append(act)     # already scored: speculative
        else:
            candidates.append(act)           # unscored: this is the result

    # 4. Extend the pipeline: run the campaign for any level that already
    #    has a validated config but no run. Onboarding a level that lacks
    #    a config needs a human (see the preflight report) — the engine
    #    will not fabricate one.
    for level in SMB_LEVELS:
        tag = level.replace("-", "_")
        if honest_eval_done(level, repo) or level_has_campaign(level, repo):
            continue
        candidates.extend(onboarding_actions(level, repo))
        # A config alone is not readiness. Generating one is cheap and
        # happens early in the W-chain, so a level can have configs while
        # still lacking its ladder, dmap and BC anchor. Launching a
        # campaign there aborts in preflight and burns an attempt for
        # nothing, so the campaign is offered only once the artifacts it
        # actually consumes exist.
        t = tag_of(level)
        ready = all((repo / x).exists() for x in (
            f"checkpoints/online_{t}/restart_states/index.json",
            f"checkpoints/wavefront/mario_{t}_dmap.pkl",
            f"checkpoints/bc_{t}/anchor_h256/vanilla_ppo_iter_00000.pt",
        ))
        if level_has_config(level, repo) and ready:
            candidates.append(Action(
                id=f"campaign_{tag}", kind="campaign", needs_emulator=True,
                timeout_h=14.0,
                cmd=["scripts/run_online_campaign.py", "--campaign-config",
                     f"configs/campaign_{tag}.yaml"],
                gate="Phase gates as pre-registered in the campaign config; "
                     "the honest eval that follows is the real claim.",
                meta={"level": level}))

    # Speculative re-consolidation of already-scored levels: after every
    # unscored result and every pipeline step, before maintenance.
    candidates.extend(deferred_resumes)

    # Maintenance goes LAST. It was first, which meant a recurring suite
    # check outranked 2-1's honest eval the moment its campaign completed
    # — the engine choosing housekeeping over the result it exists to
    # produce.
    # Token-bound and always available: keep the suite honest. A red test
    # sat unnoticed in `make test` for three days because nothing ran it
    # to completion — the same shape as HEAD not compiling for 40 hours.
    # Cheap, needs no emulator, and runs beside a campaign.
    candidates.append(Action(
        # timeout_h must exceed the --timeout passed below (5400s = 1.5h):
        # that flag is run_suite_check.py's OWN subprocess.run timeout, so
        # it needs the chance to fire and report cleanly before this
        # outer wall-clock reaper SIGKILLs the whole action. At the old
        # timeout_h=1.0 (3600s), a merely-slow (not hung) suite run was
        # killed 1500s before its own timeout could ever trigger, and the
        # kill was recorded as an action-level failure, pushing
        # consecutive_failures toward the circuit breaker for a suite
        # that was never actually stuck. 1.75h gives the inner timeout
        # 900s of margin to fire on its own first.
        id="suite_check", kind="suite", needs_emulator=False, timeout_h=1.75,
        cmd=["scripts/run_suite_check.py", "--out",
             "runs/engine/suite_check.json", "--timeout", "5400"],
        recurring=True,
        done_marker="runs/engine/suite_check.json",
        gate="Records pass/fail counts and the failing node ids. It never "
             "edits a test: a red suite is a finding for the human, and "
             "weakening a test to green it is mission failure."))


    for cand in candidates:
        got = offer(cand)
        if got is not None:
            return got
    if skipped:
        journal({"type": "plan_skipped", "skipped": skipped[:20]})
    return None


# --------------------------------------------------------------- launch

# 2026-12-18 (external audit F5): a detached child's exit status is
# visible only to its parent, and detach.py's launcher exits immediately
# -- so the reaper saw only "the process ended" and judged campaigns by
# their done_marker alone. This shim wraps every engine launch: it runs
# the action, writes the action's exit code atomically to <id>.rc, and
# exits with the same code. The shim's pid is the pid the reaper tracks
# (it outlives the child exactly as long, and start_new_session still
# makes it the session leader, so the timeout killpg reaches the whole
# group); the reaper reads the rc file once that pid is dead.
_RC_SHIM = """\
import os, subprocess, sys
rc_path, cmd = sys.argv[1], sys.argv[2:]
rc = subprocess.run(cmd).returncode
tmp = f"{rc_path}.tmp{os.getpid()}"
with open(tmp, "w") as f:
    f.write(str(rc))
os.replace(tmp, rc_path)
sys.exit(rc)
"""


def rc_path_for(action_id: str) -> Path:
    """Where launch() records an action's exit code for its reaper."""
    return ENGINE_DIR / "logs" / f"{action_id}.rc"


def launch(action: Action, repo: Path = REPO) -> int:
    """Start an action detached, in its own session. Returns pid."""
    sys.path.insert(0, str(repo))
    from scripts.detach import launch as detach_launch
    log = ENGINE_DIR / "logs" / f"{action.id}.log"
    # 2026-12-18 (external audit F5): wrap the action in the rc shim so
    # the exit code survives detachment (see _RC_SHIM). A stale rc from
    # a previous attempt of the same id is removed first, so the reaper
    # only ever reads the exit code of THIS launch.
    rc_path = rc_path_for(action.id)
    try:
        rc_path.unlink()
    except OSError:
        pass  # no stale rc from a previous attempt
    cmd = [str(repo / ".venv/bin/python"), "-c", _RC_SHIM, str(rc_path),
           "--"] + [
        str(repo / c) if c.startswith("scripts/") else c for c in action.cmd]
    return detach_launch(cmd, log, cwd=repo)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lane_of(action_or_record: Any) -> str:
    """Which slot this occupies: 'emulator' or 'token'.

    A record written before lanes existed carries no `needs_emulator`
    key, and the safe reading of a missing value is EMULATOR. The live
    example proved why: the record for a running 1-4 campaign lacked the
    key, so a permissive default filed a campaign in the token lane and
    left the engine believing the machine was free. `emulator_busy` would
    still have refused the second launch, but bookkeeping that disagrees
    with reality is how the next bug hides.
    """
    if isinstance(action_or_record, Action):
        return "emulator" if action_or_record.needs_emulator else "token"
    needs = action_or_record.get("needs_emulator")
    return "token" if needs is False else "emulator"


def running_slots(state: dict) -> dict:
    """state['running'] as {lane: record}, migrating the old single form.

    Originally one global slot, which fixed a real bug — fifteen suite
    checks launched with four running at once — and introduced another:
    the engine then did nothing at all for five and a half hours while a
    campaign held the machine, because a single slot cannot express "one
    emulator job AND one token-bound job". Two lanes keep the physics
    budget (one emulator job, always) without idling the rest.
    """
    running = state.get("running")
    if not running:
        return {}
    records = ([running] if "id" in running          # legacy single form
               else [v for v in running.values() if v])
    # The lane is RE-DERIVED from each record, never trusted from the
    # stored key. A record misfiled once would otherwise stay misfiled
    # forever: the first tick after lanes shipped wrote a running campaign
    # under "token", and reading the key back kept it there across every
    # subsequent tick.
    return {lane_of(r): r for r in records}


def reap(state: dict, repo: Path = REPO) -> Optional[dict]:
    """Settle the previously launched action. Returns a record, or None.

    Nothing did this before, which had two consequences worth naming.
    Actions were never marked completed, so any action without a
    filesystem-derived done-check re-ran until the attempt cap and was
    then abandoned. And `consecutive_failures` was initialised and read
    but never incremented, so the circuit breaker could not fire — the
    engine had a brake with no linkage to the pedal.

    Success is judged by the action's `done_marker`, not by the process
    having ended: an exit is not an outcome. Where an action declares no
    marker, an ended process is recorded as `finished` and treated as
    neither success nor failure, because claiming either would be an
    inference the engine cannot support.

    2026-12-18 (external audit F5): the exit code, when launch()'s shim
    captured one, IS an outcome and is no longer thrown away -- it is
    recorded as `exit_code` on the reap record, and a nonzero exit is a
    failure for `consecutive_failures` even when a done_marker exists
    (an aborted campaign -- kill criteria fired, exit 2 -- used to be
    recorded identically to a completed one and never armed the circuit
    breaker). The marker keeps gating what it legitimately gated: a
    verified success, and the completed-retirement that follows it,
    still require the marker to exist; a zero exit with no marker stays
    the honest "finished".
    """
    slots = running_slots(state)
    if not slots:
        return None
    records = []
    for lane in list(slots):
        rec = _reap_one(state, slots, lane, repo)
        if rec:
            records.append(rec)
    state["running"] = {k: v for k, v in slots.items() if v}
    return records[0] if records else None


def _reap_one(state: dict, slots: dict, lane: str,
              repo: Path) -> Optional[dict]:
    running = slots.get(lane)
    if not running:
        return None
    pid = int(running.get("pid", -1))
    started = float(running.get("started", 0))
    marker = running.get("done_marker")
    age_h = (time.time() - started) / 3600.0

    if pid_alive(pid):
        if age_h <= float(running.get("timeout_h", DEFAULT_ACTION_TIMEOUT_H)):
            return None
        try:
            # detach.py launches with start_new_session=True, so `pid` is a
            # session/process-group leader; a plain os.kill only kills the
            # leader and leaves its children (the actual train_game.py, in
            # run_online_campaign.py's case) running as orphans. Kill the
            # whole group so a wall-clock timeout can't leave an emulator
            # lane silently held forever.
            os.killpg(os.getpgid(pid), 9)
        except OSError:
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        slots[lane] = None
        state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
        # A heavy job that ran long enough to be killed loaded the machine
        # just as much as one that exited cleanly. Without this, a
        # timeout-killed campaign never arms the post-heavy-job settle
        # window (see machine_quiet), and a benchmark can launch
        # immediately after a 14-hour campaign is SIGKILLed for hanging.
        if running.get("needs_emulator"):
            state["last_heavy_finish"] = time.time()
        # No completed-write here: a hung run is not a verified failure of
        # the action itself, and permanently retiring the id on a single
        # timeout would make MAX_ATTEMPTS_PER_ACTION's retry/abandon path
        # in tick() unreachable, exactly as an unconditional write would
        # below. Let attempts/tick() decide whether to retry or abandon.
        rec = {"type": "reap", "action": running["id"], "outcome": "timeout",
               "hours": round(age_h, 2)}
        journal(rec)
        return rec

    if marker:
        ok = (repo / marker).exists()
        outcome = "succeeded" if ok else "failed"
    else:
        ok, outcome = None, "finished"

    # 2026-12-18 (external audit F5): consult the launch shim's exit-code
    # receipt. A captured nonzero exit is a failure regardless of the
    # marker -- the marker's existence cannot vouch for a process that
    # aborted. No rc file (a legacy running record, or the shim itself
    # was killed) means no exit-code discipline: the marker-only
    # behavior above stands unchanged.
    exit_code: Optional[int] = None
    try:
        exit_code = int(rc_path_for(running["id"]).read_text().strip())
    except (OSError, ValueError):
        exit_code = None
    if exit_code is not None and exit_code != 0:
        ok = False
        outcome = "failed"

    slots[lane] = None
    if running.get("needs_emulator"):
        state["last_heavy_finish"] = time.time()
    if ok is True:
        state["consecutive_failures"] = 0
    elif ok is False:
        state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
    # Only a VERIFIED success (a done_marker that actually exists) retires
    # the action id permanently. A verified failure, and the ambiguous
    # "finished" case for actions with no done_marker (honest_eval,
    # config/mint/select onboarding steps), must stay retryable: writing
    # to `completed` here unconditionally is what made offer()'s `a.id in
    # done` exclusion (above) fire before tick()'s MAX_ATTEMPTS_PER_ACTION
    # retry/abandon logic (below, in tick()) ever got a chance to run — a
    # single transient crash (OOM, a momentarily-locked ROM, a disk
    # hiccup) would otherwise permanently and silently retire the action
    # with no further attempt and no diagnostic. tick() itself records the
    # terminal "abandoned" status once the attempt cap is actually spent.
    if not running.get("recurring") and ok is True:
        state.setdefault("completed", {})[running["id"]] = {
            "status": outcome, "marker": marker}
    rec = {"type": "reap", "action": running["id"], "outcome": outcome,
           "marker": marker, "exit_code": exit_code}
    journal(rec)
    return rec


def load_average() -> float:
    try:
        return os.getloadavg()[0]
    except OSError:
        return float("inf")          # unknown is not quiet


def machine_quiet(state: dict) -> tuple[bool, str]:
    """Is the machine quiet enough to trust a throughput measurement?

    The hazard Phase-1 gate is why this exists. It ran twelve minutes
    after a thirteen-hour campaign ended and measured 100.1 steps/s
    against a 1,000 steps/s kill threshold — a KILL, on the research
    direction three independent Deep Research rounds had converged on.
    Re-run on a settled machine the same command measured 2,318.6
    steps/s and PASSED with 43.8 minutes projected against a 60-minute
    budget: a 23x difference attributable entirely to when it ran.

    The brief already required that benches run only on a quiet machine.
    Nothing enforced it, so the engine cheerfully benchmarked a hot one
    and recorded a false negative as a pre-registered result.
    """
    la = load_average()
    if la > QUIET_LOAD_MAX:
        return False, f"load {la:.2f} > {QUIET_LOAD_MAX}"
    last_heavy = float(state.get("last_heavy_finish", 0.0))
    if last_heavy:
        waited = time.time() - last_heavy
        if waited < QUIET_SETTLE_S:
            return False, (f"only {waited/60:.1f} min since the last heavy "
                           f"job; need {QUIET_SETTLE_S/60:.0f}")
    return True, f"load {la:.2f}, settled"


def _notify(title: str, message: str) -> None:
    """Push a macOS notification, best-effort. The engine is the one
    subsystem designed to run unattended for weeks; every halt it takes
    must reach a human's screen, not just the journal. Import is lazy
    and guarded so a broken/missing notifications module can never be
    the reason a tick fails."""
    try:
        sys.path.insert(0, str(REPO))
        from src.training.notifications import notify_macos
        notify_macos(title, message)
    except Exception:
        pass


def guard_reasons(state: dict, repo: Path = REPO) -> list[str]:
    """Everything that forbids launching anything right now."""
    out: list[str] = []
    if state.get("halted"):
        out.append(f"halted: {state['halted']}")
    if state.get("consecutive_failures", 0) >= CONSECUTIVE_FAILURE_LIMIT:
        out.append(f"circuit breaker: {state['consecutive_failures']} "
                   f"consecutive failures")
    free = disk_free_gb(repo)
    if free < DISK_FLOOR_GB:
        out.append(f"disk floor: {free:.1f} GB free < {DISK_FLOOR_GB}")
    return out


def stall_check(state: dict, repo: Path = REPO) -> list[dict]:
    """Sibling of guard_reasons(), not a member of it: a stalled wall
    routes that wall's next Forge action, it does not halt the SMB
    pipeline plan() already chose, so this never returns a reason.

    Reads every wall manifest under runs/forge/walls/*.json, computes
    each wall's campaign verdict (src/forge/stall.py::campaign_verdict),
    and journals the first time a wall reads STALLED -- latched per wall
    in state["stalled_notified"][wall_id], the same way blocked_notified
    latches above, so a steady STALLED wall does not re-journal every
    tick. The verdict is appended to STALL_RECEIPTS, sibling of PROPOSED,
    and pushed to the owner through the same notification channel a
    blocked engine uses -- a verdict that only ever reached a file on
    disk was a stream with no reader, which is how receipts die.

    RETURNS every wall currently reading STALLED as
    ``[{"wall_id", "verdict", "member_dirs", "new"}]`` -- the routing
    input tick() uses to give each one its diagnosis action
    (stall_diagnosis_action below). ``new`` marks the transition INTO
    STALLED (the tick that journals, receipts and notifies); the rest
    are steady-STALLED walls, returned so tick() can keep trying to
    route their brief on later ticks when the plan has exhausted and
    the lane is free -- routing on the transition tick alone would drop
    the brief whenever the pipeline had work that tick, and a promised
    brief that nothing retries is a notification that lied. Empty when
    nothing is stalled, including every non-STALLED verdict.

    A verdict whose "degraded" is true is refused before any of that: it
    is not STALLED-checked, never appended to STALL_RECEIPTS, and no
    stall_verdict row is journaled for it. Instead one
    stall_verdict_refused row is journaled the first time a wall reads
    degraded, latched per wall in state["degraded_notified"][wall_id],
    the same latch discipline as stalled_notified above, carrying the
    wall_id and the verdict's own "missing" list, so a wall whose
    prior_best_replay_verified is false (or that has an UNMEASURED
    member) cannot silently seed a STALLED-triggered Forge action off an
    unverified frontier.

    Import of src.forge.stall is local: the Forge is optional
    machinery, off by default, and this function is only ever called
    behind --forge. The import and the per-manifest campaign_verdict()
    call are both guarded: a manifest missing a required key (wall_id,
    prior_best, members, dir, shape, receipt) or naming an unknown
    member shape raises KeyError/ValueError out of campaign_verdict, and
    that must cost this one wall its verdict for this tick, not stop the
    engine -- tick()'s caller has no try around it.
    """
    try:
        from src.forge.stall import campaign_verdict
    except Exception as e:
        journal({"type": "stall_check_error", "error": f"import failed: {e}"})
        return []

    walls_dir = repo / "runs" / "forge" / "walls"
    if not walls_dir.exists():
        return []
    notified = state.setdefault("stalled_notified", {})
    stalled: list[dict] = []
    degraded_notified = state.setdefault("degraded_notified", {})
    for manifest_path in sorted(walls_dir.glob("*.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        wall_id = manifest.get("wall_id", manifest_path.stem)
        try:
            verdict = campaign_verdict(manifest, repo)
        except Exception as e:
            journal({"type": "stall_check_error", "wall_id": wall_id,
                     "manifest": str(manifest_path), "error": str(e)})
            continue
        if verdict["degraded"]:
            if not degraded_notified.get(wall_id):
                degraded_notified[wall_id] = True
                journal({"type": "stall_verdict_refused", "wall_id": wall_id,
                         "reason": "degraded", "missing": verdict["missing"]})
            continue
        degraded_notified.pop(wall_id, None)
        if verdict["verdict"] == "STALLED":
            is_new = not notified.get(wall_id)
            if is_new:
                notified[wall_id] = True
                journal({"type": "stall_verdict", "wall_id": wall_id,
                         "verdict": verdict})
                STALL_RECEIPTS.parent.mkdir(parents=True, exist_ok=True)
                with open(STALL_RECEIPTS, "a") as f:
                    f.write(json.dumps(verdict) + "\n")
                _notify(f"Forge wall {wall_id} STALLED",
                        f"{verdict.get('measure', '')} "
                        f"(degraded: {verdict.get('degraded')}); a "
                        f"diagnosis brief routes when the plan is "
                        f"exhausted (--stall-report reads it)")
            stalled.append({
                "wall_id": wall_id, "verdict": verdict, "new": is_new,
                "member_dirs": [m.get("dir") for m in
                                manifest.get("members", [])
                                if isinstance(m, dict)],
            })
        else:
            notified.pop(wall_id, None)
    return stalled


def stall_diagnosis_action(rec: dict, repo: Path = REPO) -> Optional[Action]:
    """The ROUTED Forge action for one newly-STALLED wall: the diagnosis
    brief scripts/diagnose_stall.py builds from the wall's first
    surviving member run. Read-only, no emulator, minutes not hours --
    the token-lane work a stalled wall earns instead of another burst
    into the same wall. Returns None when no member directory survives
    on disk, in which case the wall's verdict stays journaled and
    notified, and nothing is fabricated in its place."""
    wall_id = rec.get("wall_id")
    run_dir = next((d for d in rec.get("member_dirs", []) if d
                    and (repo / d).exists()), None)
    if wall_id is None or run_dir is None:
        return None
    brief = ENGINE_DIR / f"stall_brief_{wall_id}.md"
    return Action(
        id=f"stall_diag_{wall_id}", kind="stall_diag",
        cmd=["scripts/diagnose_stall.py", "--run", str(repo / run_dir),
             "--out", str(brief)],
        needs_emulator=False, gate="stall_diag", timeout_h=0.5,
        done_marker=str(brief),
        meta={"wall_id": wall_id, "run": str(repo / run_dir)})


def stall_report(repo: Path = REPO) -> int:
    """The STALLED stream's reader, as a command. Prints every verdict
    STALL_RECEIPTS carries, then the diagnosis brief (or its absence)
    for each wall -- the pair a human needs to act on a wall, which is
    the whole reason either file exists. A queue nobody can read is a
    queue nobody acts on; this is the read half of --forge."""
    if not STALL_RECEIPTS.exists():
        print("no stall receipts -- --forge has never seen a wall STALLED")
        return 0
    rows = []
    for line in STALL_RECEIPTS.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"wall_id": "?", "verdict": "unparseable row"})
    for r in rows:
        print(f"{r.get('t', '?')}  {r.get('wall_id', '?'):<24} "
              f"{r.get('verdict', '?'):<10} {r.get('measure', '')}")
    print()
    for wall_id in sorted({r.get("wall_id", "?") for r in rows}):
        brief = ENGINE_DIR / f"stall_brief_{wall_id}.md"
        if brief.exists():
            head = brief.read_text().splitlines()[:1]
            print(f"[{wall_id}] brief: {brief}")
            for line in head:
                print(f"    {line}")
        else:
            print(f"[{wall_id}] no diagnosis brief routed yet")
    return 0


def landing_candidates(state: dict, repo: Path = REPO) -> list[dict]:
    """PROPOSED's reader: the queued FORGE ledger entries a human has
    not landed yet.

    ``_register`` (src/forge/loop.py) appends one row per
    MECHANISM_VALIDATED proposal and its docstring has always claimed
    "the queue the engine's own landing step reads" -- except no landing
    step existed, so the queue was write-only and every rendered
    CLAIMS_ENTRY.md sat unread next to it. This is that step's read
    half. A row is a candidate when its rendered entry file still
    exists and its ``frozen_sha256`` is not already recorded in
    ``state["landed_proposed"]`` (the consumption marker; rows are
    never rewritten or deleted -- an append-only queue stays
    append-only). Landing into CLAIMS.md itself remains the separate
    commit under the owner's name the spec requires; this step puts
    each candidate in front of that commit instead of leaving it in a
    file nobody opens."""
    landed = set(state.get("landed_proposed", []))
    out: list[dict] = []
    if not PROPOSED.exists():
        return out
    for line in PROPOSED.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        sha = row.get("frozen_sha256")
        entry = row.get("entry_path")
        if sha in landed or not entry:
            continue
        entry_path = Path(entry)
        if not entry_path.is_absolute():
            entry_path = repo / entry_path
        if not entry_path.exists():
            continue
        out.append({**row, "entry_path": str(entry_path)})
    return out


def run_landing(state: dict, repo: Path = REPO, dry: bool = False) -> int:
    """The landing step's notify-and-mark half. For every candidate
    row: print it, push it to the owner, journal it, and -- only when
    the row's commit anchor can actually be read back out of CLAIMS.md
    -- record its ``frozen_sha256`` in ``state["landed_proposed"]`` so
    the next invocation is a no-op. Returns the number of candidates
    surfaced.

    2026-12-17 (F5): the mark used to happen on NOTIFY alone -- the
    docstring even said so -- so a row was consumed the moment it was
    printed, and if the human's landing into CLAIMS.md never happened,
    nothing would ever re-surface it: the queue row was marked landed
    on the strength of a notification nobody acted on. Consumption now
    requires the receipt: the row's ``commit`` anchor is checked
    against the text of ``<repo>/CLAIMS.md`` (the rendered entry's own
    header carries that anchor, so a landed entry puts it there), and
    a row whose anchor is absent stays unconsumed and re-surfaces on
    the next tick. The notify behavior is unchanged -- every candidate
    is still printed, journaled and pushed -- only the consumption
    marking got the check."""
    cands = landing_candidates(state, repo)
    if not cands:
        print("no queued proposals awaiting landing")
        return 0
    claims_path = repo / "CLAIMS.md"
    try:
        claims_text = claims_path.read_text()
    except OSError:
        # No CLAIMS.md (or unreadable): nothing has landed, so nothing
        # can be verified as landed. Every row re-surfaces; consume none.
        claims_text = ""
    for row in cands:
        summary = (f"{row.get('arm', '?')} on {row.get('wall_id', '?')} "
                   f"({row.get('status', '?')})")
        print(f"{summary}\n  entry: {row['entry_path']}")
        journal({"type": "proposal_landed_surface", "wall_id":
                 row.get("wall_id"), "arm": row.get("arm"),
                 "frozen_sha256": row.get("frozen_sha256"),
                 "entry_path": row["entry_path"]})
        _notify("FORGE proposal awaiting landing", summary)
        # 2026-12-17 (F5): consume only what CLAIMS.md itself proves.
        # Substring containment on the commit anchor: loose on purpose
        # for a short sha, and the direction of failure is safe -- a
        # false positive requires the anchor to already appear in the
        # landed ledger, which is the state this check exists to
        # detect; a miss just leaves the row queued to re-surface.
        anchor = row.get("commit")
        if not dry and anchor and anchor in claims_text:
            state.setdefault("landed_proposed", []).append(
                row.get("frozen_sha256"))
    if not dry:
        save_state(state)
    print(f"\n{len(cands)} proposal(s) surfaced; landing into CLAIMS.md "
          "is the separate commit under your name")
    return len(cands)


def tick(state: dict, repo: Path = REPO, dry: bool = False,
         forge: bool = False) -> dict:
    """One decision. Returns a record of what was decided and why.

    ``forge=False`` (the default) is byte-identical to the engine before
    the Forge existed: stall_check() is not even called, nothing is
    routed for a stalled wall, the plan is the only source of work.
    ``forge=True`` calls it once plan() has chosen an action, journaling
    and notifying on any wall that newly reads STALLED. Its diagnosis
    action (stall_diagnosis_action) is routed into the token lane ONLY
    when the plan is exhausted and the token lane is free -- the
    pipeline is never displaced, and a wall whose transition tick found
    the plan busy keeps its brief queued for a later exhausted tick
    (stall_check returns steady-STALLED walls every tick for exactly
    that). Retry is bounded: a brief that exists ends the routing, and
    a diagnosis that keeps failing walks into the same attempts cap
    every action has.
    """
    reap(state, repo)

    # An action reap() left in place is still executing. Launching anyway
    # is how fifteen suite checks were started in one session, four of
    # them running at once: reap() correctly returns None for a live pid,
    # tick() then planned and launched regardless. One action at a time.
    slots = running_slots(state)
    busy = emulator_busy()

    blocked = guard_reasons(state, repo)
    if blocked:
        # The engine halting is exactly the event its unattended-weeks
        # design brief says must not be silent (audit 2026-08-29: the
        # breaker "halts silently with no push notification, in the one
        # subsystem whose own docstring says the point is surviving
        # three weeks with nobody watching"). Latched in state the same
        # way StallNotifier latches: one banner per blocked episode,
        # re-armed when the guard clears, so a 10-minute tick loop
        # can't spam a notification per tick.
        if not state.get("blocked_notified"):
            state["blocked_notified"] = True
            _notify("NES engine blocked", "; ".join(blocked))
        rec = {"type": "tick", "decision": "blocked", "reason": "; ".join(blocked)}
        journal(rec)
        return rec
    state.pop("blocked_notified", None)

    # An action is launchable only if its lane is free AND, when it needs
    # the emulator, nothing else already holds the machine. Both
    # conditions are checked on every path: an earlier version applied the
    # busy-fallback without re-checking the lane, which re-planned
    # token-bound work straight into an occupied token slot.
    def launchable(a: Optional[Action]) -> bool:
        if a is None:
            return False
        if lane_of(a) in slots:
            return False
        return not (a.needs_emulator and busy is not None)

    action = plan(state, repo)
    stalled: list[dict] = []
    if forge:
        stalled = stall_check(state, repo)
    if not launchable(action):
        action = plan(state, repo, emulator_only=False)
        if not launchable(action):
            action = None

    # The plan is exhausted and a wall reads STALLED: route its
    # diagnosis brief into the token lane. Only here -- the pipeline is
    # never displaced (when the plan has work, the wall waits; the
    # brief routes on a later exhausted tick, which is why stall_check
    # returns steady-STALLED walls and not just the transition). The
    # diagnosis is read-only token work (no emulator, minutes not
    # hours), and the brief it writes is what the STALLED notification
    # points the owner at. Retry is bounded and self-healing: a wall
    # whose brief already exists is done, and one whose diagnosis kept
    # failing walks into the same attempts cap every action has.
    if action is None and forge and stalled:
        attempts = state.setdefault("attempts", {})
        for srec in stalled:
            diag = stall_diagnosis_action(srec, repo)
            if diag is None:
                continue
            if diag.done_marker and Path(diag.done_marker).exists():
                continue
            if attempts.get(diag.id, 0) >= MAX_ATTEMPTS_PER_ACTION:
                continue
            if slots.get(lane_of(diag)):
                continue
            action = diag
            journal({"type": "stall_diag_routed", "wall_id":
                     srec.get("wall_id"), "action": diag.id})
            break

    # "nothing to do" and "something else holds the machine" are
    # different states and are not merged: only the first means the plan
    # is genuinely exhausted.
    if action is None and (slots or busy is not None):
        reasons = [f"{r['id']} running (pid {r['pid']})"
                   for r in slots.values() if r]
        if busy is not None:
            reasons.append(f"emulator held externally (pid {busy}), "
                           f"no token-bound action available")
        rec = {"type": "tick", "decision": "wait", "reason": "; ".join(reasons)}
        journal(rec)
        return rec

    if action is None:
        rec = {"type": "tick", "decision": "idle",
               "reason": "nothing left in the computed plan"}
        journal(rec)
        return rec

    attempts = state.setdefault("attempts", {})
    n = attempts.get(action.id, 0)
    if n >= MAX_ATTEMPTS_PER_ACTION and not action.recurring:
        state.setdefault("completed", {})[action.id] = {
            "status": "abandoned", "attempts": n}
        rec = {"type": "tick", "decision": "abandon", "action": action.id,
               "reason": f"{n} attempts reached the cap"}
        journal(rec)
        return rec

    # Journal the intent BEFORE acting, so a crash mid-launch is legible.
    journal({"type": "launch_intent", "action": asdict(action),
             "attempt": n + 1})
    if dry:
        return {"type": "tick", "decision": "dry-run", "action": action.id}

    pid = launch(action, repo)
    attempts[action.id] = n + 1
    state.setdefault("last_run", {})[action.id] = time.time()
    slots[lane_of(action)] = {"id": action.id, "pid": pid,
                              "started": time.time(),
                              "timeout_h": action.timeout_h,
                              "done_marker": action.done_marker,
                              "recurring": action.recurring,
                              "needs_emulator": action.needs_emulator}
    state["running"] = slots
    rec = {"type": "tick", "decision": "launched", "action": action.id,
           "pid": pid}
    journal(rec)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interval", type=float, default=600.0)
    ap.add_argument("--preflight", action="store_true",
                    help="validate every action the planner can emit")
    ap.add_argument("--plan", action="store_true",
                    help="print the computed next action and exit")
    ap.add_argument("--halt", metavar="REASON",
                    help="set state['halted'] so guard_reasons refuses "
                         "every launch until --clear-halt; the clean "
                         "manual stop for an unattended engine "
                         "(vs kill -9 mid-action)")
    ap.add_argument("--clear-halt", action="store_true",
                    help="clear a --halt and let the engine plan again")
    ap.add_argument("--forge", action="store_true",
                    help="run stall_check() each tick, journaling and "
                         "notifying on any wall "
                         "(runs/forge/walls/*.json) that newly reads "
                         "STALLED, and routing its diagnosis brief into "
                         "the token lane when the plan is exhausted. "
                         "Absent: byte-identical to the engine before "
                         "the Forge existed.")
    ap.add_argument("--stall-report", action="store_true",
                    help="print every STALLED verdict "
                         "stall_receipts.jsonl carries plus each wall's "
                         "diagnosis brief status -- the read half of "
                         "--forge; exits without ticking")
    ap.add_argument("--landing", action="store_true",
                    help="surface queued FORGE proposals "
                         "(runs/engine/proposed_claims.jsonl) whose "
                         "rendered CLAIMS_ENTRY.md awaits the landing "
                         "commit; marks each surfaced row so the next "
                         "call is a no-op. Landing itself stays the "
                         "separate human commit.")
    args = ap.parse_args(argv)

    if args.stall_report:
        return stall_report()
    if args.landing:
        return run_landing(load_state(), dry=args.dry_run)

    state = load_state()
    if args.halt or args.clear_halt:
        if args.halt:
            state["halted"] = args.halt
            journal({"type": "halt", "reason": args.halt})
            print(f"halted: {args.halt}")
        else:
            prev = state.pop("halted", None)
            # Re-arm the blocked-notification latch: clearing the halt
            # ends the blocked episode.
            state.pop("blocked_notified", None)
            journal({"type": "halt_cleared", "was": prev})
            print(f"halt cleared (was: {prev})")
        save_state(state)
        return 0
    if args.preflight:
        empty = {"completed": {}, "attempts": {}}
        rows, seen = [], set()
        for lvl in SMB_LEVELS:
            for seed in (7, 101):
                a = honest_eval_action(lvl, seed)
                if a and a.id not in seen:
                    seen.add(a.id)
                    rows.append((a, validate_action(a)))
        probe = plan(empty)
        bad = 0
        for a, (ok, why) in rows:
            if not ok:
                bad += 1
            print(f"  [{'ok  ' if ok else 'FAIL'}] {a.id}: {why}")
        print(f"\n{len(rows) - bad}/{len(rows)} honest-eval actions runnable")
        print(f"next planned action: {probe.id if probe else 'none'}")
        return 1 if probe is None else 0
    if args.plan:
        a = plan(state)
        print(json.dumps(asdict(a), indent=2) if a else "nothing planned")
        return 0
    if args.once or args.dry_run:
        rec = tick(state, dry=args.dry_run, forge=args.forge)
        save_state(state)
        print(json.dumps(rec))
        return 0
    while True:
        state = load_state()
        rec = tick(state, forge=args.forge)
        save_state(state)
        print(json.dumps(rec), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
