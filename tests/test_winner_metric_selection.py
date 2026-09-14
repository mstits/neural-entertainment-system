"""P1-1 — winner-retention metric selection (non-ladder/non-consolidate).

The else branch of the winner-retention block (trainer.py ~8836) keyed
`save_winner` on the RAW in-training `vppo_success_rate` for every mode
without ladder/consolidate/backward metrics. That rate is inflated
relative to the honest cold probe (PR-MDP incident: winners/ retained a
"best" checkpoint at in-training 0.25 while the honest cold probe read
0.0 at all nine sampled checkpoints). The selection logic now lives in
`_select_winner_metric`, which prefers the honest cold-probe rate when
one is in scope (PLR mode populates `last_cold_metrics`) and emits a
loud warning whenever it must fall back to the inflated in-training
rate. These tests pin that contract.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.training.trainer import _select_winner_metric

ROOT = Path(__file__).resolve().parent.parent
_TRAINER_SRC = (ROOT / "src" / "training" / "trainer.py").read_text()

_INFLATED_MSG = (
    "WINNER METRIC = in-training clear_rate (INFLATED; not "
    "honest-probe verified)"
)


def test_honest_cold_rate_wins_over_in_training_rate() -> None:
    """An honest cold-probe rate in scope MUST key the winner, even when the
    in-training rate is higher (the exact PR-MDP inversion: 0.25 in-training
    vs 0.0 honest)."""
    val, name = _select_winner_metric(0.25, cold_rate=0.0, bwd_snapshot=None)
    assert val == 0.0
    assert name == "cold_seq_clear_rate"

    val, name = _select_winner_metric(0.25, cold_rate=0.63, bwd_snapshot=None)
    assert val == 0.63
    assert name == "cold_seq_clear_rate"


def test_honest_selection_does_not_log_inflated_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="src.training.trainer"):
        _select_winner_metric(0.25, cold_rate=0.4, bwd_snapshot=None)
    assert _INFLATED_MSG not in caplog.text


def test_missing_cold_rate_falls_back_and_logs_loudly(caplog) -> None:
    """No honest probe in scope (PR-MDP / plain vanilla runs never probe):
    the raw rate is still used — save_winner must keep working — but the
    fallback is flagged unmistakably in the log."""
    with caplog.at_level(logging.WARNING, logger="src.training.trainer"):
        val, name = _select_winner_metric(
            0.25, cold_rate=None, bwd_snapshot=None
        )
    assert val == 0.25
    assert name == "clear_rate"
    assert _INFLATED_MSG in caplog.text


def test_sentinel_cold_rate_is_not_treated_as_honest(caplog) -> None:
    """`last_cold_metrics` carries -1.0 sentinels when a probe scored no
    episodes; a sentinel must not silently become the winner metric."""
    with caplog.at_level(logging.WARNING, logger="src.training.trainer"):
        val, name = _select_winner_metric(
            0.25, cold_rate=-1.0, bwd_snapshot=None
        )
    assert val == 0.25
    assert name == "clear_rate"
    assert _INFLATED_MSG in caplog.text


def test_backward_mode_at_entrance_keys_on_trailing_rate(caplog) -> None:
    """Backward mode keeps its deliberate re-keying: at the entrance, the
    trailing entrance rate is the metric (no inflated-fallback warning)."""
    with caplog.at_level(logging.WARNING, logger="src.training.trainer"):
        val, name = _select_winner_metric(
            0.9, cold_rate=None,
            bwd_snapshot={"at_entrance": True, "rate": 0.12},
        )
    assert val == 0.12
    assert name == "entrance_trailing_rate"
    assert _INFLATED_MSG not in caplog.text


def test_backward_mode_pre_entrance_suppresses_winner(caplog) -> None:
    """Pre-entrance nets are never the deliverable: no metric, no save, and
    no fallback warning either."""
    with caplog.at_level(logging.WARNING, logger="src.training.trainer"):
        val, _name = _select_winner_metric(
            0.9, cold_rate=None,
            bwd_snapshot={"at_entrance": False, "rate": 0.12},
        )
    assert val is None
    assert _INFLATED_MSG not in caplog.text


def test_retention_else_branch_routes_through_selector_in_source() -> None:
    """Anchor the wiring: the retention block's else branch must call the
    selector with the honest cold rate from `last_cold_metrics`, not read
    `vppo_success_rate` bare."""
    assert "_wm_val, _wm_name = _select_winner_metric(" in _TRAINER_SRC
    assert "cold_rate=last_cold_metrics.get(" in _TRAINER_SRC


def test_plr_per_level_probe_failure_uses_sentinel_not_zero() -> None:
    """PLR cold-probe winner-selection block (~trainer.py:8474-8494): a
    failed `cold_probe.probe()` call for one level (e.g. a transiently
    unreadable entry-state file) returns `cold_seq_clear_rate=None`. That
    must not collapse into a fabricated 0.0 — indistinguishable from a
    genuine 0% clear rate, and able to force `_weakest` to 0.0 for a round
    that never actually measured the level. Every other cold-rate site in
    this file (see the ladder-path sibling, and
    `test_sentinel_cold_rate_is_not_treated_as_honest` above) uses the
    -1.0 failure sentinel instead; the PLR per-level/holdout loops must
    match."""
    assert (
        '_per_level[_lvl] = float(_c.get("cold_seq_clear_rate") or 0.0)'
        not in _TRAINER_SRC
    )
    assert (
        '_hold[_lvl] = float(_c.get("cold_seq_clear_rate") or 0.0)'
        not in _TRAINER_SRC
    )
    assert (
        "_per_level[_lvl] = (\n"
        "                        float(_lvl_rate) if _lvl_rate is not None else -1.0\n"
        "                    )"
    ) in _TRAINER_SRC
    assert (
        "_hold[_lvl] = (\n"
        "                        float(_hold_rate) if _hold_rate is not None else -1.0\n"
        "                    )"
    ) in _TRAINER_SRC


# --------------------------------------------------------------------------- #
# BL-43, trainer half: the five champion writes in `_run_vanilla_ppo` go
# through `save_winner` and count a failure toward the one halt.
# --------------------------------------------------------------------------- #


def _run_vanilla_ppo_node():
    import ast

    tree = ast.parse(_TRAINER_SRC)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Trainer":
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "_run_vanilla_ppo"
                ):
                    return item
    raise AssertionError("Trainer._run_vanilla_ppo not found")


def _is_torch_save(call) -> bool:
    import ast

    f = call.func
    return (
        isinstance(f, ast.Attribute) and f.attr == "save"
        and isinstance(f.value, ast.Name) and f.value.id == "torch"
    )


def _is_named_save_winner(call) -> bool:
    import ast

    return (
        isinstance(call.func, ast.Name) and call.func.id == "save_winner"
        and any(kw.arg == "filename" for kw in call.keywords)
    )


def _calls_record_save_failure(node) -> bool:
    import ast

    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "record_save_failure"
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "ckpt"
        ):
            return True
    return False


def test_run_vanilla_ppo_has_no_bare_torch_save() -> None:
    """The five bare `torch.save` winner writes (best_cold.pt and
    best_<level>.pt) are gone from the conductor; nothing in it writes a
    checkpoint without the atomic tmp+fsync+rename that `save_winner` and
    `CheckpointManager.save_iter` carry."""
    import ast

    fn = _run_vanilla_ppo_node()
    bare = [
        n.lineno for n in ast.walk(fn)
        if isinstance(n, ast.Call) and _is_torch_save(n)
    ]
    assert bare == [], f"bare torch.save in _run_vanilla_ppo at lines {bare}"


def test_five_named_winner_saves_count_failures_toward_the_halt() -> None:
    """Each of the five config-named champion writes is a `save_winner`
    call with `filename=`, sits in a try whose handler reports the
    exception to `ckpt.record_save_failure`, and passes the conductor's
    checkpoint dir as `out_dir` so the file stays where its readers look."""
    import ast

    fn = _run_vanilla_ppo_node()
    named = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call) and _is_named_save_winner(n)
    ]
    assert len(named) == 5, sorted(n.lineno for n in named)
    filenames = set()
    for call in named:
        kws = {kw.arg: kw.value for kw in call.keywords}
        out_dir = kws["out_dir"]
        assert (
            isinstance(out_dir, ast.Attribute) and out_dir.attr == "checkpoint_dir"
        ), call.lineno
        assert isinstance(kws["filename"], ast.Name), call.lineno
        filenames.add(kws["filename"].id)
    assert filenames == {"cold_winner_name", "clevel_winner_name"}

    guarded = []
    for tr in ast.walk(fn):
        if not isinstance(tr, ast.Try):
            continue
        body_calls = [
            n for stmt in tr.body for n in ast.walk(stmt)
            if isinstance(n, ast.Call) and _is_named_save_winner(n)
        ]
        if not body_calls:
            continue
        assert len(body_calls) == 1, tr.lineno
        assert all(
            _calls_record_save_failure(h) for h in tr.handlers
        ), f"try at line {tr.lineno} swallows a failed winner save"
        guarded.append(body_calls[0].lineno)
    assert sorted(guarded) == sorted(n.lineno for n in named)
