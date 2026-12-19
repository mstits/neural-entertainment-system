"""Extended pins for the GA checkpoint poison guard + curriculum stamp.

AUTHORED STATICALLY 2026-12-18 — run before merge.

Covers the `trainer_state` half of `save_checkpoint_atomic`'s
finiteness refusal (src/training/checkpointing.py) and the
`ga_generation` stamp it writes into curriculum.json. The
population-side refusal and the plain finite-accept are already pinned
in tests/test_ga_path_defects_2026_12_17.py; this file mirrors that
file's shell fixtures and nothing-written assertion style.

  * U18 (2026-12-17 audit): the genomes are not the only numerics in
    the GA payload — `trainer_state` embeds the shared Adam's
    `exp_avg`/`exp_avg_sq` moments and the RND module's state_dict, and
    a NaN moment LOADS fine and only detonates as NaN on the first
    post-resume step. Both sections are held to the same refusal
    contract, and a refused save writes NOTHING (the last GOOD
    checkpoint stays the rollback point and the curriculum cannot
    advance past it).
  * The `ga_generation` stamp: every successful save stamps the GA's
    generation into curriculum.json (checkpointing.py is the sole
    writer of that file) so the resume-side pairing guard in
    `Trainer.run` can refuse a curriculum written AHEAD of the
    gen_*.pt it is paired with. The stamp is omitted when the GA-like
    carries no integer `generation` (test fakes) — a legacy
    curriculum.json without the stamp skips the guard.

SKIPPED BY DESIGN (per the audit brief): the resume-side "corrupt
checkpoint/curriculum pairing" refusal itself (`ga_generation` greater
than the checkpoint's own generation -> ValueError) is inline in
`Trainer.run`'s GA resume block and needs a booted Trainer +
checkpoint_dir + loaded population to reach — not unit-testable
without a monster fixture. The checkpointing-side stamp below is the
half this file pins.

Static-analysis-friendly: no ROM, no pool, no emulator.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import torch

from src.training.genetic_algorithm import GeneticAlgorithm


class _GenomeShell:
    def __init__(self, sd: dict) -> None:
        self.state_dict = sd


class _TinyNet(torch.nn.Module):
    """Deterministic same-weights-every-time factory net (GA tests)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 3, bias=True)


def _factory() -> _TinyNet:
    return _TinyNet()


def _ga_shell(population: list, generation=None) -> types.SimpleNamespace:
    """GA-like covering what save_checkpoint_atomic touches: the
    defensively-read `population`, the `save_checkpoint` call, and —
    optionally — the integer `generation` the curriculum stamp reads."""

    def _save(path: str) -> None:
        Path(path).write_bytes(b"ga-payload")

    ga = types.SimpleNamespace(population=population, save_checkpoint=_save)
    if generation is not None:
        ga.generation = generation
    return ga


class _CurrShell:
    def state_dict(self) -> dict:
        return {"stage": 1}


def _finite_trainer_state() -> dict:
    """The layout _save_checkpoint builds: RNG streams + the shared
    Adam's per-param moments + the RND module's state_dict."""
    return {
        "rng_state": {"marker": 1},
        "optimizer_state_dict": {
            "state": {
                0: {
                    "exp_avg": torch.zeros(3),
                    "exp_avg_sq": torch.zeros(3),
                    "step": torch.tensor(1.0),
                },
            },
            "param_groups": [],
        },
        "rnd_state_dict": {"predictor.fc.weight": torch.zeros(2, 4)},
    }


# ---------------------------------------------------------------------------
# trainer_state poison guard: NaN in the optimizer moments
# ---------------------------------------------------------------------------

def test_ga_save_refuses_nan_in_optimizer_moments(tmp_path: Path) -> None:
    """A NaN Adam moment must refuse the WHOLE save — GA file AND
    curriculum.json — so the last good checkpoint stays the rollback
    point (a NaN moment loads fine and only detonates on the first
    post-resume step)."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})])
    bad = _finite_trainer_state()
    bad["optimizer_state_dict"]["state"][0]["exp_avg"] = torch.tensor(
        [0.1, float("nan"), 0.0])
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00001.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
        trainer_state=bad,
    )
    assert out is False
    # NOTHING was written — not the GA file, not curriculum.json, not a
    # leftover .tmp from a half-started atomic dance.
    assert list(tmp_path.iterdir()) == []


def test_ga_save_refuses_nan_in_rnd_state(tmp_path: Path) -> None:
    """The RND module's state_dict is the other numeric section the
    payload embeds; a NaN there is held to the same refusal contract."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})])
    bad = _finite_trainer_state()
    bad["rnd_state_dict"] = {
        "predictor.fc.weight": torch.tensor([[1.0], [float("nan")]]),
    }
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00002.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
        trainer_state=bad,
    )
    assert out is False
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# a fully finite payload still saves
# ---------------------------------------------------------------------------

def test_ga_save_accepts_finite_trainer_state(tmp_path: Path) -> None:
    """The guard must be a refusal of non-finite payloads only: the
    exact layout the trainer builds (moment tensors + a scalar step +
    RND state + rng streams) saves True and round-trips under
    `trainer_state` in the GA file."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = GeneticAlgorithm(population_size=2, network_factory=_factory)
    ga.initialize()
    state = _finite_trainer_state()
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00003.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
        trainer_state=state,
    )
    assert out is True
    assert (tmp_path / "gen_00003.pt").exists()
    assert (tmp_path / "curriculum.json").exists()
    data = torch.load(
        str(tmp_path / "gen_00003.pt"), map_location="cpu",
        weights_only=False,
    )
    # Tensors in the payload — compare with torch.equal (dict __eq__
    # against multi-element tensors is truth-ambiguous).
    loaded = data["trainer_state"]
    assert set(loaded) == set(state)
    assert loaded["rng_state"] == {"marker": 1}
    _opt = loaded["optimizer_state_dict"]["state"][0]
    assert torch.equal(_opt["exp_avg"], torch.zeros(3))
    assert torch.equal(_opt["exp_avg_sq"], torch.zeros(3))
    assert torch.equal(_opt["step"], torch.tensor(1.0))
    assert torch.equal(
        loaded["rnd_state_dict"]["predictor.fc.weight"], torch.zeros(2, 4))


# ---------------------------------------------------------------------------
# the ga_generation stamp in curriculum.json
# ---------------------------------------------------------------------------

def test_ga_generation_stamp_lands_in_curriculum(tmp_path: Path) -> None:
    """Every successful save stamps the GA's generation into
    curriculum.json alongside the curriculum's own state — the cursor
    the resume-side pairing guard compares against the checkpoint."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})], generation=7)
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00007.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
    )
    assert out is True
    stamp = json.loads((tmp_path / "curriculum.json").read_text())
    assert stamp == {"stage": 1, "ga_generation": 7}


def test_ga_generation_stamp_omitted_for_generationless_ga(
    tmp_path: Path,
) -> None:
    """A GA-like without a `generation` attribute (the test fakes the
    docstring calls out) must not gain a stamp — a legacy
    curriculum.json without the key is exactly what lets the resume
    guard skip instead of misfiring."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})])
    assert not hasattr(ga, "generation")
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00001.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
    )
    assert out is True
    stamp = json.loads((tmp_path / "curriculum.json").read_text())
    assert stamp == {"stage": 1}
    assert "ga_generation" not in stamp


def test_ga_generation_stamp_omitted_for_bool_generation(
    tmp_path: Path,
) -> None:
    """`True` IS an int to isinstance — the stamp's guard excludes bools
    explicitly, so a bool `generation` must not stamp a bogus 1."""
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})], generation=True)
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00001.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
    )
    assert out is True
    stamp = json.loads((tmp_path / "curriculum.json").read_text())
    assert "ga_generation" not in stamp
