"""Trainer-side wiring for the top-k curriculum advance gate.

The CurriculumManager only stores/filters; the trainer is what ranks the
generation's genomes by fitness and tags each episode with its top-k
membership before flushing. These tests exercise the real
`Trainer._record_curriculum_episodes` ranking path (via `__new__` + stamp,
the same pattern as test_freeze_pre_ppo_elite) so the attribution — clears
credited to top-k genomes, a lucky non-elite clear ignored — is pinned
without spinning up the emulator/network.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.training.curriculum import CurriculumManager, CurriculumStage
from src.training.trainer import Trainer


def _stages() -> list[CurriculumStage]:
    return [
        CurriculumStage(name="s1", levels=["1-1"], advance_threshold=0.8, min_episodes=10),
        CurriculumStage(name="s2", levels=["1-1", "1-2"], advance_threshold=0.8, min_episodes=10),
    ]


def _stub(cm: CurriculumManager) -> Trainer:
    t = Trainer.__new__(Trainer)
    t.curriculum = cm
    return t


def test_flush_credits_only_top_k_genomes() -> None:
    """Ranking is by mean fitness; only the top-k genomes' episodes enter the
    gate history, and a lower-fitness genome's lucky clear is excluded."""
    cm = CurriculumManager(stages=_stages(), top_k_gate=2)
    t = _stub(cm)
    # 5 genomes; top-2 by fitness are indices 0 and 2.
    pop = [SimpleNamespace(fitness=f) for f in (100.0, 5.0, 90.0, 3.0, 2.0)]
    # (level, success, global_genome_index). Index 1 (fitness 5) "clears" but
    # is NOT top-k, so it must be ignored; indices 0 and 2 are the elite.
    records = [
        ("1-1", True, 0),   # elite clear -> counts
        ("1-1", True, 1),   # non-elite lucky clear -> ignored
        ("1-1", True, 2),   # elite clear -> counts
        ("1-1", False, 3),  # non-elite fail -> ignored
        ("1-1", False, 4),  # non-elite fail -> ignored
    ]
    t._record_curriculum_episodes(pop, records)

    # Exactly the two elite episodes landed in the gate history.
    assert list(cm._stage_success_history["1-1"]) == [True, True]
    # Every episode still counted toward the min_episodes floor.
    assert cm.episodes_in_stage == 5


def test_flush_gate_moves_once_elite_sample_is_enough() -> None:
    """Across enough episodes the elite clears push stage_success_rate above 0
    (and the threshold), where the whole-population mean would stay stuck."""
    cm = CurriculumManager(stages=_stages(), top_k_gate=3)
    t = _stub(cm)
    pop = [SimpleNamespace(fitness=float(100 - i)) for i in range(30)]  # 0..2 elite
    # Six "generations" worth of a single-level population: the top-3 clear
    # every episode, everyone else fails. 6 gens * 3 elite = 18 elite clears.
    for _gen in range(6):
        records = [("1-1", i < 3, i) for i in range(30)]
        t._record_curriculum_episodes(pop, records)

    assert cm.stage_success_rate() == pytest.approx(1.0)
    assert cm.maybe_advance() is True
    assert cm.current_stage.name == "s2"


def test_flush_legacy_records_every_episode_in_order() -> None:
    """With no gate the flush records every episode, in the collected order,
    ignoring fitness entirely — identical to the old inline recording."""
    cm = CurriculumManager(stages=_stages())  # top_k_gate is None
    t = _stub(cm)
    pop = [SimpleNamespace(fitness=float(i)) for i in range(4)]
    records = [
        ("1-1", True, 0),
        ("1-1", False, 1),
        ("1-1", True, 2),
        ("1-1", False, 3),
    ]
    t._record_curriculum_episodes(pop, records)
    assert list(cm._stage_success_history["1-1"]) == [True, False, True, False]
    assert cm.episodes_in_stage == 4


# --------------------------------------------------------------------
# Stage parsing: per-stage advance gates (2026-12-17).
#
# The 2026-12-17 config conversion moved 19 profiles onto explicit
# `stage_N` dicts carrying per-stage `advance_threshold`/`min_episodes`,
# but the reader below kept hardcoding 0.8/50 -- the converted configs
# ran with the fallback gate, not the values they declare. These tests
# pin the post-fix contract: declared values win, absent values keep
# the historical 0.8/50, invalid values fail closed.
# --------------------------------------------------------------------

def _parse_stages(spec: dict) -> list[CurriculumStage]:
    # _build_curriculum_stages reads only `spec`; __new__ + call keeps
    # the parser testable without booting an emulator/pool (same
    # pattern as the flush tests above).
    return Trainer.__new__(Trainer)._build_curriculum_stages(spec)


def test_per_stage_advance_gate_values_are_honored() -> None:
    """A converted profile's declared 0.5/200 reach the CurriculumStage,
    not the hardcoded 0.8/50 the reader used to substitute."""
    stages = _parse_stages({
        "stage_1": {
            "levels": ["1-1"],
            "advance_threshold": 0.5,
            "min_episodes": 200,
        },
    })
    assert len(stages) == 1
    assert stages[0].advance_threshold == 0.5
    assert stages[0].min_episodes == 200


def test_absent_per_stage_values_keep_the_legacy_0_8_50_gate() -> None:
    """Backward compat: flat and rich-dict stages written before the
    per-stage keys existed must keep parsing to the historical
    hardcoded 0.8/50 pair -- no profile's gate moves silently."""
    stages = _parse_stages({
        "stage_1": ["1-1"],                       # legacy flat form
        "stage_2": {"levels": ["1-2"]},           # rich dict, no gates
        "stage_3": {"levels": ["1-3"], "start_state": "roms/mario_1-3.state.bin"},
    })
    assert [(s.advance_threshold, s.min_episodes) for s in stages] == [
        (0.8, 50), (0.8, 50), (0.8, 50),
    ]
    assert stages[2].start_state_path == "roms/mario_1-3.state.bin"


def test_mixed_stages_declare_their_own_gates_independently() -> None:
    """Each rich stage's gate is read from that stage's own entry, and
    a neighbouring stage's declaration must not leak into it."""
    stages = _parse_stages({
        "stage_1": {"levels": ["1-1"], "advance_threshold": 0.3, "min_episodes": 10},
        "stage_2": {"levels": ["1-2"], "advance_threshold": 0.9, "min_episodes": 500},
        "stage_3": ["1-3"],  # flat neighbour stays on the fallback
    })
    assert [(s.advance_threshold, s.min_episodes) for s in stages] == [
        (0.3, 10), (0.9, 500), (0.8, 50),
    ]


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.01, 2, "0.5", True])
def test_invalid_advance_threshold_fails_closed(bad) -> None:
    """A gate the reader would have silently ignored pre-fix must now
    refuse to build the curriculum at all -- 0.0 makes the stage
    unadvanceable, > 1.0 and non-numeric values are config typos, and
    bools are YAML `true`/`false`, not 1/0."""
    with pytest.raises(ValueError, match="stage_1.*advance_threshold"):
        _parse_stages({
            "stage_1": {"levels": ["1-1"], "advance_threshold": bad},
        })


@pytest.mark.parametrize("bad", [0, -3, 0.5, "200", True])
def test_invalid_min_episodes_fails_closed(bad) -> None:
    """min_episodes < 1 (or fractional / non-numeric / bool) must raise
    naming the stage -- the floor guards against advancing on a sample
    too small to mean anything, so a zero floor is a silent gate
    removal, the exact failure class this change closes."""
    with pytest.raises(ValueError, match="stage_1.*min_episodes"):
        _parse_stages({
            "stage_1": {"levels": ["1-1"], "min_episodes": bad},
        })
