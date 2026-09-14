"""What `make test` is wired to run, read from the Makefile text.

Three gates landed on 2026-09-13 as prerequisites of the default `test`
target, and each of these tests fails the moment its wiring is undone:

  DO-37  `pool-test`: `nes_core/src/lib.rs` puts `mod pool` behind
         `#[cfg(feature = "python")]`, so `cargo check --lib`
         (`rust-check`) and `cargo test --lib` (`purity-check`) at the
         default feature set never compile the module. Every test in
         `pool.rs` therefore passed by never running until `pool-test`,
         which links with dynamic_lookup and preloads libpython, became
         a prerequisite. Five facts keep that gate honest: the module
         is feature-gated, no other prerequisite turns the feature on,
         `pool-test` runs the crate with the feature, `test` reaches it,
         and it is phony.
  BL-46  `extension-fresh-check`: nothing else in the chain rebuilds
         the extension pytest imports, so scripts/check_extension_fresh.py
         refuses when nes_core/src is newer than the installed .so.
  BL-49  `adoption-check`: scripts/check_adoption.py --gate, the inert
         registry-key census against docs/adoption_inert_allowlist.txt.
  BL-35  `self-matching-wait-check`: scripts/check_self_matching_wait.py,
         the static scan of scripts/*.sh and *.py for a wait loop that
         polls pgrep -f or ps | grep with a pattern the waiter carries.
         tests/test_check_self_matching_wait.py seeds the shape and
         holds the scan to naming the file and line; this file holds
         `make test` to running it.

Nothing here runs make, cargo or the scripts: the Makefile is parsed as
text, so this file is safe on a box that holds the lock.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAKEFILE = REPO / "Makefile"
LIB_RS = REPO / "nes_core" / "src" / "lib.rs"

POOL_FEATURE_CFG = '#[cfg(feature = "python")]'


def _logical_lines(text: str) -> list[str]:
    """Makefile lines with backslash continuations joined into one line each."""
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        if raw.endswith("\\"):
            buf += raw[:-1] + " "
            continue
        out.append(buf + raw)
        buf = ""
    if buf:
        out.append(buf)
    return out


def _makefile_lines() -> list[str]:
    return _logical_lines(MAKEFILE.read_text(encoding="utf-8"))


def _is_rule_for(line: str, target: str) -> bool:
    if line.startswith("\t") or line.lstrip().startswith("#"):
        return False
    names = line.split(":", 1)[0].split() if ":" in line else []
    return target in names and re.match(r"[^:=]+:(?!=)", line) is not None


def _rule_prerequisites(target: str) -> list[str]:
    for line in _makefile_lines():
        if _is_rule_for(line, target):
            return line.split(":", 1)[1].split()
    raise AssertionError(f"no `{target}:` rule in {MAKEFILE}")


def _rule_recipe(target: str) -> str:
    recipe: list[str] = []
    seen = False
    for line in _makefile_lines():
        if seen:
            if line.startswith("\t"):
                recipe.append(line.strip())
                continue
            break
        seen = _is_rule_for(line, target)
    if not seen:
        raise AssertionError(f"no `{target}:` rule in {MAKEFILE}")
    return " ".join(recipe)


def _phony_targets() -> set[str]:
    names: set[str] = set()
    for line in _makefile_lines():
        if line.startswith(".PHONY:"):
            names.update(line.split(":", 1)[1].split())
    return names


def _help_text() -> str:
    return _rule_recipe("help")


# --------------------------------------------------------------- DO-37


def test_pool_module_is_behind_the_python_feature():
    """The reason `pool-test` has to exist: `cargo test --lib` cannot see it."""
    lines = LIB_RS.read_text(encoding="utf-8").splitlines()
    declarations = [i for i, line in enumerate(lines) if line.strip() == "mod pool;"]
    assert declarations, f"no `mod pool;` declaration in {LIB_RS}"
    for index in declarations:
        preceding = [line.strip() for line in lines[:index] if line.strip()]
        assert preceding and preceding[-1] == POOL_FEATURE_CFG, (
            "`mod pool;` is no longer gated on the python feature; if the module "
            "now compiles by default, re-derive whether `pool-test` is still the "
            "only gate that runs its tests"
        )


def test_no_other_test_prerequisite_compiles_the_pool_module():
    """`rust-check` and `purity-check` must stay at the default feature set."""
    prerequisites = _rule_prerequisites("test")
    assert "rust-check" in prerequisites
    assert "purity-check" in prerequisites
    for target in prerequisites:
        if target == "pool-test":
            continue
        recipe = _rule_recipe(target)
        assert "--features" not in recipe and "--all-features" not in recipe, (
            f"`{target}` now selects cargo features; if it compiles `mod pool` "
            "this test's premise (pool tests run only under pool-test) is stale"
        )


def test_pool_test_target_runs_the_pool_tests_with_the_python_feature():
    recipe = _rule_recipe("pool-test")
    assert "cargo test" in recipe
    assert "--lib" in recipe
    assert "--features python" in recipe


def test_make_test_runs_the_pool_tests():
    assert "pool-test" in _rule_prerequisites("test"), (
        "`make test` no longer runs `pool-test`, so nothing in the default gate "
        "compiles or runs nes_core's concurrency tests (DO-37)"
    )


def test_pool_test_is_phony():
    """A stray file named `pool-test` would otherwise silently skip the gate."""
    assert "pool-test" in _phony_targets()


def test_pool_test_is_in_make_help():
    assert "make pool-test" in _help_text()


# --------------------------------------------------------------- BL-46


def test_make_test_checks_the_extension_is_fresh():
    assert "extension-fresh-check" in _rule_prerequisites("test"), (
        "`make test` no longer checks the installed nes_core .so against "
        "nes_core/src, so pytest can pass against a binary that never saw "
        "the edit under test (BL-46)"
    )


def test_extension_fresh_check_runs_the_checker():
    recipe = _rule_recipe("extension-fresh-check")
    assert "scripts/check_extension_fresh.py" in recipe
    assert (REPO / "scripts" / "check_extension_fresh.py").is_file()


def test_extension_fresh_check_is_phony_and_in_help():
    assert "extension-fresh-check" in _phony_targets()
    assert "make extension-fresh-check" in _help_text()


# --------------------------------------------------------------- BL-49


def test_make_test_runs_the_adoption_gate():
    assert "adoption-check" in _rule_prerequisites("test"), (
        "`make test` no longer runs `adoption-check`, so a registry key zero "
        "configs set is visible to nobody (BL-49)"
    )


def test_adoption_check_runs_the_gate_against_the_committed_allowlist():
    recipe = _rule_recipe("adoption-check")
    assert "scripts/check_adoption.py" in recipe
    assert "--gate" in recipe
    assert (REPO / "docs" / "adoption_inert_allowlist.txt").is_file()


def test_adoption_check_is_phony_and_in_help():
    assert "adoption-check" in _phony_targets()
    assert "make adoption-check" in _help_text()


# --------------------------------------------------------------- BL-35


def test_make_test_scans_for_the_self_matching_wait():
    assert "self-matching-wait-check" in _rule_prerequisites("test"), (
        "`make test` no longer runs `self-matching-wait-check`, so a wait "
        "loop that polls the process table with its own pattern lands "
        "unseen, the shape MISTAKES.md carries twice in two days (BL-35)"
    )


def test_self_matching_wait_check_runs_the_scanner():
    recipe = _rule_recipe("self-matching-wait-check")
    assert "scripts/check_self_matching_wait.py" in recipe
    assert (REPO / "scripts" / "check_self_matching_wait.py").is_file()


def test_self_matching_wait_check_is_phony_and_in_help():
    assert "self-matching-wait-check" in _phony_targets()
    assert "make self-matching-wait-check" in _help_text()
