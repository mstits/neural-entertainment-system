.PHONY: help test parity engine show launcher control-panel bench bench-hot bench-scaling bench-phases bench-all \
        build build-pgo build-pgo-apply selftest clean clean-rust train eval scoreboard \
        test-fast selftest-learning demo gui setup-check setup-game \
        ppu_layout_check ppu-batch-profile rust-check unsafe-inventory-check \
        clear-lint mechanism-check purity-check probe-purity box-free \
        pool-test extension-fresh-check self-matching-wait-check

help:
	@echo "NES-Evolve Makefile targets:"
	@echo ""
	@echo "  Build:"
	@echo "    make build             - build nes_core (release, no PGO)"
	@echo "    make build-pgo         - build + instrument + rebuild with PGO (~3 min; +81% throughput)"
	@echo "    make build-pgo-apply   - reapply cached PGO profile (~15 s; use after small nes_core edits)"
	@echo ""
	@echo "  Train (Phase 0 onward — see docs/proposals/unified_learning_thesis.md):"
	@echo "    make setup-check       - verify venv + nes_core + torch MPS, and list which"
	@echo "                             per-game ROMs are present with their exact filenames"
	@echo "    make setup-game GAME=x - validate/hash a game's ROM and capture its start-state"
	@echo "    make train GAME=mario  - headless training for the named game (mario, contra,"
	@echo "                             megaman, castlevania, zelda, metroid)"
	@echo "                             Per-game checkpoints land in checkpoints/<game_slug>/"
	@echo "    make eval GAME=mario   - load latest checkpoint, run N eval episodes, report"
	@echo "                             clear rate + furthest stage reached"
	@echo "    make demo GAME=mario   - play the best checkpoint + record demos/<game>.gif"
	@echo "    make gui               - launch the desktop GUI (pick ROM + profile, watch live)"
	@echo "    make show              - Beat the Game (Live): the live-solve window. A bare"
	@echo "                             make show runs PROFILE (default configs/smb_4_4_micro.yaml,"
	@echo "                             a World 1-2 diagnostic from a saved state), audio on clears"
	@echo "                             (make show GAME=contra or PROFILE=configs/x.yaml for others)"
	@echo "    make launcher          - the show control panel: browse every game + banked wins,"
	@echo "                             edit every show/profile knob, save/load profiles, then"
	@echo "                             launch the show in Live Solve or Replay mode"
	@echo "    make control-panel     - alias for make launcher"
	@echo "    make scoreboard        - mission-control: progress across all six games"
	@echo ""
	@echo "  Test:"
	@echo "    make test              - pytest suite (incl. slow real-emulator guards)"
	@echo "    make test-fast         - pytest suite minus slow tests (fast inner loop)"
	@echo "    make pool-test         - nes_core pool/spectator/frame-anchor tests behind"
	@echo "                             --features python, which cargo test --lib cannot"
	@echo "                             link; a make test prerequisite"
	@echo "    make extension-fresh-check"
	@echo "                           - refuse when nes_core/src is newer than the"
	@echo "                             installed .so (fix: make build); a make test prerequisite"
	@echo "    make adoption-check    - registry keys zero configs set, against the"
	@echo "                             committed docs/adoption_inert_allowlist.txt;"
	@echo "                             a make test prerequisite"
	@echo "    make self-matching-wait-check"
	@echo "                           - refuse a scripts/*.sh or *.py wait loop that"
	@echo "                             polls pgrep -f or ps | grep with a pattern the"
	@echo "                             waiter itself carries; a make test prerequisite"
	@echo "    make probe-purity      - re-measure unwitnessed reward bytes (DO-10 hash-pinned receipt)"
	@echo "    make selftest-learning - real-loop guard: vanilla_ppo learns SMB (~25s)"
	@echo "    make selftest          - GUI widget construction (headless)"
	@echo "    make parity            - nes_core vs nes-py diff harness (under 2 min)"
	@echo "    make mechanism-check RUN=<dir> [REQUIRE=redo,sil]"
	@echo "                           - VOID a run whose armed mechanisms never fired"
	@echo ""
	@echo "  Bench (single-run; thermal-sensitive, run on a cool machine):"
	@echo "    make bench             - preprocess + policy micro-benches"
	@echo "    make bench-hot         - per-layer trainer hot-path breakdown"
	@echo "    make bench-scaling     - worker-count sweep (1,4,8,...,32)"
	@echo "    make bench-phases      - CPU+APU vs PPU-pixel split inside pool_step"
	@echo "    make bench-all         - run every bench; print a summary"
	@echo ""
	@echo "  Maint:"
	@echo "    make clean             - remove cached artifacts"
	@echo "    make clean-rust        - cargo clean nes_core/target (mixed-build hazard)"

# Default game arg for `make train` / `make eval`. Override:
#   make train GAME=zelda
GAME ?= mario

setup-check: box-free
	. .venv/bin/activate && python scripts/train_game.py --setup-check

setup-game: box-free
	. .venv/bin/activate && python scripts/train_game.py --setup-game --game $(GAME)

train: box-free
	. .venv/bin/activate && python scripts/train_game.py --game $(GAME)

eval: box-free
	. .venv/bin/activate && python scripts/eval_game.py --game $(GAME)

demo: box-free
	. .venv/bin/activate && python scripts/demo_game.py --game $(GAME)

gui: box-free
	. .venv/bin/activate && python src/gui/main.py

# Live-solve campaign window (streaming entry). The default PROFILE below is
# a single-level World 1-2 diagnostic started from its own start_state_path,
# NOT SMB from power-on. Any profile with a verified `solve:` section works:
#   make show PROFILE=configs/castlevania.yaml
#   make show GAME=contra          # convenience: resolves configs/contra.yaml
PROFILE ?= configs/smb_4_4_micro.yaml
# GAME defaults to `mario` project-wide (train/eval/demo), so only treat it as
# a show override when it's given on the command line -- otherwise `make show`
# stays byte-identical, launching --profile $(PROFILE).
GAME_ARG := $(if $(filter command line,$(origin GAME)),--game $(GAME),--profile $(PROFILE))
show: box-free
	. .venv/bin/activate && caffeinate -dis python scripts/live_solve_show.py $(GAME_ARG)

# The show control panel: a persistent settings GUI over the catalog
# (browse every game, its start-state thumbnail + banked wins, edit every
# show/profile knob, save/load self-contained profiles, then Launch the
# show in Live Solve or Replay mode as a non-blocking subprocess).
launcher control-panel: box-free
	. .venv/bin/activate && python scripts/show_launcher.py

scoreboard:
	. .venv/bin/activate && python scripts/scoreboard.py

# T1 diagnosis dispatch (DIAGNOSIS_DISPATCH_T1_2026-12-17.md): print the
# agent-ready brief for a stalled run. `make diagnose RUN=runs/<dir>`
# builds the bundle on the spot; an existing bundle JSON from
# --diagnose-bundle-dir can be passed with BUNDLE= instead.
.PHONY: diagnose
diagnose:
	. .venv/bin/activate && python scripts/diagnose_stall.py $(if $(BUNDLE),--bundle $(BUNDLE),--run $(RUN))

# One heavy job on this box at a time. The lock lives outside every
# checkout (NES_BOX_LOCK, else ~/.local/state/nes/box.lock), so a suite
# or a build started in a scratch clone sees the registered run holding
# the live tree. Exit 3 means held; the holder line names the owner and
# the reason. See src/utils/box_lock.py.
#
# Every target below that starts heavy work names this as a
# prerequisite, and make is not the only door: the heavy entry points
# call `box_lock.guard` themselves, so a bare
# `python scripts/live_solve_show.py` and the launcher's own
# subprocess.Popen refuse on the same evidence. Adding a heavy target
# without `box-free` fails tests/test_box_entry_point_guards.py.
#
# box_lock.py and run_lock.py are stdlib only, so the guard resolves an
# interpreter rather than requiring the venv: a scratch clone has no
# .venv, and a scratch clone is exactly the case this lock was written
# for. If neither the venv python nor python3 on PATH exists the recipe
# still exits nonzero, so the guard stays fail-closed.
box-free:
	@if [ -x .venv/bin/python ]; then BOX_PY=.venv/bin/python; else BOX_PY=python3; fi; \
	"$$BOX_PY" src/utils/box_lock.py require-free --me make

rust-check: box-free
	cd nes_core && cargo check --lib

# Mechanical gate on nes_core/SECURITY.md's per-file `unsafe` inventory:
# fails if a file under nes_core/src has `unsafe` but no entry in the
# doc, if a doc entry names a file no longer in the tree, or if a
# per-file count has drifted beyond a small tolerance. This is what
# should have caught the doc claiming "three call sites in the entire
# crate" for ~4 months while the real count grew to 155 across 11
# files -- see nes_core/SECURITY.md and scripts/check_unsafe_inventory.py.
unsafe-inventory-check:
	.venv/bin/python scripts/check_unsafe_inventory.py

# Refuse a solve profile that declares clear machinery it cannot fire, and
# name every profile whose `solutions` count is a compile-time constant
# rather than a search outcome. See scripts/clear_reachability.py for why
# `() > ()` made 40 of 45 profiles structurally unable to bank a win.
clear-lint:
	@.venv/bin/python scripts/clear_reachability.py --all --quiet
	@echo "  (drop --quiet for the per-profile listing, including every"
	@echo "   profile whose solution count is a constant)"

# Refuse a RUN whose armed mechanisms never fired. Returns VOID (not FAIL)
# for any mechanism that announced itself and whose own counter never moved
# for the whole run, and UNAUDITABLE for one that emits no counter at all --
# because a counter at zero is a null result while zero observations of a
# counter is ignorance. ReDo logged `recycled 0 cum 0` on ~2,000 per-iteration
# checks across all 8 v27+v28 runs while being registered as one of two
# variables; see docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md section 6.
#
#   make mechanism-check RUN=runs/v27_fresh_recovery REQUIRE=redo
mechanism-check:
	@.venv/bin/python scripts/check_mechanism_receipt.py $(RUN) \
	    $(if $(REQUIRE),--require $(REQUIRE),)

# Refuse a RAM address this repo formally quarantined that is still live
# in the layer that EXECUTES. A `quarantined_external_knowledge:` block in
# configs/ retracts the documentation claim; it does not touch the Rust
# constant or the Python literal that actually runs. This target closes
# that gap tree-wide — configs, Rust, Python, tests — and fails on any live
# use that is not disclosed in
# docs/purity/engine_quarantine_disclosures.yaml. It lives under tests/
# rather than scripts/ on purpose: `test_no_source_file_reads_the_
# quarantine_key` forbids any PRODUCTION path from reading a quarantine
# block, and a checker that enforces the quarantine must not become the
# one thing that consumes it. Run it bare for the per-site listing,
# ENFORCED and reported alike:
#
#   .venv/bin/python tests/purity_engine_scan.py
# The Rust half of the purity gate. `rust-check` above runs `cargo check`,
# which compiles but runs NOTHING — so the five `win_witness_guard` tests
# (the only ones that DRIVE each reward arm through the byte its ledger row
# names, and prove the disarmed arms cannot report success) were not in any
# default gate. They run in well under two seconds.
purity-check: box-free
	@.venv/bin/python tests/purity_engine_scan.py --check
	@cd nes_core && cargo test --lib win_witness_guard --quiet

# Re-measure the bytes rewards.rs asserts win/boss semantics for, on ROMs
# this repo has never witnessed the event on (scripts/probe_unwitnessed_
# bytes.py). DO-10 hash-pinned: every receipt records the rom_sha256 and
# start_state_sha256 it actually read, so a swapped ROM with the same
# filename cannot stand in for the receipt undetected.
probe-purity: box-free
	@.venv/bin/python scripts/probe_unwitnessed_bytes.py

mistakes-check:
	@.venv/bin/python scripts/mistakes_tally.py --check > /dev/null || \
	  (.venv/bin/python scripts/mistakes_tally.py --check; exit 1)

# Adoption gate, a `test:` prerequisite: the registry keys zero configs
# set, checked against docs/adoption_inert_allowlist.txt. That file
# pins the inert set as it stood on 2026-09-13 (25 keys), the accepted
# red state. A key not on the list fails `make test`; a listed key that
# gains a config fails too until its line is deleted, so the list only
# shrinks. The full census (lockless writers under runs/ and
# checkpoints/, solve: key drift, glob readers with no quarantine
# awareness) is the bare script without --gate; it still exits 1 on
# findings this repo has today, and nothing has accepted those.
.PHONY: adoption-check
adoption-check:
	@.venv/bin/python scripts/check_adoption.py --gate

# Lineage guard for the four banked LEARNED rates: each run manifest's
# own recorded profile pointer, that profile's checkpoint_scale, every
# recorded phase config, and the run's metrics.jsonl, checked for the
# dense x-ladder ever having paid. Standalone, NOT a `test:`
# prerequisite: it reads runs/ and checkpoints/, both gitignored, so a
# clean checkout would fail it for want of inputs rather than for a real
# finding. The checkout-safe half of the same evidence (the four
# committed profiles, plus the guard's detectors against tmp fixtures)
# is tests/test_check_learned_lineage.py, which the suite does collect.
.PHONY: lineage-check
lineage-check:
	@.venv/bin/python scripts/check_learned_lineage.py > /dev/null || \
	  (.venv/bin/python scripts/check_learned_lineage.py; exit 1)

# Coordination layer self-tests, not wired into `test:` as a prerequisite.
.PHONY: worktree-census git-safe-selftest census-selftest
worktree-census:
	@.venv/bin/python scripts/worktree_census.py --repo .

git-safe-selftest:
	@bash tests/test_git_safe.sh

census-selftest:
	@.venv/bin/python tests/test_worktree_census.py

# The extension pytest imports is whatever `make build` last wrote into
# the venv: nothing in this chain rebuilds it, and rust-check installs
# nothing. Refuse when any nes_core source is newer than the installed
# .so, naming the .so by the build id run manifests record, so a Rust
# edit cannot pass pytest against last week's binary. Fix: make build.
extension-fresh-check:
	@.venv/bin/python scripts/check_extension_fresh.py

# A wait loop in scripts/ that polls `pgrep -f <word>` or `ps | grep
# <word>` with the word spelled out matches its own shell, or its own
# grep, or any monitor that quotes it, and reads a quiet box as busy
# until it is killed (MISTAKES.md 2026-09-08 and 2026-09-09, the same
# mechanism in two files). The 2026-09-08 fix reached one script; this
# scan reads every scripts/*.sh and *.py and names the file and line.
# Fix: bracket one character of the pattern, or wait on a pid file,
# `box_lock.py wait`, or `proc_shape.py busy`.
self-matching-wait-check:
	@.venv/bin/python scripts/check_self_matching_wait.py

# pool-test runs last among the prerequisites: it is the only one that
# compiles and runs the whole crate, so the cheap refusals come first.
# Small frame-resize matrices can spend more time scheduling BLAS workers
# than computing. Scope the default to pytest, leaving training untouched.
test: box-free rust-check extension-fresh-check unsafe-inventory-check self-matching-wait-check clear-lint purity-check mistakes-check adoption-check pool-test
	. .venv/bin/activate && OPENBLAS_NUM_THREADS=$${OPENBLAS_NUM_THREADS:-1} pytest tests/ -q --timeout=120

test-fast: box-free
	. .venv/bin/activate && OPENBLAS_NUM_THREADS=$${OPENBLAS_NUM_THREADS:-1} pytest tests/ -q -m "not slow" --timeout=120

selftest-learning: box-free
	. .venv/bin/activate && pytest tests/test_learning_regression.py -q -m slow --timeout=180 -s

parity: box-free
	. .venv/bin/activate && pytest tests/parity/ -q -m parity --timeout=60

# Pool/spectator/frame-anchor lib tests live behind `--features python`,
# whose extension-module linking drops libpython from test binaries —
# they are invisible to plain `cargo test --lib`. This target links with
# dynamic_lookup and preloads the venv's libpython so they actually run.
# Single-threaded: the spectator pacing tests assert wall-clock bands.
# A `test:` prerequisite since DO-37 landed. Two operational rules, both
# measured: put no SIP-protected binary in front of this target (`nice`
# is one) or the test binary aborts before `main` with no `test result:`
# line, and never run it while a pytest shares the venv. To lower
# priority, renice the shell instead.
pool-test: box-free
	CARGO_TARGET_DIR=/tmp/nes_pool_test_target \
	RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
	DYLD_INSERT_LIBRARIES=$$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('LIBDIR'))")/libpython3.11.dylib \
	cargo test --manifest-path nes_core/Cargo.toml --lib --features python -- --test-threads=1

# ROM-library scan: probe every ROM in a directory for load/reset/step
# panics and timeouts, then re-probe every `ok` ROM for a frozen (static)
# screen. See scripts/rom_library_scan.py module docstring.
.PHONY: rom-scan rom-scan-static-selftest
rom-scan: box-free
	. .venv/bin/activate && python scripts/rom_library_scan.py \
	  --roms-dir roms --out scan_results --workers 8

rom-scan-static-selftest: box-free
	. .venv/bin/activate && pytest tests/test_rom_library_scan_static.py -v

# `asm_cpu` (AArch64 6502 fast path) is ON by default here, and that is a
# deliberate, receipted decision — not drift. Rationale, the list of which
# ROMs/mappers are lockstep-verified clean vs unverified, and the rule for
# when `disable_asm_cpu` is a real safety net vs superstition:
#   docs/research/ASM_CPU_STATUS_2026-08-25.md
# Do not flip this default without re-reading that doc; an older memory
# claiming "default builds skip asm_cpu" is stale (it never held in this
# repo's history) and the fidelity premise behind it is refuted by the
# nes_core/tests/asm_vs_slow_*.rs family.
build: box-free
	(cd nes_core && ../.venv/bin/maturin develop --release --features "python,asm_cpu")

build-pgo: box-free
	bash scripts/pgo_build.sh full

build-pgo-apply: box-free
	bash scripts/pgo_build.sh apply

# Event-driven-PPU campaign (docs/proposals/ppu_event_driven_catchup.md).
# Rung-0 layout gate: fail if a rung changed the machine code of the hot
# Ppu::tick body. Regenerate the golden only on an intentional,
# gate-passing tick change: bash scripts/ppu_layout_check.sh regen
ppu_layout_check: box-free
	bash scripts/ppu_layout_check.sh check

# Rung-0 batchable-fraction measurement for one ROM+state. Example:
#   make ppu-batch-profile ROM="roms/zelda.nes" STATE="roms/zelda_start_ctrl.state.bin"
ROM ?= roms/Super Mario Bros. (World).nes
STATE ?=
ppu-batch-profile: box-free
	(cd nes_core && cargo build --release --features ppu_batch_stats --example ppu_batch_profile)
	PROF_ROM="$(ROM)" PROF_STATE="$(STATE)" \
	  nes_core/target/release/examples/ppu_batch_profile

bench: box-free
	. .venv/bin/activate && python scripts/bench.py

bench-hot: box-free
	. .venv/bin/activate && python scripts/bench_hot_path.py --workers 16 --steps 200 --frame-skip 16

bench-scaling: box-free
	. .venv/bin/activate && python scripts/bench_worker_scaling.py

bench-phases: box-free
	. .venv/bin/activate && python scripts/bench_emulator_phases.py

bench-all: bench-hot bench-scaling bench-phases
	@echo "=== done; see docs/proposals/pgo_results.md for the perf shape ==="

selftest: box-free
	. .venv/bin/activate && QT_QPA_PLATFORM=offscreen python tests/gui_selftest.py

clean:
	rm -rf .pytest_cache __pycache__ **/__pycache__ **/**/__pycache__
	find . -name "*.pyc" -delete

clean-rust: box-free
	cd nes_core && cargo clean

# Provenance gate for Learned-ledger training inputs (see CLAIMS.md):
# allowlist integrity, quarantine intact, no profile references
# quarantined artifacts. Run before any Learned-ledger training run
# and before publishing any number.
engine:
	@. .venv/bin/activate && python scripts/engine_status.py

engine-check:
	@. .venv/bin/activate && python scripts/engine_status.py --check

provenance-check:
	.venv/bin/python scripts/provenance_check.py

# Cold-boot replay of the banked flagship tape (docs/receipts/full_run/
# full_tape.npy) against every level boundary in receipts.json, writing a
# dated JSON receipt with full build provenance. Takes 2-4 minutes; not a
# `test` prerequisite for that reason. Run after any nes_core change that
# could touch emulation fidelity.
verify-full-run: box-free
	.venv/bin/python scripts/verify_full_run.py
