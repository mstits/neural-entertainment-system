# nes_core

The in-tree Rust NES emulator supplies the console, parallel worker pool,
save states, reward functions and audio mixer. Python imports the PyO3
extension as `nes_core`. The [architecture guide](../docs/ARCHITECTURE.md)
maps the implementation to the training, search and replay paths.

## Build and inspect

Run these commands from the **repository root** after
[macOS setup](../README.md#quickstart). Rebuild the extension whenever
Rust changes. A standalone Cargo build does not install the Python wheel.

```sh
make build
make extension-fresh-check
.venv/bin/python -c 'import nes_core as n; print(n.supported_mappers()); print(n.reward_ids())'
```

The release build enables `python,asm_cpu`. The Rust interpreter is the
reference path. On AArch64 the assembly implementation accelerates CPU
execution. For Rust-only work run `cargo build --release` in `nes_core/`.
When a build appears stale, check the active virtual environment and
extension freshness before interpreting new results.

## Python interface

| API | Use |
| --- | --- |
| `NESEnvironment(rom_path, frame_skip=4)` | One console. `step(mask)` returns an RGB frame and a completion flag. |
| `get_frame()` | Read a 240 by 256 by 3 RGB array without advancing time. |
| `save_state()` and `load_state(blob)` | Snapshot and restore a compatible machine state. |
| `Pool(rom_path=path, num_workers=n, frame_skip=4)` | One worker per instance for batched simulation. |
| `Pool.step_all(masks)` | One four-field tuple per worker. See [pool data flow](../docs/ARCHITECTURE.md#data-flow-for-a-pool-step). |
| `cpu_state()`, `get_ram(addr)`, `get_ram_range(start, end)` | Single-environment diagnostics. The pixel-only controller consumes none of these. |

Snapshots use a versioned prefix and a serialized body. The
[serializer](src/serialize/mod.rs) supports older layouts. Some historic
start files contain button sequences. See [loader behavior](SECURITY.md)
before migrating files. For reproducible experiments retain source hashes,
controller cadence and expected events. Serialized byte length can change.

## Validate

```sh
(cd nes_core && cargo test --features asm_cpu --test nestest_validation)
(cd nes_core && cargo test --test nes20_prg_ram_sizing)
make pool-test
make parity
```

The CPU trace is included. Some parity and mapper tests need local games
or reference software. Use the [current issues](KNOWN_ISSUES.md),
[security notes](SECURITY.md) and [validation guide](../docs/README.md#validation)
to interpret failures. The mapper registry measures implemented IDs.
The [boot census](../docs/receipts/rom_census/axrom_recheck_2026-12-23.md)
measures framebuffer motion, a separate property.
