"""nes-py wrapped to look like `nes_core.NESEnvironment` for the GUI
play window. nes_core's emulator core has a long-standing CPU/PPU
timing divergence from nes-py that breaks SMB / Zelda / Contra
gameplay (Mario falls through floor, Link can't transition screens).

Until the nes_core core bug is fixed (multi-day PPU/CPU/timing dive),
this adapter lets the Play window use nes-py — which we know plays
these games correctly — without touching the rest of the codebase.

API mirrors `nes_core.NESEnvironment`:
  * `__init__(rom_path, frame_skip=1)` — accepts the same kwargs we
    actually use; ignores anything we don't. Exception:
    `start_state_path` is REFUSED at construction (nes-py has no
    savestate loader, so honoring it is impossible and ignoring it
    would silently record demos of the wrong content -- same
    fail-loud rule as `rust_pool_adapter.RustPool`).
  * `reset()` → returns the first frame as a numpy uint8 (240, 256, 3).
  * `step(action_bitmask)` → returns `(frame, done)`, matching nes_core.
    Skips frames per `frame_skip`.
  * `get_frame()` → last rendered frame.
  * `get_ram_range(start, end)` → numpy uint8 view of RAM[start:end]
    (raises ValueError out of range, matching nes_core).
  * `get_ram(addr)` → single byte.

Button bitmask layout matches nes_core / `frame_utils.py`:
  RIGHT 0x80 LEFT 0x40 DOWN 0x20 UP 0x10
  START 0x08 SELECT 0x04 B 0x02 A 0x01

Toggle the GUI to use this via env var:
    NES_PY_BACKEND=1 python -m src.gui.main
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import nes_py


class NESpyEnvironment:
    def __init__(
        self, rom_path, frame_skip: int = 1, start_state_path=None, **_unused,
    ):
        # nes-py's NESEnv always cold-boots; it cannot load a savestate.
        # Silently ignoring start_state_path here meant the Play window
        # recorded demos of the title screen / wrong level and the S-key
        # wrote a legacy action tape of the wrong content (2026-12
        # audit). Mirror rust_pool_adapter: refuse loudly at
        # construction instead of letting a caller believe warm-start
        # happened. Checked BEFORE NESEnv is built so the refusal costs
        # no emulator boot.
        if start_state_path is not None:
            raise ValueError(
                f"start_state_path={start_state_path!r} is not supported by "
                "the nes-py backend: NESEnv cannot load savestates, so "
                "proceeding would cold-boot and silently record demos of "
                "the wrong content. Warm-start is verified only on the "
                "nes_core backend -- run without NES_PY_BACKEND=1 or drop "
                "start_state_path to cold-boot deliberately."
            )
        self._env = nes_py.NESEnv(str(rom_path))
        self._frame_skip = max(1, int(frame_skip))
        self._last_frame: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        frame = self._env.reset()
        # nes-py returns (240, 256, 3) uint8 RGB. Same as nes_core.
        self._last_frame = np.asarray(frame, dtype=np.uint8)
        return self._last_frame

    def step(self, action: int) -> tuple[np.ndarray, bool]:
        frame = None
        done = False
        for _ in range(self._frame_skip):
            r = self._env.step(int(action))
            # L2 (2026-12-17): detect the gym API version by tuple
            # LENGTH, not by assuming. The old code treated any
            # non-4-tuple as "5-tuple, take r[2] = terminated" and
            # silently DROPPED `truncated` -- a time-limit truncation
            # (5-tuple API, gym >= 0.25) then never registered as
            # done and the episode kept stepping past its end.
            if len(r) == 5:
                # gym 5-tuple: (obs, reward, terminated, truncated, info).
                frame, _reward, terminated, truncated, _info = r
                done = bool(terminated) or bool(truncated)
            else:
                # gym 4-tuple: (obs, reward, done, info). Older nes-py.
                frame, _reward, done, _info = r
            if done:
                break
        self._last_frame = np.asarray(frame, dtype=np.uint8)
        return self._last_frame, bool(done)

    def close(self) -> None:
        # L4 (2026-12-17): the Play window's teardown used to swallow
        # an AttributeError here every close (this adapter had no
        # close() at all). nes-py's NESEnv is a gym.Env and does
        # expose close() -- call it when present so its pygame/SDL
        # resources release like every other backend's; absence stays
        # a silent no-op for robustness against nes-py version drift.
        env_close = getattr(self._env, "close", None)
        if env_close is not None:
            env_close()

    def get_frame(self) -> np.ndarray:
        if self._last_frame is None:
            return np.zeros((240, 256, 3), dtype=np.uint8)
        return self._last_frame

    def get_ram_range(self, start: int, end: int) -> np.ndarray:
        # nes_core raises ValueError on a bad range (python.rs
        # get_ram_range: `end <= start || end > 0x0800`); mirror it so
        # both backends agree at the API edge. The old numpy-slice
        # truncation silently returned the wrong bytes for an
        # out-of-range window instead of failing loud.
        if end <= start or end > 0x0800:
            raise ValueError("RAM range out of bounds (0..=0x800)")
        return np.asarray(self._env.ram[start:end], dtype=np.uint8)

    def get_ram(self, addr: int) -> int:
        return int(self._env.ram[addr])
