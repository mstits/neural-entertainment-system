"""
Neural Entertainment System (NES) GUI entry point.

Launches the PyQt6 main window. When the user clicks Start, launches a
training Thread in the same process and opens the emulator grid window.

All coupling between trainer and GUI is in-process:
  * The trainer owns a `nes_core.Pool` (Rust, rayon-parallel) which runs
    N NES instances inside the GUI process.
  * Frames flow trainer → GUI via a thread-safe callback (`frame_sink`).
  * Metrics, reward updates, audio mixer, and narrator captions go
    through plain `queue.Queue` instances — no multiprocessing.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

# Repo root on sys.path so `import src...` resolves when this file is run
# directly (`python src/gui/main.py` / `make gui`) — running a script puts
# only its own directory on the path, not the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.gui.audio_mixer_window import AudioMixerWindow
from src.gui.emulator_grid import EmulatorGrid
from src.gui.main_window import MainWindow
from src.gui.metrics_window import MetricsWindow
from src.gui.play_window import PlayWindow
from src.gui.replay_window import ReplayWindow
from src.gui.reward_tuning_window import RewardTuningWindow
from src.gui.training_dashboard import TrainingDashboardWindow
from src.utils import box_lock

# G2 (2026-12-18): module-level logger so the queue-drain paths can log
# unexpected failures instead of swallowing them. The local
# `import logging as _logging` blocks elsewhere predate this and still
# work; new code should use _log.
_log = logging.getLogger(__name__)


def _reward_weight_keys(profile: dict) -> frozenset[str]:
    """The reward_weights keys this profile's reward arm reads."""
    import nes_core
    return frozenset(
        nes_core.reward_weight_keys(str(profile.get("reward_id") or "")) or ())


def _run_trainer(
    config: dict,
    frame_sink,
    metrics_queue,
    control_queue,
    reward_queue,
    audio_queue,
    narrator_queue,
    stop_event: threading.Event,
    error_holder: Optional[list] = None,
) -> None:
    """Thread entry point. Builds a Trainer and runs it until stop.

    `error_holder`, if provided, is a 1-element list the caller can
    inspect after the thread dies to tell whether it exited cleanly
    (error_holder[0] stays None) or crashed with an exception
    (error_holder[0] == exception instance). Without this, the GUI
    status message can't distinguish "training finished normally"
    from "training crashed in gen 0" — both surface as a dead thread.
    """
    from src.training.trainer import Trainer, find_latest_checkpoint, load_game_profile

    profile = load_game_profile(config["profile_path"])
    rw_override_path = config.get("reward_overrides_path")
    if rw_override_path:
        try:
            with open(rw_override_path) as _fh:
                override = yaml.safe_load(_fh) or {}
        except Exception:
            # G1 (2026-12-18): falling back to baseline weights here is
            # fine, but doing it silently is not. The .exception() call
            # below IS the surfacing channel for this failure;
            # error_holder stays reserved for fatal errors that end the
            # run. Appending here used to make _check_trainer_alive
            # report a run that trained cleanly as
            # "Training stopped -- ScannerError" (errs[0]) and mask any
            # real later crash.
            import logging as _logging
            _logging.getLogger(__name__).exception(
                "failed to load reward_overrides_path=%s — "
                "training with profile baseline reward weights instead",
                rw_override_path,
            )
            override = {}
        for section in ("reward_weights", "reinforce", "ga_params", "dreamer"):
            if section in override:
                merged = dict(profile.get(section, {}))
                merged.update(override[section])
                profile[section] = merged
    if config.get("max_episode_steps"):
        profile["max_episode_steps"] = int(config["max_episode_steps"])
    if config.get("activity_timeout_steps") is not None:
        # The window sends this for every game, and the reward builder
        # refuses a key its arm does not read. Only an arm that has the
        # knob gets it; for the others it never did anything.
        if "activity_timeout_steps" in _reward_weight_keys(profile):
            weights = profile.setdefault("reward_weights", {})
            weights["activity_timeout_steps"] = int(
                config["activity_timeout_steps"])

    env_spec = config.get("env_spec", "nes_core:NESEnvironment")

    # Dispatch on training_mode. This key routes ONLY dreamer vs
    # everything-else: `dreamer` swaps to the world-model trainer, any
    # other value (including the `ga_ppo` fallback here for profiles
    # that omit the key) falls into Trainer -- which reads the profile's
    # separate `trainer_mode` key, defaults to vanilla_ppo, and warns
    # that ga_ppo is the legacy plateaued path (trainer.py ~1255).
    # The GUI surface (frame_sink, metrics_queue) is identical so the
    # dashboard works for both. The MainWindow dropdown can override
    # the profile's value at run time so users don't need to edit YAML
    # to switch modes.
    override = str(config.get("trainer_mode_override") or "").strip().lower()
    if override:
        training_mode = override
    else:
        training_mode = str(profile.get("training_mode", "ga_ppo")).lower()
    if training_mode == "dreamer":
        from src.training.dreamer import DreamerTrainer
        try:
            d_trainer = DreamerTrainer(
                rom_path=config["rom_path"],
                game_profile=profile,
                num_instances=config["num_instances"],
                frame_sink=frame_sink,
                metrics_queue=metrics_queue,
                env_spec=env_spec,
                start_state_path=config.get("start_state_path"),
                max_episode_steps=int(config.get("max_episode_steps", 100_000)),
            )
        except Exception as exc:
            # Construction failures (bad profile, bad ROM) must reach the
            # GUI via error_holder too — otherwise they escape as a raw
            # thread exception and _check_trainer_alive reports a clean
            # finish. Mirror the run()-crash guard below.
            import logging as _logging
            _logging.getLogger(__name__).exception(
                "dreamer trainer construction failed with uncaught exception"
            )
            if error_holder is not None:
                error_holder.append(exc)
            stop_event.set()
            raise

        def _control_listener_dreamer() -> None:
            while not stop_event.is_set():
                try:
                    msg = control_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if msg == "stop":
                    d_trainer.stop()
                    return

        t = threading.Thread(target=_control_listener_dreamer, daemon=True)
        t.start()
        try:
            d_trainer.run(num_steps=10_000_000)
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).exception(
                "dreamer trainer crashed with uncaught exception"
            )
            if error_holder is not None:
                error_holder.append(exc)
            raise
        finally:
            stop_event.set()
        return

    try:
        trainer = Trainer(
            rom_path=config["rom_path"],
            game_profile=profile,
            num_instances=config["num_instances"],
            population_size=config["population_size"],
            frame_sink=frame_sink,
            metrics_queue=metrics_queue,
            reward_queue=reward_queue,
            audio_queue=audio_queue,
            narrator_queue=narrator_queue,
            start_state_path=config.get("start_state_path"),
            bc_demo_path=config.get("bc_demo_path"),
            env_spec=env_spec,
            max_episode_steps=int(config.get("max_episode_steps", 1000)),
        )
    except Exception as exc:
        # Same guard as the run() call below: a construction-time failure
        # (bad profile, bad ROM) has to land in error_holder so
        # _check_trainer_alive surfaces it instead of the misleading
        # "generation budget reached" message.
        import logging as _logging
        _logging.getLogger(__name__).exception(
            "trainer construction failed with uncaught exception"
        )
        if error_holder is not None:
            error_holder.append(exc)
        stop_event.set()
        raise

    # The "Resume from latest checkpoint" checkbox drives BOTH resume
    # paths: the GA `gen_*.pt` load below, and the vanilla_ppo
    # `vanilla_ppo_iter_*.pt` auto-resume inside _run_vanilla_ppo. The
    # latter used to fire unconditionally, so an unticked box silently
    # continued a supposedly-fresh run; `fresh_start` now gates it.
    want_resume = bool(config.get("resume"))
    resume_from = None
    if want_resume:
        latest = find_latest_checkpoint(trainer.checkpoint_dir)
        if latest:
            resume_from = str(latest)

    def _control_listener() -> None:
        while not stop_event.is_set():
            try:
                msg = control_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if msg == "stop":
                trainer.stop()
                return

    t = threading.Thread(target=_control_listener, daemon=True)
    t.start()

    try:
        trainer.run(
            num_generations=10_000, resume_from=resume_from,
            fresh_start=not want_resume,
        )
    except Exception as exc:
        # Capture the exception so _check_trainer_alive can surface it
        # to the user as a real error instead of the misleading
        # "Training finished (generation budget reached)" message.
        import logging as _logging
        _logging.getLogger(__name__).exception(
            "training thread crashed with uncaught exception"
        )
        if error_holder is not None:
            error_holder.append(exc)
        raise
    finally:
        stop_event.set()


class AppController:
    """Glue between the main window, the emulator grid, and the trainer thread."""

    def __init__(self) -> None:
        self.app = QApplication(sys.argv)
        self.app.setApplicationName("NES")
        self.app.aboutToQuit.connect(self._on_quit_sync)

        self.main_window = MainWindow()
        self.main_window.start_requested.connect(self._on_start)
        self.main_window.stop_requested.connect(self._on_stop)
        self.main_window.play_requested.connect(self._on_play)
        self.main_window.replay_requested.connect(self._on_replay)
        self.main_window.tune_rewards_requested.connect(self._on_tune_rewards)
        self.main_window.audio_mixer_requested.connect(self._on_audio_mixer)
        self.main_window.start_state_change_requested.connect(
            self._on_start_state_changed
        )
        self.main_window.dashboard_requested.connect(self._on_dashboard_request)

        self.grid_window: EmulatorGrid | None = None
        self.metrics_window: MetricsWindow | None = None
        self.dashboard_window: TrainingDashboardWindow | None = None
        self.play_window: PlayWindow | None = None
        self.replay_window: ReplayWindow | None = None
        self.tuning_window: RewardTuningWindow | None = None
        self.audio_window: AudioMixerWindow | None = None
        self.training_thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self.watchdog = None
        self.metrics_queue: Optional[queue.Queue] = None
        self.control_queue: Optional[queue.Queue] = None
        self.reward_queue: Optional[queue.Queue] = None
        self.audio_queue: Optional[queue.Queue] = None
        self.narrator_queue: Optional[queue.Queue] = None
        self.metrics_timer: QTimer | None = None
        self.narrator_timer: QTimer | None = None
        # G4 (2026-12-18): controller-owned highlight-ingest timer.
        self._ingest_timer: QTimer | None = None
        self.highlight_recorder = None
        self._shutdown_timer: QTimer | None = None
        self._shutdown_deadline: float = 0.0
        self._active_profile_weights: dict = {}
        self._num_instances: int = 0
        self._dashboard_config: Optional[dict] = None

        # Latest frame per worker — written by the trainer thread via
        # `_frame_sink`, read by the grid's QTimer on the main thread.
        # Access is protected by `_frames_lock`; we swap references
        # rather than copy the arrays, so the lock is held only long
        # enough to replace a pointer.
        self._latest_frames: list[np.ndarray] = []
        self._latest_seq: list[int] = []
        self._frames_lock = threading.Lock()

    def _frame_sink(self, results) -> None:
        """Called by the trainer thread after every step_all / reset_all.
        Swap per-worker frames into the shared slot; the GUI polling
        callback picks them up on the next tick."""
        with self._frames_lock:
            for r in results:
                wid = r.worker_id
                if 0 <= wid < len(self._latest_frames):
                    new = r.frame
                    if new is self._latest_frames[wid]:
                        # G7 (2026-12-18): a done worker re-ships the SAME
                        # cached ndarray object every poll
                        # (rust_pool_adapter._materialize hands the
                        # zero-copy `_last_frames` cache back). Skip the
                        # seq bump + store for identical objects so dead
                        # workers stop re-triggering the full QImage copy
                        # + scale in the grid paint every poll. Live
                        # workers ship a fresh Rust array per step, so
                        # identity never matches and their updates still
                        # land. (StepResult carries no frame_id, so
                        # object identity is the reliable comparison.)
                        continue
                    self._latest_frames[wid] = new
                    self._latest_seq[wid] += 1

    def _ingest_frames(self) -> None:
        """G4 (2026-12-18): highlight-recorder ingest tick, driven by the
        controller's own 33 ms QTimer so it keeps running whether or not
        the grid window is open (the grid's provider previously did this
        job, and closing the grid mid-run silently stopped ingest while
        the recorder kept capturing pre-close frames off a frozen ring).
        Reads the same `_latest_frames` slots under the same
        `_frames_lock` the grid provider uses."""
        rec = self.highlight_recorder
        if rec is None:
            return
        with self._frames_lock:
            frames = list(self._latest_frames)
        for i, frame in enumerate(frames):
            rec.ingest(i, frame)

    def _on_start(self, config: dict) -> None:
        import logging as _logging
        _log = _logging.getLogger(__name__)
        if self.training_thread is not None and not self.training_thread.is_alive():
            _log.info("[start] reaping dead trainer thread before fresh start")
            self._finalize_stop()
        if self.training_thread is not None and self.training_thread.is_alive():
            _log.warning(
                "[start] IGNORED — prior training thread still alive. "
                "Wait for Stop to complete before restarting."
            )
            # MainWindow._on_start() emits start_requested (this slot runs
            # synchronously in-place, same-thread signal) and then
            # unconditionally re-enables its buttons and overwrites the
            # status line with "Starting training…" once this call
            # returns. Any correction made here would be clobbered before
            # the user ever sees it, so defer it to the next event-loop
            # iteration, after that overwrite has already happened.
            QTimer.singleShot(0, self._revert_ignored_start)
            return
        _log.info(
            "[start] prior state: thread=%s grid_window=%s",
            self.training_thread, self.grid_window,
        )
        env_spec = getattr(self, "env_spec", "nes_core:NESEnvironment")
        config = {**config, "env_spec": env_spec}
        num_instances = config["num_instances"]

        # In-process frame exchange. Trainer thread writes; GUI timer reads.
        self._latest_frames = [
            np.zeros((240, 256, 3), dtype=np.uint8) for _ in range(num_instances)
        ]
        self._latest_seq = [0] * num_instances

        # Plain in-process queues — no multiprocessing, no shm.
        self.metrics_queue = queue.Queue(maxsize=128)
        self.control_queue = queue.Queue(maxsize=8)
        self.reward_queue = queue.Queue(maxsize=32)
        self.audio_queue = queue.Queue(maxsize=32)
        self.narrator_queue = queue.Queue(maxsize=256)
        self._num_instances = num_instances

        try:
            profile_data = yaml.safe_load(Path(config["profile_path"]).read_text())
            merged = dict(profile_data.get("reward_weights", {}))
        except Exception:
            profile_data = {}
            merged = {}
        overrides_path = config.get("reward_overrides_path")
        if overrides_path:
            try:
                overrides_data = yaml.safe_load(Path(overrides_path).read_text()) or {}
                for k, v in (overrides_data.get("reward_weights") or {}).items():
                    merged[k] = v
            except Exception:
                pass
        self._active_profile_weights = merged

        def _grid_provider() -> list:
            # G4 (2026-12-18): paint path ONLY. Highlight ingest used to
            # ride along here, which meant it died with the grid
            # window's QTimer -- closing the grid mid-run silently
            # stopped ingest while the trainer kept capturing off a
            # frozen ring. Ingest now runs from the controller's own
            # _ingest_timer (see _ingest_frames), independent of grid
            # visibility.
            out: list = []
            with self._frames_lock:
                for i in range(num_instances):
                    out.append((self._latest_frames[i], self._latest_seq[i]))
            return out

        # M3 (2026-12-17): every other failure path in this file is
        # contained via _report_window_error/error_holder, but this
        # setup block ran bare -- a bad checkpoint-dir mount, an
        # unwritable highlights dir, or a dashboard/pyqtgraph
        # construction failure escaped the Start button's Qt slot and
        # aborted the whole app. Wrap it and route to the same
        # surfaces, unwinding any windows already created so a failed
        # Start doesn't leave a half-built grid behind.
        try:
            self.grid_window = EmulatorGrid(num_instances=num_instances)
            self.grid_window.set_frame_provider(_grid_provider)
            self.grid_window.show()
            _log.info(
                "[start] grid_window created + shown (num_instances=%d)",
                num_instances,
            )

            from src.gui.highlight_recorder import HighlightRecorder
            self.highlight_recorder = HighlightRecorder(
                num_workers=num_instances,
                out_dir="highlights",
            )

            # Mirror Trainer.__init__'s own derive_checkpoint_dir("./checkpoints",
            # game_profile.get("name")) call exactly (same default base, same
            # profile dict, same key) so the dashboard watches the file the
            # trainer thread actually writes to instead of a flat legacy path.
            from src.training.profile_utils import derive_checkpoint_dir
            metrics_path = derive_checkpoint_dir("./checkpoints", profile_data.get("name")) / "metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            # Unified observer view. Replaces the standalone MetricsWindow as
            # the primary "watch learning happen" surface.
            rom_label = Path(config.get("rom_path", "")).name or "(no ROM)"
            profile_label = Path(config.get("profile_path", "")).stem or "-"
            # Stash so the user can reopen the dashboard mid-run via the
            # MainWindow button if they accidentally closed it.
            self._dashboard_config = {
                "metrics_path": str(metrics_path),
                "depth_memo_path": str(metrics_path.parent / "depth_memo.jsonl"),
                "highlights_dir": "highlights",
                "rom_label": rom_label,
                "profile_label": profile_label,
                "instances": num_instances,
            }
            self.dashboard_window = TrainingDashboardWindow(**self._dashboard_config)
            self.dashboard_window.show()

            self._stop_event = threading.Event()
            # 1-element mutable slot the trainer thread fills with its
            # exception (if any) so _check_trainer_alive can distinguish
            # clean completion from a mid-run crash.
            self._trainer_error: list = []
            self.training_thread = threading.Thread(
                target=_run_trainer,
                args=(
                    config,
                    self._frame_sink,
                    self.metrics_queue,
                    self.control_queue,
                    self.reward_queue,
                    self.audio_queue,
                    self.narrator_queue,
                    self._stop_event,
                    self._trainer_error,
                ),
                daemon=True,
            )
            self.training_thread.start()

            try:
                from src.gui.watchdog import Watchdog
                self.watchdog = Watchdog()
                wd_path = self.watchdog.start()
                _log.info("[start] watchdog logging to %s", wd_path)
            except Exception as exc:
                _log.warning("[start] watchdog failed to start: %s", exc)
                self.watchdog = None

            self.metrics_timer = QTimer(self.app)
            self.metrics_timer.timeout.connect(self._on_tick)
            self.metrics_timer.start(500)

            self.narrator_timer = QTimer(self.app)
            self.narrator_timer.timeout.connect(self._drain_narrator)
            self.narrator_timer.start(50)

            # G4 (2026-12-18): highlight ingest runs on the controller's
            # own timer, decoupled from the grid window's visibility --
            # the recorder must keep draining `_latest_frames` even if
            # the user closes the grid mid-run.
            self._ingest_timer = QTimer(self.app)
            self._ingest_timer.timeout.connect(self._ingest_frames)
            self._ingest_timer.start(33)
        except Exception as exc:
            _log.exception("[start] setup failed -- containing instead of aborting")
            # Unwind whatever was built, windows FIRST (finalize_stop
            # drops the references; closing after it would leak the
            # on-screen windows). If the trainer thread already
            # started, tell it to stop and let _check_trainer_alive
            # finalize on its way down; otherwise reset the session
            # state outright so Start can be pressed again.
            for win_attr in ("grid_window", "dashboard_window"):
                win = getattr(self, win_attr, None)
                if win is not None:
                    try:
                        win.close()
                    except Exception:
                        pass
                    setattr(self, win_attr, None)
            self.highlight_recorder = None
            # G10 (2026-12-18): nulling a running QTimer without
            # stop() leaks an active timer; stop before dropping the
            # reference.
            if self.narrator_timer is not None:
                self.narrator_timer.stop()
            self.narrator_timer = None
            # G4 (2026-12-18): same teardown for the ingest timer.
            if self._ingest_timer is not None:
                self._ingest_timer.stop()
            self._ingest_timer = None
            # A dashboard config stashed mid-failure points at a run
            # that never started; the reopen button must not resurrect it.
            self._dashboard_config = None
            if self.training_thread is not None and self.training_thread.is_alive():
                if self._stop_event is not None:
                    self._stop_event.set()
                if self.control_queue is not None:
                    try:
                        self.control_queue.put_nowait("stop")
                    except Exception:
                        pass
                # Rare path (failure after thread.start()): keep a
                # metrics tick alive so _check_trainer_alive still
                # finalizes when the thread stops -- with the timer dead
                # nothing else would poll it before the next Start.
                if self.metrics_timer is None:
                    self.metrics_timer = QTimer(self.app)
                    self.metrics_timer.timeout.connect(self._on_tick)
                    self.metrics_timer.start(500)
            else:
                if self.metrics_timer is not None:
                    try:
                        self.metrics_timer.stop()
                    except Exception:
                        pass
                self.metrics_timer = None
                self._finalize_stop()
            self._report_window_error(
                "Cannot start training",
                f"{Path(config.get('rom_path', '')).name or 'run'} "
                f"({num_instances} instances)",
                exc,
            )
            QTimer.singleShot(0, self._revert_ignored_start)
            return

    def _revert_ignored_start(self) -> None:
        """Undo the optimistic button/status state MainWindow._on_start()
        applies right after emitting start_requested, for the case where
        this controller ignored that request (prior training thread still
        mid-shutdown). Run via QTimer.singleShot so it lands after
        MainWindow's own handler has finished."""
        mw = self.main_window
        mw.start_btn.setEnabled(True)
        mw.stop_btn.setEnabled(False)
        mw.tune_btn.setEnabled(False)
        mw.audio_btn.setEnabled(False)
        mw.dashboard_btn.setEnabled(False)
        if hasattr(mw, "_show_status"):
            try:
                mw._show_status(
                    "Start ignored: previous training still shutting down."
                )
            except Exception:
                pass

    def _on_tick(self) -> None:
        self._drain_metrics()
        self._check_trainer_alive()

    def _drain_narrator(self) -> None:
        q = self.narrator_queue
        if q is None or self.grid_window is None:
            return
        # G2 (2026-12-18): a per-event parse failure used to `continue`
        # silently; now it logs, but only on the 1st/10th/100th
        # consecutive failure (same escalation shape as watchdog._run's
        # consec_fail counter) so a malformed stream can't spam the log.
        consec_parse_fail = 0
        try:
            while True:
                ev = q.get_nowait()
                try:
                    wid = int(ev.get("worker_id", -1))
                    text = str(ev.get("caption") or "")
                    banner = bool(ev.get("first_ever", False))
                    name = str(ev.get("genome_name") or "")
                except Exception:
                    consec_parse_fail += 1
                    if consec_parse_fail in (1, 10, 100):
                        _log.warning(
                            "narrator event parse failed %d consecutive "
                            "times; dropping events until one parses",
                            consec_parse_fail,
                            exc_info=True,
                        )
                    continue
                consec_parse_fail = 0
                if not text:
                    continue
                if name:
                    self.grid_window.set_tile_name(wid, name)
                # L5 (2026-12-17): attempt the clip BEFORE the banner.
                # The gold banner's promise is "this moment was
                # captured" -- if the MP4 write actually failed, showing
                # it would be a lie, so HighlightWriteError skips the
                # banner entirely. Cooldown / empty-ring Nones are NOT
                # failures and keep the banner.
                kind = str(ev.get("kind") or "")
                should_clip = banner or kind == "triforce"
                clip_failed = False
                if should_clip and self.highlight_recorder is not None:
                    try:
                        self.highlight_recorder.capture(
                            worker_id=wid,
                            kind=kind or "event",
                            genome_name=name or "unknown",
                            label=text,
                        )
                    except Exception as exc:
                        from src.gui.highlight_recorder import HighlightWriteError
                        # G2 (2026-12-18): uses the module-level _log now
                        # (a local rebind here would have shadowed it for
                        # the whole method).
                        if isinstance(exc, HighlightWriteError):
                            _log.warning(
                                "highlight capture failed for worker %d "
                                "(%s): %s -- banner suppressed",
                                wid, kind or "event", exc,
                            )
                            clip_failed = True
                        else:
                            _log.warning(
                                "highlight capture error for worker %d "
                                "(%s): %s: %s",
                                wid, kind or "event",
                                type(exc).__name__, exc,
                            )
                if not clip_failed:
                    self.grid_window.show_caption(wid, text, banner=banner)
        except queue.Empty:
            pass
        except Exception:
            # G2 (2026-12-18): genuinely unexpected drain failures used
            # to vanish; log them (queue.Empty above is the normal
            # empty-queue path and stays quiet).
            _log.warning("narrator drain error", exc_info=True)

    def _drain_metrics(self) -> None:
        if self.metrics_queue is None:
            return
        latest = None
        try:
            while True:
                latest = self.metrics_queue.get_nowait()
        except queue.Empty:
            pass
        except Exception:
            # G2 (2026-12-18): same visibility as the narrator drain.
            _log.warning("metrics drain error", exc_info=True)
        if latest is not None:
            self.main_window.update_metrics(latest)

    def _check_trainer_alive(self) -> None:
        t = self.training_thread
        if t is None or t.is_alive():
            return
        # Distinguish a clean completion/stop from an exception-died
        # thread. _run_trainer's except branch appends the exception
        # to self._trainer_error; if it's non-empty the thread
        # crashed, surface the underlying error class + message so
        # the user sees the real problem instead of the misleading
        # "generation budget reached" (which was tonight's 2026-04-22
        # UX complaint — every exception looked like a normal finish).
        errs = getattr(self, "_trainer_error", None)
        if errs:
            exc = errs[0]
            self.main_window._show_status(
                f"Training stopped — {type(exc).__name__}: {str(exc)[:160]}"
            )
        else:
            self.main_window._show_status(
                "Training finished (generation budget reached or stopped)."
            )
        self._on_stop()
        self.main_window.start_btn.setEnabled(True)
        self.main_window.stop_btn.setEnabled(False)

    def _show_window(self, attr: str, factory) -> None:
        widget = getattr(self, attr, None)
        if widget is not None:
            try:
                widget.show()
                widget.raise_()
                widget.activateWindow()
                return
            except RuntimeError:
                setattr(self, attr, None)
        widget = factory()
        setattr(self, attr, widget)
        widget.show()
        widget.raise_()
        widget.activateWindow()

    def _report_window_error(self, title: str, subject: str, exc: Exception) -> None:
        """Surface a window-open failure (bad ROM, corrupt checkpoint,
        missing profile) as a clear dialog instead of letting the
        exception escape the Qt slot — an uncaught slot exception aborts
        the whole app on PyQt6."""
        import logging as _logging
        _logging.getLogger(__name__).exception("%s (%s)", title, subject)
        try:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self.main_window,
                title,
                f"{subject}\n\n{type(exc).__name__}: {exc}",
            )
        except Exception:
            # No display / dialog unavailable — fall back to the main
            # window status line so the failure is still visible.
            try:
                self.main_window._show_status(
                    f"{title}: {type(exc).__name__}: {str(exc)[:160]}"
                )
            except Exception:
                pass

    def _on_play(self, rom_path: str) -> None:
        existing = self.play_window
        if existing is not None:
            try:
                existing.close()
                existing.deleteLater()
            except Exception:
                pass
            self.play_window = None
        # PlayWindow's constructor loads + resets the ROM; a missing or
        # corrupt file raises here. Contain it so the app survives.
        try:
            self.play_window = PlayWindow(rom_path=rom_path)
        except Exception as exc:
            self.play_window = None
            self._report_window_error(
                "Cannot open Play window", Path(rom_path).name or rom_path, exc
            )
            return
        self.play_window.show()
        self.play_window.raise_()
        self.play_window.activateWindow()

    def _on_audio_mixer(self) -> None:
        # Gate on a live trainer. If construction crashed (ISSUE-2) or the
        # run ended, audio_queue is None or stale and nothing drains it —
        # opening the mixer would be a silent no-op, so say why instead.
        t = self.training_thread
        if self.audio_queue is None or t is None or not t.is_alive():
            self.main_window._show_status(
                "Audio mixer needs a running trainer — press Start first."
            )
            return

        _push = self._push_audio_update

        existing = self.audio_window
        instance_match = (
            existing is not None
            and getattr(existing, "num", None) == (self._num_instances or 1)
        )
        if instance_match:
            try:
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                self.audio_window = None

        if self.audio_window is not None:
            try:
                self.audio_window.close()
                self.audio_window.deleteLater()
            except RuntimeError:
                pass
            self.audio_window = None

        self.audio_window = AudioMixerWindow(
            num_instances=self._num_instances or 1,
            on_change=_push,
        )
        self.audio_window.show()
        self.audio_window.raise_()
        self.audio_window.activateWindow()

    def _push_reward_updates(self, updates: dict) -> bool:
        # M4 (2026-12-17): the acknowledgment must be real. The
        # trainer's reward_queue is maxsize=32; a full queue used to
        # swallow queue.Full here while the tuning window went on
        # claiming "sent: ...". Return False on a dropped push so
        # RewardTuningWindow._emit_changes can say NOT delivered.
        if self.reward_queue is None:
            return False
        try:
            self.reward_queue.put_nowait(updates)
        except queue.Full:
            return False
        # G3 (2026-12-18): the state mirror must only ever reflect
        # acknowledged deliveries (M4 contract). The merge used to run
        # BEFORE the put, so a queue.Full drop still seeded the tuning
        # window's initial_weights with never-delivered values on the
        # next open. Mirror only on the success path.
        for k, v in updates.items():
            if not k.startswith("__"):
                self._active_profile_weights[k] = v
        return True

    def _push_audio_update(self, upd: dict) -> bool:
        # M4 (2026-12-17): same real-acknowledgment contract as the
        # reward queue -- False on a dropped update (queue full /
        # session gone), so the mixer's status can be honest.
        if self.audio_queue is None:
            return False
        try:
            self.audio_queue.put_nowait(upd)
        except queue.Full:
            return False
        return True

    def _on_tune_rewards(self) -> None:
        if self.reward_queue is None:
            return

        _push = self._push_reward_updates

        if self.tuning_window is not None:
            try:
                self.tuning_window.show()
                self.tuning_window.raise_()
                self.tuning_window.activateWindow()
                return
            except RuntimeError:
                self.tuning_window = None

        self.tuning_window = RewardTuningWindow(
            initial_weights=self._active_profile_weights,
            on_change=_push,
        )
        self.tuning_window.show()
        self.tuning_window.raise_()
        self.tuning_window.activateWindow()

    def _on_dashboard_request(self) -> None:
        """Reopen the dashboard if the user closed it mid-run."""
        if self._dashboard_config is None:
            return
        existing = self.dashboard_window
        if existing is not None:
            try:
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                # The Qt object was deleted; rebuild below.
                self.dashboard_window = None
        self.dashboard_window = TrainingDashboardWindow(**self._dashboard_config)
        self.dashboard_window.show()
        self.dashboard_window.raise_()
        self.dashboard_window.activateWindow()

    def _on_start_state_changed(self, path: str) -> None:
        if self.training_thread is None or not self.training_thread.is_alive():
            return
        if self.reward_queue is None:
            return
        try:
            payload = {"__start_state_path__": path if path else None}
            self.reward_queue.put_nowait(payload)
            label = Path(path).name if path else "(none — cold reset)"
            self.main_window._show_status(
                f"Start-state swap queued: {label}. "
                "Pool will rebuild before the next generation."
            )
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "Could not queue start-state swap (%s)", exc,
            )
            self.main_window._show_status(
                "Start-state swap could not be queued — Stop and Start to apply."
            )

    def _on_replay(self, config: dict) -> None:
        if self.replay_window is not None:
            try:
                self.replay_window.close()
                self.replay_window.deleteLater()
            except RuntimeError:
                pass
            self.replay_window = None
        # ReplayWindow loads the profile YAML, opens the ROM, and
        # torch.loads the checkpoint — any of which can raise on a
        # missing/corrupt file or an arch mismatch. Contain it so a bad
        # pick shows a dialog instead of taking the app down.
        try:
            self.replay_window = ReplayWindow(
                rom_path=config["rom_path"],
                profile_path=config["profile_path"],
                checkpoint_path=config["checkpoint_path"],
                start_state_path=config.get("start_state_path"),
            )
        except Exception as exc:
            self.replay_window = None
            subject = (
                Path(config.get("checkpoint_path", "")).name
                or config.get("rom_path", "")
            )
            self._report_window_error("Cannot open Replay window", subject, exc)
            return
        self.replay_window.show()
        self.replay_window.raise_()
        self.replay_window.activateWindow()

    def _on_stop(self) -> None:
        import logging as _logging
        _log = _logging.getLogger(__name__)
        _log.info(
            "[stop] received — thread=%s alive=%s grid_window=%s",
            self.training_thread,
            self.training_thread.is_alive() if self.training_thread else False,
            self.grid_window,
        )
        if self.control_queue is not None:
            try:
                self.control_queue.put_nowait("stop")
            except Exception as exc:
                _log.warning("control_queue full on stop (%s)", exc)
        if self._stop_event is not None:
            self._stop_event.set()

        if self.metrics_timer:
            self.metrics_timer.stop()
            self.metrics_timer = None
        if self.narrator_timer:
            self.narrator_timer.stop()
            self.narrator_timer = None
        # G4 (2026-12-18): no more deliveries once the run stops.
        if self._ingest_timer is not None:
            self._ingest_timer.stop()
            self._ingest_timer = None

        if self.grid_window is not None:
            self.grid_window.close()
            self.grid_window = None
        if self.metrics_window is not None:
            self.metrics_window.close()
            self.metrics_window = None
        if self.dashboard_window is not None:
            self.dashboard_window.close()
            self.dashboard_window = None
        if self.tuning_window is not None:
            self.tuning_window.close()
            self.tuning_window = None
        if self.audio_window is not None:
            self.audio_window.close()
            self.audio_window = None

        if self.training_thread is None or not self.training_thread.is_alive():
            self._finalize_stop()
            return

        import time as _time
        self._shutdown_deadline = _time.monotonic() + 5.0
        if self._shutdown_timer is None:
            self._shutdown_timer = QTimer(self.app)
            self._shutdown_timer.timeout.connect(self._poll_shutdown)
        self._shutdown_timer.start(100)

    def _poll_shutdown(self) -> None:
        t = self.training_thread
        if t is None:
            self._stop_shutdown_timer()
            self._finalize_stop()
            return
        if not t.is_alive():
            t.join(timeout=0.0)
            self._stop_shutdown_timer()
            self._finalize_stop()
            return
        import time as _time
        if _time.monotonic() >= self._shutdown_deadline:
            # Thread won't join within the deadline -- it is still
            # alive and running for real. Do NOT clear training_thread
            # or call _finalize_stop() here: that would re-enable Start
            # while this orphaned Trainer keeps running, letting a
            # second Trainer spin up on the same checkpoint_dir. Leave
            # the reference in place so _on_start's alive-thread guard
            # keeps rejecting a fresh Start until this thread actually
            # dies (at which point _on_start's own reap-dead-thread
            # branch finalizes it normally). (We can't forcibly kill a
            # Python thread; the Rust pool drops its workers when
            # trainer.run returns, which should happen on the next
            # step_all.)
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "[stop] training thread did not join within the "
                "shutdown deadline -- abandoning join; thread is "
                "still alive and running"
            )
            self._stop_shutdown_timer()

    def _stop_shutdown_timer(self) -> None:
        if self._shutdown_timer is not None:
            self._shutdown_timer.stop()
            self._shutdown_timer = None

    def _finalize_stop(self) -> None:
        import gc as _gc
        import logging as _logging
        _log = _logging.getLogger(__name__)
        _log.info("[finalize_stop] entering")
        if self.watchdog is not None:
            try:
                self.watchdog.stop()
            except Exception:
                pass
            self.watchdog = None
        self.training_thread = None
        self._stop_event = None
        # G4 (2026-12-18): belt-and-braces -- the ingest timer must be
        # dead before _latest_frames is dropped below.
        if self._ingest_timer is not None:
            self._ingest_timer.stop()
            self._ingest_timer = None
        # Force cycle collection so the prior Trainer's pre-allocated
        # trajectory buffers (up to ~8 GB each) release their pages
        # before the next Start. Without this, Stop→Start quickly
        # doubles RSS and can OOM the host.
        _freed = _gc.collect()
        _log.info("[finalize_stop] gc.collect freed %d cycles", _freed)
        if self.grid_window is not None:
            self.grid_window = None
        self.highlight_recorder = None
        self.metrics_queue = None
        self.control_queue = None
        self.reward_queue = None
        self.audio_queue = None
        self.narrator_queue = None
        self._latest_frames = []
        self._latest_seq = []
        self._dashboard_config = None
        _log.info("[finalize_stop] complete — ready for next Start")

    def _on_quit_sync(self) -> None:
        if self._shutdown_timer is not None:
            try:
                self._shutdown_timer.stop()
            except Exception:
                pass
            self._shutdown_timer = None
        if self.metrics_timer is not None:
            try:
                self.metrics_timer.stop()
            except Exception:
                pass
            self.metrics_timer = None
        if self.narrator_timer is not None:
            try:
                self.narrator_timer.stop()
            except Exception:
                pass
            self.narrator_timer = None
        if self._ingest_timer is not None:
            # G4 (2026-12-18): stop ingest on app quit too.
            try:
                self._ingest_timer.stop()
            except Exception:
                pass
            self._ingest_timer = None
        if self._stop_event is not None:
            self._stop_event.set()
        if self.control_queue is not None:
            try:
                self.control_queue.put_nowait("stop")
            except Exception:
                pass
        t = self.training_thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        if self.watchdog is not None:
            try:
                self.watchdog.stop()
            except Exception:
                pass
            self.watchdog = None
        self.training_thread = None
        self._stop_event = None
        self.grid_window = None
        self.metrics_window = None
        self.dashboard_window = None
        self.tuning_window = None
        self.audio_window = None
        self.replay_window = None
        self.play_window = None
        self.metrics_queue = None
        self.control_queue = None
        self.reward_queue = None
        self.audio_queue = None
        self.narrator_queue = None
        self._latest_frames = []
        self._latest_seq = []

    def run(self) -> int:
        self.main_window.show()
        return self.app.exec()


def main() -> int:
    box_lock.guard("gui")
    import argparse
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Neural Entertainment System GUI")
    parser.add_argument(
        "--env-backend",
        choices=("nes_core",),
        default="nes_core",
        help="Emulator core. `nes_core` is the in-tree Rust NES core.",
    )
    parser.parse_known_args()

    # QApplication construction (inside AppController) fails hard on a
    # machine with no window server and no offscreen platform plugin.
    # Turn the raw Qt abort into an actionable message + clean exit code.
    try:
        controller = AppController()
    except Exception as exc:
        logging.getLogger(__name__).error(
            "Failed to start the GUI (%s: %s). On a headless machine, run "
            "with QT_QPA_PLATFORM=offscreen.",
            type(exc).__name__, exc,
        )
        return 1
    controller.env_spec = "nes_core:NESEnvironment"
    return controller.run()


if __name__ == "__main__":
    sys.exit(main())
