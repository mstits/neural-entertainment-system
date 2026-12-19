"""Live training metrics window.

Uses pyqtgraph for fast updates. Reads the trainer's JSONL metrics log every
second and repaints best/avg fitness, curriculum success-rate, and a
per-signal reward breakdown so the user can see WHICH rewards are firing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pyqtgraph as pg
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMainWindow, QVBoxLayout, QWidget


# Deterministic colors per reward signal so plots stay consistent across
# refreshes. Color palette chosen for dark backgrounds.
# Re-use the dashboard's color resolver so this window matches the
# palette in the main dashboard. Pulling the function avoids drifting
# two parallel dicts.
from src.gui.training_dashboard import _color_for_signal as _color_for_signal
# M2 (2026-12-17): shared defensive row parser -- a non-numeric value in
# metrics.jsonl used to raise out of this window's QTimer slot and kill
# the whole app. Same mechanism as the dashboard, one implementation.
from src.gui.training_dashboard import parse_metric_row as parse_metric_row


class MetricsWindow(QMainWindow):
    def __init__(self, metrics_path: str | Path) -> None:
        super().__init__()
        self.setWindowTitle("NES — Training Metrics")
        self.resize(1000, 720)

        self.metrics_path = Path(metrics_path)
        self._build_ui()

        self._generations: list[int] = []
        self._best: list[float] = []
        self._avg: list[float] = []
        self._success: list[float] = []
        # {signal_name: list_of_values_per_generation}
        self._reward_signals: dict[str, list[float]] = {}
        self._signal_curves: dict[str, pg.PlotDataItem] = {}

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(1000)

    def closeEvent(self, event) -> None:
        # Stop the refresh timer so a pending tick can't fire into
        # destroyed pyqtgraph widgets after the window closes.
        try:
            if self._timer is not None:
                self._timer.stop()
        except Exception:
            pass
        super().closeEvent(event)

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        self.setCentralWidget(central)

        self.fitness_plot = pg.PlotWidget(title="Fitness (best / avg)")
        self.fitness_plot.setLabel("bottom", "Generation")
        self.fitness_plot.setLabel("left", "Cumulative reward")
        self.fitness_plot.addLegend()
        self.best_curve = self.fitness_plot.plot(
            [], [], pen=pg.mkPen("#4caf50", width=2), name="best"
        )
        self.avg_curve = self.fitness_plot.plot(
            [], [], pen=pg.mkPen("#2196f3", width=2), name="avg"
        )
        layout.addWidget(self.fitness_plot)

        self.signal_plot = pg.PlotWidget(
            title="Reward signal breakdown (avg per-genome contribution per gen)"
        )
        self.signal_plot.setLabel("bottom", "Generation")
        self.signal_plot.setLabel("left", "Reward contribution")
        self.signal_plot.addLegend(offset=(10, 10))
        self.signal_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.signal_plot)

        self.success_plot = pg.PlotWidget(title="Curriculum stage success rate")
        self.success_plot.setLabel("bottom", "Generation")
        self.success_plot.setLabel("left", "Success rate")
        self.success_plot.setYRange(0.0, 1.0)
        self.success_curve = self.success_plot.plot(
            [], [], pen=pg.mkPen("#ff9800", width=2)
        )
        layout.addWidget(self.success_plot)

    def _refresh(self) -> None:
        if not self.metrics_path.exists():
            return

        self._generations.clear()
        self._best.clear()
        self._avg.clear()
        self._success.clear()
        self._reward_signals.clear()
        # Per-signal x-axis: each signal gets the SUBSET of generation
        # numbers where its reward fired. Old code stored only y-values
        # and tried to pad-prepend zeros to align with the full gen
        # axis — that worked for signals that started late but produced
        # silently wrong plots when a signal STOPPED firing mid-run
        # (the missing entries are at the END not the start; prepending
        # shifts the visible data and gens 50-99 would display gens
        # 0-49's signal).
        signal_gens: dict[str, list[int]] = {}

        with open(self.metrics_path, "r") as f:
            for line in f:
                # M2 (2026-12-17): parse_metric_row never raises; a
                # malformed row (bad JSON or a non-numeric
                # generation/best_fitness/reward_* value) is skipped
                # with a one-time warning instead of aborting the app.
                # All-or-nothing per row, so these parallel lists can't
                # go misaligned on a half-parsed row.
                parsed = parse_metric_row(line)
                if parsed is None:
                    continue
                row, _raw = parsed
                gen = row["generation"]
                self._generations.append(gen)
                self._best.append(row["best_fitness"])
                self._avg.append(row["avg_fitness"])
                self._success.append(row["success_rate"])
                # Collect every reward_* key so new signals added to
                # the reward function surface automatically. Track gen
                # alongside each value so the plot uses the actual
                # generation number for x even when the signal is
                # missing on some gens.
                for signal, val in row["reward_signals"].items():
                    self._reward_signals.setdefault(signal, []).append(val)
                    signal_gens.setdefault(signal, []).append(gen)
        # Stash for the per-signal plot below; same indexing as
        # `_reward_signals` so the loop pairs (xs, ys) correctly.
        self._signal_gens = signal_gens

        self.best_curve.setData(self._generations, self._best)
        self.avg_curve.setData(self._generations, self._avg)
        self.success_curve.setData(self._generations, self._success)

        # Draw/update each signal's curve. Create on first appearance,
        # update thereafter. Order the plot by most-contribution-first
        # so legend is useful at a glance.
        total_abs = sorted(
            self._reward_signals.items(),
            key=lambda kv: sum(abs(x) for x in kv[1]),
            reverse=True,
        )
        for signal, values in total_abs:
            color = _color_for_signal(signal)
            curve = self._signal_curves.get(signal)
            # Use the per-signal gen list (only the gens this signal
            # actually fired) so the x and y arrays always align —
            # even when the signal has gaps mid-run.
            xs = self._signal_gens.get(signal, self._generations)
            if curve is None:
                curve = self.signal_plot.plot(
                    xs, values,
                    pen=pg.mkPen(color, width=2), name=signal,
                )
                self._signal_curves[signal] = curve
            else:
                curve.setData(xs, values)
