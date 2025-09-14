"""
Landmark smoothing and simple gap handling.

Current approach (incremental):
- Supports modes: none, ema, sgolay.
- Processes per-frame landmark dict (name -> Point-like object with x,y,visibility).
- Returns a new dict with potentially smoothed coordinates (visibility unchanged).
- EMA: online, no buffering required.
- Savitzky-Golay: requires SciPy; maintains a rolling window per landmark.
  If insufficient history (< window), falls back to raw positions.
- Basic small-gap forward fill: if a landmark missing this frame (not present or visibility<vis_min)
  but was present last frame and gap length <= gap_max, we forward-fill last known position
  (marked with same visibility). True interpolation requiring future values is deferred.

Limitations / Future:
- Proper interpolation across future frames (need buffering).
- Angle-level smoothing vs coordinate-level experimentation.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional
import math

try:
    from scipy.signal import savgol_filter  # type: ignore
    _HAVE_SG = True
except Exception:
    _HAVE_SG = False


@dataclass
class SimplePoint:
    x: float
    y: float
    visibility: float


class LandmarkSmoother:
    def __init__(
        self,
        mode: str = "none",
        ema_alpha: float = 0.3,
        sg_window: int = 7,
        sg_poly: int = 2,
        vis_min: float = 0.5,
        gap_max: int = 5,
    ) -> None:
        self.mode = mode
        self.ema_alpha = ema_alpha
        self.sg_window = sg_window if sg_window % 2 == 1 else sg_window + 1  # enforce odd
        self.sg_poly = sg_poly
        self.vis_min = vis_min
        self.gap_max = gap_max

        # Per-landmark EMA state: name -> (x, y)
        self._ema_state: Dict[str, tuple[float, float]] = {}

        # Per-landmark history for SG: name -> deque of (x,y)
        self._history: Dict[str, deque] = {}

        # Track consecutive missing frames for forward fill
        self._missing_counts: Dict[str, int] = {}

    def _smooth_ema(self, name: str, x: float, y: float) -> tuple[float, float]:
        if name not in self._ema_state:
            self._ema_state[name] = (x, y)
            return x, y
        px, py = self._ema_state[name]
        ax = self.ema_alpha * x + (1 - self.ema_alpha) * px
        ay = self.ema_alpha * y + (1 - self.ema_alpha) * py
        self._ema_state[name] = (ax, ay)
        return ax, ay

    def _smooth_sg(self, name: str, x: float, y: float) -> tuple[float, float]:
        hist = self._history.setdefault(name, deque(maxlen=self.sg_window))
        hist.append((x, y))
        if len(hist) < self.sg_window or not _HAVE_SG:
            return x, y
        xs = [p[0] for p in hist]
        ys = [p[1] for p in hist]
        try:
            sx = savgol_filter(xs, self.sg_window, self.sg_poly)[-1]
            sy = savgol_filter(ys, self.sg_window, self.sg_poly)[-1]
            return float(sx), float(sy)
        except Exception:
            return x, y

    def process_frame(self, landmarks: Dict[str, SimplePoint]) -> Dict[str, SimplePoint]:
        """
        Input: dict name->SimplePoint for current frame (only visible/valid landmarks).
        Output: dict with smoothing applied and small-gap forward fill.
        """
        output: Dict[str, SimplePoint] = {}

        # First pass: handle provided landmarks
        for name, pt in landmarks.items():
            if pt.visibility >= self.vis_min:
                x, y = pt.x, pt.y
                if self.mode == "ema":
                    x, y = self._smooth_ema(name, x, y)
                elif self.mode == "sgolay":
                    x, y = self._smooth_sg(name, x, y)
                # Reset missing count
                self._missing_counts[name] = 0
                output[name] = SimplePoint(x=x, y=y, visibility=pt.visibility)
            else:
                # Treat as missing (will try forward fill)
                self._handle_missing(name, output)

        # Second pass: any landmark previously seen but absent now
        prev_names = set(list(self._ema_state.keys()) + list(self._history.keys()) + list(self._missing_counts.keys()))
        for name in prev_names:
            if name not in landmarks and name not in output:
                self._handle_missing(name, output)

        return output

    def _handle_missing(self, name: str, output: Dict[str, SimplePoint]):
        cnt = self._missing_counts.get(name, 0) + 1
        self._missing_counts[name] = cnt
        if cnt <= self.gap_max:
            # Forward fill using last EMA state if exists (EMA approximates last value)
            if name in self._ema_state:
                x, y = self._ema_state[name]
                output[name] = SimplePoint(x=x, y=y, visibility=0.0)  # visibility 0 to mark filled
        # else: beyond gap_max we do nothing (landmark absent)

__all__ = ["LandmarkSmoother", "SimplePoint"]