"""
Metrics computation pipeline for gait analysis.

Stages handled here (incremental design step):
1. Collect per-frame pose landmarks (from PoseExtractor).
2. Maintain rolling data for ankle baselines (per-leg stance baseline).
3. Compute per-leg metrics (hip flexion, knee angle, leg length, foot height, foot lift angle).
4. Compute speed (mid-hip displacement) in pixels/second.
5. Provide a FrameMetrics dataclass for downstream CSV export.
6. Provide summary accumulation helpers (averages ignoring NaN).

Smoothing, interpolation, advanced peak detection will be layered later.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Iterable
import math

from ..utils.geometry import (
    Point,
    compute_side_metrics,
    mid_hip,
    speed_px_s,
)

# Landmarks names we expect for ankles
LEFT_ANKLE = "LEFT_ANKLE"
RIGHT_ANKLE = "RIGHT_ANKLE"

# ---------------------------------
# Data Structures
# ---------------------------------

@dataclass
class FrameMetrics:
    frame_index: int
    time_s: float
    speed_px_s: float = math.nan

    hipFlex_L: float = math.nan
    hipFlex_R: float = math.nan
    knee_L: float = math.nan
    knee_R: float = math.nan
    footHeight_L: float = math.nan
    footHeight_R: float = math.nan
    footLiftAngle_L: float = math.nan
    footLiftAngle_R: float = math.nan
    legLength_L: float = math.nan
    legLength_R: float = math.nan

    valid_L: int = 0
    valid_R: int = 0

    # Foot swing phase peak flags (1 = peak detected for that frame)
    footPeak_L: int = 0
    footPeak_R: int = 0

    def as_row(self) -> List:
        return [
            self.frame_index,
            self.time_s,
            self.speed_px_s,
            self.hipFlex_L,
            self.hipFlex_R,
            self.knee_L,
            self.knee_R,
            self.footHeight_L,
            self.footHeight_R,
            self.footLiftAngle_L,
            self.footLiftAngle_R,
            self.legLength_L,
            self.legLength_R,
            self.valid_L,
            self.valid_R,
            self.footPeak_L,
            self.footPeak_R,
        ]

CSV_HEADER = [
    "frame",
    "time_s",
    "speed_px_s",
    "hipFlex_L",
    "hipFlex_R",
    "knee_L",
    "knee_R",
    "footHeight_L",
    "footHeight_R",
    "footLiftAngle_L",
    "footLiftAngle_R",
    "legLength_L",
    "legLength_R",
    "valid_L",
    "valid_R",
    "footPeak_L",
    "footPeak_R",
]

# ---------------------------------
# Baseline Estimator
# ---------------------------------

class BaselineEstimator:
    """
    Estimate per-leg stance baseline ankle y (larger y = lower in image).
    Strategy (initial, simplified):
      - Collect ankle y values while vertical velocity is below threshold.
      - After min_samples or at end, compute median to produce baseline.
    """

    def __init__(
        self,
        velocity_threshold: float = 15.0,  # px/s
        min_samples: int = 15,
    ) -> None:
        self.velocity_threshold = velocity_threshold
        self.min_samples = min_samples
        self._samples_L: List[float] = []
        self._samples_R: List[float] = []
        self.baseline_L: float = math.nan
        self.baseline_R: float = math.nan
        self._prev_L: Optional[Point] = None
        self._prev_R: Optional[Point] = None
        self._prev_time: Optional[float] = None

    def update(self, landmarks: Dict[str, Point], time_s: float) -> None:
        ank_L = landmarks.get(LEFT_ANKLE)
        ank_R = landmarks.get(RIGHT_ANKLE)

        if ank_L and ank_R and ak_valid(ank_L) and ak_valid(ank_R):
            if self._prev_time is not None and self._prev_L and self._prev_R:
                dt = time_s - self._prev_time
                if dt > 0:
                    vy_L = abs((ank_L.y - self._prev_L.y) / dt)
                    vy_R = abs((ank_R.y - self._prev_R.y) / dt)
                    if vy_L < self.velocity_threshold:
                        self._samples_L.append(ank_L.y)
                    if vy_R < self.velocity_threshold:
                        self._samples_R.append(ank_R.y)
            # Update previous
            self._prev_L = ank_L
            self._prev_R = ank_R
            self._prev_time = time_s

    def finalize_if_ready(self) -> None:
        if math.isnan(self.baseline_L) and len(self._samples_L) >= self.min_samples:
            self.baseline_L = median(self._samples_L)
        if math.isnan(self.baseline_R) and len(self._samples_R) >= self.min_samples:
            self.baseline_R = median(self._samples_R)

    def force_finalize(self) -> None:
        """
        Called at end if still NaN: fallback to max (largest) y as conservative baseline.
        """
        if math.isnan(self.baseline_L) and self._samples_L:
            self.baseline_L = max(self._samples_L)
        if math.isnan(self.baseline_R) and self._samples_R:
            self.baseline_R = max(self._samples_R)

# ---------------------------------
# Helper Functions
# ---------------------------------

def median(values: List[float]) -> float:
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])

def ak_valid(p: Point) -> bool:
    return p is not None and p.valid

# ---------------------------------
# Metrics Computer
# ---------------------------------

class MetricsComputer:
    """
    Stateless computations + baseline management + previous mid-hip storage for speed.
    """

    def __init__(self, fps: float, horizontal_speed_only: bool = False) -> None:
        self.fps = fps if fps > 0 else 30.0
        self.horizontal_speed_only = horizontal_speed_only
        self._prev_mid_hip: Optional[Point] = None
        self._baseline = BaselineEstimator()

    def process_frame(self, frame_index: int, time_s: float, landmarks: Dict[str, Point]) -> FrameMetrics:
        # Update baseline estimator first
        self._baseline.update(landmarks, time_s)
        self._baseline.finalize_if_ready()

        # Compute mid-hip speed
        cur_mid = mid_hip(landmarks)
        if cur_mid and self._prev_mid_hip:
            spd = speed_px_s(self._prev_mid_hip, cur_mid, self.fps, self.horizontal_speed_only)
        else:
            spd = math.nan
        if cur_mid:
            self._prev_mid_hip = cur_mid

        # Compute side metrics
        mL = compute_side_metrics("LEFT", landmarks, self._baseline.baseline_L)
        mR = compute_side_metrics("RIGHT", landmarks, self._baseline.baseline_R)

        fm = FrameMetrics(
            frame_index=frame_index,
            time_s=time_s,
            speed_px_s=spd,
            hipFlex_L=mL.hip_flex_deg,
            hipFlex_R=mR.hip_flex_deg,
            knee_L=mL.knee_deg,
            knee_R=mR.knee_deg,
            footHeight_L=mL.foot_height,
            footHeight_R=mR.foot_height,
            footLiftAngle_L=mL.foot_lift_deg,
            footLiftAngle_R=mR.foot_lift_deg,
            legLength_L=mL.leg_length,
            legLength_R=mR.leg_length,
            valid_L=1 if mL.valid else 0,
            valid_R=1 if mR.valid else 0,
        )
        return fm

    def finalize(self) -> None:
        self._baseline.force_finalize()

# ---------------------------------
# Summary Accumulator
# ---------------------------------

@dataclass
class SummaryAccumulator:
    speed: List[float] = field(default_factory=list)
    hipFlex_L: List[float] = field(default_factory=list)
    hipFlex_R: List[float] = field(default_factory=list)
    knee_L: List[float] = field(default_factory=list)
    knee_R: List[float] = field(default_factory=list)
    footLift_L: List[float] = field(default_factory=list)
    footLift_R: List[float] = field(default_factory=list)
    frames_processed: int = 0
    frames_valid_L: int = 0
    frames_valid_R: int = 0

    def add(self, fm: FrameMetrics) -> None:
        self.frames_processed += 1
        if not math.isnan(fm.speed_px_s):
            self.speed.append(fm.speed_px_s)
        if not math.isnan(fm.hipFlex_L):
            self.hipFlex_L.append(fm.hipFlex_L)
        if not math.isnan(fm.hipFlex_R):
            self.hipFlex_R.append(fm.hipFlex_R)
        if not math.isnan(fm.knee_L):
            self.knee_L.append(fm.knee_L)
        if not math.isnan(fm.knee_R):
            self.knee_R.append(fm.knee_R)
        if not math.isnan(fm.footLiftAngle_L):
            self.footLift_L.append(fm.footLiftAngle_L)
        if not math.isnan(fm.footLiftAngle_R):
            self.footLift_R.append(fm.footLiftAngle_R)
        self.frames_valid_L += fm.valid_L
        self.frames_valid_R += fm.valid_R

    def _mean(self, arr: List[float]) -> float:
        return sum(arr)/len(arr) if arr else math.nan

    def to_dict(self) -> Dict[str, float]:
        return {
            "avg_speed_px_s": self._mean(self.speed),
            "avg_hipFlex_L": self._mean(self.hipFlex_L),
            "avg_hipFlex_R": self._mean(self.hipFlex_R),
            "avg_knee_L": self._mean(self.knee_L),
            "avg_knee_R": self._mean(self.knee_R),
            "avg_footLiftAngle_L": self._mean(self.footLift_L),
            "avg_footLiftAngle_R": self._mean(self.footLift_R),
            "frames_processed": self.frames_processed,
            "frames_valid_L": self.frames_valid_L,
            "frames_valid_R": self.frames_valid_R,
        }

__all__ = [
    "FrameMetrics",
    "CSV_HEADER",
    "MetricsComputer",
    "SummaryAccumulator",
]