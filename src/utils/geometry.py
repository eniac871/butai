"""
Geometry and biomechanical helper functions for gait analysis.

Functions here operate on lightweight dictionaries of landmarks
{ "LEFT_HIP": Landmark, ... } where Landmark has x, y, visibility.
They are pure (stateless) and return floats (degrees or pixels) or math.nan.
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import math

# Small epsilon to avoid division by zero
_EPS = 1e-6
_RAD2DEG = 180.0 / math.pi

# ---------------------------
# Dataclasses
# ---------------------------

@dataclass
class Point:
    x: float
    y: float
    visibility: float = 1.0

    @property
    def valid(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y) or self.visibility <= 0.0)

@dataclass
class SideMetrics:
    hip_flex_deg: float = math.nan
    knee_deg: float = math.nan
    foot_height: float = math.nan       # pixels
    foot_lift_deg: float = math.nan
    leg_length: float = math.nan
    valid: bool = False

# ---------------------------
# Vector utilities
# ---------------------------

def _vec(a: Point, b: Point) -> Tuple[float, float]:
    return (b.x - a.x, b.y - a.y)

def _norm(v: Tuple[float, float]) -> float:
    return math.hypot(v[0], v[1])

def _dot(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return a[0]*b[0] + a[1]*b[1]

def safe_angle(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    """
    Return angle between vectors u and v in degrees.
    Returns math.nan if invalid.
    """
    nu = _norm(u)
    nv = _norm(v)
    if nu < _EPS or nv < _EPS:
        return math.nan
    cos_t = _dot(u, v) / (nu * nv)
    # Clamp for numerical stability
    cos_t = max(-1.0, min(1.0, cos_t))
    return math.degrees(math.acos(cos_t))

# ---------------------------
# Angle helpers
# ---------------------------

def hip_flexion(side: str, lms: Dict[str, Point]) -> float:
    """
    Hip flexion angle: angle between torso vector (midShoulder - midHip)
    and thigh vector (hip - knee).
    side: "LEFT" or "RIGHT"
    """
    shoulder_L = lms.get("LEFT_SHOULDER")
    shoulder_R = lms.get("RIGHT_SHOULDER")
    hip_L = lms.get("LEFT_HIP")
    hip_R = lms.get("RIGHT_HIP")
    knee = lms.get(f"{side}_KNEE")
    hip = lms.get(f"{side}_HIP")

    if not all([shoulder_L, shoulder_R, hip_L, hip_R, knee, hip]):
        return math.nan
    if not all([p.valid for p in [shoulder_L, shoulder_R, hip_L, hip_R, knee, hip]]):
        return math.nan

    mid_sh = Point((shoulder_L.x + shoulder_R.x)/2.0, (shoulder_L.y + shoulder_R.y)/2.0)
    mid_hip = Point((hip_L.x + hip_R.x)/2.0, (hip_L.y + hip_R.y)/2.0)

    torso_vec = _vec(mid_hip, mid_sh)          # upward vector
    thigh_vec = _vec(hip, knee)                # downward towards knee
    return safe_angle(torso_vec, thigh_vec)

def knee_angle(side: str, lms: Dict[str, Point]) -> float:
    """
    Knee joint angle (internal) between thigh and shank.
    """
    hip = lms.get(f"{side}_HIP")
    knee = lms.get(f"{side}_KNEE")
    ankle = lms.get(f"{side}_ANKLE")
    if not all([hip, knee, ankle]):
        return math.nan
    if not all([p.valid for p in [hip, knee, ankle]]):
        return math.nan

    thigh = _vec(knee, hip)      # vector from knee to hip
    shank = _vec(knee, ankle)    # vector from knee to ankle
    return safe_angle(thigh, shank)

def leg_length(side: str, lms: Dict[str, Point]) -> float:
    hip = lms.get(f"{side}_HIP")
    ankle = lms.get(f"{side}_ANKLE")
    if not hip or not ankle or not hip.valid or not ankle.valid:
        return math.nan
    return _norm(_vec(hip, ankle))

def foot_height(side: str, lms: Dict[str, Point], baseline_y: float) -> float:
    """
    Positive upwards (baseline_y - ankle_y). If baseline unknown or ankle invalid -> nan.
    """
    ankle = lms.get(f"{side}_ANKLE")
    if ankle is None or not ankle.valid or math.isnan(baseline_y):
        return math.nan
    h = baseline_y - ankle.y
    return h if h > 0 else 0.0

def foot_lift_angle(height: float, leg_len: float) -> float:
    if math.isnan(height) or math.isnan(leg_len) or leg_len < _EPS or height <= 0:
        return math.nan
    ratio = max(0.0, min(1.0, height / leg_len))
    return math.degrees(math.asin(ratio))

# ---------------------------
# Aggregated side metrics
# ---------------------------

def compute_side_metrics(side: str, lms: Dict[str, Point], baseline_y: float) -> SideMetrics:
    """
    Compute all metrics for one side.
    """
    hip_flex = hip_flexion(side, lms)
    knee = knee_angle(side, lms)
    leg_len = leg_length(side, lms)
    f_height = foot_height(side, lms, baseline_y)
    f_lift = foot_lift_angle(f_height, leg_len)

    valid = not math.isnan(hip_flex) and not math.isnan(knee)
    return SideMetrics(
        hip_flex_deg=hip_flex,
        knee_deg=knee,
        foot_height=f_height,
        foot_lift_deg=f_lift,
        leg_length=leg_len,
        valid=valid
    )

# ---------------------------
# Mid-hip point & speed helpers
# ---------------------------

def mid_hip(lms: Dict[str, Point]) -> Optional[Point]:
    lh = lms.get("LEFT_HIP")
    rh = lms.get("RIGHT_HIP")
    if not lh or not rh or not lh.valid or not rh.valid:
        return None
    return Point((lh.x + rh.x)/2.0, (lh.y + rh.y)/2.0, (lh.visibility + rh.visibility)/2.0)

def displacement(p_prev: Point, p_cur: Point) -> float:
    return math.hypot(p_cur.x - p_prev.x, p_cur.y - p_prev.y)

def speed_px_s(p_prev: Point, p_cur: Point, fps: float, horizontal_only: bool = False) -> float:
    if p_prev is None or p_cur is None or fps <= 0:
        return math.nan
    if horizontal_only:
        dx = p_cur.x - p_prev.x
        return abs(dx) * fps
    return displacement(p_prev, p_cur) * fps

__all__ = [
    "Point",
    "SideMetrics",
    "safe_angle",
    "hip_flexion",
    "knee_angle",
    "leg_length",
    "foot_height",
    "foot_lift_angle",
    "compute_side_metrics",
    "mid_hip",
    "speed_px_s",
]