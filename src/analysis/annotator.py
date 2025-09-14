"""
Rich video annotation utilities.

Features:
- Draw skeletal connections
- Label key body segments (Head, Torso, Left/Right Arm, Left/Right Leg)
- Overlay per-leg angles (hip flexion, knee angle, foot lift angle), foot heights, speed
- Highlight detected foot swing peaks (ankle height local maxima)
- Foot height visualization (bar from ankle to stance baseline + baseline marker)
- Placeholder for future stride cycle indexing

Inputs:
- frame: BGR np.ndarray
- pose_frame: PoseFrame (from pose_extractor)
- frame_metrics: FrameMetrics (from metrics pipeline)
"""

from __future__ import annotations
import cv2
import math
from typing import Tuple, Dict

try:
    from analysis.pose_extractor import PoseFrame
    from analysis.metrics import FrameMetrics
except ImportError:
    # Fallback for type checkers
    PoseFrame = object  # type: ignore
    FrameMetrics = object  # type: ignore

# Basic skeleton connections (subset focusing on torso & legs)
_CONNECTIONS = [
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_SHOULDER", "LEFT_HIP"),
    ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"),
    ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_HIP", "RIGHT_KNEE"),
    ("RIGHT_KNEE", "RIGHT_ANKLE"),
]

# Colors (B,G,R)
COLORS = {
    "skeleton": (0, 255, 0),
    "text": (255, 255, 255),
    "panel_bg": (32, 32, 32),
    "panel_border": (128, 128, 128),
    "left_leg": (255, 140, 0),
    "right_leg": (0, 165, 255),
    "warn": (0, 0, 255),
    "peak": (0, 0, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX

def _draw_panel(frame, lines, origin=(10, 60)):
    """
    Draw a semi-transparent info panel with metric lines.
    """
    x, y = origin
    line_h = 18
    pad_x = 6
    pad_y = 6
    width = max([cv2.getTextSize(t, FONT, 0.5, 1)[0][0] for t in lines]) + pad_x * 2
    height = line_h * len(lines) + pad_y * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), COLORS["panel_bg"], -1)
    cv2.rectangle(overlay, (x, y), (x + width, y + height), COLORS["panel_border"], 1)
    alpha = 0.65
    frame[y:y+height, x:x+width] = cv2.addWeighted(overlay[y:y+height, x:x+width], alpha, frame[y:y+height, x:x+width], 1 - alpha, 0)

    ty = y + pad_y + 12
    for line in lines:
        cv2.putText(frame, line, (x + pad_x, ty), FONT, 0.5, COLORS["text"], 1, cv2.LINE_AA)
        ty += line_h


def _valid(pf: PoseFrame, name: str, vis_thresh: float) -> bool:
    lm = pf.landmarks.get(name)
    return lm is not None and lm.visibility >= vis_thresh


def draw_skeleton(frame, pf: PoseFrame, vis_thresh: float):
    for a, b in _CONNECTIONS:
        if _valid(pf, a, vis_thresh) and _valid(pf, b, vis_thresh):
            la = pf.landmarks[a]
            lb = pf.landmarks[b]
            cv2.line(frame, (int(la.x), int(la.y)), (int(lb.x), int(lb.y)), COLORS["skeleton"], 2)
    for name, lm in pf.landmarks.items():
        if lm.visibility >= vis_thresh:
            cv2.circle(frame, (int(lm.x), int(lm.y)), 4, COLORS["skeleton"], -1)


def label_body_regions(frame, pf: PoseFrame, vis_thresh: float):
    """
    Minimal semantic labels: Head (approx using shoulders midpoint), Torso, L.Leg, R.Leg.
    """
    shL = pf.landmarks.get("LEFT_SHOULDER")
    shR = pf.landmarks.get("RIGHT_SHOULDER")
    hipL = pf.landmarks.get("LEFT_HIP")
    hipR = pf.landmarks.get("RIGHT_HIP")

    if all([shL, shR, hipL, hipR]):
        # Head label above shoulder midpoint
        mid_sh_x = int((shL.x + shR.x) / 2)
        mid_sh_y = int((shL.y + shR.y) / 2)
        cv2.putText(frame, "Head", (mid_sh_x - 15, max(0, mid_sh_y - 25)), FONT, 0.5, COLORS["text"], 1, cv2.LINE_AA)
        # Torso label
        mid_torso_x = int((hipL.x + hipR.x) / 2)
        mid_torso_y = int((hipL.y + hipR.y) / 2)
        cv2.putText(frame, "Torso", (mid_torso_x - 18, mid_torso_y), FONT, 0.5, COLORS["text"], 1, cv2.LINE_AA)

    # Legs labels near knees
    kneeL = pf.landmarks.get("LEFT_KNEE")
    if kneeL and kneeL.visibility >= vis_thresh:
        cv2.putText(frame, "L-Leg", (int(kneeL.x) - 20, int(kneeL.y)), FONT, 0.45, COLORS["left_leg"], 1, cv2.LINE_AA)
    kneeR = pf.landmarks.get("RIGHT_KNEE")
    if kneeR and kneeR.visibility >= vis_thresh:
        cv2.putText(frame, "R-Leg", (int(kneeR.x) - 20, int(kneeR.y)), FONT, 0.45, COLORS["right_leg"], 1, cv2.LINE_AA)


def overlay_metrics(frame, fm: FrameMetrics):
    """
    Panel with speed and per-leg metrics (degrees) and peak flags.
    """
    def fmt(v, prec=1):
        return f"{v:.{prec}f}" if v == v else "NaN"  # NaN check

    peak_tag_L = "*" if fm.footPeak_L else ""
    peak_tag_R = "*" if fm.footPeak_R else ""

    lines = [
        f"Speed px/s: {fmt(fm.speed_px_s)}",
        f"HipFlex L/R: {fmt(fm.hipFlex_L)}/{fmt(fm.hipFlex_R)}",
        f"Knee L/R: {fmt(fm.knee_L)}/{fmt(fm.knee_R)}",
        f"FootLift L/R: {fmt(fm.footLiftAngle_L)}/{fmt(fm.footLiftAngle_R)}",
        f"FootH L/R px: {fmt(fm.footHeight_L)}/{fmt(fm.footHeight_R)}",
        f"Peaks L/R: {fm.footPeak_L}{peak_tag_L}/{fm.footPeak_R}{peak_tag_R}",
    ]
    _draw_panel(frame, lines, origin=(10, 50))


def _draw_peak_markers(frame, pf: PoseFrame, fm: FrameMetrics, vis_thresh: float):
    """
    Draw visual markers at ankle locations when a foot peak flag is set.
    """
    if fm.footPeak_L:
        ankL = pf.landmarks.get("LEFT_ANKLE")
        if ankL and ankL.visibility >= vis_thresh:
            cv2.circle(frame, (int(ankL.x), int(ankL.y)), 9, COLORS["peak"], 2)
            cv2.circle(frame, (int(ankL.x), int(ankL.y)), 3, COLORS["peak"], -1)
    if fm.footPeak_R:
        ankR = pf.landmarks.get("RIGHT_ANKLE")
        if ankR and ankR.visibility >= vis_thresh:
            cv2.circle(frame, (int(ankR.x), int(ankR.y)), 9, COLORS["peak"], 2)
            cv2.circle(frame, (int(ankR.x), int(ankR.y)), 3, COLORS["peak"], -1)


def _draw_foot_height_bars(frame, pf: PoseFrame, fm: FrameMetrics, vis_thresh: float):
    """
    Visualize foot height:
      - Vertical bar from ankle to inferred baseline (baseline_y = ankle_y + footHeight)
      - Short horizontal tick to mark baseline.
    Uses stored footHeight_* from metrics (>=0).
    """
    h, w = frame.shape[:2]

    def clamp_y(y: float) -> int:
        return int(max(0, min(h - 1, y)))

    # LEFT
    ankL = pf.landmarks.get("LEFT_ANKLE")
    if ankL and ankL.visibility >= vis_thresh and fm.footHeight_L == fm.footHeight_L:
        baseline_y_L = ankL.y + fm.footHeight_L
        yA = clamp_y(ankL.y)
        yB = clamp_y(baseline_y_L)
        x = int(ankL.x)
        col = COLORS["left_leg"]
        cv2.line(frame, (x, yA), (x, yB), col, 2)
        # baseline tick
        cv2.line(frame, (x - 8, yB), (x + 8, yB), col, 1)

    # RIGHT
    ankR = pf.landmarks.get("RIGHT_ANKLE")
    if ankR and ankR.visibility >= vis_thresh and fm.footHeight_R == fm.footHeight_R:
        baseline_y_R = ankR.y + fm.footHeight_R
        yA = clamp_y(ankR.y)
        yB = clamp_y(baseline_y_R)
        x = int(ankR.x)
        col = COLORS["right_leg"]
        cv2.line(frame, (x, yA), (x, yB), col, 2)
        cv2.line(frame, (x - 8, yB), (x + 8, yB), col, 1)


def annotate_frame(
    frame,
    pose_frame: PoseFrame,
    frame_metrics: FrameMetrics,
    visibility_thresh: float = 0.5,
    draw_angles: bool = True,
    draw_peaks: bool = True,
    draw_foot_height: bool = True,
) -> None:
    """
    High-level annotation orchestrator:
    - Draw skeleton
    - Label body regions
    - Overlay metrics panel
    - Highlight ankle peak frames (optional)
    - Draw foot height bars & baseline markers (optional)
    """
    draw_skeleton(frame, pose_frame, visibility_thresh)
    label_body_regions(frame, pose_frame, visibility_thresh)
    if draw_angles:
        overlay_metrics(frame, frame_metrics)
    if draw_peaks:
        _draw_peak_markers(frame, pose_frame, frame_metrics, visibility_thresh)
    if draw_foot_height:
        _draw_foot_height_bars(frame, pose_frame, frame_metrics, visibility_thresh)


__all__ = ["annotate_frame"]