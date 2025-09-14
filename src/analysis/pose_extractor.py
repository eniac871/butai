"""
Pose extraction wrapper around MediaPipe Pose.
Provides per-frame landmark pixels + normalized coords + visibility.

Dependencies: mediapipe, opencv-python, numpy
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import mediapipe as mp

# Selected landmark indices (MediaPipe Pose v0.10+)
MP_LANDMARKS = mp.solutions.pose.PoseLandmark

# Core joints required for current metrics
REQUIRED_LANDMARKS = [
    MP_LANDMARKS.LEFT_SHOULDER,
    MP_LANDMARKS.RIGHT_SHOULDER,
    MP_LANDMARKS.LEFT_HIP,
    MP_LANDMARKS.RIGHT_HIP,
    MP_LANDMARKS.LEFT_KNEE,
    MP_LANDMARKS.RIGHT_KNEE,
    MP_LANDMARKS.LEFT_ANKLE,
    MP_LANDMARKS.RIGHT_ANKLE,
]

NAME_MAP = {lm.name: lm.value for lm in MP_LANDMARKS}

@dataclass
class Landmark:
    name: str
    x: float          # pixel x
    y: float          # pixel y
    x_norm: float     # normalized 0..1
    y_norm: float
    visibility: float

@dataclass
class PoseFrame:
    frame_index: int
    time_s: float
    width: int
    height: int
    landmarks: Dict[str, Landmark]

    def get(self, name: str) -> Optional[Landmark]:
        return self.landmarks.get(name)

class PoseExtractor:
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=enable_segmentation,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def close(self) -> None:
        if self._pose:
            self._pose.close()

    def extract(self, frame_bgr: np.ndarray, frame_index: int, fps: float) -> Optional[PoseFrame]:
        """
        Process a BGR frame and return PoseFrame or None if detection failed.
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._pose.process(frame_rgb)
        if not results.pose_landmarks:
            return None

        lm_list = results.pose_landmarks.landmark
        landmarks: Dict[str, Landmark] = {}

        for lm in REQUIRED_LANDMARKS:
            l = lm_list[lm.value]
            # Guard normalized values
            if any(math.isnan(v) for v in (l.x, l.y)) or l.visibility is None:
                continue
            x_norm = float(l.x)
            y_norm = float(l.y)
            # Convert to pixel (clamp just in case)
            x_px = float(np.clip(x_norm * w, 0, w - 1))
            y_px = float(np.clip(y_norm * h, 0, h - 1))
            landmarks[lm.name] = Landmark(
                name=lm.name,
                x=x_px,
                y=y_px,
                x_norm=x_norm,
                y_norm=y_norm,
                visibility=float(l.visibility),
            )

        if not landmarks:
            return None

        time_s = frame_index / fps if fps > 0 else frame_index / 30.0
        return PoseFrame(
            frame_index=frame_index,
            time_s=time_s,
            width=w,
            height=h,
            landmarks=landmarks,
        )

def draw_basic_skeleton(frame: np.ndarray, pose_frame: PoseFrame, visibility_thresh: float = 0.0) -> None:
    """
    Quick minimal skeleton overlay for early debugging (should be replaced by full annotator later).
    """
    color = (0, 255, 0)
    radius = 4
    thickness = 2

    def valid(name: str) -> bool:
        lm = pose_frame.get(name)
        return lm is not None and lm.visibility >= visibility_thresh

    pairs = [
        ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
        ("LEFT_HIP", "RIGHT_HIP"),
        ("LEFT_SHOULDER", "LEFT_HIP"),
        ("RIGHT_SHOULDER", "RIGHT_HIP"),
        ("LEFT_HIP", "LEFT_KNEE"),
        ("LEFT_KNEE", "LEFT_ANKLE"),
        ("RIGHT_HIP", "RIGHT_KNEE"),
        ("RIGHT_KNEE", "RIGHT_ANKLE"),
    ]

    # Draw joints
    for name, lm in pose_frame.landmarks.items():
        if lm.visibility < visibility_thresh:
            continue
        cv2.circle(frame, (int(lm.x), int(lm.y)), radius, color, -1)

    # Draw bones
    for a, b in pairs:
        if valid(a) and valid(b):
            la = pose_frame.get(a)
            lb = pose_frame.get(b)
            cv2.line(frame, (int(la.x), int(la.y)), (int(lb.x), int(lb.y)), color, thickness)

__all__ = [
    "PoseExtractor",
    "PoseFrame",
    "Landmark",
    "draw_basic_skeleton",
]