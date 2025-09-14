"""
Command line interface for gait analysis processing.

Implemented features:
- Read input video
- Extract pose (MediaPipe)
- Landmark smoothing (EMA / Savitzky-Golay) prior to metrics
- Compute per-frame metrics (angles, speed, baseline estimation)
- Foot peak detection (3-point local maxima with min separation & prominence)
- Write CSV (frame-level)
- Write summary JSON (averages)
- Optional annotated output video (rich overlay: skeleton + angles + speed + foot heights)
- Basic progress display

Pending / future:
- Enhanced error handling & warnings
- Unit tests & performance tuning
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import math
from collections import deque
from typing import Optional

import cv2
from tqdm import tqdm

from .analysis.pose_extractor import PoseExtractor
from .analysis.metrics import (
    MetricsComputer,
    SummaryAccumulator,
    CSV_HEADER,
)
from .analysis.smoothing import LandmarkSmoother, SimplePoint
from .analysis.annotator import annotate_frame
from .utils.geometry import Point


# Foot peak detection default parameters (may be overridden by CLI args)
PEAK_MIN_SEP = 8          # minimum frame separation between detected peaks
PEAK_PROMINENCE = 5.0     # minimum pixel prominence versus immediate neighbors
# Early exit guard if no detections for many frames
NO_DETECTION_EARLY_EXIT_FRAMES = 120

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="gait_analyzer",
        description="Analyze gait metrics from a fixed-camera video using MediaPipe Pose."
    )
    p.add_argument("--input", required=True, help="Input video file (mp4)")
    p.add_argument("--out-csv", default="outputs/metrics.csv", help="Output CSV file path")
    p.add_argument("--summary-json", default="outputs/summary.json", help="Summary JSON output path")
    p.add_argument("--out-video", default=None, help="Annotated output video path (optional)")
    p.add_argument("--min-visibility", type=float, default=0.5, help="Visibility threshold for drawing (annotation only for now)")
    p.add_argument("--smoothing", choices=["none", "ema", "sgolay"], default="none", help="Landmark smoothing mode")
    p.add_argument("--every-nth-frame", type=int, default=1, help="Process every Nth frame to reduce compute cost")
    p.add_argument("--speed-horizontal-only", action="store_true", help="Compute speed using horizontal displacement only")
    p.add_argument("--show", action="store_true", help="Display live preview window")
    p.add_argument("--limit-frames", type=int, default=0, help="Optional cap on number of frames processed (0 = all)")
    p.add_argument("--debug", action="store_true", help="Enable extra debug logging")

    # Peak detection overrides
    p.add_argument("--peak-min-sep", type=int, default=PEAK_MIN_SEP, help="Minimum frame separation between foot height peaks")
    p.add_argument("--peak-prominence", type=float, default=PEAK_PROMINENCE, help="Minimum pixel prominence for a foot height peak")

    # Annotation feature toggles
    p.add_argument("--no-annot-peaks", action="store_true", help="Disable drawing peak markers in annotated video")
    p.add_argument("--no-annot-footheight", action="store_true", help="Disable drawing foot height bars/baseline in annotated video")

    return p.parse_args()


def ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def open_video(path: str):
    if not os.path.exists(path):
        print(f"[ERROR] Video file not found: {path}", file=sys.stderr)
        sys.exit(2)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video: {path}", file=sys.stderr)
        sys.exit(2)
    return cap


def get_fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0 or fps > 300:
        return 30.0
    return fps


def init_video_writer(out_path: str, width: int, height: int, fps: float):
    ensure_dir(out_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(out_path, fourcc, fps, (width, height))


def write_summary(summary_path: str, summary_data: dict):
    ensure_dir(summary_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)


def main():
    args = parse_args()

    # Override globals with runtime parameters
    global PEAK_MIN_SEP, PEAK_PROMINENCE
    PEAK_MIN_SEP = max(1, args.peak_min_sep)
    PEAK_PROMINENCE = max(0.0, args.peak_prominence)

    cap = open_video(args.input)
    fps = get_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print("[ERROR] Video appears to have zero frames or metadata unavailable.", file=sys.stderr)
        sys.exit(2)

    if args.limit_frames > 0:
        total_est = min(total_frames, args.limit_frames)
    else:
        total_est = total_frames

    ensure_dir(args.out_csv)
    csv_file = open(args.out_csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(CSV_HEADER)

    pose = PoseExtractor()
    metrics_comp = MetricsComputer(fps=fps, horizontal_speed_only=args.speed_horizontal_only)
    summary = SummaryAccumulator()
    # Initialize landmark smoother (integration of smoothing module)
    smoother = LandmarkSmoother(mode=args.smoothing)

    out_writer = None
    annotated = args.out_video is not None
    if annotated:
        # Tentatively open after first processed frame when we know size.
        pass

    frame_index = 0
    processed_count = 0
    detection_count = 0  # number of frames with any pose detected

    # Buffer for 3-frame window peak detection (delays CSV emission by up to 2 frames)
    buffer = deque()  # holds FrameMetrics
    last_peak_L = -10_000
    last_peak_R = -10_000

    pbar = tqdm(total=total_est if total_est > 0 else None, desc="Processing", unit="frame")

    try:
        while True:
            if args.limit_frames > 0 and processed_count >= args.limit_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % args.every_nth_frame != 0:
                frame_index += 1
                continue

            h, w = frame.shape[:2]

            pf = pose.extract(frame, frame_index, fps)
            if pf is not None:
                detection_count += 1
                # Build raw landmarks for smoothing (only those present)
                raw_for_smoothing = {
                    name: SimplePoint(x=lm.x, y=lm.y, visibility=lm.visibility)
                    for name, lm in pf.landmarks.items()
                }
                smoothed = smoother.process_frame(raw_for_smoothing)

                # Convert smoothed output into geometry Point objects
                lms = {
                    name: Point(x=sp.x, y=sp.y, visibility=sp.visibility)
                    for name, sp in smoothed.items()
                }

                fm = metrics_comp.process_frame(
                    frame_index=pf.frame_index,
                    time_s=pf.time_s,
                    landmarks=lms,
                )
                summary.add(fm)

                # Append to buffer for peak detection (need 3 frames window)
                buffer.append(fm)
                if len(buffer) == 3:
                    prev_fm, mid_fm, next_fm = buffer[0], buffer[1], buffer[2]

                    # LEFT leg peak detection
                    if (not math.isnan(prev_fm.footHeight_L)
                        and not math.isnan(mid_fm.footHeight_L)
                        and not math.isnan(next_fm.footHeight_L)):
                        if (mid_fm.footHeight_L > prev_fm.footHeight_L
                            and mid_fm.footHeight_L > next_fm.footHeight_L
                            and (mid_fm.footHeight_L - prev_fm.footHeight_L) >= PEAK_PROMINENCE
                            and (mid_fm.footHeight_L - next_fm.footHeight_L) >= PEAK_PROMINENCE
                            and (mid_fm.frame_index - last_peak_L) >= PEAK_MIN_SEP):
                            mid_fm.footPeak_L = 1
                            last_peak_L = mid_fm.frame_index

                    # RIGHT leg peak detection
                    if (not math.isnan(prev_fm.footHeight_R)
                        and not math.isnan(mid_fm.footHeight_R)
                        and not math.isnan(next_fm.footHeight_R)):
                        if (mid_fm.footHeight_R > prev_fm.footHeight_R
                            and mid_fm.footHeight_R > next_fm.footHeight_R
                            and (mid_fm.footHeight_R - prev_fm.footHeight_R) >= PEAK_PROMINENCE
                            and (mid_fm.footHeight_R - next_fm.footHeight_R) >= PEAK_PROMINENCE
                            and (mid_fm.frame_index - last_peak_R) >= PEAK_MIN_SEP):
                            mid_fm.footPeak_R = 1
                            last_peak_R = mid_fm.frame_index

                    # Emit oldest frame in buffer (cannot become a peak anymore)
                    emit_fm = buffer.popleft()
                    csv_writer.writerow(emit_fm.as_row())

                if annotated:
                    if out_writer is None:
                        out_writer = init_video_writer(args.out_video, w, h, fps)
                    # Rich annotation (skeleton + angles panel + foot heights + speed)
                    annotate_frame(
                        frame,
                        pf,
                        fm,
                        visibility_thresh=args.min_visibility,
                        draw_peaks=not args.no_annot_peaks,
                        draw_foot_height=not args.no_annot_footheight,
                    )
                    # Add time/frame overlay (separate from metrics panel)
                    cv2.putText(frame,
                                f"t={fm.time_s:.2f}s frame={fm.frame_index}",
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA)
                    out_writer.write(frame)

                if args.show:
                    cv2.imshow("Gait Analysis", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        print("Esc pressed - exiting early.")
                        break

            processed_count += 1
            frame_index += 1
            pbar.update(1)

            if detection_count == 0 and processed_count == NO_DETECTION_EARLY_EXIT_FRAMES:
                print(f"[ERROR] No pose detections in first {NO_DETECTION_EARLY_EXIT_FRAMES} processed frames. Exiting.", file=sys.stderr)
                break

        # Flush remaining buffered frames (last two that could not be peak centers)
        while buffer:
            csv_writer.writerow(buffer.popleft().as_row())

        # Finalization
        metrics_comp.finalize()
        # Baseline warning if still NaN
        bL = metrics_comp._baseline.baseline_L  # type: ignore
        bR = metrics_comp._baseline.baseline_R  # type: ignore
        if math.isnan(bL) or math.isnan(bR):
            print("[WARN] One or both stance baselines unresolved (insufficient low-velocity ankle samples). Foot height values may be unreliable.", file=sys.stderr)
        summ_dict = summary.to_dict()
        write_summary(args.summary_json, summ_dict)

    finally:
        pbar.close()
        cap.release()
        pose.close()
        csv_file.close()
        if out_writer:
            out_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if args.debug:
        print("[DEBUG] Summary:")
        print(json.dumps(summ_dict, indent=2))

    print(f"[INFO] Done. CSV: {args.out_csv}  Summary: {args.summary_json}")
    if annotated:
        print(f"[INFO] Annotated video: {args.out_video}")


if __name__ == "__main__":
    main()