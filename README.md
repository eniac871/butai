# Gait Analyzer

Lightweight single-camera (fixed) gait metric extractor using MediaPipe Pose + OpenCV. Produces per-frame CSV, summary JSON, and optional annotated video.

## Features

- Pose extraction (MediaPipe Pose)
- Landmark smoothing (none / EMA / Savitzky-Golay)
- Per-frame metrics: hip flexion, knee angle, leg length, foot height, foot lift angle, speed
- Stance baseline estimation (per-leg median of low vertical velocity ankle y)
- Foot swing peak detection (3-frame local maxima, min separation & prominence)
- Annotated video (skeleton, metrics panel, peak markers, foot height bars)
- Early exit if no detections; baseline resolution warning
- Configurable peak detection & annotation toggles

## Quick Start

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m src.cli --input path/to/video.mp4 --out-csv outputs/metrics.csv --summary-json outputs/summary.json --out-video outputs/annot.mp4 --smoothing ema --show
```

## CLI Arguments

```text
--input (required)                Input mp4
--out-csv                         Frame metrics CSV (default outputs/metrics.csv)
--summary-json                    Summary JSON (default outputs/summary.json)
--out-video                       Annotated mp4 (optional)
--min-visibility                  Draw threshold (default 0.5)
--smoothing {none,ema,sgolay}     Landmark smoothing (default none)
--every-nth-frame N               Process every Nth frame (default 1)
--speed-horizontal-only           Only horizontal component for speed
--show                            Live preview window
--limit-frames K                  Cap processed frames
--debug                           Print debug summary
--peak-min-sep INT                Override peak min frame separation (default 8)
--peak-prominence FLOAT           Override peak prominence px (default 5.0)
--no-annot-peaks                  Disable peak markers
--no-annot-footheight             Disable foot height bars
```

## Outputs

1. CSV (per frame): columns order

```
frame,time_s,speed_px_s,hipFlex_L,hipFlex_R,knee_L,knee_R,footHeight_L,footHeight_R,footLiftAngle_L,footLiftAngle_R,legLength_L,legLength_R,valid_L,valid_R,footPeak_L,footPeak_R
```

2. Summary JSON:
```json
{
  "avg_speed_px_s": ...,
  "avg_hipFlex_L": ...,
  "avg_hipFlex_R": ...,
  "avg_knee_L": ...,
  "avg_knee_R": ...,
  "avg_footLiftAngle_L": ...,
  "avg_footLiftAngle_R": ...,
  "frames_processed": ...,
  "frames_valid_L": ...,
  "frames_valid_R": ...
}
```

3. Annotated video (optional):
- Panel: speed, angles, foot heights, peak flags
- Peak frames: red ankle marker
- Foot height bars: vertical colored bar ankle→baseline + baseline tick

## Metric Definitions

Coordinate system: OpenCV image space, origin top-left, +x right, +y down.

Let:
- $H_L,H_R$ hip centers (LEFT\_HIP / RIGHT\_HIP)
- $S_L,S_R$ shoulder centers (LEFT\_SHOULDER / RIGHT\_SHOULDER)
- $K_L,K_R$ knees, $A_L,A_R$ ankles

Torso vector (side-agnostic):
$T = \text{mid\_hip} \rightarrow \text{mid\_shoulder}$; mid points are simple averages.

Hip flexion (per side):
$ \theta_{hip} = \text{angle\_deg}(T, \text{hip} \rightarrow \text{knee}) $

Knee angle (internal):
$ \theta_{knee} = \text{angle\_deg}((\text{knee} \rightarrow \text{hip}), (\text{knee} \rightarrow \text{ankle})) $

Leg length (instant):
$ L = \| \text{hip} - \text{knee} \| + \| \text{knee} - \text{ankle} \| $

Baseline (per leg):
Median ankle $y$ while vertical velocity $<$ threshold; fallback = max sample if insufficient.

Foot height:
$ h = \text{baseline}_y - y_{ankle} \ge 0 $

Foot lift angle:
$ \alpha = \arcsin\left(\frac{h}{L}\right)$ (in degrees) if $L>0$ else NaN. (Small-angle approximation for relative elevation.)

Speed (mid-hip):
$ v = \frac{ \| P_t - P_{t-1} \| }{\Delta t}$ (or horizontal component only) multiplied by $fps$ already handled in [`utils/geometry.speed_px_s()`](src/utils/geometry.py:1).

Peak detection:
A frame $f$ is a peak if footHeight at $f$ exceeds its immediate neighbors (window size 3), each difference $\ge$ prominence, and last peak at least min separation frames prior.

## Baseline Reliability

If baseline unresolved (warning emitted) foot height & derived foot lift angles may be unstable (expect NaNs or small values). Ensure some stance (low vertical motion) frames early in video.

## Smoothing

Mode selection via `--smoothing`:
- none: raw landmarks
- ema: exponential moving average (online)
- sgolay: Savitzky-Golay on fixed window (centred)

Applied before metric computations.

Implementation in [`src/analysis/smoothing.py`](src/analysis/smoothing.py:1).

## Key Modules

- CLI / orchestration: [`src/cli.py`](src/cli.py:1)
- Pose extraction: [`src/analysis/pose_extractor.py`](src/analysis/pose_extractor.py:1)
- Metrics & baseline: [`src/analysis/metrics.py`](src/analysis/metrics.py:1)
- Geometry math: [`src/utils/geometry.py`](src/utils/geometry.py:1)
- Annotation: [`src/analysis/annotator.py`](src/analysis/annotator.py:1)
- Smoothing: [`src/analysis/smoothing.py`](src/analysis/smoothing.py:1)

## Error Handling

Implemented:
- Missing / unreadable video → exit code 2
- Zero-frame video guard
- Early exit if no pose detections in first 120 processed frames
- Baseline unresolved warning on finalize

Planned:
- Structured warning aggregation
- Optional log file

## Limitations

- Single subject, upright, fixed camera
- No perspective correction / real-world scaling
- Gait events (heel strike / toe off) not explicitly detected
- Foot lift angle assumes small-angle vertical approximation

## Suggested Improvements (Backlog)

- Stride segmentation
- Automatic treadmill belt compensation
- Outlier smoothing for transient landmark drops
- Confidence-weighted EMA

## License

Internal / TBD.
