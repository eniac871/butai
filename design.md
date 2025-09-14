# Video Gait Analysis Design (OpenCV + MediaPipe Pose)

## 1. Scope
Process a fixed-camera MP4 (~10MB) with a single person walking across frame. Output:
1. Annotated video (skeleton + per-frame metrics).
2. Frame-level CSV (left/right angles, speed, heights, leg lengths).
3. Summary JSON (overall averages).
Angles required:
- Hip flexion (torso vs thigh) per leg.
- Knee angle per leg.
- Foot lift angle per leg (derived from ankle height).
Also compute foot height (pixels) and speed (pixels/second).

## 2. Coordinate System
OpenCV frame coordinate system:
- Origin (0,0) top-left.
- x increases rightward.
- y increases downward.
- All pixel coordinates are integer after rounding from floating point source.
For geometric computations we keep float precision.

Time:
- Frame index f (0-based).
- Timestamp t = f / FPS (seconds).
FPS obtained from video metadata; fallback to 30.0 if invalid (guard).

## 3. MediaPipe Pose Landmarks Used
Indices (Pose full body):
- Shoulders: LEFT_SHOULDER, RIGHT_SHOULDER
- Hips: LEFT_HIP, RIGHT_HIP
- Knees: LEFT_KNEE, RIGHT_KNEE
- Ankles: LEFT_ANKLE, RIGHT_ANKLE
(Other landmarks (elbows, wrists, head) can be drawn but not needed for current metrics.)

We store:
- Normalized (x_n, y_n) in [0,1]
- Pixel (x, y) = (x_n * width, y_n * height)
- Visibility v (confidence from MediaPipe)

## 4. Derived Helper Points
Mid hip (pelvis center):
$P_{hipMid} = \frac{P_{LHIP} + P_{RHIP}}{2}$

Mid shoulder:
$P_{shMid} = \frac{P_{LSHOULDER} + P_{RSHOULDER}}{2}$

Torso vector (for hip flexion):
$\vec T = P_{shMid} - P_{hipMid}$

Left thigh vector:
$\vec{Thigh_L} = P_{LKNEE} - P_{LHIP}$

Left shank vector:
$\vec{Shank_L} = P_{LANKLE} - P_{LKNEE}$

(Analogous definitions for right side.)

Leg length approximation (per frame, per leg):
$L_{leg,L} = \|P_{LHIP} - P_{LANKLE}\|$

## 5. Angle Definitions

### 5.1 Hip Flexion Angle (per leg)
Definition: Angle between torso vector and thigh vector.
For left leg:
$\theta_{hipFlex,L} = \arccos\left(\frac{\vec T \cdot \vec{Thigh_L}}{\|\vec T\|\|\vec{Thigh_L}\|}\right)$
Convert to degrees:
$\theta_{deg} = \theta_{rad} * \frac{180}{\pi}$

Same for right:
$\theta_{hipFlex,R}$ with $\vec{Thigh_R}$.

### 5.2 Knee Angle (per leg)
Internal angle at the knee between thigh and shank.
Left:
$\theta_{knee,L} = \arccos\left(\frac{(-\vec{Thigh_L}) \cdot \vec{Shank_L}}{\|\vec{Thigh_L}\|\|\vec{Shank_L}\|}\right)$
(We use $-\vec{Thigh_L}$ so both vectors emanate from knee.)
Right analogous.

### 5.3 Foot Height and Foot Lift Angle
Let ankle pixel y coordinate be $y_{ankle}$ (larger means lower in image).
Per-leg stance baseline (ground) $y_{base,leg}$ computed (Section 7).
Foot height (positive up):
$h_{foot,leg} = y_{base,leg} - y_{ankle}$
If $h_{foot,leg} < 0$ after noise: clamp to 0.

Foot lift angle:
$ \theta_{footLift,leg} = \arcsin\left(\frac{h_{foot,leg}}{L_{leg,leg}}\right)$ (clamp ratio to [0,1]).
Then degrees as before.

## 6. Speed
Reference point: mid hip $P_{hipMid}$.
Frame displacement:
$d_f = \|P_{hipMid}^{(f)} - P_{hipMid}^{(f-1)}\|$
Instant speed (pixels/s):
$ speed_f = d_f * FPS $
Optionally we may compute horizontal-only speed:
$ speedX_f = |x_{hipMid}^{(f)} - x_{hipMid}^{(f-1)}| * FPS $
Default: full 2D magnitude unless lateral-only requested.

Smoothed speed can be produced after smoothing positions (see Section 8).

## 7. Stance Baseline Estimation (Per Leg)
Goal: Estimate $y_{base,leg}$ for each leg = median ankle y during stance frames.
Algorithm:
1. Collect raw ankle y series per leg with visibility ≥ threshold (e.g. 0.5).
2. Compute ankle vertical velocity $v_{y,f} = |y_f - y_{f-1}| * FPS$.
3. Preliminary stance candidates where:
   - $v_{y,f} < v_{y,thresh}$ (e.g. 15 px/s) AND
   - Preliminary foot height relative to provisional max y is small (within top X% of y values near bottom).
4. Gather candidate y values and take median → $y_{base,leg}$.
5. If insufficient candidates (fallback): use max (largest) ankle y as baseline.

## 8. Visibility Filtering and Interpolation
Per joint:
- Mark joint valid if visibility ≥ vis_min (default 0.5).
- Gaps shorter than gap_max (e.g. 5 frames) linearly interpolate (x,y).
- Longer gaps: leave NaN; downstream angles will be NaN for that frame.

## 9. Smoothing Strategy
Applied after interpolation:
1. Optional Exponential Moving Average (EMA) on coordinates:
   $X^{ema}_f = \alpha X_f + (1 - \alpha) X^{ema}_{f-1}$ (default $\alpha = 0.3$).
2. Optional Savitzky-Golay (window 7, polyorder 2) on coordinates or derived angles if user selects (--smoothing sgolay).
3. Angles recomputed from smoothed coordinates OR angles themselves lightly smoothed (do not double smooth both).
Policy: compute from smoothed coordinates for consistency.

## 10. Foot Peak Detection (Optional Diagnostic)
Use ankle height series $h_{foot,leg}$:
- Find local maxima where:
  - Height ≥ mean + k * std (k ~ 0.5) OR top N peaks.
  - Distance between peaks ≥ min_step_frames (e.g. 8 at 30 FPS).
Peaks can be annotated (optional overlay).

## 11. CSV Schema (Per Frame)
Columns (all degrees):
frame
time_s
speed_px_s
hipFlex_L
hipFlex_R
knee_L
knee_R
footHeight_L
footHeight_R
footLiftAngle_L
footLiftAngle_R
legLength_L
legLength_R
valid_L (1/0 if primary leg metrics valid)
valid_R

(Validity flags allow user to discard noisy frames.)

## 12. Summary JSON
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

Averages exclude NaN frames.

## 13. Error Handling
- Video open failure: exit with code 2.
- Zero readable frames: exit with code 3.
- Pose not detected for first N frames (e.g. 30) → warn and continue; if never detected → empty CSV except header + summary with zeros/NaN.
- Division by zero (vector norm < epsilon) → angle = NaN for that frame.

## 14. CLI Arguments (Planned)
--input path.mp4
--out-video annotated.mp4
--out-csv metrics.csv
--summary-json summary.json
--min-visibility 0.5
--smoothing none|ema|sgolay
--every-nth-frame 1
--show (optional real-time display)
--speed-horizontal-only (optional)
--debug-peaks (annotate foot peaks)

## 15. Module Structure
src/
  analysis/
    pose_extractor.py
    metrics.py
    smoothing.py
    annotator.py
    summary.py
  utils/
    geometry.py
    io.py
  cli.py
tests/
  test_geometry.py
outputs/ (created at runtime)

## 16. Pose Extractor Outline
- Initialize MediaPipe Pose with static_image_mode = False, model_complexity=1, smooth_landmarks=True.
- On each frame:
  - Convert BGR→RGB
  - Process
  - Extract landmarks list (33)
  - For required indices produce (x, y, visibility) in pixels
  - Return dictionary + frame_index + timestamp

## 17. Geometry Utilities (Planned Functions)
- safe_angle(u, v) → degrees (NaN if invalid)
- hip_flexion(side, landmarks)
- knee_angle(side, landmarks)
- leg_length(side, landmarks)
- foot_height(side, ankle_y, baseline_y)
- foot_lift_angle(height, leg_length)

All return float or NaN.

## 18. NaN Propagation Rules
If any required joint invalid:
- hip flexion: need shoulder mid, hip mid, hip(side), knee(side)
- knee angle: need hip(side), knee(side), ankle(side)
- foot height: need ankle(side) baseline known
Return NaN and mark valid_side=0.

## 19. Performance Considerations
- MediaPipe Pose at 30 FPS on typical CPU acceptable for single person (model_complexity=1).
- Optionally downscale frame if width > 1280 to reduce latency.
- Frame skipping (--every-nth-frame) reduces compute; time_s still correct by using original FPS.

## 20. Potential Extensions (Future)
- Real-world speed calibration using known reference length.
- Multiple persons (filter by largest visibility aggregate).
- Gait phase classification.

## 21. Processing Pipeline Diagram
```mermaid
flowchart LR
A[Read frame] --> B[Pose extraction]
B --> C[Visibility filter & interpolate]
C --> D[Smoothing]
D --> E[Compute angles & speed]
E --> F[Foot baseline compute (deferred until enough frames)]
F --> G[Update metrics row]
G --> H[Annotate frame]
H --> I[Write video frame]
G --> J[Append CSV data]
I --> K[End when frames exhausted]
J --> K
K --> L[Compute summary JSON]
```

## 22. Validation Plan
1. Run on sample video; verify no runtime errors.
2. Spot-check frames where leg lifted: hip flexion increases logically.
3. Temporarily dump intermediate joint coordinates JSON (debug mode) for manual inspection.
4. Confirm summary averages match manual mean of CSV columns.

## 23. Constants (Initial Defaults)
- vis_min = 0.5
- gap_max = 5 frames
- ema_alpha = 0.3
- sg_window = 7
- sg_poly = 2
- v_y_thresh = 15 px/s
- epsilon_norm = 1e-6

## 24. Quality Notes
- Because camera is fixed and perspective uncorrected, vertical distances (pixel) vary with depth. We assume near-constant depth; otherwise consider homography calibration later.

## 25. Implementation Order
1. Project skeleton
2. pose_extractor
3. geometry utilities + tests
4. metrics pipeline (raw)
5. baseline detection
6. smoothing integration
7. annotator
8. CLI + exports
9. summary
10. performance tuning
11. finalize docs

End of design.