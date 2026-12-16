# Algorithms

This page explains each stage of the STAMPIX pipeline, the formula it uses, and where the
code lives.

## 1. Person detection: YOLOv8 (`stampix/detector.py`)

- Each frame passes through the YOLOv8 CNN backbone. Features are extracted at several scales,
  and the head predicts a bounding box, a confidence score and a class for each object. Only
  the `person` class is kept.
- **Non-Maximum Suppression** removes overlapping duplicate boxes (IoU 0.5).
- The confidence threshold is low (0.25) because people seen from the air are small and
  partly hidden.
- **Tiled inference** (still images): the image is split into `n × n` crops overlapping by 20%,
  plus the full frame. Each crop runs through the detector, the boxes are shifted back into
  image coordinates, and a greedy NMS merges them. Small people take up more of the network
  input this way. On a top-down test image, yolov8x found 2 people without tiling and 27 with
  2 × 2 tiling.

Output per person: `(x1, y1, x2, y2, confidence[, track_id])`.

## 2. Multi-object tracking: ByteTrack / DeepSORT family (`detector.track`, `tracking.py`)

Tracking gives each person a stable ID across frames:

1. **Motion prediction (Kalman filter).** Predicted state = previous state + motion estimate.
   This handles short occlusions and smooths box movement.
2. **Data association (Hungarian algorithm).** A cost matrix of distances (and appearance
   similarity, for DeepSORT) between predictions and new detections is solved for the
   minimum-cost assignment. ByteTrack also re-uses low-confidence detections, which helps in
   dense crowds.

**Unique counting.** `Unique = |{IDs seen in ≥ min_hits frames}|`, stored as a set. Requiring
`min_hits` (default 5) filters ID switches and one-frame false positives.

## 3. 2D grid mapping and density (`density.py`)

- **Coordinate mapping:** `cell = (⌊x / cell_px⌋, ⌊y / cell_px⌋)`, using the centre point of
  each box.
- **Density accumulation:** the count in each cell goes up by one for each person in it.
- **Capacity density:** `d = clip(count / capacity_per_cell, 0, 1)`. Used for risk, because it
  keeps an absolute scale.
- **Min-max normalization** (display only): `(v − min) / (max − min)`.
- **Persons per m²:** `N / (cells × cell_area_m2)`.
- **Sliding-window smoothing:** the moving average of the last *N* frames stabilizes the
  displayed counts and drives the temporal risk term.
- **Heatmap:** the density grid is upsampled, Gaussian-blurred, and coloured with JET
  (blue = low, yellow = medium, red = high) over the frame.

## 4. Motion analysis (`motion.py`)

From each track's last *k* positions:

- velocity `v = Δposition / Δt`
- acceleration = change in speed between the first and second halves of the window

These are aggregated per cell, ignoring anyone moving slower than 5 px/s:

| Indicator | Formula | Signals |
|---|---|---|
| mean speed | mean ‖v‖ | rushing |
| direction variance | `1 − ‖Σ v̂ / n‖` (circular variance) | turbulence, chaotic flow |
| counter-flow ratio | share with `v̂ · mean_dir < cos 120°` | people pushing against the flow |
| acceleration spikes | share with accel ≥ threshold | sudden surge or panic |

`instability = 0.5 · dir_var + 0.3 · counterflow + 0.2 · accel_spikes`, clipped to [0, 1].

## 5. Stampede risk prediction (`risk.py`)

```
score_cell = w_d · d + w_m · instability · min(1, 2d) + w_t · |d − d̄_window|
```

Defaults: `w_d = 0.55, w_m = 0.30, w_t = 0.15`. If there is no motion data (a still image),
`w_m` is added to `w_d`.

| Level | Condition | Meaning |
|---|---|---|
| NORMAL | score < 0.45 | stable flow, low density |
| WARNING | 0.45 ≤ score < 0.70 | density rising or motion irregular |
| CRITICAL | score ≥ 0.70 | high density plus chaotic movement |

The frame level is the maximum cell score. It steps down only after the score falls
`hysteresis` (0.05) below the current threshold.

## 6. Alert generation (`alerts.py`)

An alert is raised when `level ≥ WARNING`. A cooldown (default 10 s) suppresses repeats, but an
escalation from WARNING to CRITICAL is always raised immediately. Delivery is event-driven:
in-process subscribers, an optional JSON webhook on a background thread, and the dashboard
(`/api/alerts`, `/stats`). The dashboard also listens to a Firebase `alerts` collection for SOS
reports from the field.

## 7. Evacuation routing: Dijkstra (`routing.py`)

The density grid is a graph with 8-connected cells; a diagonal step costs √2. Entering a cell
costs `step_length × cost(d)`:

- fast: `1 + 2d`
- comfort: `1 + 12d²`
- `d ≥ 0.95`: impassable

One Dijkstra run from the person's cell stops at the first exit cell popped from the heap,
which is the cheapest exit overall. Corner-cutting between two walls is not allowed. The
CrowdSense page runs the same algorithm in the browser for its per-person fast and comfort
exit paths.
