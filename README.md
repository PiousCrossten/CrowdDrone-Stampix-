<div align="center">

<img src="docs/images/drone_hero.png" alt="STAMPIX drone" width="560">

# STAMPIX

### AI-driven drone system for predictive crowd safety and stampede prevention

*Catch the first ripple before it becomes a wave.*

[![tests](https://github.com/PiousCrossten/stampix/actions/workflows/tests.yml/badge.svg)](https://github.com/PiousCrossten/stampix/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![yolov8](https://img.shields.io/badge/detector-YOLOv8%20%2B%20ByteTrack-00b3ff)
![flask](https://img.shields.io/badge/server-Flask-black)
![license](https://img.shields.io/badge/license-MIT-green)

</div>

A blocked exit, a sudden push or a rush toward a gate can turn a calm crowd into a stampede
within seconds. In India alone, **stampedes killed more than 3,000 people between 2001 and 2022**,
and most of these disasters began as small, local surges that nobody saw in time.

STAMPIX puts a camera drone over the crowd and a ground station behind it. The ground station:

1. **detects and tracks** every person in the aerial feed (YOLOv8 + ByteTrack),
2. **maps density** on a live 2D occupancy grid and heatmap,
3. **reads crowd motion**: speed, turbulence, counter-flow and sudden surges,
4. **scores stampede risk** per grid cell (NORMAL / WARNING / CRITICAL) *before* a crush forms,
5. **alerts and responds**: dashboard alarms, SOS feed, Dijkstra evacuation routes and an
   **autonomous medical-kit drop**.

| | |
|---|---|
| **Drone platform** | semi-autonomous quadcopter, GPS waypoint navigation |
| **Payload** | up to **2 kg** (medical kit, servo release) |
| **Endurance** | **~30 min** per charge |
| **Detection** | YOLOv8 person class, tiled inference for small aerial targets |
| **Tracking** | ByteTrack (Kalman filter + Hungarian assignment), unique-person counting |
| **Risk model** | density + motion instability + temporal surge, with hysteresis |
| **Routing** | density-aware Dijkstra, *fast* and *comfort* modes |
| **Tests** | 46 pytest tests, no GPU / weights / video needed |

> STAMPIX is an academic research prototype. Risk levels support human operators and do not
> replace trained crowd-safety staff.

---

## Contents

- [Gallery](#gallery)
- [System architecture](#system-architecture)
- [How the risk engine works](#how-the-risk-engine-works)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [API](#api)
- [Configuration](#configuration)
- [Drone hardware](#drone-hardware)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Related work](#related-work)
- [Acknowledgements, license and citation](#acknowledgements-license-and-citation)

---

## Gallery

| Drone in flight with medical kit | Medical kit drop test |
|---|---|
| ![drone with medkit](docs/images/drone_medkit_field.jpg) | ![medkit drop](docs/images/medkit_drop_flight.jpg) |

| Live detection and tracking (input feed) | 2D grid view with track IDs and trails |
|---|---|
| ![tracking feed](docs/images/tracking_feed.jpg) | ![grid view](docs/images/grid_view.jpg) |

| Live concert density map | Command dashboard prototype |
|---|---|
| ![heatmap](docs/images/live_concert_heatmap.png) | ![dashboard](docs/images/dashboard_prototype.jpg) |

More photos: [`docs/images/`](docs/images/). CAD for the kit-release mechanism:
[`assets/cad/`](assets/cad/). 3D drone model: [`assets/3d/Drone.glb`](assets/3d/Drone.glb).

---

## System architecture

![STAMPIX architecture](docs/images/architecture.jpg)

The drone does no heavy computing. It streams video to a **ground-station edge computer**,
which runs all the AI. This keeps the airframe light, so flight time stays long, and the system
keeps working with limited or no internet.

### Processing pipeline

```mermaid
flowchart LR
    V["Drone video<br/>RTSP / file / webcam"] --> D["YOLOv8<br/>person detection"]
    D --> T["ByteTrack<br/>Kalman + Hungarian<br/>persistent IDs"]
    T --> G["Density grid<br/>persons per cell"]
    T --> M["Motion field<br/>speed, turbulence,<br/>counter-flow, surges"]
    G --> R["Risk engine<br/>per-cell score<br/>+ hysteresis"]
    M --> R
    R --> A["Alerts<br/>cooldown, escalation,<br/>webhook"]
    R --> E["Dijkstra<br/>evacuation routes"]
    A --> UI["Command dashboard<br/>feeds, heatmap, map,<br/>SOS, paramedics"]
    E --> UI
    A --> K["Medical-kit<br/>drone dispatch"]
```

### Modules

| # | Module | Code | What it does |
|---|---|---|---|
| 1 | Aerial crowd monitoring | `pipeline.StreamProcessor` | reads the drone stream, loops files, publishes frames |
| 2 | Detection and density | `detector`, `density` | YOLOv8 persons, tiled inference, grid counts, heatmap |
| 3 | Motion and behaviour | `tracking`, `motion` | unique IDs, trails, velocity, flow-field indicators |
| 4 | Stampede risk prediction | `risk` | per-cell risk score, NORMAL / WARNING / CRITICAL |
| 5 | Alerts and emergency response | `alerts`, `server` | de-duplicated alerts, webhook, SOS feed, paramedics |
| 6 | Geo-mapping and visualization | `render`, `server/templates` | grid view, heatmap, Leaflet map, CrowdSense mapper |
| 7 | Evacuation routing | `routing` | density-weighted Dijkstra to the nearest safe exit |
| 8 | Medical-kit deployment | hardware + dashboard | servo-release payload flown to a GPS waypoint |

---

## How the risk engine works

Each frame produces a person count for every grid cell and, from the tracked trajectories,
a motion field. They combine into one score per cell:

```
risk = 0.55 · density  +  0.30 · motion_instability · presence  +  0.15 · |density − density_avg|
```

| Term | Meaning | Why it matters |
|---|---|---|
| `density` | people in cell / safe capacity, clipped to [0, 1] | absolute scale: a uniformly packed crowd still scores high (per-frame min-max normalization would hide it) |
| `motion_instability` | 0.5 · direction variance + 0.3 · counter-flow + 0.2 · acceleration spikes | turbulence and counter-flow come before a crush |
| `presence` | `min(1, 2 · density)` | one person running in an empty cell is not a stampede |
| temporal term | change from the sliding-window average | catches sudden surges toward a gate |

- **Direction variance** is the circular variance `1 − |mean unit velocity|`: 0 means everyone
  moves together, 1 means chaotic flow.
- **Counter-flow** is the share of movers heading more than 120° against the cell's dominant
  direction.
- **Hysteresis**: the global level steps *down* only after the score drops 0.05 below the
  threshold, so the alarm does not flicker.
- **Still images**: with no motion data, the motion weight is folded into density, so a packed
  cell in a photo can still reach CRITICAL.

Thresholds: WARNING ≥ 0.45, CRITICAL ≥ 0.70. All weights live in
[`configs/config.yaml`](configs/config.yaml).

### Unique-person counting

The first prototype divided the tracker's ID count by two to hide ID switches. Here, a track
ID counts as a unique person **only after it has been seen in `min_hits` frames** (default 5).
That filters out the short-lived IDs created by occlusions and false positives, without a magic
constant.

### Evacuation routing

Dijkstra's algorithm runs over the density grid. Each cell's cost rises with its crowd density,
and cells at 95% of capacity or more are treated as walls:

| Mode | Cell cost | Behaviour |
|---|---|---|
| `fast` | `1 + 2·d` | shortest route, mild avoidance |
| `comfort` | `1 + 12·d²` | detours around crowded areas |

The router searches all exits at once and returns the cheapest one. The start cell is always
allowed to be left, even if it is full.

More detail, including formulas for every stage: [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

---

## Quickstart

```bash
git clone https://github.com/PiousCrossten/stampix.git
cd stampix
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# PyTorch first (pick the wheel for your CUDA version, or CPU), then the rest
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

YOLOv8 weights download automatically on first run. Use `yolov8x.pt` (default, most accurate)
on a GPU, or `yolov8n.pt` / `yolov8s.pt` on CPU.

## Usage

### Live dashboard

```bash
python -m stampix --source path/to/drone_video.mp4            # or rtsp://<drone-ip>/live, or 0 for a webcam
python -m stampix --source 0 --weights yolov8n.pt --device cpu
```

Open **http://localhost:5000**:

| Page | What it shows |
|---|---|
| `/` | command dashboard: live feed, grid view toggle, telemetry, Leaflet map, alerts, SOS, paramedic dispatch, chat |
| `/crowdsense` | upload a drone photo to get an interactive virtual venue map: density heatmap, per-person menu, fast / comfort exit paths |
| `/hospitals` | nearby hospital directory with bed availability |

### Analyse a single image

```bash
python scripts/analyze_image.py crowd.jpg --out results/
# -> crowd_detections.jpg, crowd_heatmap.jpg, crowd_grid.jpg, crowd_report.json
```

**Tiled inference** splits the image into overlapping crops plus the full frame, then merges the
boxes with NMS. On a top-down test image with yolov8x, it raised the people found from **2 to
27**. Control it with `--tiles` (1 = off).

### Analyse a recorded flight (headless)

```bash
python scripts/analyze_video.py flight.mp4 --out results/
# -> flight_grid.mp4 (annotated grid view) + flight_stats.csv (per-frame counts, risk, speed)
```

### SOS alerts (optional, Firebase)

The dashboard can listen to a Firestore `alerts` collection, for example one fed by a mobile SOS
app. Copy `.env.example` to `.env`, fill in your Firebase web config, and export the variables.
Without them, the dashboard runs normally with SOS sync turned off. **No keys are stored in the
code.**

---

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | uptime, stream state and source, Firebase enabled |
| `GET /stats` | live stats: current / unique / smoothed people, active cells, top cells, mean speed, risk |
| `GET /original_feed` · `/grid_feed` · `/heatmap_feed` | latest JPEG of each view |
| `GET /stream/<original\|grid\|heatmap>` | MJPEG stream (VLC, OBS, `<img>`) |
| `GET /api/alerts?limit=20` | recent alerts, newest first |
| `POST /api/detect` | multipart `image` → detections (pixel + normalized), grid counts, risk report |
| `POST /api/route` | `{density, start, exits, mode}` → Dijkstra path to the best exit |

```bash
curl -F image=@crowd.jpg http://localhost:5000/api/detect
curl -X POST http://localhost:5000/api/route -H "Content-Type: application/json" \
     -d '{"density": [[0,0,0],[0,1,0],[0,0,0]], "start": [1,0], "exits": [[1,2]], "mode": "comfort"}'
```

---

## Configuration

Everything is in [`configs/config.yaml`](configs/config.yaml). Any key can be overridden with an
environment variable named `STAMPIX_<SECTION>_<KEY>`:

```bash
STAMPIX_SOURCE_URI=rtsp://192.168.1.10/live
STAMPIX_DETECTOR_WEIGHTS=yolov8s.pt
STAMPIX_RISK_CAPACITY_PER_CELL=8
STAMPIX_ALERTS_WEBHOOK_URL=https://example.org/hooks/stampix
```

Calibrate `grid.cell_area_m2` and `risk.capacity_per_cell` for your flight altitude. A common
safety reference is that crowds above about **4–5 people/m²** become dangerous.

---

## Drone hardware

| Drone | Kit-release mechanism (CAD) | Payload box (CAD) |
|---|---|---|
| ![drone top](docs/images/drone_top.png) | ![release](assets/cad/medkit_release_mechanism.jpg) | ![box](assets/cad/medkit_payload_box.jpg) |

- Quadcopter frame with GPS, IMU + GPS fused stabilization, semi-autonomous waypoint flight
- High-resolution RGB camera with a wide field of view, streamed to the ground station
- Servo-actuated release carrying **up to 2 kg** (first-aid kit), **~30 min** endurance
- Optional speaker for voice-guided evacuation announcements

See [`docs/HARDWARE.md`](docs/HARDWARE.md) for details.

---

## Repository layout

```
stampix/
  config.py             typed settings from YAML + STAMPIX_* env overrides
  detector.py           YOLOv8 wrapper, tiled inference, NMS, ByteTrack tracking
  tracking.py           track registry, trails, min-hits unique counting
  density.py            occupancy grid, capacity density, hotspots, moving averages
  motion.py             velocity / acceleration, flow field, turbulence, counter-flow
  risk.py               per-cell risk score, levels, hysteresis
  routing.py            density-aware Dijkstra evacuation routing
  alerts.py             alert manager: cooldown, escalation, webhook
  render.py             annotated feed, 2D grid view, heatmap overlay
  pipeline.py           CrowdAnalyzer (per frame) + StreamProcessor (background thread)
  cli.py                python -m stampix
  server/               Flask app + dashboard, CrowdSense and hospital pages
scripts/                run_server, analyze_image, analyze_video
tests/                  46 pytest tests with a fake detector (no GPU, weights or video)
configs/config.yaml     all tunable parameters
docs/                   ALGORITHMS, HARDWARE, RELATED_WORK, images
assets/                 3D drone model (GLB) and CAD renders
```

## Testing

```bash
pip install -r requirements-dev.txt      # no torch / ultralytics needed
pytest -q
ruff check stampix tests scripts
```

CI runs the suite on Python 3.10–3.12 for every push and pull request.

---

## Limitations

- **Top-down recall.** COCO-trained YOLOv8 misses many people seen from directly overhead at
  high altitude. Tiling helps a lot, but a model fine-tuned on aerial data (VisDrone,
  DroneCrowd) or a density-regression network (CSRNet) is the proper fix for very dense crowds.
  See the roadmap.
- **Pixel units.** Speeds and densities are in image space. Turning them into m/s and people/m²
  requires the camera altitude and intrinsics; `cell_area_m2` is a manual calibration.
- **Moving camera.** Motion features assume a roughly stationary view (hovering drone). While
  the drone translates, camera ego-motion adds to track velocities.
- **Risk thresholds are heuristic.** The weights and thresholds are engineered rather than
  learned. They have not yet been validated against labelled stampede footage.
- **Research prototype.** Not a certified safety system. The demo dashboard's telemetry panel
  uses simulated values until it is wired to the flight controller (MAVLink).

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Drone platform, payload release, aerial video acquisition | done |
| 2 | YOLOv8 + ByteTrack detection, unique counting, 2D grid view | done |
| 3 | Density grid, motion field, risk engine, alerts, Dijkstra routing | done |
| 4 | Command dashboard, CrowdSense mapper, SOS + paramedic flow | done |
| 5 | Fine-tune on VisDrone / DroneCrowd; CSRNet density branch for very dense scenes | next |
| 6 | MAVLink telemetry, ego-motion compensation, georeferenced (GPS) risk zones | planned |
| 7 | Learned risk model on labelled crowd-anomaly data (e.g. CADG), on-drone Jetson inference | planned |

## Related work

STAMPIX builds on crowd counting (CSRNet, CL-DCNN), aerial datasets (VisDrone, D-PTUAC, CADG),
lightweight detectors (FL-YOLOv8), crowd-anomaly surveys, and Dijkstra-based evacuation
planning. Most prior systems either use fixed CCTV or only count and visualize. STAMPIX combines
aerial monitoring, *predictive* risk scoring and active intervention in one system.
A summary of 20 papers is in [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Acknowledgements, license and citation

Developed as a B.Tech CSE (IoT) final-year project at the Department of Computer Science and
Engineering, B.S. Abdur Rahman Crescent Institute of Science and Technology, under the
supervision of **Mrs. R. Sivasankari**, Assistant Professor / CSE.

- **YOLOv8** and **ByteTrack** via [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- **Leaflet** for maps, **Firebase** for the SOS alert feed

Code is released under the [MIT License](LICENSE). Ultralytics YOLOv8 is AGPL-3.0; check its
terms before commercial use. If you use this work, see [`CITATION.cff`](CITATION.cff).
