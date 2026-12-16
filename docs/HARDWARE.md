# Drone hardware

| | |
|---|---|
| Airframe | quadcopter, carbon-fibre arms, folding landing gear |
| Navigation | GPS module, IMU + GPS fused stabilization, semi-autonomous waypoint flight |
| Camera | high-resolution RGB, wide field of view, live stream to the ground station |
| Payload | servo-actuated release, **up to 2 kg** (first-aid / medical kit) |
| Endurance | **~30 minutes** per charge |
| Compute | none heavy on board: all AI runs on the ground-station edge computer |
| Link | wireless video + telemetry; works without internet |

## Why edge processing on the ground

Running YOLOv8x on the drone would mean a heavier computer, a bigger battery, and shorter
flights. Streaming to a ground-station GPU keeps the airframe light, so flight time stays long,
keeps latency low (under ~200 ms on a local link), and lets the system work offline at venues
with poor connectivity.

## Medical-kit deployment

1. An operator (or a CRITICAL alert plus an SOS report) picks the GPS coordinates of the
   incident.
2. The drone flies the waypoint mission and hovers at a safe altitude.
3. The servo releases the kit box ([CAD](../assets/cad/)). The drone returns, or resumes
   monitoring.

| In flight with kit | Kit box on the ground |
|---|---|
| ![](images/drone_medkit_field.jpg) | ![](images/drone_medkit_ground.jpg) |

| Urban flight test | Close-up |
|---|---|
| ![](images/drone_flight_urban.jpg) | ![](images/drone_flight_closeup.jpg) |

## 3D model

[`assets/3d/Drone.glb`](../assets/3d/Drone.glb) can be viewed in any glTF viewer. GitHub
renders it directly in the file view.
