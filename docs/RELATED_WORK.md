# Related work

A summary of the literature review behind STAMPIX, and the gap it fills.

| # | Work | Approach | Strength | Gap STAMPIX addresses |
|---|---|---|---|---|
| 1 | Mabrouk et al., 2025 | YOLOv7 person detection + Random Forest / Gradient Boosting on optical-flow features (UMN dataset) | very high anomaly accuracy | fixed cameras only; no aerial monitoring or intervention |
| 2 | TLFA_PF (drone crowd density) | temporal + location-sensitive fused attention pyramid, SE blocks | robust density under varying conditions | density only; no anomaly prediction or response |
| 3 | Ito et al., 2025: CADG | multi-view drone + ground crowd-anomaly dataset, temporal encoder | enables aerial anomaly research | unstable detection from moving drones; no evacuation |
| 4 | Sharif et al., 2025 | survey of deep crowd-anomaly methods (AE, CNN, transformer, hybrid) | maps trends and challenges | no real-time aerial deployment |
| 5 | Altowairqi et al., 2024 | sparse feature tracking + Delaunay triangulation + NN | accurate and efficient | stationary cameras only |
| 6 | Rethnasamy Arun, 2024 | IoT smart crowd monitoring with YOLO-GHOST | lightweight IoT counting | no predictive stampede risk |
| 7 | Xue et al., 2024: FL-YOLOv8 | lighter YOLOv8 with feature-fusion optimization | real-time on edge / drones | generic detection, no crowd safety |
| 8 | Zhao et al., 2024: CL-DCNN | cross-level dilated CNN for congested counting | lower MAE under occlusion | no behaviour or decision layer |
| 9 | Alansari et al., 2024: D-PTUAC | drone person-tracking dataset (uniform appearance) | realistic aerial tracking challenges | dataset only |
| 10 | Chen et al., 2023 | review of YOLO-based UAV technologies | UAV advantages for large areas | no predictive safety system |
| 11 | Kaka Khel et al., 2023 | YOLOv4 + pruning + attention: count, speed, direction | real-time monitoring | reactive, no risk prediction |
| 12 | Ibrahim et al., 2022 | Dijkstra + cellular automata evacuation routing | obstacle-aware evacuation | needs prior knowledge, no live sensing |
| 13 | Rezaee et al., 2021 | taxonomy of crowd-anomaly detection | structured comparison | real-time / aerial issues open |
| 14 | Zhu et al., 2018: VisDrone | drone detection and tracking benchmark | standard UAV vision dataset | no crowd-behaviour modelling |
| 15 | Li et al., 2018: CSRNet | dilated CNN density maps for congested scenes | accurate dense counting | no temporal or safety analytics |
| 16 | Zhang et al., 2018 | physics-inspired crowd surveillance (fluid dynamics, social force) | interpretable dynamics | computationally expensive |
| 17 | Al-Sheary & Almagbile, 2017 | UAV crowd density via image segmentation | early proof of aerial monitoring | classic image processing, no AI prediction |

**The gap.** Existing work does one of the following: counts people from fixed cameras, publishes
aerial datasets, or plans evacuation offline. STAMPIX combines **aerial sensing → tracking →
density + motion risk prediction → alerting → routing → physical intervention (medical-kit
drop)** in one deployable system.
