"""Typed settings loaded from ``configs/config.yaml`` with environment overrides."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


@dataclass
class DetectorConfig:
    weights: str = "yolov8x.pt"
    conf: float = 0.25
    iou: float = 0.5
    tracker: str = "bytetrack.yaml"
    device: str | None = None
    imgsz: int | None = None
    # Tiled inference for still images: split into tiles x tiles overlapping crops so
    # small, distant people in high-altitude shots are still detected.
    image_tiles: int = 2
    tile_overlap: float = 0.2


@dataclass
class SourceConfig:
    uri: str = "fn_vd.mp4"  # file path, RTSP/HTTP URL, or webcam index ("0")
    loop: bool = True


@dataclass
class GridConfig:
    cell_px: int = 40
    # Approximate ground area covered by one cell (m^2), used for persons/m^2.
    cell_area_m2: float = 4.0


@dataclass
class TrackingConfig:
    min_hits: int = 5  # a track ID counts as a unique person only after N frames
    trail_length: int = 20
    max_age_frames: int = 60


@dataclass
class RiskConfig:
    capacity_per_cell: float = 6.0  # people per cell that maps to density 1.0
    smoothing_window: int = 15
    w_density: float = 0.55
    w_motion: float = 0.30
    w_temporal: float = 0.15
    warning: float = 0.45
    critical: float = 0.70
    hysteresis: float = 0.05
    accel_threshold: float = 150.0  # px/s^2 that counts as an acceleration spike


@dataclass
class AlertConfig:
    cooldown_s: float = 10.0
    webhook_url: str | None = None


@dataclass
class FirebaseConfig:
    apiKey: str | None = None
    authDomain: str | None = None
    projectId: str | None = None
    storageBucket: str | None = None
    messagingSenderId: str | None = None
    appId: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.apiKey and self.projectId)


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 5000
    jpeg_quality: int = 80
    max_upload_mb: int = 25


@dataclass
class Settings:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    firebase: FirebaseConfig = field(default_factory=FirebaseConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def load(cls, path: str | os.PathLike | None = None, env: bool = True) -> Settings:
        """Load YAML (if present), then apply ``STAMPIX_*`` environment overrides."""
        path = Path(path) if path else DEFAULT_CONFIG
        data: dict[str, Any] = {}
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        settings = _build(cls, data)
        if env:
            settings.apply_env(os.environ)
        return settings

    def apply_env(self, environ: os._Environ[str] | dict[str, str]) -> None:
        """Override fields from ``STAMPIX_<SECTION>_<FIELD>`` variables.

        Example: ``STAMPIX_SOURCE_URI=rtsp://drone/live`` or
        ``STAMPIX_FIREBASE_APIKEY=...``.
        """
        for section in dataclasses.fields(self):
            obj = getattr(self, section.name)
            for f in dataclasses.fields(obj):
                key = f"STAMPIX_{section.name}_{f.name}".upper()
                if key in environ:
                    setattr(obj, f.name, _coerce(environ[key], getattr(obj, f.name)))


def _build(cls, data: dict[str, Any]):
    kwargs = {}
    hints = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in (data or {}).items():
        if key not in hints:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        default = hints[key].default_factory() if hints[key].default_factory is not dataclasses.MISSING else None  # type: ignore[misc]
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            kwargs[key] = _build(type(default), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _coerce(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw or None
