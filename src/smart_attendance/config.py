"""Application settings, loaded from config.toml (see config.example.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ENV_VAR = "SMART_ATTENDANCE_CONFIG"


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0


@dataclass(frozen=True)
class FaceConfig:
    model: str = "facenet"
    # Chosen with scripts/evaluate.py: no impostor accepted, with a margin of 0.08
    # below the closest impostor pair (see docs/evaluation).
    threshold: float = 0.70
    use_gpu: bool = True


@dataclass(frozen=True)
class EnrollmentConfig:
    poses: tuple[str, ...] = ("Depan", "Samping", "Tambahan")
    photos_per_pose: int = 10


@dataclass(frozen=True)
class VerificationConfig:
    consecutive_matches: int = 5
    timeout_seconds: float = 15.0


@dataclass(frozen=True)
class Config:
    root: Path = field(default_factory=Path.cwd)
    camera: CameraConfig = field(default_factory=CameraConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    enrollment: EnrollmentConfig = field(default_factory=EnrollmentConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    data_dir_name: str = "data"
    models_dir_name: str = "models"

    @property
    def data_dir(self) -> Path:
        return self.root / self.data_dir_name

    @property
    def models_dir(self) -> Path:
        return self.root / self.models_dir_name

    @property
    def model_path(self) -> Path:
        return self.models_dir / f"{self.face.model}.onnx"


def load_config(path: str | Path | None = None) -> Config:
    """Load settings from `path`, $SMART_ATTENDANCE_CONFIG or ./config.toml.

    Missing file or missing keys fall back to the defaults above. Relative paths
    in the file are resolved against the folder that holds the file.
    """
    if path is None:
        path = os.environ.get(ENV_VAR) or Path.cwd() / "config.toml"
    path = Path(path)
    if not path.exists():
        return Config()

    with path.open("rb") as f:
        raw = tomllib.load(f)

    paths = raw.get("paths", {})
    enrollment = dict(raw.get("enrollment", {}))
    if "poses" in enrollment:
        enrollment["poses"] = tuple(enrollment["poses"])
    return Config(
        root=path.resolve().parent,
        camera=CameraConfig(**raw.get("camera", {})),
        face=FaceConfig(**raw.get("face", {})),
        enrollment=EnrollmentConfig(**enrollment),
        verification=VerificationConfig(**raw.get("verification", {})),
        data_dir_name=paths.get("data_dir", "data"),
        models_dir_name=paths.get("models_dir", "models"),
    )
