"""Application settings, loaded from config.toml (see config.example.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ENV_VAR = "SMART_ATTENDANCE_CONFIG"


@dataclass(frozen=True)
class AppConfig:
    theme: str = "system"  # "light", "dark" or "system" (follow Windows)
    # Temporary switch until proper roles (developer / administrator / user) exist.
    developer_mode: bool = False

    def __post_init__(self) -> None:
        if self.theme not in {"light", "dark", "system"}:
            raise ValueError(f'[app] theme must be "light", "dark" or "system", not {self.theme!r}')


CAMERA_TEST_MODES = ("single", "multi")


@dataclass(frozen=True)
class DeveloperConfig:
    # Camera Test: "single" recognises only the largest face (like attendance),
    # "multi" recognises every face in view. Can be switched inside the app.
    camera_test_mode: str = "multi"

    def __post_init__(self) -> None:
        if self.camera_test_mode not in CAMERA_TEST_MODES:
            raise ValueError('[developer] camera_test_mode must be "single" or "multi", '
                             f"not {self.camera_test_mode!r}")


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
    poses: tuple[str, ...] = ("Front", "Side", "Extra")
    photos_per_pose: int = 10


@dataclass(frozen=True)
class VerificationConfig:
    consecutive_matches: int = 5
    timeout_seconds: float = 15.0


@dataclass(frozen=True)
class Config:
    root: Path = field(default_factory=Path.cwd)
    app: AppConfig = field(default_factory=AppConfig)
    developer: DeveloperConfig = field(default_factory=DeveloperConfig)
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
        app=AppConfig(**raw.get("app", {})),
        developer=DeveloperConfig(**raw.get("developer", {})),
        camera=CameraConfig(**raw.get("camera", {})),
        face=FaceConfig(**raw.get("face", {})),
        enrollment=EnrollmentConfig(**enrollment),
        verification=VerificationConfig(**raw.get("verification", {})),
        data_dir_name=paths.get("data_dir", "data"),
        models_dir_name=paths.get("models_dir", "models"),
    )
