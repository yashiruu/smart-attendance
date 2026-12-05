from pathlib import Path

from smart_attendance.config import Config, load_config


def test_missing_file_gives_defaults(tmp_path):
    cfg = load_config(tmp_path / "nope.toml")
    assert cfg.camera.index == Config().camera.index
    assert cfg.face.model == "facenet"


def test_values_and_relative_paths(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[camera]\nindex = 1\n[face]\nthreshold = 0.6\n'
        '[enrollment]\nposes = ["A", "B"]\n[paths]\ndata_dir = "d"\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.camera.index == 1
    assert cfg.face.threshold == 0.6
    assert cfg.enrollment.poses == ("A", "B")
    assert cfg.data_dir == tmp_path / "d"
    assert cfg.model_path == tmp_path / "models" / "facenet.onnx"


def test_example_config_is_valid():
    example = Path(__file__).parents[1] / "config.example.toml"
    cfg = load_config(example)
    assert cfg.face.threshold == Config().face.threshold
