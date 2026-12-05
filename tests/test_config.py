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


def test_app_section(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[app]\ntheme = "dark"\ndeveloper_mode = true\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.app.theme == "dark"
    assert cfg.app.developer_mode is True
    assert Config().app.developer_mode is False


def test_invalid_theme_is_rejected(tmp_path):
    import pytest

    path = tmp_path / "config.toml"
    path.write_text('[app]\ntheme = "blue"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="theme"):
        load_config(path)


def test_developer_section(tmp_path):
    import pytest

    assert Config().developer.camera_test_mode == "multi"
    path = tmp_path / "config.toml"
    path.write_text('[developer]\ncamera_test_mode = "single"\n', encoding="utf-8")
    assert load_config(path).developer.camera_test_mode == "single"
    path.write_text('[developer]\ncamera_test_mode = "all"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="camera_test_mode"):
        load_config(path)
