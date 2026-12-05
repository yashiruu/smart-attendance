import numpy as np
import pytest

from smart_attendance.face.detector import Box
from smart_attendance.ui.camera_view import GREEN, RED, draw_box, label_font_scale


@pytest.mark.parametrize("face_width,expected", [
    (100, 0.4),   # small/far face: clamped to the minimum
    (300, 0.6),   # proportional: 300 * 0.002
    (600, 0.8),   # large/near face: clamped to the maximum
])
def test_label_font_scale_at_reference_width(face_width, expected):
    assert label_font_scale(face_width, 640) == expected


def test_label_font_scale_scales_with_frame_width():
    # Same face, twice the resolution: text keeps the same size on screen.
    assert label_font_scale(600, 1280) == 2 * label_font_scale(300, 640)


def test_draw_box_handles_face_at_top_edge():
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_box(frame, Box(10, 0, 200, 200), RED, "Tidak dikenal (1.10)")
    draw_box(frame, Box(300, 200, 150, 150), GREEN, "Andi (0.35)")
    assert frame.any()
