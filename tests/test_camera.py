import numpy as np

from smart_attendance import camera


class FakeCapture:
    """Cameras 0 and 2 exist (2 at 640x480); camera 1 opens but gives no frame."""

    released: list[int] = []

    def __init__(self, index, backend):
        self.index = index

    def isOpened(self):  # noqa: N802 (OpenCV API name)
        return self.index in (0, 1, 2)

    def read(self):
        if self.index == 0:
            return True, np.zeros((720, 1280, 3), np.uint8)
        if self.index == 2:
            return True, np.zeros((480, 640, 3), np.uint8)
        return False, None

    def release(self):
        FakeCapture.released.append(self.index)


def test_list_cameras(monkeypatch):
    FakeCapture.released = []
    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCapture)
    found = camera.list_cameras(max_index=4)
    assert [(c.index, c.width, c.height) for c in found] == [(0, 1280, 720), (2, 640, 480)]
    assert found[0].label == "Camera 0 (1280×720)"
    assert sorted(FakeCapture.released) == [0, 1, 2, 3]  # every probe is released
