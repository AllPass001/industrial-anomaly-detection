"""Keep camera initialization, reads and parameter updates on one thread."""

from queue import Empty, SimpleQueue
from threading import Event, Lock
import math

import cv2
from PySide6.QtCore import QThread, Signal

from camera_devices import video_devices

PARAMETERS = {
    "exposure": ("曝光", cv2.CAP_PROP_EXPOSURE),
    "gain": ("增益", cv2.CAP_PROP_GAIN),
    "fps": ("采集帧率", cv2.CAP_PROP_FPS),
}


class CameraThread(QThread):
    connected = Signal(str, int, int, object)
    problem = Signal(str)
    parameters_applied = Signal(object)

    def __init__(self, index: int, parent=None, *, device_link: str = ""):
        super().__init__(parent)
        self.index = index
        self.device_link = device_link
        self._stop = Event()
        self._lock = Lock()
        self._settings = SimpleQueue()
        self._frame = None
        self._index = 0

    def latest(self, after: int | None = None):
        with self._lock:
            if self._frame is None or self._index == after:
                return None
            return self._index, self._frame

    def stop(self):
        self._stop.set()

    @property
    def stopping(self):
        return self._stop.is_set()

    def apply(self, changes: dict[str, float]):
        self._settings.put(changes)

    @staticmethod
    def values(capture):
        return {name: capture.get(code) for name, (_, code) in PARAMETERS.items()}

    def _update_settings(self, capture):
        while not self._stop.is_set():
            try:
                changes = self._settings.get_nowait()
            except Empty:
                return
            results = {}
            for name, requested in changes.items():
                _, identifier = PARAMETERS[name]
                accepted = capture.set(identifier, requested)
                actual = capture.get(identifier)
                matches = math.isclose(actual, requested, rel_tol=0.04, abs_tol=0.1)
                results[name] = (accepted, matches, actual)
            self.parameters_applied.emit(results)

    def _publish(self, image):
        with self._lock:
            self._index += 1
            self._frame = image

    def run(self):
        capture = None
        try:
            frame = None
            backends = [("Media Foundation", cv2.CAP_MSMF)]
            if self.device_link:
                device = next((item for item in video_devices() if item.link == self.device_link), None)
                if device is None:
                    if not self._stop.is_set():
                        self.problem.emit("所选相机已断开。请重新连接后点击「刷新」再选择。")
                    return
                self.index = device.index
            else:
                # Numbered entries keep the original DirectShow fallback.
                backends.append(("DirectShow", cv2.CAP_DSHOW))
            for backend_name, backend in backends:
                if self._stop.is_set():
                    return
                candidate = cv2.VideoCapture(self.index, backend)
                if candidate.isOpened():
                    for _ in range(10):
                        if self._stop.is_set():
                            break
                        success, image = candidate.read()
                        if success and image is not None and image.size:
                            frame = image
                            break
                        self._stop.wait(0.06)
                if frame is not None:
                    capture = candidate
                    self._publish(frame)
                    self.connected.emit(backend_name, frame.shape[1], frame.shape[0], self.values(capture))
                    break
                candidate.release()
            if capture is None:
                if not self._stop.is_set():
                    self.problem.emit("相机未返回画面。请检查隐私遮挡、占用和 Windows 的桌面应用相机权限。")
                return

            misses = 0
            while not self._stop.is_set():
                self._update_settings(capture)
                success, frame = capture.read()
                if success and frame is not None and frame.size:
                    self._publish(frame)
                    misses = 0
                else:
                    misses += 1
                    if misses >= 14:
                        self.problem.emit("摄像头画面已中断，可以关闭后重新连接。")
                        return
                    self._stop.wait(0.07)
        except (cv2.error, OSError) as exc:
            if not self._stop.is_set():
                self.problem.emit(f"摄像头读取失败：{str(exc).splitlines()[0]}")
        finally:
            if capture is not None:
                capture.release()
            with self._lock:
                self._frame = None
