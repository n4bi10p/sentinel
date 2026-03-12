import logging

import cv2
import numpy as np


class Camera:
    def __init__(self, camera_index: int, width: int, height: int, fps: int, logger: logging.Logger):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.logger = logger
        self.cap = None
        self._consecutive_failures = 0
        self._open()

    def _open(self) -> None:
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"No camera found at index {self.camera_index}. Check USB connection.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.logger.info("Camera initialized %sx%s @ %sfps", actual_w, actual_h, actual_fps)

    def warmup(self, frames: int = 12) -> None:
        for _ in range(frames):
            if self.cap is None:
                break
            self.cap.read()

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._consecutive_failures += 1
            return False, None
        self._consecutive_failures = 0
        return True, frame

    def needs_reinit(self, threshold: int = 20) -> bool:
        return self._consecutive_failures >= threshold

    def reinitialize(self) -> None:
        self.logger.warning("Reinitializing camera after repeated read failures")
        self.release()
        self._open()
        self.warmup()
        self._consecutive_failures = 0

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
