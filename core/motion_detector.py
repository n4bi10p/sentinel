import time

import cv2
import numpy as np


class MotionDetector:
    def __init__(self, threshold: int, min_area: int, cooldown_seconds: int):
        self.threshold = threshold
        self.min_area = min_area
        self.cooldown_seconds = cooldown_seconds
        self.previous_frame = None
        self.last_trigger_time = 0.0

    def detect(self, frame: np.ndarray) -> tuple[bool, list[tuple[int, int, int, int]]]:
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.previous_frame is None:
            self.previous_frame = gray
            return False, []

        diff = cv2.absdiff(self.previous_frame, gray)
        _, thresh = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        scale_x = frame.shape[1] / 640.0
        scale_y = frame.shape[0] / 360.0

        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            regions.append((int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)))

        self.previous_frame = gray

        if not regions:
            return False, []

        now = time.time()
        if now - self.last_trigger_time < self.cooldown_seconds:
            return False, []

        self.last_trigger_time = now
        return True, regions

    @staticmethod
    def draw_motion_boxes(frame: np.ndarray, regions: list[tuple[int, int, int, int]]) -> np.ndarray:
        out = frame.copy()
        for x, y, w, h in regions:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return out
