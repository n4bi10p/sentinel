from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

import cv2
import numpy as np


@dataclass
class ClipResult:
    clip_path: str
    frame_count: int
    duration_seconds: float


class VideoRecorder:
    def __init__(
        self,
        clip_dir: str,
        fps: int,
        pre_event_seconds: int = 5,
        post_event_seconds: int = 15,
        output_size: tuple[int, int] = (640, 360),
    ):
        self.clip_dir = Path(clip_dir)
        self.clip_dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(fps, 1)
        self.pre_event_seconds = pre_event_seconds
        self.post_event_seconds = post_event_seconds
        self.output_size = output_size

        self._lock = Lock()
        self._pre_buffer = deque(maxlen=self.fps * self.pre_event_seconds)
        self._recording = False
        self._event_label = "event"
        self._event_frames: list[np.ndarray] = []
        self._event_end: datetime | None = None

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        return cv2.resize(frame, self.output_size, interpolation=cv2.INTER_AREA)

    def ingest_frame(self, frame: np.ndarray, ts: datetime) -> ClipResult | None:
        resized = self._resize(frame)
        with self._lock:
            self._pre_buffer.append((ts, resized.copy()))
            if not self._recording:
                return None

            self._event_frames.append(resized.copy())
            if self._event_end is not None and ts >= self._event_end:
                return self._finalize_locked()
            return None

    def start_or_extend_event(self, event_label: str, ts: datetime) -> None:
        with self._lock:
            if not self._recording:
                self._recording = True
                self._event_label = event_label or "event"
                self._event_frames = [f.copy() for _, f in self._pre_buffer]
            self._event_end = ts + timedelta(seconds=self.post_event_seconds)

    def force_finalize(self) -> ClipResult | None:
        with self._lock:
            if not self._recording:
                return None
            return self._finalize_locked()

    def _finalize_locked(self) -> ClipResult | None:
        if not self._event_frames:
            self._reset_locked()
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"sentinel_{ts}_{self._event_label}.mp4"
        path = self.clip_dir / filename

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, float(self.fps), self.output_size)
        if not writer.isOpened():
            self._reset_locked()
            raise RuntimeError(f"Failed to open VideoWriter for {path}")

        for f in self._event_frames:
            writer.write(f)
        writer.release()

        count = len(self._event_frames)
        duration = count / float(self.fps)
        result = ClipResult(str(path), count, duration)
        self._reset_locked()
        return result

    def _reset_locked(self) -> None:
        self._recording = False
        self._event_label = "event"
        self._event_frames = []
        self._event_end = None
