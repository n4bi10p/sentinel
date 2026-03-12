from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Lock

import cv2
import numpy as np


class FrameBuffer:
    def __init__(self, buffer_size: int, snapshot_dir: str):
        self._lock = Lock()
        self._buffer = deque(maxlen=buffer_size)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def add_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._buffer.append({"timestamp": datetime.now(), "frame": frame.copy()})

    def get_latest(self) -> tuple[datetime, np.ndarray] | None:
        with self._lock:
            if not self._buffer:
                return None
            item = self._buffer[-1]
            return item["timestamp"], item["frame"].copy()

    def get_recent(self, n: int = 5) -> list[tuple[datetime, np.ndarray]]:
        with self._lock:
            items = list(self._buffer)[-n:]
        return [(x["timestamp"], x["frame"].copy()) for x in items]

    def save_snapshot(self, frame: np.ndarray, label: str = "alert") -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"sentinel_{ts}_{label}.jpg"
        path = self.snapshot_dir / filename
        ok = cv2.imwrite(str(path), frame)
        if not ok:
            raise RuntimeError(f"Failed to save snapshot: {path}")
        return str(path)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
