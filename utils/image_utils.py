import base64

import cv2
import numpy as np


def resize_frame(frame: np.ndarray, max_width: int = 1024) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    ratio = max_width / float(w)
    new_size = (max_width, int(h * ratio))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def frame_to_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode frame to JPEG")
    return encoded.tobytes()


def frame_to_base64(frame: np.ndarray, quality: int = 85) -> str:
    return base64.b64encode(frame_to_bytes(frame, quality=quality)).decode("utf-8")


def save_frame(frame: np.ndarray, filepath: str) -> bool:
    return bool(cv2.imwrite(filepath, frame))


def frames_to_base64_list(frames: list[np.ndarray]) -> list[str]:
    return [frame_to_base64(frame) for frame in frames]
