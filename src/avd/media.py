"""Shared media helpers: file types, frame orientation, perceptual hashing."""
from __future__ import annotations

import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".3gp", ".wmv", ".webm", ".mpg", ".mpeg"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".wma"}


def oriented_bgr(frame, long_side: int) -> np.ndarray:
    """Decode a PyAV video frame to BGR, scaled so its long side is `long_side`,
    and rotated upright according to the container's display matrix."""
    scale = long_side / max(frame.width, frame.height)
    tw = max(2, int(round(frame.width * scale)) // 2 * 2)
    th = max(2, int(round(frame.height * scale)) // 2 * 2)
    arr = frame.reformat(width=tw, height=th, format="bgr24").to_ndarray()
    # PyAV reports the display-matrix rotation as a counter-clockwise angle;
    # np.rot90 with positive k also rotates counter-clockwise.
    k = int(round((getattr(frame, "rotation", 0) or 0) / 90)) % 4
    if k:
        arr = np.ascontiguousarray(np.rot90(arr, k))
    return arr


def fingerprint(gray: np.ndarray) -> bytes:
    """A tiny normalised picture (16x16, zero mean, unit length) used to recognise the
    same image after resizing or recompression: two fingerprints' dot product is
    their correlation. A featureless image gives all zeros, which matches nothing."""
    import cv2

    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return (small / norm if norm > 1.0 else np.zeros_like(small)).tobytes()
