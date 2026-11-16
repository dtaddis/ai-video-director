"""Synthetic media for tests: no real footage is ever needed or committed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def texture(seed: int, size: tuple[int, int] = (240, 320), level: int = 128) -> np.ndarray:
    """A smooth random RGB pattern with enough detail to track."""
    import cv2

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (size[0], size[1], 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3).astype(np.float32)
    img = (img - img.mean()) * 3 + level
    return np.clip(img, 0, 255).astype(np.uint8)


def make_video(path: Path, scenes: list[tuple[int, int, float]], fps: int = 30, tone: float | None = None) -> Path:
    """Write a video made of scenes: (texture seed, brightness level, seconds).
    Each scene pans slowly so there is camera motion to measure. `tone` adds a
    sound track: a steady note at that frequency."""
    import av

    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
        if tone:
            a = c.add_stream("aac", rate=48000)
            a.layout = "stereo"
            total = int(sum(sec for *_, sec in scenes) * 48000)
            wave_ = (0.3 * np.sin(2 * np.pi * tone * np.arange(total) / 48000)).astype(np.float32)
            for start in range(0, total, 1024):
                chunk = np.zeros((2, 1024), dtype=np.float32)
                part = wave_[start:start + 1024]
                chunk[:, :len(part)] = part
                frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                frame.sample_rate, frame.pts = 48000, start
                for packet in a.encode(frame):
                    c.mux(packet)
            for packet in a.encode():
                c.mux(packet)
        for seed, level, seconds in scenes:
            base = texture(seed, (240, 400), level)
            for i in range(int(seconds * fps)):
                x = min(i, 80)
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(base[:, x:x + 320]), format="rgb24")
                for packet in s.encode(frame):
                    c.mux(packet)
        for packet in s.encode():
            c.mux(packet)
    return path


def make_photo(path: Path, seed: int, size: tuple[int, int] = (600, 800), exif_date: str | None = None, quality: int = 92) -> Path:
    from PIL import Image

    im = Image.fromarray(texture(seed, size))
    exif = Image.Exif()
    if exif_date:
        exif[0x0132] = exif_date
        exif[0x0110] = "TestCam"
    im.save(path, quality=quality, exif=exif)
    return path


@pytest.fixture
def media_dir(tmp_path: Path) -> Path:
    d = tmp_path / "source"
    d.mkdir()
    return d


def make_tone(path: Path, seconds: float, hz: float = 220.0) -> Path:
    """A music track stand-in: a steady note in a WAV file."""
    import wave

    samples = (0.4 * np.sin(2 * np.pi * hz * np.arange(int(seconds * 48000)) / 48000) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(np.repeat(samples, 2).tobytes())
    return path
