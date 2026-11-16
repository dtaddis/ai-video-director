"""Turn the edit into a film: a timeline, a music bed, optional title cards, and the rendered file."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, db, edit
from .project import Project

Progress = Callable[[float, str], None]
FONTS = ["segoesc.ttf", "Inkfree.ttf", "Gabriola.ttf", "Apple Chancery.ttf", "DejaVuSerif-Italic.ttf", "DejaVuSans.ttf"]


@dataclass
class Shot:
    """One item on the timeline, with frame-accurate placement."""
    kind: str  # 'video' | 'photo' | 'card'
    role: str  # 'talk' | 'broll' | 'photo' | 'card'
    path: str
    src_in: float
    frames: int
    start: int  # first timeline frame
    has_audio: bool = False
    fps: float | None = None
    media_id: int | None = None
    width: int | None = None
    height: int | None = None
    media_duration: float | None = None


# ---------------------------------------------------------------- output choices

RESOLUTIONS = {"480p": 480, "720p": 720, "1080p": 1080, "1440p": 1440, "4k": 2160}  # the short side, in pixels
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "4:3": (4, 3), "16:10": (16, 10), "1:1": (1, 1), "21:9": (21, 9)}
QUALITIES = ("low", "medium", "high", "lossless")
CODECS = {
    "h264": {"label": "H.264: plays everywhere", "encoder": "libx264"},
    "hevc": {"label": "H.265 (HEVC): smaller files, newer devices", "encoder": "libx265"},
    "av1": {"label": "AV1: smallest files, recent devices and browsers", "encoder": "libsvtav1"},
    "mpeg4": {"label": "MPEG-4: for old players", "encoder": "mpeg4"},
}


def output_size(settings: dict, preview: bool = False) -> tuple[int, int]:
    """Picture size from the resolution and shape chosen. The resolution names the short
    side, so 1080p is 1920x1080 in landscape and 1080x1920 in portrait. A preview is capped small."""
    short = RESOLUTIONS.get(settings.get("resolution"), 1080)
    if preview:
        short = min(short, 540)
    a, b = ASPECTS.get(settings.get("aspect"), (16, 9))
    long = int(round(short * max(a, b) / min(a, b) / 2)) * 2
    return (long, short) if a >= b else (short, long)


def encoder_for(codec: str, quality: str, size: tuple[int, int], fps: int, fast: bool = False) -> tuple[str, dict, int | None]:
    """The encoder, its options and (for codecs steered by bit rate) the bit rate."""
    quality = quality if quality in QUALITIES else "high"
    if codec == "hevc":
        options = {"preset": "fast" if fast else "medium"}
        options.update({"x265-params": "lossless=1"} if quality == "lossless" else {"crf": {"low": "30", "medium": "26", "high": "21"}[quality]})
        return "libx265", options, None
    if codec == "av1":
        # This encoder has no true lossless mode; its highest quality setting stands in for it.
        return "libsvtav1", {"crf": {"low": "45", "medium": "35", "high": "27", "lossless": "8"}[quality], "preset": "10" if fast else "8"}, None
    if codec == "mpeg4":
        per_pixel = {"low": 0.08, "medium": 0.15, "high": 0.25, "lossless": 0.6}[quality]
        return "mpeg4", {}, int(size[0] * size[1] * fps * per_pixel)
    return "libx264", {"crf": {"low": "28", "medium": "23", "high": "18", "lossless": "0"}[quality], "preset": "veryfast" if fast else "medium"}, None


def available_codecs() -> dict[str, str]:
    """The codecs this installation can actually write, with their descriptions."""
    import av

    out = {}
    for key, spec in CODECS.items():
        try:
            av.codec.Codec(spec["encoder"], "w")
            out[key] = spec["label"]
        except Exception:
            continue
    return out


def card_text(proj: Project, which: str) -> str:
    """The message on a title card: yours, or the default built from the project's name."""
    text = (proj.settings.get(f"{which}_text") or "").strip()
    if text:
        return text
    return f"Welcome to {proj.name}" if which == "start" else f"Thanks for watching {proj.name}"


def timeline(con: sqlite3.Connection, proj: Project, out_dir: Path, size: tuple[int, int] | None = None) -> tuple[list[Shot], int]:
    """The edit as shots on a frame grid, with the title cards you switched on. Returns (shots, total frames)."""
    fps = int(proj.settings["frame_rate"])
    size = size or output_size(proj.settings)
    rows = edit.load(con)
    shots: list[Shot] = []
    at = 0
    if rows and proj.settings.get("start_card"):
        n = round(float(proj.settings["start_card_seconds"]) * fps)
        shots.append(Shot("card", "card", str(card_image(con, proj, out_dir, "start", size)), 0.0, n, at))
        at += n
    for r in rows:
        n = max(1, round((r["src_out"] - r["src_in"]) * fps))
        shots.append(Shot(r["kind"], r["role"], r["path"], r["src_in"], n, at, bool(r["has_audio"]) and r["kind"] == "video",
                          r["fps"], r["media_id"], r["width"], r["height"], r["media_duration"]))
        at += n
    if rows and proj.settings.get("end_card"):
        n = round(float(proj.settings["end_card_seconds"]) * fps)
        shots.append(Shot("card", "card", str(card_image(con, proj, out_dir, "end", size)), 0.0, n, at))
        at += n
    return shots, at


# ---------------------------------------------------------------- title cards

def _font(settings: dict, size: int):
    from PIL import ImageFont

    wanted = [settings.get("end_font")] if settings.get("end_font") else []
    for name in wanted + FONTS:
        for base in ("", "C:/Windows/Fonts/", "/System/Library/Fonts/Supplemental/", "/usr/share/fonts/truetype/dejavu/"):
            try:
                return ImageFont.truetype(base + name, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _spaced_text(draw, centre_x: float, y: float, text: str, font, spacing: float) -> None:
    """Draw text centred with wide letter spacing, as on a title card."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    x = centre_x - (sum(widths) + spacing * (len(text) - 1)) / 2
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=(255, 255, 255))
        x += w + spacing


def pick_end_photo(con: sqlite3.Connection, settings: dict) -> str | None:
    """The photo for the end card: yours if chosen, otherwise a sharp group photo with
    the most main characters in it, favouring the end of the year."""
    if settings.get("end_photo"):
        row = con.execute("SELECT path FROM media WHERE id = ?", (settings["end_photo"],)).fetchone()
        if row:
            return row["path"]
    row = con.execute(
        f"""SELECT m.path FROM media m JOIN visual v ON v.media_id = m.id
            LEFT JOIN faces f ON f.media_id = m.id LEFT JOIN people p ON p.id = f.person_id
            WHERE m.kind = 'photo' AND {db.ACTIVE} AND (m.choice IS NULL OR m.choice != 'exclude')
            GROUP BY m.id
            ORDER BY (m.choice = 'pin') DESC, COUNT(DISTINCT CASE WHEN p.tier IN ('star', 'costar') THEN COALESCE(p.name, p.id) END) DESC,
                     MIN(COUNT(f.id), 6) DESC, m.captured_at DESC LIMIT 1"""
    ).fetchone()
    return row["path"] if row else None


def card_image(con: sqlite3.Connection, proj: Project, out_dir: Path, which: str, size: tuple[int, int]) -> Path:
    """A title card: your message in white script on black. The closing card can also
    carry a photo, with the first line of the message above it and the rest below."""
    from PIL import Image, ImageDraw, ImageOps

    from .ingest import _register_heif

    w, h = size
    card = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(card)
    lines = [line.strip() for line in card_text(proj, which).splitlines() if line.strip()]
    spacing = w * 0.006
    scale = 0.055 if min(w, h) == h else 0.035

    def fitted(text: str):
        """The largest font, up to the usual size, at which the line fits the card."""
        size_px = int(max(w, h) * scale if w < h else h * 0.055)
        while size_px > 10:
            font = _font(proj.settings, size_px)
            if sum(draw.textlength(ch, font=font) for ch in text) + spacing * (len(text) - 1) <= w * 0.88:
                return font, size_px
            size_px = int(size_px * 0.9)
        return _font(proj.settings, 10), 10

    photo = pick_end_photo(con, proj.settings) if which == "end" and proj.settings.get("end_card_photo") else None
    if photo and Path(photo).is_file():
        _register_heif()
        with Image.open(photo) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((int(w * 0.46), int(h * 0.5)))
            card.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
        above, below = lines[:1], lines[1:]
        for text in above:
            font, px = fitted(text)
            _spaced_text(draw, w / 2, h * 0.14 - px / 2, text, font, spacing)
        for i, text in enumerate(below):
            font, px = fitted(text)
            _spaced_text(draw, w / 2, h * 0.84 - px / 2 + i * px * 1.5, text, font, spacing)
    else:
        sized = [fitted(text) for text in lines]
        total = sum(px * 1.6 for _, px in sized)
        y = (h - total) / 2
        for text, (font, px) in zip(lines, sized):
            _spaced_text(draw, w / 2, y, text, font, spacing)
            y += px * 1.6
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"card-{which}.png"
    card.save(path)
    return path


# ---------------------------------------------------------------- sound

def mix(shots: list[Shot], total_frames: int, proj: Project, progress: Progress | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (full mix, music bed alone), both (n, 2) float32 at 48 kHz. Speech plays
    at full level with the music dipped beneath it; other video keeps a little of its
    own sound under the music."""
    fps = int(proj.settings["frame_rate"])
    n = int(round(total_frames / fps * audio.SR))
    clips = np.zeros((n, 2), dtype=np.float32)
    broll_gain = audio.db_to_gain(float(proj.settings["broll_gain_db"]))
    talk: list[tuple[float, float]] = []
    for i, s in enumerate(shots):
        t0, t1 = s.start / fps, (s.start + s.frames) / fps
        if s.role == "talk":
            talk.append((t0, t1))
        if s.has_audio:
            seg = audio.fade_edges(audio.read_audio(s.path, s.src_in, s.src_in + s.frames / fps))
            a = int(round(t0 * audio.SR))
            seg = seg[: n - a]
            clips[a:a + len(seg)] += seg * (1.0 if s.role == "talk" else broll_gain)
        if progress and i % 10 == 0:
            progress(0.15 * i / max(1, len(shots)), "Mixing sound")
    merged: list[list[float]] = []
    for t0, t1 in talk:  # speech moments close together share one dip
        if merged and t0 - merged[-1][1] < 1.5:
            merged[-1][1] = t1
        else:
            merged.append([t0, t1])
    bed = audio.music_bed(proj.music, n / audio.SR)
    bed *= audio.gain_envelope(n, [(a, b) for a, b in merged], audio.db_to_gain(float(proj.settings["duck_db"])))[:, None]
    fade = min(n // 2, 4 * audio.SR)
    if fade:
        bed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    bed *= 0.8
    return np.clip(clips + bed, -1.0, 1.0), bed


# ---------------------------------------------------------------- pictures

def _fit(w: int, h: int, size: tuple[int, int]) -> tuple[int, int]:
    scale = min(size[0] / w, size[1] / h)
    return max(2, int(round(w * scale)) // 2 * 2), max(2, int(round(h * scale)) // 2 * 2)


def _on_canvas(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Centre a picture on black, cropping anything that overhangs."""
    canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    h, w = img.shape[:2]
    if w > size[0]:
        x = (w - size[0]) // 2
        img, w = img[:, x:x + size[0]], size[0]
    if h > size[1]:
        y = (h - size[1]) // 2
        img, h = img[y:y + size[1]], size[1]
    y, x = (size[1] - h) // 2, (size[0] - w) // 2
    canvas[y:y + h, x:x + w] = img
    return canvas


def video_frames(path: str, src_in: float, count: int, fps: int, size: tuple[int, int]):
    """Yield `count` upright frames at the timeline rate starting at `src_in`, shown whole
    on black. Sources at other frame rates are resampled by nearest earlier frame."""
    import av

    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        origin = float(v.start_time * v.time_base) if v.start_time is not None else 0.0
        if src_in > 0.5:
            c.seek(int((src_in + origin) * 1e6))
        last = shown = None
        k = 0

        def picture(frame) -> np.ndarray:
            quarter = int(round((getattr(frame, "rotation", 0) or 0) / 90)) % 4
            w, h = (frame.height, frame.width) if quarter % 2 else (frame.width, frame.height)
            tw, th = _fit(w, h, size)
            arr = frame.reformat(width=th if quarter % 2 else tw, height=tw if quarter % 2 else th, format="bgr24").to_ndarray()
            if quarter:
                arr = np.ascontiguousarray(np.rot90(arr, quarter))
            return _on_canvas(arr, size)

        for frame in c.decode(v):
            if frame.time is None:
                continue
            t = frame.time - origin
            while k < count and src_in + k / fps < t - 1e-4:
                if last is not None:
                    if shown is None:
                        shown = picture(last)
                    yield shown
                    k += 1
                else:
                    break  # nothing decoded before the start point yet: this frame becomes the first
            if k >= count:
                return
            last, shown = frame, None
        if last is not None:
            shown = picture(last)
            while k < count:
                yield shown
                k += 1


def photo_frames(path: str, count: int, size: tuple[int, int], zoom_in: bool = True, fade: int = 0):
    """A still shown whole on black with a slow push in or out; `fade` frames of fade at each end."""
    import cv2
    from PIL import Image, ImageOps

    from .ingest import _register_heif

    _register_heif()
    with Image.open(path) as im:
        im.draft("RGB", (size[0] * 2, size[1] * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        base = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    tw, th = _fit(base.shape[1], base.shape[0], (int(size[0] * 1.1), int(size[1] * 1.1)))
    if tw < base.shape[1]:  # shrink once, so the per-frame zoom is cheap
        base = cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA)
    for k in range(count):
        f = k / max(1, count - 1)
        zoom = 1.0 + 0.05 * (f if zoom_in else 1 - f) if not fade else 1.0
        tw, th = _fit(base.shape[1], base.shape[0], (int(size[0] * zoom), int(size[1] * zoom)))
        frame = _on_canvas(cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA), size)
        if fade:
            level = min(1.0, k / fade, (count - 1 - k) / fade)
            frame = (frame * level).astype(np.uint8)
        yield frame


# ---------------------------------------------------------------- render

def render(con: sqlite3.Connection, proj: Project, out: Path, size: tuple[int, int] | None = None,
           progress: Progress | None = None, max_seconds: float | None = None, preview: bool = False) -> dict:
    """Render the edit to an MP4 using the project's output settings. `preview` makes a
    small, quick H.264 file instead; `max_seconds` renders only the start."""
    import av

    fps = int(proj.settings["frame_rate"])
    size = tuple(size or output_size(proj.settings, preview))
    codec, quality = ("h264", "medium") if preview else (proj.settings.get("codec", "h264"), proj.settings.get("quality", "high"))
    encoder, options, bit_rate = encoder_for(codec, quality, size, fps, fast=preview)
    out.parent.mkdir(parents=True, exist_ok=True)
    shots, total = timeline(con, proj, out.parent, size)
    if not shots:
        raise ValueError("There is no edit yet. Build one first.")
    if max_seconds:
        limit = int(max_seconds * fps)
        shots = [s for s in shots if s.start < limit]
        shots[-1].frames = min(shots[-1].frames, limit - shots[-1].start)
        total = shots[-1].start + shots[-1].frames
    sound, _ = mix(shots, total, proj, progress)

    with av.open(str(out), "w") as c:
        vs = c.add_stream(encoder, rate=fps)
        vs.width, vs.height, vs.pix_fmt = size[0], size[1], "yuv420p"
        vs.options = options
        if bit_rate:
            vs.bit_rate = bit_rate
        aus = c.add_stream("aac", rate=audio.SR)
        aus.layout = "stereo"
        aus.bit_rate = 192000
        fifo = av.AudioFifo()
        sent = 0  # audio samples handed to the encoder
        encoded = [0]  # audio samples encoded so far
        frame_no = 0

        def push_audio(upto: int, flush: bool = False) -> None:
            nonlocal sent
            if upto > sent:
                chunk = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[sent:upto].T), format="fltp", layout="stereo")
                chunk.sample_rate = audio.SR
                fifo.write(chunk)
                sent = upto
            size_ = aus.codec_context.frame_size or 1024
            while fifo.samples >= size_ or (flush and fifo.samples):
                frame = fifo.read(min(size_, fifo.samples))
                frame.sample_rate = audio.SR
                frame.time_base = Fraction(1, audio.SR)
                frame.pts = encoded[0]
                encoded[0] += frame.samples
                for packet in aus.encode(frame):
                    c.mux(packet)

        def put(img: np.ndarray) -> None:
            nonlocal frame_no
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = frame_no
            for packet in vs.encode(frame):
                c.mux(packet)
            frame_no += 1

        for i, s in enumerate(shots):
            if s.kind == "video":
                frames = video_frames(s.path, s.src_in, s.frames, fps, size)
            else:
                frames = photo_frames(s.path, s.frames, size, zoom_in=i % 2 == 0, fade=fps if s.kind == "card" else 0)
            made = 0
            last = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            for img in frames:
                last = img
                put(img)
                made += 1
            while made < s.frames:  # a source that ran out early holds its last picture
                put(last)
                made += 1
            push_audio(int(round(frame_no / fps * audio.SR)))
            if progress:
                progress(0.15 + 0.85 * frame_no / total, f"Rendering shot {i + 1} of {len(shots)}")
        for packet in vs.encode():
            c.mux(packet)
        push_audio(len(sound), flush=True)
        for packet in aus.encode():
            c.mux(packet)
    return {"path": str(out), "seconds": total / fps, "shots": len(shots), "size": list(size), "codec": "h264" if preview else codec,
            "quality": "medium" if preview else quality}
