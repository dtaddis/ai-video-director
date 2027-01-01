"""Turn the edit into a film: a timeline, a music bed, optional title cards, and the rendered file."""
from __future__ import annotations

import functools
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, colour, db, drives, edit, recorder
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
    event_id: int | None = None
    when: str | None = None
    fade_in: int = 0  # frames fading up from black
    fade_out: int = 0  # frames fading down to black
    xfade: int = 0  # frames this shot overlaps the one before it in a cross-fade
    # Cutaways: other pictures shown while this shot's sound carries on. Each has the source's
    # path, kind, media_id, width, height, fps, media_duration, src_in, and `at` / `frames`
    # (where in this shot it starts, and for how long, in frames).
    covers: list = field(default_factory=list)
    heard: str = "muted"  # how its sound is heard: 'talk' | 'mixed' | 'alone' | 'muted' (see edit.hearing)
    log: bool = False  # flat Log colour, to be put right (see colour)
    recording: str | None = None  # a separate recording heard instead of the clip's own sound (see recorder)
    rec_in: float = 0.0  # where this shot starts in it
    settled: bool = False  # its timing has been checked against the clip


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


def card_text(proj: Project, which: str, settings: dict | None = None) -> str:
    """The message on a title card: yours, or the default built from the project's name."""
    text = ((settings or proj.settings).get(f"{which}_text") or "").strip()
    if text:
        return text
    return f"Welcome to {proj.name}" if which == "start" else f"Thanks for watching {proj.name}"


def timeline(con: sqlite3.Connection, proj: Project, out_dir: Path, size: tuple[int, int] | None = None,
             transitions: bool = True) -> tuple[list[Shot], int]:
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
    heard = edit.hearing(con, rows, proj.settings)
    better = recorder.choose(con, rows, proj.settings)
    cover_media = {}
    wanted = {cv["media_id"] for r in rows for cv in edit.covers_of(r)}
    if wanted:
        marks = ", ".join("?" * len(wanted))
        cover_media = {m["id"]: m for m in con.execute(f"SELECT * FROM media WHERE id IN ({marks})", tuple(wanted))}
    for r in rows:
        n = max(1, round((r["src_out"] - r["src_in"]) * fps))
        covers = []
        for cv in edit.covers_of(r):
            m = cover_media.get(cv["media_id"])
            start = round(cv["at"] * fps)
            length = min(round((cv["src_out"] - cv["src_in"]) * fps), n - start)
            if m is None or length < fps // 2:
                continue
            covers.append({"path": m["path"], "kind": m["kind"], "media_id": m["id"], "width": m["width"], "height": m["height"],
                           "fps": m["fps"], "media_duration": m["duration"], "src_in": cv["src_in"], "at": start, "frames": length,
                           "log": colour.is_log(m, proj.settings)})
        shots.append(Shot(r["kind"], r["role"], r["path"], r["src_in"], n, at, bool(r["has_audio"]) and r["kind"] == "video",
                          r["fps"], r["media_id"], r["width"], r["height"], r["media_duration"], event_id=r["event_id"], when=r["captured_at"],
                          covers=covers, heard=heard[r["id"]], log=colour.is_log(r, proj.settings)))
        use = better.get(r["id"])
        if use and use["used"] and shots[-1].heard != "muted":
            shots[-1].recording, shots[-1].rec_in = use["path"], use["at"]
        at += n
    if rows and proj.settings.get("end_card"):
        n = round(float(proj.settings["end_card_seconds"]) * fps)
        shots.append(Shot("card", "card", str(card_image(con, proj, out_dir, "end", size)), 0.0, n, at))
        at += n
    # Without transitions every shot simply follows the last: that is what an editing timeline wants.
    return shots, (plan_transitions(shots, proj.settings, fps) if transitions else at)


# ---------------------------------------------------------------- title cards

# Fonts made of symbols and icons rather than letters: no use for a message.
_NOT_LETTERS = ("symbol", "wingdings", "webdings", "marlett", "mdl2", "fluent icons", "emoji", "mt extra", "holomdl", "dingbat")


def _font_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR", "C:/Windows")
        local = os.environ.get("LOCALAPPDATA", str(home / "AppData/Local"))
        return [Path(windir) / "Fonts", Path(local) / "Microsoft/Windows/Fonts"]
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library/Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local/share/fonts", home / ".fonts"]


@functools.lru_cache(maxsize=1)
def installed_fonts() -> tuple[dict, ...]:
    """The fonts on this computer that can write a title card: each with its file, family and
    style, and a label to show. Read once; restart the app to see fonts installed since."""
    from PIL import ImageFont

    found: dict[str, dict] = {}
    for folder in _font_dirs():
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            try:
                family, style = ImageFont.truetype(str(path), 12).getname()
            except Exception:
                continue
            family, style = (family or path.stem).strip(), (style or "Regular").strip()
            if any(word in family.lower() for word in _NOT_LETTERS):
                continue
            label = family if style.lower() in ("regular", "normal", "book", "roman") else f"{family} {style}"
            found.setdefault(label.lower(), {"path": str(path), "family": family, "style": style, "label": label})
    return tuple(sorted(found.values(), key=lambda f: f["label"].lower()))


def font_file(path: str | None) -> str | None:
    """`path` if it is one of the installed fonts, otherwise None (the default)."""
    if not path:
        return None
    wanted = os.path.normcase(os.path.abspath(path))
    return next((f["path"] for f in installed_fonts() if os.path.normcase(os.path.abspath(f["path"])) == wanted), None)


def _font(settings: dict, size: int):
    from PIL import ImageFont

    wanted = [settings.get("card_font")] if settings.get("card_font") else []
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
    the most main characters in it, favouring the latest."""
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
    """A title card, saved as a picture for the film."""
    card = card_picture(con, proj, which, size)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"card-{which}.png"
    card.save(path)
    return path


def card_picture(con: sqlite3.Connection, proj: Project, which: str, size: tuple[int, int], settings: dict | None = None):
    """A title card: your message in white script on black. The closing card can also
    carry a photo, with the first line of the message above it and the rest below.
    `settings` stand in for the project's, to preview a change before it is made."""
    from PIL import Image, ImageDraw, ImageOps

    from .ingest import _register_heif

    settings = settings or proj.settings
    w, h = size
    card = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(card)
    lines = [line.strip() for line in card_text(proj, which, settings).splitlines() if line.strip()]
    spacing = w * 0.006
    scale = 0.055 if min(w, h) == h else 0.035

    def fitted(text: str):
        """The largest font, up to the usual size, at which the line fits the card."""
        size_px = int(max(w, h) * scale if w < h else h * 0.055)
        while size_px > 10:
            font = _font(settings, size_px)
            if sum(draw.textlength(ch, font=font) for ch in text) + spacing * (len(text) - 1) <= w * 0.88:
                return font, size_px
            size_px = int(size_px * 0.9)
        return _font(settings, 10), 10

    photo = pick_end_photo(con, settings) if which == "end" and settings.get("end_card_photo") else None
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
    return card


# ---------------------------------------------------------------- sound

def _joined(spans: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    """Stretches of time, with any closer together than `gap` seconds joined into one."""
    out: list[list[float]] = []
    for t0, t1 in sorted(spans):
        if out and t0 - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], t1)
        else:
            out.append([t0, t1])
    return [(a, b) for a, b in out]


def mix(shots: list[Shot], total_frames: int, proj: Project, progress: Progress | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (full mix, music bed alone), both (n, 2) float32 at 48 kHz.

    Levels are set by ear-style targets rather than fixed gains, because phone speech is
    often 15 dB quieter than mastered music. Speech is brought up to its target, the music
    sits at its own lower target and dips well beneath whenever someone is speaking (and fades out
    altogether under a shot you asked to hear on its own). Some other video keeps its own sound at a
    steady level mixed with the music (mixed_share, at broll_gain_db); the rest plays muted."""
    fps = int(proj.settings["frame_rate"])
    st = proj.settings
    recorder.settle(shots, fps, print)
    n = int(round(total_frames / fps * audio.SR))
    clips = np.zeros((n, 2), dtype=np.float32)
    talk: list[tuple[float, float]] = []
    alone: list[tuple[float, float]] = []  # shots heard on their own, with no music
    for i, s in enumerate(shots):
        t0, t1 = s.start / fps, (s.start + s.frames) / fps
        if s.heard == "alone":
            alone.append((t0, t1))
        elif s.heard == "talk":
            talk.append((t0, t1))
        if s.has_audio and s.heard != "muted":
            path, start = (s.recording, s.rec_in) if s.recording else (s.path, s.src_in)
            seg = audio.read_audio(path, start, start + s.frames / fps)
            if s.heard == "alone" and s.role != "talk":  # a recital, a song: one steady gain keeps its loud and soft parts
                gain = audio.gain_to_reach(seg, float(st["speech_db"]), max_boost_db=12.0, max_cut_db=40.0)
            elif s.role == "talk":  # level all the way through: no word too quiet, no shriek too loud
                seg, gain = audio.level(seg, float(st["speech_db"])), 1.0
            else:  # mixed with the music, at a steady level too
                gain = audio.gain_to_reach(seg, float(st["speech_db"]) + float(st["broll_gain_db"]), max_boost_db=6.0, max_cut_db=40.0)
            nxt = shots[i + 1] if i + 1 < len(shots) else None
            seg = audio.fade_edges(seg, max(0.02, max(s.fade_in, s.xfade) / fps), max(0.02, max(s.fade_out, nxt.xfade if nxt else 0) / fps))
            a = int(round(t0 * audio.SR))
            seg = seg[: n - a]
            clips[a:a + len(seg)] += seg * gain
        if progress and i % 10 == 0:
            progress(0.15 * i / max(1, len(shots)), "Mixing sound")
    merged = _joined(talk, 1.5)  # speech moments close together share one dip
    bed = audio.music_bed(proj.music, n / audio.SR)
    if bed.any():
        bed *= audio.gain_to_reach(bed, float(st["music_db"]), max_boost_db=20.0)
    bed *= audio.gain_envelope(n, [(a, b) for a, b in merged], audio.db_to_gain(float(st["duck_db"])), ramp=0.5)[:, None]
    # Shots heard on their own: the music fades out just before and back in just after.
    bed *= audio.gain_envelope(n, _joined(alone, 3.0), 0.0, ramp=0.75)[:, None]
    fade = min(n // 2, 4 * audio.SR)
    if fade:
        bed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return audio.limit(clips + bed), bed  # never touches full scale, even where music and a shriek meet


def plan_transitions(shots: list[Shot], settings: dict, fps: int) -> int:
    """Decide where the film fades and cross-fades, and return its new length in frames.

    An event that gets a real sequence (three shots or more) fades up from black at its start
    and down at its end; neighbouring days that each get a sequence are treated as one chapter,
    so a week away is not broken up by fades. Within an event, some cuts between shots without
    speech become cross-fades. Cross-fades overlap two shots, so they shorten the film a little."""
    from datetime import datetime, timedelta

    body = [s for s in shots if s.kind != "card"]
    for s in body:
        s.fade_in = s.fade_out = s.xfade = 0
    half = round(0.5 * fps)
    if settings.get("event_fades"):
        size: dict = {}
        for s in body:
            size[s.event_id] = size.get(s.event_id, 0) + 1
        for a, b in zip(body, body[1:]):
            if a.event_id == b.event_id:
                continue
            both = size[a.event_id] >= 3 and size[b.event_id] >= 3
            near = a.when and b.when and abs(datetime.fromisoformat(b.when) - datetime.fromisoformat(a.when)) <= timedelta(hours=36)
            if (size[a.event_id] >= 3 or size[b.event_id] >= 3) and not (both and near):
                a.fade_out, b.fade_in = min(half, a.frames // 3), min(half, b.frames // 3)
    share = {"never": 0.0, "sometimes": 0.35, "often": 0.7}.get(settings.get("crossfades"), 0.0)
    if share:
        for a, b in zip(body, body[1:]):
            plain = a.role != "talk" and b.role != "talk" and not a.fade_out and not b.fade_in
            if a.event_id == b.event_id and plain and min(a.frames, b.frames) >= 2 * fps:
                # A steady pseudo-random choice, so the same film gets the same cross-fades every time.
                if ((a.media_id or 0) * 2654435761 + (b.media_id or 0) * 40503) % 1000 < share * 1000:
                    b.xfade = half
    at = 0
    for s in shots:
        at -= s.xfade
        s.start = at
        at += s.frames
    return at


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


def video_frames(path: str, src_in: float, count: int, fps: int, size: tuple[int, int], log: bool = False):
    """Yield `count` upright frames at the timeline rate starting at `src_in`, shown whole
    on black. Sources at other frame rates are resampled by nearest earlier frame. `log`
    footage is given normal colour."""
    import av

    grade = colour.Grader() if log else None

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
            w, h = (th, tw) if quarter % 2 else (tw, th)
            arr = grade(frame, w, h) if grade else frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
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


def shot_frames(s: Shot, fps: int, size: tuple[int, int], zoom_in: bool = True):
    """Every frame of a shot: its own pictures, giving way to its cutaways where it has them."""
    if s.kind != "video":
        return photo_frames(s.path, s.frames, size, zoom_in=zoom_in, fade=fps if s.kind == "card" else 0)
    if not s.covers:
        return video_frames(s.path, s.src_in, s.frames, fps, size, s.log)

    def frames():
        k = 0
        for cv in sorted(s.covers, key=lambda c: c["at"]):
            start, length = max(cv["at"], k), min(cv["frames"], s.frames - max(cv["at"], k))
            if length <= 0:
                continue
            if start > k:
                yield from video_frames(s.path, s.src_in + k / fps, start - k, fps, size, s.log)
            if cv["kind"] == "video":
                yield from video_frames(cv["path"], cv["src_in"], length, fps, size, cv.get("log", False))
            else:
                yield from photo_frames(cv["path"], length, size, zoom_in=zoom_in)
            k = start + length
        if k < s.frames:
            yield from video_frames(s.path, s.src_in + k / fps, s.frames - k, fps, size, s.log)

    return frames()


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
    unreadable = drives.summarise([s.path for s in shots if s.kind != "card"] + [cv["path"] for s in shots for cv in s.covers])
    if unreadable:
        raise FileNotFoundError(unreadable)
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

        held: list[np.ndarray] = []  # the end of the last shot, kept back to cross-fade into this one
        for i, s in enumerate(shots):
            frames = shot_frames(s, fps, size, zoom_in=i % 2 == 0)
            keep_back = shots[i + 1].xfade if i + 1 < len(shots) else 0
            incoming, held = held, []
            last = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            source = iter(frames)
            for k in range(s.frames):
                img = next(source, None)
                if img is None:
                    img = last  # a source that ran out early holds its last picture
                last = img
                level = 1.0
                if s.fade_in and k < s.fade_in:
                    level = (k + 1) / (s.fade_in + 1)
                if s.fade_out and k >= s.frames - s.fade_out:
                    level = min(level, (s.frames - k) / (s.fade_out + 1))
                if level < 1.0:
                    img = (img * level).astype(np.uint8)
                if k < len(incoming):  # cross-fade: the previous shot's ending gives way to this one
                    mix_in = (k + 1) / (len(incoming) + 1)
                    img = (incoming[k] * (1 - mix_in) + img * mix_in).astype(np.uint8)
                if keep_back and k >= s.frames - keep_back:
                    held.append(img)
                else:
                    put(img)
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
