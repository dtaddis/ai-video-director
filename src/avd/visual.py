"""Visual analysis of one file: quality and motion signals, preview frames, faces.

These functions run in worker processes, so they take plain values and return
plain dicts; the caller writes the results to the database."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .media import oriented_bgr

LONG_SIDE = 640  # analysis and preview resolution for video
PHOTO_FACE_SIDE = 1280  # photos get a closer look for faces
MIN_EMBED_PX = 40  # faces smaller than this are counted but not identified
_models: dict = {}


def _face_models():
    if not _models:
        import cv2

        from .models import model_path

        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        _models["det"] = cv2.FaceDetectorYN.create(str(model_path("yunet")), "", (320, 320), 0.7, 0.3, 50)
        _models["rec"] = cv2.FaceRecognizerSF.create(str(model_path("sface")), "")
    return _models["det"], _models["rec"]


def detect_faces(img: np.ndarray) -> list[dict]:
    """Faces in an upright BGR image. Boxes are fractions of the image size."""
    det, rec = _face_models()
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, found = det.detect(img)
    out = []
    for f in found if found is not None else []:
        x, y, fw, fh = (float(v) for v in f[:4])
        score = float(f[14])
        emb = None
        if min(fw, fh) >= MIN_EMBED_PX and score >= 0.8:
            emb = rec.feature(rec.alignCrop(img, f)).flatten().astype(np.float32)
        out.append({"x": x / w, "y": y / h, "w": fw / w, "h": fh / h, "score": score, "size_px": min(fw, fh), "emb": emb})
    return out


def _sharpness(gray: np.ndarray) -> float:
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


THUMB_QUALITY = 70  # WebP: about half the size of the JPEG at quality 82 these frames used to be, and as clear


def encode_thumb(img: np.ndarray) -> tuple[bool, np.ndarray]:
    import cv2

    return cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, THUMB_QUALITY])


def _save_thumb(img: np.ndarray, root: Path, media_id: int, t: float) -> str:
    rel = Path("cache") / "thumbs" / str(media_id) / f"{int(round(t * 1000)):08d}.webp"
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = encode_thumb(img)
    if ok:
        out.write_bytes(buf.tobytes())  # imwrite cannot handle non-ASCII paths on Windows
    return rel.as_posix()


QUICK_PIXELS = 1600 * 900  # a quick scan jumps between keyframes only in video this big; smaller video decodes fast anyway


def analyze_video(path: str, media_id: int, root: str, analysis_fps: float, thumb_interval: float, faces: bool = True,
                  quick: bool = False, gpu: bool = False, keep_thumbs: bool = True) -> dict:
    import av
    import cv2

    root_p = Path(root)
    if quick:
        with av.open(path) as c:
            v = c.streams.video[0]
            big = (v.codec_context.width or 0) * (v.codec_context.height or 0) >= QUICK_PIXELS
        if big:
            return quick_video(path, media_id, root, thumb_interval, faces, gpu)
    t_list, sharp, bright, sx, sy, resp, diff = [], [], [], [], [], [], []
    cuts, thumbs, face_rows = [], [], []
    prev_small = prev_hist = window = None
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        duration = c.duration / 1e6 if c.duration else 0.0
        fps = float(v.average_rate) if v.average_rate else 30.0
        step = 1.0 / analysis_fps
        thumb_step = max(thumb_interval, duration / 300)  # cap previews for very long files
        next_sample, next_thumb = 0.0, min(1.0, duration / 2)
        t0 = None
        for i, frame in enumerate(c.decode(v)):
            t = frame.time if frame.time is not None else i / fps
            if t0 is None:
                t0 = t
            t -= t0
            if t < next_sample and t < next_thumb:
                continue
            img = oriented_bgr(frame, LONG_SIDE)
            if t >= next_thumb:
                next_thumb = t + thumb_step
                if keep_thumbs:
                    thumbs.append({"t": t, "path": _save_thumb(img, root_p, media_id, t)})
                if faces:
                    face_rows.extend({**f, "t": t} for f in detect_faces(img))
            if t < next_sample:
                continue
            next_sample = max(next_sample + step, t + step / 2)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, max(16, round(160 * gray.shape[0] / gray.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
            hist /= max(hist.sum(), 1)
            dx = dy = r = d = 0.0
            if prev_small is not None:
                if window is None:
                    window = cv2.createHanningWindow((small.shape[1], small.shape[0]), cv2.CV_32F)
                (dx, dy), r = cv2.phaseCorrelate(prev_small, small, window)
                d = float(np.abs(small - prev_small).mean())
                # A hard cut: the picture changes wholesale with no coherent camera movement.
                if 0.5 * float(np.abs(hist - prev_hist).sum()) > 0.4 and r < 0.1:
                    cuts.append(t)
            prev_small, prev_hist = small, hist
            t_list.append(t)
            sharp.append(_sharpness(gray))
            bright.append(float(gray.mean()))
            sx.append(dx / 160)
            sy.append(dy / 160)
            resp.append(r)
            diff.append(d)

    signals_rel = (Path("cache") / "signals" / f"{media_id}.npz").as_posix()
    (root_p / signals_rel).parent.mkdir(parents=True, exist_ok=True)
    shift = np.stack([np.array(sx), np.array(sy)], axis=1) if t_list else np.zeros((0, 2))
    np.savez_compressed(
        root_p / signals_rel, t=np.array(t_list), sharpness=np.array(sharp), brightness=np.array(bright),
        shift=shift, response=np.array(resp), diff=np.array(diff),
    )
    # Camera movement in frame-widths per second, and how jerky that movement is.
    tracked = shift[np.array(resp) > 0.05] if len(shift) else shift
    speed = np.hypot(tracked[:, 0], tracked[:, 1]) * analysis_fps if len(tracked) else np.zeros(1)
    jitter = np.hypot(*np.diff(tracked, axis=0).T) * analysis_fps if len(tracked) > 2 else np.zeros(1)
    return {
        "media_id": media_id,
        "sharpness": float(np.median(sharp)) if sharp else None,
        "brightness": float(np.mean(bright)) if bright else None,
        "motion": float(np.median(speed)),
        "shake": float(np.median(jitter)),
        "cuts": cuts,
        "signals": signals_rel,
        "thumbs": thumbs,
        "faces": face_rows,
    }


def analyze_photo(path: str, media_id: int, root: str, faces: bool = True) -> dict:
    import cv2
    from PIL import Image, ImageOps

    from .ingest import _register_heif

    _register_heif()
    with Image.open(path) as im:
        im.draft("RGB", (PHOTO_FACE_SIDE * 2, PHOTO_FACE_SIDE * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((PHOTO_FACE_SIDE, PHOTO_FACE_SIDE))
        big = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    scale = LONG_SIDE / max(big.shape[:2])
    img = cv2.resize(big, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else big
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "media_id": media_id,
        "sharpness": _sharpness(gray),
        "brightness": float(gray.mean()),
        "motion": None,
        "shake": None,
        "cuts": [],
        "signals": None,
        "thumbs": [{"t": 0.0, "path": _save_thumb(img, Path(root), media_id, 0.0)}],
        "faces": [{**f, "t": 0.0} for f in detect_faces(big)] if faces else [],
    }


def quick_video(path: str, media_id: int, root: str, interval: float, faces: bool = True, gpu: bool = False) -> dict:
    """A quick look at a big video: jump to the keyframe nearest every `interval` seconds and
    decode just three frames there, instead of decoding every frame of the file. Reads a
    small part of the file, so it is many times faster from a hard drive. The three frames
    give the preview, the faces, sharpness and light, and the camera's movement and shake
    at that instant (from how the picture shifts frame to frame)."""
    import av
    import cv2

    root_p = Path(root)
    t_list, sharp, bright, shift, jit, resp, diff = [], [], [], [], [], [], []
    thumbs, face_rows = [], []
    window = None
    kw = {}
    if gpu:  # the graphics card's video decoder: a separate part of the chip from the AI models
        from av.codec.hwaccel import HWAccel

        kw["hwaccel"] = HWAccel(device_type="cuda", allow_software_fallback=True)
    with av.open(path, **kw) as c:
        v = c.streams.video[0]
        v.thread_type = "SLICE"  # frame threading would decode several frames ahead after every jump
        duration = c.duration / 1e6 if c.duration else 0.0
        fps = float(v.average_rate) if v.average_rate else 30.0
        tb = v.time_base
        start = float(v.start_time * tb) if v.start_time is not None else 0.0
        step = max(interval, duration / 300)
        last = None
        for target in np.arange(min(0.5, duration / 2), max(duration, 0.01), step):
            try:
                c.seek(int((target + start) / tb), stream=v, backward=True)
            except av.error.FFmpegError:
                continue
            got = []
            for frame in c.decode(v):
                if frame.time is not None:
                    got.append(frame)
                if len(got) == 3:
                    break
            if not got:
                continue
            t = got[0].time - start
            if last is not None and t <= last + 0.25:
                continue  # keyframes further apart than the step: this one was seen already
            last = t
            imgs = [oriented_bgr(f, LONG_SIDE) for f in got]
            thumbs.append({"t": t, "path": _save_thumb(imgs[0], root_p, media_id, t)})
            if faces:
                face_rows.extend({**f, "t": t} for f in detect_faces(imgs[0]))
            grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
            smalls = [cv2.resize(g, (160, max(16, round(160 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
                      for g in grays]
            moves, r = [], 1.0
            for a, b in zip(smalls, smalls[1:]):
                if window is None:
                    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
                (dx, dy), rr = cv2.phaseCorrelate(a, b, window)
                moves.append((dx / 160, dy / 160))
                r = min(r, rr)
            moves = moves or [(0.0, 0.0)]
            t_list.append(t)
            sharp.append(_sharpness(grays[0]))
            bright.append(float(grays[0].mean()))
            shift.append(moves[0])
            jit.append(float(np.hypot(moves[-1][0] - moves[0][0], moves[-1][1] - moves[0][1])) * fps * JITTER_SCALE if len(moves) > 1 else 0.0)
            resp.append(r if len(smalls) > 1 else 0.0)
            diff.append(float(np.abs(smalls[1] - smalls[0]).mean()) if len(smalls) > 1 else 0.0)

    signals_rel = (Path("cache") / "signals" / f"{media_id}.npz").as_posix()
    (root_p / signals_rel).parent.mkdir(parents=True, exist_ok=True)
    shift_a = np.array(shift, dtype=np.float64).reshape(-1, 2)
    jit_a, resp_a = np.array(jit), np.array(resp)
    # `rate` says what `shift` was measured over (one frame), and `jitter` is given directly,
    # because samples here are seconds apart rather than a fraction of a second.
    np.savez_compressed(root_p / signals_rel, t=np.array(t_list), sharpness=np.array(sharp), brightness=np.array(bright),
                        shift=shift_a, response=resp_a, diff=np.array(diff), rate=np.array(fps), jitter=jit_a)
    steady = resp_a > 0.05
    speed = np.hypot(shift_a[steady, 0], shift_a[steady, 1]) * fps if steady.any() else np.zeros(1)
    return {
        "media_id": media_id,
        "sharpness": float(np.median(sharp)) if sharp else None,
        "brightness": float(np.mean(bright)) if bright else None,
        "motion": float(np.median(speed)),
        "shake": float(np.median(jit_a[steady])) if steady.any() else 0.0,
        "cuts": [],  # edits inside a recording cannot be told from samples seconds apart
        "signals": signals_rel,
        "thumbs": thumbs,
        "faces": face_rows,
        "detail": "quick",
    }


JITTER_SCALE = 1.57  # makes the quick shake figure match the full one (measured on 40 real videos; they agree at r = 0.86)


def analyze(job: dict) -> dict:
    """Process-pool entry point. Never raises; errors come back in the result."""
    try:
        if job["kind"] == "video":
            return analyze_video(job["path"], job["id"], job["root"], job["analysis_fps"], job["thumb_interval"], job.get("faces", True),
                                 job.get("quick", False), job.get("gpu", False), job.get("thumbs", True))
        return analyze_photo(job["path"], job["id"], job["root"], job.get("faces", True))
    except Exception as exc:
        return {"media_id": job["id"], "error": f"{type(exc).__name__}: {exc}"[:300]}
