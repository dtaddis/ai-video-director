"""What is happening in each clip and photo, according to a vision model running on
this computer. Frames (with the names of recognised people written on them) and
the transcript go in; a short structured description comes out."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from . import llm

CHUNK = 45.0  # seconds of video described per request
FRAMES = 8  # frames shown to the model per request
CLIP_KINDS = ["family_moment", "performance_or_event", "scenery_or_place", "screen_recording", "forwarded_or_meme", "other"]
PHOTO_KINDS = ["family_photo", "scenery_or_place", "food_or_object", "screenshot", "document", "forwarded_or_meme", "other"]
JUNK = {"screen_recording", "forwarded_or_meme", "screenshot", "document"}  # not footage they took themselves

SYSTEM = (
    "You describe someone's own videos and photos for a film they are making from them: home videos, a trip, an event, or a short film they are acting out themselves. Be concrete and factual: "
    "say what is actually visible and audible. Where a name is written on a frame next to a face, use that name; "
    "never invent names. Clips that are not their own footage (memes, forwarded videos, adverts, "
    "screen recordings, documents) must be labelled as such.\n"
    "Score 'interest' strictly, as an editor choosing the best of a large collection would. Smiling people are normal "
    "and do not raise the score. 1 = unusable or empty: blurred, accidental, nothing happens. 2 = dull: people or "
    "scenery with nothing going on. 3 = a nice ordinary moment; this is the usual score and most things get it. "
    "4 = something specific is happening: a clear reaction, a joke, a performance, an achievement, a special occasion "
    "under way. 5 = rare: the key instant of a big occasion (candles blown out, a first step, the main present opened, "
    "a line spoken on stage) or something truly hilarious or moving. Give 5 to very few.\n"
    "summary: between 12 and 30 words, one or two sentences, with the specifics a film editor would want: who is there "
    "(by name if written on the frame, otherwise by description such as 'a toddler in a red coat'), exactly what they "
    "do, how they react, and anything that changes during the clip. No preamble such as 'The photo shows'. "
    "Keep the other answers short. activity, setting, mood: at most 4 words each. occasion: at most 3 words naming the occasion "
    "(for example 'birthday party', 'Christmas', 'beach holiday', 'school play'), or exactly 'none' when it is an "
    "ordinary day. Do not explain your ratings and do not repeat the date.\n"
    "Choose 'kind' carefully. family_moment / family_photo: their own footage or photos of people, including selfies, "
    "meals, outings, children playing, and people in costume acting out a scene for a film of their own. performance_or_event: a live show, play, concert, match or ceremony that "
    "someone attended and filmed in person. scenery_or_place: views, buildings or nature where no person is the subject. "
    "food_or_object: a close-up of a thing. screenshot / screen_recording: a capture of a phone, computer, television or "
    "game screen, including video-game footage and clips taken from cinema films, cartoons or programmes. document: a photographed page, letter, form, "
    "receipt or label, where text is the subject. forwarded_or_meme: a joke image, advert, viral clip or anything made by "
    "strangers to be passed around. other: none of these. When kind is screenshot, screen_recording, document or "
    "forwarded_or_meme, interest must be 1.\n"
    "For photos, also score 'feeling' and 'humour' from 1 to 5, as strictly. feeling: how warm, tender or moving it is: "
    "1 = none (a view, an object), 2 = a friendly but ordinary pose, 3 = some warmth (a cuddle, a proud smile), "
    "4 = clearly loving or touching, 5 = a picture to treasure for ever (a newborn held for the first "
    "time, a grandparent's embrace). humour: how funny or playful: 1 = not at all, which is most photos, 3 = playful "
    "(a pulled face, dressing up), 5 = laugh-out-loud (a mishap, a perfectly timed reaction)."
)

CLIP_SCHEMA = llm.obj(
    summary={"type": "string", "description": "One or two plain sentences: who does what, where."},
    activity={"type": "string", "description": "The main activity in a few words."},
    setting={"type": "string", "description": "The place, in a few words."},
    occasion={"type": "string", "description": "The occasion if there clearly is one (birthday, Christmas, holiday trip, school play...), otherwise 'none'."},
    mood={"type": "string", "description": "One or two words."},
    kind={"type": "string", "enum": CLIP_KINDS},
    interest={"type": "integer", "minimum": 1, "maximum": 5},
    best_moment={"type": "number", "description": "Seconds from the start of the clip where the best moment is."},
)
PHOTO_SCHEMA = llm.obj(
    summary={"type": "string", "description": "One plain sentence: who or what is in the photo, and where."},
    occasion={"type": "string", "description": "The occasion if there clearly is one, otherwise 'none'."},
    kind={"type": "string", "enum": PHOTO_KINDS},
    interest={"type": "integer", "minimum": 1, "maximum": 5},
    feeling={"type": "integer", "minimum": 1, "maximum": 5, "description": "How warm, tender or moving it is."},
    humour={"type": "integer", "minimum": 1, "maximum": 5, "description": "How funny or playful it is."},
)


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def labelled_frame(root: Path, thumb: str, faces: list[sqlite3.Row]) -> bytes:
    """A preview frame as JPEG bytes, with each named person's name drawn by their face."""
    data = (root / thumb).read_bytes()
    named = [f for f in faces if f["name"]]
    if not named and data[:3] == b"\xff\xd8\xff":
        return data
    # Preview frames are kept as WebP; the model is always sent a JPEG, which every vision model reads.
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return data
    h, w = img.shape[:2]
    for f in named:
        x, y, fw, fh = int(f["x"] * w), int(f["y"] * h), int(f["w"] * w), int(f["h"] * h)
        cv2.rectangle(img, (x, y), (x + fw, y + fh), (255, 255, 255), 1)
        (tw, th), _ = cv2.getTextSize(f["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y - 6 if y - 6 - th > 0 else min(h - 4, y + fh + th + 6)
        cv2.rectangle(img, (x, ty - th - 4), (x + tw + 6, ty + 4), (0, 0, 0), -1)
        cv2.putText(img, f["name"], (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else data


def grids(frames: list[bytes], stamps: list[str]) -> list[bytes]:
    """Frames arranged four to a picture, each stamped with its time. The model spends
    the same effort on any picture whatever its size, so a grid shows it four frames for
    the cost of one with almost no loss of detail. One or two frames are sent as they are."""
    if len(frames) <= 2:
        return frames
    import cv2

    decoded = [cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR) for f in frames]
    pairs = [(img, stamp) for img, stamp in zip(decoded, stamps) if img is not None]
    if not pairs:
        return frames[:2]
    h, w = pairs[0][0].shape[:2]
    out = []
    for i in range(0, len(pairs), 4):
        group = pairs[i:i + 4]
        rows = (len(group) + 1) // 2  # no empty row of black for the model to wonder about
        sheet = np.zeros((rows * h + 6 * (rows - 1), 2 * w + 6, 3), dtype=np.uint8)
        for k, (img, stamp) in enumerate(group):
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            img = img.copy()
            (tw, th), _ = cv2.getTextSize(stamp, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (0, 0), (tw + 12, th + 14), (0, 0, 0), -1)
            cv2.putText(img, stamp, (6, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            y, x = (k // 2) * (h + 6), (k % 2) * (w + 6)
            sheet[y:y + h, x:x + w] = img
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            out.append(buf.tobytes())
    return out or frames[:2]


def jobs_for(con: sqlite3.Connection, root: Path, media: sqlite3.Row) -> list[dict]:
    """The requests needed to describe one file: one per photo, one per stretch of video."""
    mid = media["id"]
    thumbs = con.execute("SELECT t, path FROM thumbs WHERE media_id = ? ORDER BY t", (mid,)).fetchall()
    if not thumbs:
        return []
    faces = con.execute(
        "SELECT f.t, f.x, f.y, f.w, f.h, CASE WHEN p.hidden THEN NULL ELSE p.name END AS name "
        "FROM faces f LEFT JOIN people p ON p.id = f.person_id WHERE f.media_id = ?", (mid,)).fetchall()
    when = datetime.fromisoformat(media["captured_at"])
    source = "received through WhatsApp" if media["origin"] == "whatsapp" else "from their own phone or camera"
    names = sorted({f["name"] for f in faces if f["name"]})
    who = f"People recognised by face (their names are written on the frames): {', '.join(names)}.\n" if names else ""

    if media["kind"] == "photo":
        image = labelled_frame(root, thumbs[0]["path"], list(faces))
        text = f"A photo taken on {when:%A %d %B %Y}, {source}.\n{who}Describe this photo."
        return [{"media_id": mid, "t0": 0.0, "t1": 0.0, "text": text, "images": [image], "schema": PHOTO_SCHEMA}]

    duration = media["duration"] or 0.0
    speech = con.execute("SELECT t0, t1, text, speaker, voice_id FROM speech WHERE media_id = ? ORDER BY t0", (mid,)).fetchall()
    from .voices import BEHIND_RULE, Speakers

    speakers = Speakers(con)
    labels = [speakers.label(mid, s["voice_id"], s["speaker"]) for s in speech]
    behind = any(speakers.behind(mid, s["voice_id"], s["speaker"]) for s in speech)
    holder = media["filmed_by"] if "filmed_by" in media.keys() else None
    camera = ((f"Filmed by {holder}, who is behind the camera and not in the picture.\n" if holder else "")
              + (BEHIND_RULE + "\n" if behind or holder else ""))
    parts = 1 if duration <= 60 else int(np.ceil(duration / CHUNK))
    out = []
    for i in range(parts):
        t0, t1 = (0.0, duration) if parts == 1 else (i * duration / parts, (i + 1) * duration / parts)
        inside = [t for t in thumbs if t0 <= t["t"] < t1 or (i == parts - 1 and t["t"] >= t0)]
        if not inside:
            continue
        picks = [inside[j] for j in sorted({int(round(k)) for k in np.linspace(0, len(inside) - 1, min(FRAMES, len(inside)))})]
        frames = [labelled_frame(root, t["path"], [f for f in faces if abs(f["t"] - t["t"]) < 0.01]) for t in picks]
        images = grids(frames, [_clock(t["t"]) for t in picks])
        said = [(s, who) for s, who in zip(speech, labels) if s["t1"] > t0 and s["t0"] < t1]
        lines = "\n".join(f"[{_clock(s['t0'])}] {'(' + who + ') ' if who else ''}\"{s['text']}\"" for s, who in said)[:1500]
        span = "" if parts == 1 else f" This is the part from {_clock(t0)} to {_clock(t1)}."
        text = (
            f"A video recorded on {when:%A %d %B %Y}, {duration:.0f} seconds long, {source}.{span}\n"
            f"{len(picks)} frames follow in time order, taken at: {', '.join(_clock(t['t']) for t in picks)}. "
            + ("They are laid out four to a picture, read left to right then top to bottom, each stamped with its time.\n" if len(picks) > 2 else "\n")
            + who
            + camera
            + (f"Speech heard (transcribed automatically, may contain errors):\n{lines}\n" if lines else "No speech was detected.\n")
            + "Describe this clip."
        )
        out.append({"media_id": mid, "t0": t0, "t1": t1, "text": text, "images": images, "schema": CLIP_SCHEMA})
    return out


def describe(ep: llm.Endpoint, job: dict) -> dict:
    """Run one request. Never raises: a failure comes back as {'error': ...}."""
    try:
        data = llm.chat(ep, SYSTEM, job["text"], images=job["images"], schema=job["schema"], max_tokens=400, num_ctx=8192)
        data["interest"] = int(min(5, max(1, data.get("interest", 3))))
        for key in ("feeling", "humour"):
            if key in data:
                data[key] = int(min(5, max(1, data[key])))
        return {"media_id": job["media_id"], "t0": job["t0"], "t1": job["t1"], "data": data}
    except Exception as exc:
        return {"media_id": job["media_id"], "t0": job["t0"], "t1": job["t1"], "error": f"{type(exc).__name__}: {exc}"[:300]}


def store(con: sqlite3.Connection, result: dict, model: str) -> None:
    con.execute(
        "INSERT OR REPLACE INTO described (media_id, t0, t1, data, model) VALUES (?, ?, ?, ?, ?)",
        (result["media_id"], result["t0"], result["t1"], json.dumps(result["data"]), model),
    )


def for_media(con: sqlite3.Connection) -> dict[int, dict]:
    """One merged description per file: the highest interest of its parts, summaries joined,
    and 'junk' when it is not their own footage. A file is only junk if the model
    both labelled it so and found it dull, and nobody you named is in it: one wrong label
    must not throw away a real moment."""
    known = {r[0] for r in con.execute(
        "SELECT DISTINCT f.media_id FROM faces f JOIN people p ON p.id = f.person_id WHERE p.name IS NOT NULL AND NOT p.hidden")}
    parts: dict[int, list[dict]] = {}
    for r in con.execute("SELECT media_id, t0, t1, data FROM described ORDER BY media_id, t0"):
        parts.setdefault(r["media_id"], []).append({**json.loads(r["data"]), "t0": r["t0"], "t1": r["t1"]})
    out = {}
    for mid, chunks in parts.items():
        best = max(chunks, key=lambda c: c.get("interest", 3))
        occasions = [c["occasion"] for c in chunks if c.get("occasion") and c["occasion"].lower() != "none"]
        out[mid] = {
            "summary": " ".join(c.get("summary", "") for c in chunks[:4]).strip(),
            "interest": best.get("interest", 3),
            "kind": max({c.get("kind", "other") for c in chunks}, key=lambda k: sum(c.get("kind") == k for c in chunks)),
            "occasion": occasions[0] if occasions else None,
            "activity": best.get("activity"),
            "feeling": max((c["feeling"] for c in chunks if "feeling" in c), default=None),
            "humour": max((c["humour"] for c in chunks if "humour" in c), default=None),
            "parts": chunks,
        }
        out[mid]["junk"] = out[mid]["kind"] in JUNK and out[mid]["interest"] <= 2 and mid not in known
    return out
