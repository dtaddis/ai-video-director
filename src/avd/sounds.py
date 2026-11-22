"""Sounds other than speech, and when they happen: laughter, shrieks, cheering, gasps,
crying, paper tearing. An editor hears a reaction before seeing it, and these mark the
instants worth a close look. Everything runs on this computer.

The tagger is a small model trained on AudioSet's 527 everyday sounds. It listens to the
recording in overlapping slices of a second and a half, so a sound's start and end are
known to about half a second. Sudden jumps in loudness are found from the waveform itself."""
from __future__ import annotations

import numpy as np

RATE = 16000
WINDOW, HOP = 1.5, 0.5  # seconds listened to at once, and how far each slice moves on

# AudioSet's names for the sounds that matter to an editor, in plain words. Reactions are people
# responding to something; actions are the thing happening.
REACTIONS = {
    "Laughter": "laughter", "Baby laughter": "laughter", "Giggle": "laughter", "Snicker": "laughter",
    "Belly laugh": "laughter", "Chuckle, chortle": "laughter",
    "Screaming": "screaming", "Shout": "shouting", "Yell": "shouting", "Children shouting": "shouting",
    "Whoop": "whooping", "Cheering": "cheering", "Applause": "applause", "Clapping": "applause",
    "Gasp": "gasp", "Crying, sobbing": "crying", "Baby cry, infant cry": "crying", "Whimper": "crying", "Wail, moan": "crying",
    "Squeal": "squealing", "Singing": "singing", "Child singing": "singing", "Choir": "singing",
}
ACTIONS = {
    "Crumpling, crinkling": "paper crinkling", "Tearing": "tearing", "Splash, splatter": "splashing",
    "Fireworks": "fireworks", "Firecracker": "fireworks", "Jingle bell": "jingle bells",
    "Dog": "dog barking", "Bark": "dog barking", "Cat": "cat", "Meow": "cat",
    "Smash, crash": "crash", "Shatter": "smash", "Bouncing": "bouncing",
}
SUDDEN = "sudden loud sound"
REACTION_WORDS = set(REACTIONS.values())
THRESHOLD = 0.25  # how sure the tagger must be


def tagger(threads: int = 4):
    """The sound tagger, downloaded and unpacked the first time (about 48 MB)."""
    import sherpa_onnx

    from .models import model_dir

    folder = model_dir("sounds")
    model = next((p for p in folder.glob("*.onnx") if "int8" in p.name), None) or next(folder.glob("*.onnx"))
    config = sherpa_onnx.AudioTaggingConfig(
        model=sherpa_onnx.AudioTaggingModelConfig(ced=str(model), num_threads=threads, provider="cpu"),
        labels=str(folder / "class_labels_indices.csv"), top_k=12)
    return sherpa_onnx.AudioTagging(config)


def tag(model, audio: np.ndarray) -> list[tuple[float, float, str, float]]:
    """Every sound worth knowing about in a recording, as (start, end, label, confidence)."""
    wanted = {**REACTIONS, **ACTIONS}
    hits: dict[str, list[tuple[float, float]]] = {}
    n, step = int(WINDOW * RATE), int(HOP * RATE)
    if len(audio) < RATE // 2:
        return []
    starts = range(0, max(1, len(audio) - n + step), step)
    for s in starts:
        piece = audio[s:s + n]
        if len(piece) < RATE // 2 or float(np.abs(piece).max()) < 1e-3:
            continue  # silence
        stream = model.create_stream()
        stream.accept_waveform(RATE, piece)
        best: dict[str, float] = {}
        for e in model.compute(stream):
            label = wanted.get(e.name)
            if label and e.prob >= THRESHOLD:
                best[label] = max(best.get(label, 0.0), float(e.prob))
        for label, p in best.items():
            hits.setdefault(label, []).append((s / RATE, p))
    return runs(hits, len(audio) / RATE)


def runs(hits: dict[str, list[tuple[float, float]]], duration: float) -> list[tuple[float, float, str, float]]:
    """Slices that heard the same sound, one after another, become one stretch. The slices on
    either side that did not hear it pin it down: it began after the slice before had ended,
    and was over before the slice after began."""
    out = []
    for label, found in hits.items():
        found.sort()
        group: list[tuple[float, float]] = []
        for start, p in found + [(float("inf"), 0.0)]:
            if group and start - group[-1][0] > HOP + 1e-6:
                first, last = group[0][0], group[-1][0]
                t0 = first + WINDOW - HOP if first > 0 else 0.0
                t1 = last + HOP if last + HOP <= duration - 0.5 else duration
                if t1 - t0 < 0.3:  # heard by one slice alone: somewhere in its middle
                    t0, t1 = first + HOP, first + WINDOW - HOP
                out.append((round(t0, 2), round(min(duration, t1), 2), label, round(max(q for _, q in group), 3)))
                group = []
            group.append((start, p))
    return sorted(out)


def sudden(audio: np.ndarray, jump_db: float = 12.0, floor_db: float = -35.0) -> list[tuple[float, float, str, float]]:
    """Moments the sound jumps up: a shriek, a bang, a burst of laughter after quiet."""
    frame = RATE // 20  # 50 ms
    k = len(audio) // frame
    if k < 30:
        return []
    rms = np.sqrt(np.mean(audio[:k * frame].reshape(k, frame) ** 2, axis=1) + 1e-12)
    level = 20 * np.log10(rms)
    out: list[tuple[float, float, str, float]] = []
    last = -10.0
    for i in range(20, k):
        before = float(np.median(level[i - 20:i]))
        rise = float(level[i]) - before
        if rise >= jump_db and level[i] > floor_db and i * 0.05 - last >= 1.5:
            last = i * 0.05
            out.append((round(last, 2), round(last + 0.5, 2), SUDDEN, round(rise, 1)))
    return out


def for_media(con, media_id: int) -> list:
    return con.execute("SELECT t0, t1, label, score FROM sounds WHERE media_id = ? ORDER BY t0", (media_id,)).fetchall()


def heard(rows, t0: float, t1: float, sudden_too: bool = False) -> list[str]:
    """The sounds heard between t0 and t1, in plain words, as '12.5s laughter'."""
    return [f"{r['t0']:.1f}s {r['label']}" for r in rows if r["t1"] > t0 and r["t0"] < t1 and (sudden_too or r["label"] != SUDDEN)]
