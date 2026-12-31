"""Who is talking. Every stretch of speech gets a voice-print; voice-prints that
sound alike are grouped; and a group is given a name when one named person is
reliably on screen while that voice speaks. You can correct or add names.

This is approximate. Short phrases, children's voices and people talking over
each other all blur the groups, and the person holding the camera is heard but
never seen, so their voice needs naming by hand."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import people
from .models import MODELS

MIN_SECONDS = 0.7  # shorter than this, a voice-print is noise
MATCH = 0.25  # average similarity between two groups of stretches for them to be one voice
JOIN = 0.35  # similarity to a voice's centre for a stretch left over to be counted as that voice
MAX_FOUNDING = 6000  # grouping compares every stretch with every other: past this many, the longest found the groups
MIN_GROUP = 4
PRINT_MODEL = MODELS["voice"][2][:12]  # stored with each voice-print; one from another model is made again
SUGGEST_VOTES, SUGGEST_SHARE = 3, 0.6
_extractor = None


def _get_extractor():
    global _extractor
    if _extractor is None:
        import sherpa_onnx

        from .models import model_path

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path("voice")), num_threads=4, provider="cpu")
        _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    return _extractor


def voiceprint(samples: np.ndarray) -> np.ndarray:
    """The voice-print of mono 16 kHz audio, as a unit vector."""
    ex = _get_extractor()
    stream = ex.create_stream()
    stream.accept_waveform(sample_rate=16000, waveform=np.ascontiguousarray(samples, dtype=np.float32))
    stream.input_finished()
    v = np.array(ex.compute(stream), dtype=np.float32)
    return v / max(1e-9, float(np.linalg.norm(v)))


def embed(con: sqlite3.Connection, track: Callable[[Iterable, int, str], Iterable] = lambda items, n, d: items) -> int:
    """Give every stretch of speech that lacks one a voice-print, and replace those an older
    model made. Returns how many were made."""
    from .speech import decode_audio

    files = con.execute(
        "SELECT DISTINCT m.id, m.path FROM speech s JOIN media m ON m.id = s.media_id "
        "WHERE (s.voice IS NULL OR s.voice_model IS NOT ?) AND s.t1 - s.t0 >= ? AND m.missing = 0 ORDER BY m.id",
        (PRINT_MODEL, MIN_SECONDS)).fetchall()
    made = 0
    for f in track(files, len(files), "Listening to voices"):
        try:
            audio = decode_audio(f["path"])
        except Exception:
            continue
        for s in con.execute("SELECT id, t0, t1 FROM speech WHERE media_id = ? AND (voice IS NULL OR voice_model IS NOT ?) AND t1 - t0 >= ?",
                             (f["id"], PRINT_MODEL, MIN_SECONDS)).fetchall():
            part = audio[int(s["t0"] * 16000): int(s["t1"] * 16000)]
            if len(part) < MIN_SECONDS * 16000:
                continue
            con.execute("UPDATE speech SET voice = ?, voice_model = ? WHERE id = ?", (voiceprint(part).tobytes(), PRINT_MODEL, s["id"]))
            made += 1
        con.commit()
    return made


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _group(emb: np.ndarray, length: np.ndarray, match: float) -> np.ndarray:
    """A voice number per voice-print, -1 for those too unlike any voice heard often enough."""
    labels = np.full(len(emb), -1)
    founding = np.sort(np.argsort(-length, kind="stable")[:MAX_FOUNDING])
    # Joining the most alike first, by the average over whole groups, keeps one person's shouting
    # and mumbling together without letting a single lucky likeness run two people into one.
    n = len(founding)
    found = np.array(people.cluster_tracks(emb[founding], np.minimum(length[founding], 6.0), [set()] * n, [None] * n, match))
    voices = [lab for lab in np.unique(found) if np.sum(found == lab) >= MIN_GROUP]
    if not voices:
        return labels
    for lab in voices:
        labels[founding[found == lab]] = lab
    sims = emb @ _unit(np.array([emb[labels == lab].sum(axis=0) for lab in voices])).T
    nearest = np.argmax(sims, axis=1)
    join = (labels < 0) & (sims[np.arange(len(emb)), nearest] >= JOIN)
    labels[join] = np.array(voices)[nearest[join]]
    return labels


def _told(con: sqlite3.Connection) -> list[dict]:
    """What you said about voices before: their names, and which is the person filming. Each is
    known again by how its lines sound now, as its stored centre may be from an older model."""
    told = []
    for v in con.execute("SELECT * FROM voices WHERE (name IS NOT NULL AND suggested = 0) OR camera = 1").fetchall():
        prints = [np.frombuffer(r["voice"], dtype=np.float32) for r in
                  con.execute("SELECT voice FROM speech WHERE voice_id = ? AND voice_model = ? AND voice IS NOT NULL", (v["id"], PRINT_MODEL))]
        # Lines whose prints are still an older model's: their files are away, on a drive not plugged in.
        away = [r["id"] for r in con.execute("SELECT id FROM speech WHERE voice_id = ? AND voice IS NOT NULL AND voice_model IS NOT ?",
                                             (v["id"], PRINT_MODEL))]
        centre = _unit(np.sum(prints, axis=0)) if prints else None
        if centre is None and not away and v["centroid"]:  # all its lines have been transcribed afresh
            centre = np.frombuffer(v["centroid"], dtype=np.float32)
        told.append(dict(v, name=None if v["suggested"] else v["name"], centre=centre, away=away, now=None))
    return told


def rebuild(con: sqlite3.Connection, match: float = MATCH) -> int:
    """Group voice-prints into voices, keep the names you gave, suggest names for the
    rest from who is on screen, and write each stretch of speech's speaker."""
    rows = con.execute("SELECT id, media_id, t0, t1, voice FROM speech WHERE voice IS NOT NULL AND voice_model = ?", (PRINT_MODEL,)).fetchall()
    told = _told(con)
    named = [v for v in told if v["centre"] is not None]
    con.execute("DELETE FROM voices")
    con.execute("UPDATE speech SET voice_id = NULL, speaker = NULL")
    emb = np.array([np.frombuffer(r["voice"], dtype=np.float32) for r in rows]).reshape(len(rows), -1)
    length = np.array([r["t1"] - r["t0"] for r in rows])
    labels = _group(emb, length, match) if rows else np.zeros(0, dtype=int)

    # Who is visible, by face, while each stretch of speech is heard.
    on_screen: dict[int, list[tuple[float, str]]] = {}
    for f in con.execute("SELECT f.media_id, f.t, p.name FROM faces f JOIN people p ON p.id = f.person_id WHERE p.name IS NOT NULL AND NOT p.hidden"):
        on_screen.setdefault(f["media_id"], []).append((f["t"], f["name"]))

    order = sorted(np.unique(labels[labels >= 0]), key=lambda lab: -int(np.sum(labels == lab)))
    count = 0
    for lab in order:
        idx = np.flatnonzero(labels == lab)
        if len(idx) < MIN_GROUP:
            continue
        count += 1
        centroid = emb[idx].sum(axis=0)
        centroid /= max(1e-9, float(np.linalg.norm(centroid)))
        name, suggested, camera = None, 0, 0
        if named:
            sims = [float(centroid @ v["centre"]) for v in named]
            if max(sims) >= 0.6:
                same = named[int(np.argmax(sims))]
                name, camera = same["name"], int(same["camera"] or 0)
                same["now"] = same["now"] or count
        # Never guess the camera person's name from who is on screen: they are the one not in it.
        if name is None and not camera:
            votes: dict[str, int] = {}
            for i in idx:
                r = rows[int(i)]
                seen = {n for t, n in on_screen.get(r["media_id"], []) if r["t0"] - 1.0 <= t <= r["t1"] + 1.0}
                if len(seen) == 1:  # only one known person in shot: probably them talking
                    votes[next(iter(seen))] = votes.get(next(iter(seen)), 0) + 1
            if votes:
                best = max(votes, key=votes.get)
                if votes[best] >= SUGGEST_VOTES and votes[best] / sum(votes.values()) >= SUGGEST_SHARE:
                    name, suggested = best, 1
        # The example to play back: a longish stretch close to the middle of the group.
        sample = rows[int(idx[np.argmax((emb[idx] @ centroid) * np.minimum(length[idx], 4.0))])]["id"]
        con.execute("INSERT INTO voices (id, name, suggested, camera, n_segments, centroid, sample_speech) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (count, name, suggested, camera, len(idx), centroid.astype(np.float32).tobytes(), sample))
        con.executemany("UPDATE speech SET voice_id = ?, speaker = ? WHERE id = ?", [(count, name, rows[int(i)]["id"]) for i in idx])
    # Lines that can't be listened to again yet keep what you said about them until they can.
    for v in told:
        if not v["away"]:
            continue
        if v["now"] is None:
            count += 1
            v["now"] = count
            con.execute("INSERT INTO voices (id, name, suggested, camera, n_segments, sample_speech) VALUES (?, ?, 0, ?, ?, ?)",
                        (count, v["name"], int(v["camera"] or 0), len(v["away"]), v["away"][0]))
        con.executemany("UPDATE speech SET voice_id = ?, speaker = ? WHERE id = ?", [(v["now"], v["name"], i) for i in v["away"]])
    con.commit()
    return count


def set_name(con: sqlite3.Connection, voice_id: int, name: str | None) -> None:
    name = (name or "").strip() or None
    con.execute("UPDATE voices SET name = ?, suggested = 0 WHERE id = ?", (name, voice_id))
    con.execute("UPDATE speech SET speaker = ? WHERE voice_id = ?", (name, voice_id))
    _watch_again(con, "SELECT DISTINCT media_id FROM speech WHERE voice_id = ?", (voice_id,))
    con.commit()


def set_camera(con: sqlite3.Connection, voice_id: int, camera: bool) -> None:
    """Mark a voice as the person filming (or not). A name that was only a guess from who was
    on screen is dropped: for the person filming, that guess is someone else."""
    con.execute("UPDATE voices SET camera = ? WHERE id = ?", (int(camera), voice_id))
    if camera:
        con.execute("UPDATE voices SET name = NULL, suggested = 0 WHERE id = ? AND suggested = 1", (voice_id,))
        con.execute("UPDATE speech SET speaker = (SELECT name FROM voices WHERE id = ?) WHERE voice_id = ?", (voice_id, voice_id))
    _watch_again(con, "SELECT DISTINCT media_id FROM speech WHERE voice_id = ?", (voice_id,))
    con.commit()


def set_filmed_by(con: sqlite3.Connection, media_ids: list[int], name: str | None) -> None:
    """Who held the camera for these clips, when it was not the usual person (None: the usual one)."""
    name = (name or "").strip() or None
    con.executemany("UPDATE media SET filmed_by = ? WHERE id = ?", [(name, m) for m in media_ids])
    _watch_again(con, f"SELECT id FROM media WHERE id IN ({','.join('?' * len(media_ids))})", tuple(media_ids))
    con.commit()


def _watch_again(con: sqlite3.Connection, sql: str, args: tuple) -> None:
    """The vision model read these clips with the old idea of who was talking: have it watch
    them again next time (its old notes are kept until then)."""
    ids = [r[0] for r in con.execute(sql, args)]
    con.executemany("DELETE FROM done WHERE media_id = ? AND stage = 'describe'", [(m,) for m in ids])


class Speakers:
    """Who said each line, as the models are told it. Lines from behind the camera say so, so
    the person filming is never taken for someone in the picture."""

    def __init__(self, con: sqlite3.Connection):
        self.camera = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM voices WHERE camera = 1")}
        self.filmed_by = {r["id"]: r["filmed_by"] for r in con.execute("SELECT id, filmed_by FROM media WHERE filmed_by IS NOT NULL")}

    def behind(self, media_id: int, voice_id: int | None, speaker: str | None) -> bool:
        """Was this line said by whoever was filming?"""
        holder = self.filmed_by.get(media_id)
        if holder:  # someone else filmed this one: only their own words come from behind the camera
            return bool(speaker) and speaker.casefold() == holder.casefold()
        return voice_id in self.camera

    def label(self, media_id: int, voice_id: int | None, speaker: str | None) -> str | None:
        """'Ann', 'Ann, behind the camera', 'the person filming, behind the camera', or None."""
        if self.behind(media_id, voice_id, speaker):
            who = speaker or self.filmed_by.get(media_id) or self.camera.get(voice_id) or "the person filming"
            return f"{who}, behind the camera"
        return speaker


BEHIND_RULE = ("A speaker marked 'behind the camera' is the person filming: heard but not in the picture. "
               "Never describe them as one of the people seen, and never take their words as said by someone in shot.")
