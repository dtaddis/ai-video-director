"""Sound: reading audio from files, building the music bed, and the final mix."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000


def read_audio(path: str, t0: float = 0.0, t1: float | None = None) -> np.ndarray:
    """Stereo float32 audio at 48 kHz, shape (n, 2), for the given stretch of a file.
    Returns exactly round((t1 - t0) * SR) samples, padded with silence if the file is short."""
    import av

    chunks: list[np.ndarray] = []
    first = None
    with av.open(path) as c:
        if not c.streams.audio:
            return np.zeros((0 if t1 is None else int(round((t1 - t0) * SR)), 2), dtype=np.float32)
        stream = c.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=SR)
        if t0 > 0.5:
            c.seek(int(max(0.0, t0 - 0.5) * 1e6))
        for packet in c.demux(stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            stop = False
            for frame in frames:
                when = frame.time if frame.time is not None else 0.0
                if t1 is not None and when > t1 + 0.1:
                    stop = True
                    break
                for r in resampler.resample(frame):
                    if first is None:
                        first = when
                    chunks.append(r.to_ndarray().reshape(-1, 2))
            if stop:
                break
    if not chunks:
        return np.zeros((0 if t1 is None else int(round((t1 - t0) * SR)), 2), dtype=np.float32)
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    skip = int(round((t0 - (first or 0.0)) * SR))
    audio = audio[skip:] if skip > 0 else np.concatenate([np.zeros((-skip, 2), np.float32), audio])
    if t1 is None:
        return audio
    n = int(round((t1 - t0) * SR))
    if len(audio) < n:
        audio = np.concatenate([audio, np.zeros((n - len(audio), 2), np.float32)])
    return audio[:n]


def music_bed(tracks: list[str], seconds: float, crossfade: float = 2.0) -> np.ndarray:
    """Your tracks played one after another, crossfaded, repeating if the film is longer
    than the music, cut to length. Shape (n, 2); silence if there are no tracks."""
    n = int(round(seconds * SR))
    bed = np.zeros((n, 2), dtype=np.float32)
    if not tracks or n == 0:
        return bed
    loaded = [a for a in (read_audio(t) for t in tracks) if len(a) > SR]
    if not loaded:
        return bed
    xf = min(int(crossfade * SR), min(len(a) for a in loaded) // 2)
    ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
    pos, i = 0, 0
    while True:
        track = loaded[i % len(loaded)].copy()
        if pos > 0:
            track[:xf] *= ramp  # fade in over the tail of the previous track
        track[-xf:] *= ramp[::-1]
        end = min(n, pos + len(track))
        bed[pos:end] += track[: end - pos]
        if end >= n:
            return bed
        pos = end - xf  # the next track starts under the fading tail of this one
        i += 1


def gain_envelope(n: int, quiet: list[tuple[float, float]], quiet_gain: float, ramp: float = 0.4) -> np.ndarray:
    """A gain curve that is 1 everywhere except the given stretches, where it eases down
    to `quiet_gain` and back. Used to dip the music under speech."""
    env = np.ones(n, dtype=np.float32)
    r = int(ramp * SR)
    for t0, t1 in quiet:
        a, b = max(0, int(t0 * SR) - r), min(n, int(t1 * SR) + r)
        if b <= a:
            continue
        shape = np.full(b - a, quiet_gain, dtype=np.float32)
        k = min(r, (b - a) // 2)
        if k > 0:
            shape[:k] = np.linspace(1.0, quiet_gain, k)
            shape[-k:] = np.linspace(quiet_gain, 1.0, k)
        env[a:b] = np.minimum(env[a:b], shape)
    return env


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


def fade_edges(audio: np.ndarray, head: float = 0.02, tail: float | None = None) -> np.ndarray:
    """Fades at both ends, in seconds: tiny by default so cuts do not click, longer where a
    shot fades or cross-fades."""
    for seconds, at_start in ((head, True), (head if tail is None else tail, False)):
        k = min(int(seconds * SR), len(audio) // 2)
        if k > 0:
            ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)[:, None]
            if at_start:
                audio[:k] *= ramp
            else:
                audio[-k:] *= ramp[::-1]
    return audio


def loudness_db(audio: np.ndarray) -> float:
    """How loud a stretch of sound is, in dB below full scale, judged on its louder half so
    that pauses and silences do not drag the figure down."""
    if len(audio) < SR // 10:
        return -120.0
    n = len(audio) // (SR // 10)
    blocks = np.sqrt((audio[: n * (SR // 10)].reshape(n, -1) ** 2).mean(axis=1))
    loud = np.sort(blocks)[n // 2:]
    return float(20 * np.log10(max(1e-6, float(np.sqrt((loud ** 2).mean())))))


def gain_to_reach(audio: np.ndarray, target_db: float, max_boost_db: float = 15.0, max_cut_db: float = 30.0) -> float:
    """The factor that brings this sound to the target loudness, within sensible limits."""
    change = float(np.clip(target_db - loudness_db(audio), -max_cut_db, max_boost_db))
    return db_to_gain(change)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
