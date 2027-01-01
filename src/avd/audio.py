"""Sound: reading audio from files, building the music bed, and the final mix."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000


def read_audio(path: str, t0: float = 0.0, t1: float | None = None, rate: int = SR) -> np.ndarray:
    """Stereo float32 audio, shape (n, 2), at 48 kHz unless told otherwise, for the given stretch of a file.
    Returns exactly round((t1 - t0) * rate) samples, padded with silence if the file is short."""
    import av

    chunks: list[np.ndarray] = []
    first = None
    with av.open(path) as c:
        if not c.streams.audio:
            return np.zeros((0 if t1 is None else int(round((t1 - t0) * rate)), 2), dtype=np.float32)
        stream = c.streams.audio[0]
        # Skip the picture: otherwise every video packet on the way is read off the drive too.
        for s in c.streams:
            if s.type != "audio":
                s.discard = av.stream.Discard.all
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=rate)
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
        return np.zeros((0 if t1 is None else int(round((t1 - t0) * rate)), 2), dtype=np.float32)
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    skip = int(round((t0 - (first or 0.0)) * rate))
    audio = audio[skip:] if skip > 0 else np.concatenate([np.zeros((-skip, 2), np.float32), audio])
    if t1 is None:
        return audio
    n = int(round((t1 - t0) * rate))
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


def level(audio: np.ndarray, target_db: float, max_boost_db: float = 20.0, max_cut_db: float = 15.0,
          ceiling_db: float = -2.0) -> np.ndarray:
    """Speech brought to a steady level all the way through, not only on average: a voice
    far from the phone is lifted, one right next to it or a shriek is brought down, and
    pauses are left alone so background hiss is not pumped up. The gain moves smoothly
    (down quickly, up slowly) so it is never heard working, and no peak is let past the ceiling."""
    if len(audio) < SR // 5:
        return audio * gain_to_reach(audio, target_db, max_boost_db, max_cut_db)
    hop = SR // 20  # 50 ms
    n = len(audio) // hop
    mono = np.abs(audio[: n * hop]).max(axis=1) if audio.ndim == 2 else np.abs(audio[: n * hop])
    power = ((audio[: n * hop] ** 2).mean(axis=1) if audio.ndim == 2 else audio[: n * hop] ** 2).reshape(n, hop).mean(axis=1)
    # Loudness over the last 0.4 s, so a word is judged whole rather than syllable by syllable.
    k = 8
    smooth = np.convolve(power, np.ones(k) / k, mode="same")
    block_db = 10 * np.log10(np.maximum(smooth, 1e-12))
    overall = target_db - loudness_db(audio)
    want = np.clip(target_db - block_db, -max_cut_db, max_boost_db)
    want = 0.2 * np.clip(overall, -max_cut_db, max_boost_db) + 0.8 * want  # most of the way, never flattened
    quiet = block_db < target_db - 30  # a pause or silence: hold the gain
    peak_db = 20 * np.log10(np.maximum(mono.reshape(n, hop).max(axis=1), 1e-9))
    gain = np.empty(n, dtype=np.float64)
    g = float(np.clip(overall, -max_cut_db, max_boost_db))
    down, up = 1 - np.exp(-1 / 2.0), 1 - np.exp(-1 / 16.0)  # about 0.1 s down, 0.8 s up
    for i in range(n):
        if not quiet[i]:
            g += (want[i] - g) * (down if want[i] < g else up)
        gain[i] = g
    # The ceiling: look ahead a little so a shriek is caught as it starts, not after.
    room = ceiling_db - peak_db
    ahead = np.minimum.reduce([np.roll(room, -s) for s in range(3)])
    ahead[-2:] = room[-2:]
    gain = np.minimum(gain, ahead)
    gain = np.minimum.reduce([gain, np.roll(gain, 1), np.roll(gain, -1)])  # no click where the limiter grabs
    centres = (np.arange(n) + 0.5) * hop
    per_sample = np.interp(np.arange(len(audio)), centres, gain)
    out = audio * (10 ** (per_sample / 20)).astype(np.float32)[:, None] if audio.ndim == 2 else audio * (10 ** (per_sample / 20)).astype(np.float32)
    return out.astype(np.float32)


def limit(audio: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """The last step of the mix: music and speech together never pass the ceiling. The gain
    dips a moment before a peak and comes back over a fifth of a second, so it is not heard."""
    hop = SR // 100  # 10 ms
    n = len(audio) // hop
    if n < 3:
        return np.clip(audio, -1.0, 1.0)
    ceiling = db_to_gain(ceiling_db)
    peak = np.abs(audio[: n * hop]).reshape(n, -1).max(axis=1)
    if len(audio) > n * hop:
        peak[-1] = max(peak[-1], float(np.abs(audio[n * hop:]).max()))
    want = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    ahead = np.minimum.reduce([np.roll(want, -s) for s in range(3)])
    ahead[-2:] = want[-2:]
    gain = np.empty(n)
    g = 1.0
    back = 1 - np.exp(-1 / 20.0)  # about 0.2 s to recover
    for i in range(n):
        g = ahead[i] if ahead[i] < g else g + (ahead[i] - g) * back
        gain[i] = g
    per_sample = np.interp(np.arange(len(audio)), (np.arange(n) + 0.5) * hop, gain).astype(np.float32)
    out = audio * (per_sample[:, None] if audio.ndim == 2 else per_sample)
    return np.clip(out, -ceiling, ceiling)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
