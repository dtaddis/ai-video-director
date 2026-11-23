"""Speech transcription with word-level timing, so edits never cut through a sentence."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

_dll_dirs_added = False


def _nvidia_lib_dirs() -> list[Path]:
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return []
    sub = "bin" if sys.platform == "win32" else "lib"
    return [d for base in spec.submodule_search_locations for d in Path(base).glob(f"*/{sub}") if d.is_dir()]


def cuda_available() -> bool:
    """True when a CUDA device exists and the cuBLAS/cuDNN runtime actually loads.
    CTranslate2 aborts the whole process if those libraries are missing at
    inference time, so this is checked up front."""
    global _dll_dirs_added
    dirs = _nvidia_lib_dirs()
    if sys.platform == "win32" and not _dll_dirs_added:
        for d in dirs:
            os.add_dll_directory(str(d))
            os.environ["PATH"] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"
        _dll_dirs_added = True
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            return False
        names = ("cublas64_12.dll", "cudnn_ops64_9.dll") if sys.platform == "win32" else ("libcublas.so.12", "libcudnn_ops.so.9")
        for name in names:
            located = next((d / name for d in dirs if (d / name).exists()), None)
            ctypes.CDLL(str(located) if located else name)
        return True
    except Exception:
        return False


def load_model(name: str = "auto", device: str = "auto"):
    """Returns (model, description). 'auto' picks the best model the hardware can run quickly."""
    from faster_whisper import WhisperModel

    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    if name == "auto":
        name = "large-v3-turbo" if device == "cuda" else "small"
    compute = "float16" if device == "cuda" else "int8"
    return WhisperModel(name, device=device, compute_type=compute), f"{name} on {device}"


def decode_audio(path: str, rate: int = 16000):
    """The file's first audio track as mono float32 at 16 kHz (what Whisper expects)."""
    import av
    import numpy as np

    chunks = []
    with av.open(path) as c:
        if not c.streams.audio:
            return np.zeros(0, dtype=np.float32)
        # Tell the reader to skip the picture: without this it still reads every video packet
        # off the drive, which on a big 4K file is most of the time.
        for s in c.streams:
            if s.type != "audio":
                s.discard = av.stream.Discard.all
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for packet in c.demux(c.streams.audio[0]):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue  # a damaged packet; keep what can be read
            for frame in frames:
                chunks.extend(r.to_ndarray().reshape(-1) for r in resampler.resample(frame))
        chunks.extend(r.to_ndarray().reshape(-1) for r in resampler.resample(None))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(model, path: str, language: str | None = None, audio=None) -> list[dict]:
    """Speech segments for one file, each with its words and their timings. Pass `audio`
    (mono float32 at 16 kHz) if the file has already been decoded."""
    if audio is None:
        audio = decode_audio(path)
    if len(audio) < 1600:  # under a tenth of a second: nothing to hear
        return []
    segments, info = model.transcribe(
        audio, language=language, word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
    )
    out = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        words = [[round(w.start, 3), round(w.end, 3), w.word.strip(), round(w.probability, 3)] for w in (s.words or [])]
        out.append({
            "t0": s.start, "t1": s.end, "text": text, "language": info.language,
            "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob, "words": words,
        })
    return out
