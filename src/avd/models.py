"""Small model files fetched once from their official source and cached locally.
The download request carries no information about you or your footage."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    # name: (filename, url, sha256)
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    # Saved under a name of its own: the same URL used to serve a version that never levelled its
    # input, and a copy of that one may already be in the cache.
    "voice": (
        "wespeaker_en_voxceleb_resnet34_cmn.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx",
        "6928c40c3b5c695352998c261cb6f2250c4e52a991e324c0f63c2e10fe7c31f8",
    ),
    # Tells laughter, shrieks, cheering, crying, paper tearing and 500 other sounds apart (AudioSet's classes).
    "sounds": (
        "sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2",
        "bec8bfa0af2c20ec3a9e7c6dd6c92d0fb6e96d6b25370ebe7a48e7283a60a02c",
    ),
    "sface": (
        "face_recognition_sface_2021dec.onnx",
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def cache_dir() -> Path:
    base = os.environ.get("AVD_CACHE")
    return Path(base) if base else Path.home() / ".cache" / "avd"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_path(name: str) -> Path:
    """Path to a model file, downloading and verifying it on first use."""
    filename, url, expected = MODELS[name]
    path = cache_dir() / "models" / filename
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "avd"})
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    digest = _sha256(tmp)
    if expected and digest != expected:
        tmp.unlink()
        raise RuntimeError(f"{filename}: checksum mismatch (got {digest}); refusing to use it")
    tmp.replace(path)
    return path


def model_dir(name: str) -> Path:
    """A model that comes as an archive of several files: downloaded, checked and unpacked once."""
    import tarfile

    archive = model_path(name)
    folder = archive.parent / archive.name.split(".tar")[0]
    if not (folder / ".unpacked").exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            for m in tar.getmembers():
                if not m.isfile():
                    continue
                src = tar.extractfile(m)
                if src is None:
                    continue
                # Unpacked flat, by file name alone: no path inside the archive is trusted.
                with src, open(folder / Path(m.name).name, "wb") as out:
                    out.write(src.read())
        (folder / ".unpacked").write_text("ok", encoding="utf-8")
    return folder


def ensure_models(names: tuple[str, ...] = ("yunet", "sface")) -> None:
    for name in names:
        model_path(name)
