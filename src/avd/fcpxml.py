"""Export the edit as FCPXML, which DaVinci Resolve (and Final Cut Pro) can open as a
timeline: every shot is a reference to your original file with its in and out points,
so everything stays editable.

Where a separate recording is clearer than the camera, it is laid beneath its shot, in step, with
the camera's own sound turned right down above it. Flat "Log" footage is left flat, to grade there.

The music goes in as one finished track with the dips under speech already made.
That is the one thing baked in: if you move speech around in Resolve, the dips stay
where they were. The untouched tracks are still your own files to swap back in."""
from __future__ import annotations

import sqlite3
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

from . import audio, recorder
from .project import Project, slugify
from .render import Shot, mix, output_size, timeline

STANDARD_RATES = [(23.976, Fraction(1001, 24000)), (24, Fraction(1, 24)), (25, Fraction(1, 25)), (29.97, Fraction(1001, 30000)),
                  (30, Fraction(1, 30)), (50, Fraction(1, 50)), (59.94, Fraction(1001, 60000)), (60, Fraction(1, 60)),
                  (119.88, Fraction(1001, 120000)), (120, Fraction(1, 120))]


def frame_duration(fps: float | None) -> Fraction:
    """The duration of one frame. Phones and messaging apps record at uneven rates
    (28.9, 29.1...), which editing software does not accept, so every source is
    declared at the nearest standard rate."""
    if not fps:
        return Fraction(1, 30)
    return min(STANDARD_RATES, key=lambda rd: abs(fps - rd[0]) / rd[0])[1]


def tc(value: Fraction) -> str:
    return "0s" if value == 0 else (f"{value.numerator}s" if value.denominator == 1 else f"{value.numerator}/{value.denominator}s")


def ft(frames: int, frame: Fraction) -> str:
    """A whole number of frames as a time, written over the frame rate's own
    denominator (90/30s, not 3s) so it is unmistakably on a frame boundary."""
    return "0s" if frames == 0 else f"{frames * frame.numerator}/{frame.denominator}s"


def export(con: sqlite3.Connection, proj: Project, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int(proj.settings["frame_rate"])
    width, height = output_size(proj.settings)
    # Shots go in end to end with plain cuts; fades and cross-fades are left for you to add in the editor.
    shots, total = timeline(con, proj, out_dir, (width, height), transitions=False)
    if not shots:
        raise ValueError("There is no edit yet. Build one first.")
    recorder.settle(shots, fps, print)
    formats_of = {r["path"]: r for r in con.execute("SELECT path, duration, rate, channels FROM recordings")}
    frame = Fraction(1, fps)
    slug = slugify(proj.name)

    music_path = None
    if proj.music:
        _, bed = mix(shots, total, proj)
        music_path = out_dir / f"{slug}-music.wav"
        audio.write_wav(music_path, bed)

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(resources, "format", id="r1", name=f"FFVideoFormat{width}x{height}p{fps}", frameDuration=tc(frame),
                  width=str(width), height=str(height))
    formats: dict[tuple, str] = {}
    assets: dict[str, tuple[str, str, Fraction]] = {}  # path -> (asset id, format id, source frame duration)

    def format_for(s: Shot) -> tuple[str, Fraction]:
        still = s.kind != "video"
        key = (s.width, s.height, None if still else frame_duration(s.fps))
        if key not in formats:
            fid = f"r{len(formats) + 2}"
            attrs = {"id": fid, "width": str(s.width or width), "height": str(s.height or height)}
            if still:
                attrs["name"] = "FFVideoFormatRateUndefined"
            else:
                attrs["frameDuration"] = tc(key[2])
            ET.SubElement(resources, "format", **attrs)
            formats[key] = fid
        return formats[key], (frame if still else key[2])

    def asset_for(s: Shot) -> tuple[str, str, Fraction]:
        if s.path not in assets:
            fid, source_frame = format_for(s)
            aid = f"a{len(assets) + 1}"
            attrs = {"id": aid, "name": Path(s.path).name, "start": "0s", "hasVideo": "1", "format": fid, "videoSources": "1"}
            if s.kind == "video":
                frames_in_source = round((s.media_duration or 0) / float(source_frame))
                attrs["duration"] = ft(frames_in_source, source_frame)
                if s.has_audio:
                    attrs.update(hasAudio="1", audioSources="1", audioChannels="2", audioRate="48000")
            else:
                attrs["duration"] = "0s"
            asset = ET.SubElement(resources, "asset", **attrs)
            ET.SubElement(asset, "media-rep", kind="original-media", src=Path(s.path).resolve().as_uri())
            assets[s.path] = (aid, fid, source_frame)
        return assets[s.path]

    recorded: dict[str, str] = {}  # separate recordings -> asset id
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=proj.name)
    project = ET.SubElement(event, "project", name=proj.name)
    sequence = ET.SubElement(project, "sequence", format="r1", duration=ft(total, frame), tcStart="0s", tcFormat="NDF",
                             audioLayout="stereo", audioRate="48k")
    spine = ET.SubElement(sequence, "spine")
    broll_db = f"{float(proj.settings['broll_gain_db']):g}dB"

    for i, s in enumerate(shots):
        aid, fid, source_frame = asset_for(s)
        offset, duration = ft(s.start, frame), ft(s.frames, frame)
        if s.kind == "video":
            start_frames = round(s.src_in / float(source_frame))  # on a source frame boundary
            start = ft(start_frames, source_frame)
            clip = ET.SubElement(spine, "asset-clip", ref=aid, offset=offset, name=Path(s.path).name, start=start,
                                 duration=duration, format=fid, tcFormat="NDF")
            if s.has_audio and (s.recording or s.heard in ("mixed", "muted")):  # speech and shots heard alone stay at full level
                ET.SubElement(clip, "adjust-volume", amount=broll_db if s.heard == "mixed" and not s.recording else "-96dB")
            clip_start = start
        else:
            clip = ET.SubElement(spine, "video", ref=aid, offset=offset, name=Path(s.path).name, start="0s", duration=duration)
            clip_start = "0s"
        if s.recording:  # its clearer sound, on a lane of its own beneath
            if s.recording not in recorded:
                about = formats_of[s.recording]
                recorded[s.recording] = f"s{len(recorded) + 1}"
                asset = ET.SubElement(resources, "asset", id=recorded[s.recording], name=Path(s.recording).name, start="0s",
                                      duration=ft(int(about["duration"] * audio.SR), Fraction(1, audio.SR)), hasAudio="1", audioSources="1",
                                      audioChannels=str(about["channels"] or 2), audioRate=str(about["rate"] or audio.SR))
                ET.SubElement(asset, "media-rep", kind="original-media", src=Path(s.recording).resolve().as_uri())
            sound = ET.SubElement(clip, "asset-clip", ref=recorded[s.recording], lane="-2", offset=clip_start, name=Path(s.recording).name,
                                  start=ft(max(0, round(s.rec_in * audio.SR)), Fraction(1, audio.SR)), duration=duration, audioRole="dialogue")
            if s.heard == "mixed":
                ET.SubElement(sound, "adjust-volume", amount=broll_db)
        # Cutaways sit above the shot (lane 1), pictures only, while its sound carries on beneath.
        for cv in s.covers:
            c = Shot(cv["kind"], "broll", cv["path"], cv["src_in"], cv["frames"], 0, False, cv["fps"], cv["media_id"],
                     cv["width"], cv["height"], cv["media_duration"])
            caid, cfid, cframe = asset_for(c)
            at = Fraction(clip_start[:-1]) if clip_start != "0s" else Fraction(0)
            at += cv["at"] * frame
            if c.kind == "video":
                cstart = ft(round(cv["src_in"] / float(cframe)), cframe)
                over = ET.SubElement(clip, "asset-clip", ref=caid, lane="1", offset=tc(at), name=Path(c.path).name, start=cstart,
                                     duration=ft(cv["frames"], frame), format=cfid, tcFormat="NDF")
                ET.SubElement(over, "adjust-volume", amount="-96dB")
            else:
                ET.SubElement(clip, "video", ref=caid, lane="1", offset=tc(at), name=Path(c.path).name, start="0s",
                              duration=ft(cv["frames"], frame))
        if i == 0 and music_path is not None:
            # The music is attached beneath the first shot and runs under the whole film.
            ET.SubElement(resources, "asset", id="music", name=music_path.name, start="0s", duration=ft(total, frame),
                          hasAudio="1", audioSources="1", audioChannels="2", audioRate="48000").append(
                ET.Element("media-rep", kind="original-media", src=music_path.resolve().as_uri()))
            ET.SubElement(clip, "asset-clip", ref="music", lane="-1", offset=clip_start, name="Music", start="0s",
                          duration=ft(total, frame), audioRole="music")

    ET.indent(root)
    path = out_dir / f"{slug}.fcpxml"
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return {"fcpxml": str(path), "music": str(music_path) if music_path else None, "shots": len(shots), "seconds": total / fps}
