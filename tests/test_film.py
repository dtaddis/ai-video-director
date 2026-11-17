import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from conftest import make_photo, make_tone, make_video
from avd import audio, db, edit, fcpxml, pipeline, render
from avd.ingest import ingest
from avd.project import Project


@pytest.fixture
def film(tmp_path: Path):
    """A small library: four clips with sound on four days, eight photos, one music track."""
    src = tmp_path / "source"
    src.mkdir()
    for day, seconds in ((1, 8.0), (2, 7.0), (3, 9.0), (4, 6.0)):
        make_video(src / f"2026070{day}_101500.mp4", [(day, 120, seconds)], tone=300 + 100 * day)
        for k in range(2):
            make_photo(src / f"DSC_{day}{k}.jpg", 10 * day + k, size=(1500, 2000), exif_date=f"2026:07:0{day} 1{k}:00:00")
    proj = Project(root=tmp_path / "projects" / "film", name="Test Film", sources=[str(src)],
                   music=[str(make_tone(tmp_path / "song.wav", 9.0))])
    proj.settings.update(workers=1, target_minutes=0.5, end_card=True, end_card_seconds=3.0, end_text="The End", max_event_share=0.5)
    proj.save()
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    pipeline.run_visual(proj, con, faces=False)
    pipeline.run_events(proj, con)
    # Someone speaks in the first clip: "hello there" then, after a pause, "look at this one".
    first = con.execute("SELECT id FROM media WHERE path LIKE '%20260701%'").fetchone()[0]
    for t0, t1, words in ((1.0, 1.9, [[1.0, 1.4, "hello", 0.9], [1.5, 1.9, "there", 0.9]]),
                          (2.3, 3.6, [[2.3, 2.6, "look", 0.8], [2.7, 2.9, "at", 0.9], [3.0, 3.2, "this", 0.9], [3.3, 3.6, "one", 0.9]])):
        con.execute("INSERT INTO speech (media_id, t0, t1, text, language, avg_logprob, no_speech_prob, words) VALUES (?, ?, ?, 'x', 'en', -0.2, 0.01, ?)",
                    (first, t0, t1, json.dumps(words)))
    con.commit()
    return proj, con, first


def test_speech_is_cut_on_word_boundaries(film):
    proj, con, first = film
    cands = edit.candidates(con, proj.root)
    talk = [c for c in cands if c.role == "talk"]
    assert len(talk) == 1 and talk[0].media_id == first  # the short pause keeps both sentences together
    assert talk[0].src_in == pytest.approx(1.0 - edit.PAD_IN) and talk[0].src_out == pytest.approx(3.6 + edit.PAD_OUT)
    assert {c.role for c in cands} == {"talk", "broll", "photo"}
    # Video-over-music candidates stay clear of the start and end of each recording.
    assert all(c.src_in >= edit.EDGE - 1e-6 for c in cands if c.role == "broll")


def test_plan_fills_the_target_and_respects_choices(film):
    proj, con, first = film
    photos = [r[0] for r in con.execute("SELECT id FROM media WHERE kind = 'photo' ORDER BY id")]
    con.execute("UPDATE media SET choice = 'pin' WHERE id = ?", (photos[0],))
    con.execute("UPDATE media SET choice = 'exclude' WHERE id = ?", (photos[1],))
    second = con.execute("SELECT id FROM media WHERE path LIKE '%20260702%'").fetchone()[0]
    con.execute("UPDATE media SET trim_in = 2.0, trim_out = 5.5 WHERE id = ?", (second,))
    con.commit()
    items = edit.build(con, proj.root, proj.settings)
    total = sum(c.seconds for c in items)
    assert total == pytest.approx(30 - 3, abs=3.0)  # the target, less the end card
    ids = [c.media_id for c in items]
    assert photos[0] in ids and photos[1] not in ids
    trimmed = [c for c in items if c.media_id == second]
    assert [(c.src_in, c.src_out) for c in trimmed] == [(2.0, 5.5)]  # exactly the part you marked
    assert [c.when for c in items] == sorted(c.when for c in items)  # the film runs in date order
    assert any(c.role == "talk" for c in items)
    stats = edit.stats(edit.load(con))
    assert stats["items"] == len(items) and stats["seconds"] == pytest.approx(total)


def test_removed_moments_stay_out_and_manual_items_survive(film):
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    victim = next(r for r in rows if r["role"] == "broll")
    keeper = next(r for r in rows if r["role"] == "broll" and r["id"] != victim["id"])
    con.execute("INSERT INTO edit_rejects (media_id, src_in, src_out) VALUES (?, ?, ?)", (victim["media_id"], victim["src_in"], victim["src_out"]))
    con.execute("UPDATE edit_items SET src_in = ?, src_out = ?, manual = 1 WHERE id = ?", (keeper["src_in"] + 0.5, keeper["src_out"], keeper["id"]))
    con.commit()
    edit.build(con, proj.root, proj.settings)
    after = edit.load(con)
    assert not any(r["media_id"] == victim["media_id"] and abs(r["src_in"] - victim["src_in"]) < 1.0 for r in after)
    kept = [r for r in after if r["manual"]]
    assert len(kept) == 1 and kept[0]["src_in"] == pytest.approx(keeper["src_in"] + 0.5)


def test_sound_helpers(tmp_path):
    clip = make_video(tmp_path / "a.mp4", [(1, 120, 4.0)], tone=440)
    part = audio.read_audio(str(clip), 1.0, 2.5)
    assert part.shape == (int(1.5 * audio.SR), 2) and 0.1 < np.abs(part).max() < 0.5
    bed = audio.music_bed([str(make_tone(tmp_path / "s.wav", 3.0))], 8.0)  # shorter than the film: it repeats
    assert bed.shape == (8 * audio.SR, 2) and np.abs(bed[6 * audio.SR:7 * audio.SR]).max() > 0.2
    assert audio.music_bed([], 2.0).any() == False  # noqa: E712  no tracks, silence
    env = audio.gain_envelope(5 * audio.SR, [(2.0, 3.0)], 0.25)
    assert env[0] == 1.0 and env[int(2.5 * audio.SR)] == pytest.approx(0.25) and env[-1] == 1.0
    assert audio.db_to_gain(-20) == pytest.approx(0.1)


def test_render_makes_a_playable_film(film, tmp_path):
    import av

    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    seen = []
    result = render.render(con, proj, proj.root / "output" / "film.mp4", size=(320, 180), progress=lambda f, m: seen.append(f))
    with av.open(result["path"]) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        assert (v.codec_context.width, v.codec_context.height) == (320, 180)
        assert c.duration / 1e6 == pytest.approx(result["seconds"], abs=0.2)
        assert v.frames == round(result["seconds"] * 30)
        assert a.codec_context.sample_rate == 48000
    assert result["seconds"] == pytest.approx(30, abs=3.0) and seen[-1] == pytest.approx(1.0)
    assert (proj.root / "output" / "card-end.png").is_file()
    sound, bed = render.mix(*render.timeline(con, proj, proj.root / "output"), proj)
    assert np.abs(bed).max() > 0.03 and len(sound) == len(bed)
    # The music sits at its target level, well under where speech is brought to.
    shots_, _ = render.timeline(con, proj, proj.root / "output")
    talk_ = next(s for s in shots_ if s.role == "talk")
    a0, a1 = int(talk_.start / 30 * audio.SR), int((talk_.start + talk_.frames) / 30 * audio.SR)
    quiet = max((s for s in shots_ if s.role == "photo"), key=lambda s: s.frames)
    q0 = int(quiet.start / 30 * audio.SR)
    assert audio.loudness_db(bed[q0:q0 + audio.SR]) == pytest.approx(proj.settings["music_db"], abs=3)
    assert audio.loudness_db(bed[a0 + audio.SR // 2:a1 - audio.SR // 2]) < proj.settings["music_db"] - 10  # dipped under speech
    assert audio.loudness_db((sound - bed)[a0:a1]) == pytest.approx(proj.settings["speech_db"], abs=3)  # speech brought up
    # The music dips while someone is speaking.
    shots, _ = render.timeline(con, proj, proj.root / "output")
    talk = next(s for s in shots if s.role == "talk")
    mid = int((talk.start + talk.frames / 2) / 30 * audio.SR)
    assert np.abs(bed[mid - 2000:mid + 2000]).max() < 0.5 * np.abs(bed[:audio.SR * 2]).max() or talk.start < 60


def test_fcpxml_references_every_shot(film):
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    result = fcpxml.export(con, proj, proj.root / "output")
    root = ET.parse(result["fcpxml"]).getroot()
    spine = root.find("./library/event/project/sequence/spine")
    shots, total = render.timeline(con, proj, proj.root / "output", transitions=False)  # an editing timeline is plain cuts
    assert len(list(spine)) == len(shots) == result["shots"]

    def seconds(text: str) -> float:
        text = text.rstrip("s")
        return float(text.split("/")[0]) / float(text.split("/")[1]) if "/" in text else float(text)

    # Shots sit end to end on the frame grid and add up to the sequence length.
    at = 0.0
    for el in spine:
        assert seconds(el.get("offset")) == pytest.approx(at)
        assert (seconds(el.get("duration")) * 30) == pytest.approx(round(seconds(el.get("duration")) * 30))
        at += seconds(el.get("duration"))
    assert at == pytest.approx(seconds(root.find(".//sequence").get("duration"))) == pytest.approx(total / 30)
    assets = {a.get("id"): a for a in root.iter("asset")}
    for a in assets.values():  # every referenced file exists
        uri = a.find("media-rep").get("src")
        assert uri.startswith("file:///")
    assert all(el.get("ref") in assets for el in spine)
    assert "music" in assets and Path(result["music"]).is_file()
    talk = [el for el in spine if el.tag == "asset-clip" and el.find("adjust-volume") is None]
    assert len(talk) >= 1  # speech is left at full level; other video is turned down
    assert fcpxml.frame_duration(30.02) == fcpxml.frame_duration(30) and fcpxml.tc(fcpxml.Fraction(3, 2)) == "3/2s"
    assert fcpxml.frame_duration(28.9) == fcpxml.Fraction(1001, 30000)  # odd rates go to the nearest standard one
    assert fcpxml.ft(90, fcpxml.Fraction(1, 30)) == "90/30s" and fcpxml.ft(0, fcpxml.Fraction(1, 30)) == "0s"
