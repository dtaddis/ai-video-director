import json

import numpy as np
import pytest

from avd import db, director, edit, llm, pipeline, understand, voices

from test_film import film  # noqa: F401  (fixture)


# ---------------------------------------------------------------- talking to models

def test_reply_parsing():
    assert llm.parse_json('{"a": 1}') == {"a": 1}
    assert llm.parse_json('<think>hmm {"x": 0}</think>\nHere you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(llm.LLMError):
        llm.parse_json("no json here")


def test_pictures_only_go_to_this_computer(monkeypatch):
    settings = {"llm_url": "http://127.0.0.1:11434", "vision_model": "v", "planner_model": "p",
                "planner_url": "https://api.example.com/v1", "planner_api_key": "k"}
    vision, planner = llm.endpoint(settings, "vision"), llm.endpoint(settings, "planner")
    assert vision.is_local and vision.is_ollama and vision.allow_images
    assert not planner.is_local and not planner.is_ollama and not planner.allow_images and planner.api_key == "k"
    sent = []
    monkeypatch.setattr(llm, "_post", lambda url, body, key, timeout: sent.append((url, body, key)) or
                        {"choices": [{"message": {"content": '{"ok": true}'}}], "message": {"content": '{"ok": true}'}})
    with pytest.raises(llm.LLMError, match="Refusing to send pictures"):
        llm.chat(planner, "s", "u", images=[b"jpeg"])
    assert not sent  # refused before anything left the machine
    # Text to the planner uses the OpenAI-style API, with the key and a strict schema.
    assert llm.chat(planner, "s", "u", schema=llm.obj(ok={"type": "boolean"})) == {"ok": True}
    url, body, key = sent[-1]
    assert url == "https://api.example.com/v1/chat/completions" and key == "k"
    assert body["response_format"]["json_schema"]["strict"] is True and body["messages"][1]["content"] == "u"
    # A cloud address for vision is refused too, unless the project explicitly allows it.
    cloud = llm.endpoint({**settings, "llm_url": "https://api.example.com/v1"}, "vision")
    assert not cloud.allow_images
    assert llm.endpoint({**settings, "llm_url": "https://api.example.com/v1", "allow_cloud_vision": True}, "vision").allow_images
    # Pictures to Ollama on this computer go through its own API, with the context size set.
    llm.chat(vision, "s", "u", images=[b"jpeg"], schema=llm.obj(ok={"type": "boolean"}), num_ctx=4096)
    url, body, _ = sent[-1]
    assert url == "http://127.0.0.1:11434/api/chat" and body["options"]["num_ctx"] == 4096
    assert body["messages"][1]["images"] and body["format"]["required"] == ["ok"]


def test_a_model_that_only_thinks_is_reported_clearly(monkeypatch):
    monkeypatch.setattr(llm, "_post", lambda *a: {"message": {"content": "", "thinking": "hmm"}, "done_reason": "length"})
    with pytest.raises(llm.LLMError, match="ran out of room"):
        llm.chat(llm.Endpoint("http://127.0.0.1:11434", "thinker"), "s", "u")


# ---------------------------------------------------------------- describing clips

def fake_describe(ep, job):
    photo = job["schema"] is understand.PHOTO_SCHEMA
    junk = "DSC_40" in job.get("path", "")
    data = {"summary": "A child opens a present.", "occasion": "birthday", "interest": 4,
            "kind": ("family_photo" if photo else "family_moment")}
    if not photo:
        data.update(activity="opening presents", setting="living room", mood="excited", best_moment=2.0)
    return {"media_id": job["media_id"], "t0": job["t0"], "t1": job["t1"], "data": data}


def test_requests_carry_frames_names_and_speech(film):  # noqa: F811
    proj, con, first = film
    con.execute("UPDATE speech SET speaker = 'Robin' WHERE media_id = ?", (first,))
    con.execute("INSERT INTO people (id, name, n_faces, n_media) VALUES (1, 'Robin', 5, 1)")
    thumb_t = con.execute("SELECT t FROM thumbs WHERE media_id = ? ORDER BY t LIMIT 1", (first,)).fetchone()[0]
    con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, person_id) VALUES (?, ?, .4, .3, .2, .3, .9, 80, 1)", (first, thumb_t))
    con.commit()
    row = con.execute("SELECT * FROM media WHERE id = ?", (first,)).fetchone()
    jobs = understand.jobs_for(con, proj.root, row)
    assert len(jobs) == 1 and 1 <= len(jobs[0]["images"]) <= understand.FRAMES
    text = jobs[0]["text"]
    assert "Wednesday 01 July 2026" in text and "8 seconds long" in text
    assert '(Robin) "x"' in text and "names are written on the frames): Robin" in text
    plain = (proj.root / con.execute("SELECT path FROM thumbs WHERE media_id = ? ORDER BY t LIMIT 1", (first,)).fetchone()[0]).read_bytes()
    assert jobs[0]["images"][0] != plain  # the name has been drawn onto the frame
    photo = con.execute("SELECT * FROM media WHERE kind = 'photo' LIMIT 1").fetchone()
    pj = understand.jobs_for(con, proj.root, photo)
    assert len(pj) == 1 and len(pj[0]["images"]) == 1 and pj[0]["schema"] is understand.PHOTO_SCHEMA
    assert plain[8:12] == b"WEBP"  # preview frames are kept small as WebP...
    assert all(img[:3] == b"\xff\xd8\xff" for img in jobs[0]["images"] + pj[0]["images"])  # ...and the model is sent JPEG


def test_describe_stage_stores_and_resumes(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    monkeypatch.setattr(understand, "describe", fake_describe)
    result = pipeline.run_describe(proj, con)
    assert result == {"processed": 12, "failed": 0}
    assert pipeline.run_describe(proj, con)["processed"] == 0
    info = understand.for_media(con)
    assert len(info) == 12 and info[first]["interest"] == 4 and info[first]["junk"] is False
    assert pipeline.summary(con)["described"] == 12 and pipeline.summary(con)["describe_pending"] == 0
    # A screen recording or a forward is recognised as not the family's own footage.
    con.execute("UPDATE described SET data = ? WHERE media_id = ?", (json.dumps({"summary": "A meme.", "kind": "forwarded_or_meme", "interest": 1}), first))
    assert understand.for_media(con)[first]["junk"] is True


# ---------------------------------------------------------------- the director

def test_director_decides_what_the_film_is_about(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    monkeypatch.setattr(understand, "describe", fake_describe)
    pipeline.run_describe(proj, con)
    junk = con.execute("SELECT id FROM media WHERE path LIKE '%20260703%'").fetchone()[0]
    con.execute("UPDATE described SET data = ? WHERE media_id = ?", (json.dumps({"summary": "A meme.", "kind": "forwarded_or_meme", "interest": 1}), junk))
    con.commit()
    events = [r[0] for r in con.execute("SELECT id FROM events ORDER BY t0")]
    asked = []

    def fake_chat(ep, system, user, images=None, schema=None, **kw):
        asked.append(user)
        if schema is director.EVENT_SCHEMA:
            ids = [w.rstrip(":") for w in user.split() if w.startswith("m") and w[1:].isdigit()]
            first_day = "01 July" in user
            return {"title": "First birthday at home", "summary": "Presents are opened.", "category": "birthday", "importance": 4 if first_day or "04 July" in user else 2,
                    "ratings": [{"id": i, "rating": 5 if i == "m1" else 2} for i in ids]}
        # The year: only the first and last days matter.
        return {"story": "A year of birthdays.", "headline": [events[0], events[-1]], "leave_out": events[1:-1]}

    monkeypatch.setattr(llm, "chat", fake_chat)
    proj.settings["brief"] = "We are a family of four; birthdays matter most."
    result = director.direct(con, proj.root, proj.settings)
    # Three events are read; the fourth is only a meme and two photos, so it is not worth a question.
    assert result["events"] == 3 and result["failed"] == 0 and result["story"] == "A year of birthdays."
    assert "birthdays matter most" not in asked[0]  # the brief goes in the instructions, the event in the question
    assert "A child opens a present. (interest 4/5)" in asked[0] and 'speech 0:00-0:04: "Robin: x' not in asked[0]
    assert "A meme." not in "".join(asked)  # junk never reaches the director
    assert con.execute("SELECT COUNT(*) FROM moments_ai WHERE rating = 5").fetchone()[0] == 3  # one top pick per event it read

    n = len(asked)
    director.direct(con, proj.root, proj.settings)
    assert len(asked) == n + 1  # events are remembered; only the year is weighed again

    items = edit.build(con, proj.root, proj.settings)
    used_events = {c.event_id for c in items}
    assert {events[0], events[-1]} <= used_events and events[1] not in used_events  # a dull day it asked to leave out is gone
    titles = {json.loads(r[0])["title"] for r in con.execute("SELECT data FROM events_ai")}
    assert titles == {"Birthday at home"}  # "first" was not in the notes, so it is not in the title
    assert all(c.media_id != junk for c in items)
    assert sum(c.seconds for c in items) > 12


# ---------------------------------------------------------------- voices

def test_voices_are_grouped_and_named_from_who_is_on_screen(film):  # noqa: F811
    proj, con, first = film
    rng = np.random.default_rng(3)
    centres = rng.normal(size=(2, 256))
    con.execute("DELETE FROM speech")
    con.execute("INSERT INTO people (id, name, n_faces, n_media) VALUES (1, 'Robin', 9, 1)")
    for i in range(12):
        who = i % 2  # two voices take turns
        v = centres[who] + 0.3 * rng.normal(size=256)
        v = (v / np.linalg.norm(v)).astype(np.float32)
        con.execute("INSERT INTO speech (media_id, t0, t1, text, voice, voice_model) VALUES (?, ?, ?, 'x', ?, ?)",
                    (first, i * 10.0, i * 10.0 + 2.0, v.tobytes(), voices.PRINT_MODEL))
        if who == 0:  # Robin is on screen whenever the first voice speaks; nobody is when the second does
            con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, person_id) VALUES (?, ?, 0, 0, .1, .1, .9, 80, 1)", (first, i * 10.0 + 1.0))
    con.commit()
    assert voices.rebuild(con) == 2
    found = {r["name"]: r for r in con.execute("SELECT * FROM voices")}
    assert set(found) == {"Robin", None} and found["Robin"]["suggested"] == 1 and found["Robin"]["n_segments"] == 6
    assert con.execute("SELECT COUNT(*) FROM speech WHERE speaker = 'Robin'").fetchone()[0] == 6
    # Naming the voice behind the camera labels everything it says, and survives regrouping.
    voices.set_name(con, found[None]["id"], "Dad")
    assert con.execute("SELECT COUNT(*) FROM speech WHERE speaker = 'Dad'").fetchone()[0] == 6
    voices.rebuild(con)
    names = {r["name"]: r["suggested"] for r in con.execute("SELECT name, suggested FROM voices")}
    assert names == {"Robin": 1, "Dad": 0}


def _say(con, media_id, centre, n, start, rng, model, spread=1.2):
    """`n` lines in one voice. The spread is that of real short lines: about 0.4 alike."""
    ids = []
    for i in range(n):
        v = centre + spread * rng.normal(size=256)
        t = start + i * 10.0
        ids.append(con.execute("INSERT INTO speech (media_id, t0, t1, text, voice, voice_model) VALUES (?, ?, ?, 'x', ?, ?)",
                               (media_id, t, t + 1.5, (v / np.linalg.norm(v)).astype(np.float32).tobytes(), model)).lastrowid)
    return ids


def test_one_person_saying_most_of_it_does_not_hide_the_others(film):  # noqa: F811
    proj, con, first = film
    rng = np.random.default_rng(5)
    con.execute("DELETE FROM speech")
    lines = [_say(con, first, rng.normal(size=256), n, 1000.0 * k, rng, voices.PRINT_MODEL) for k, n in enumerate((21, 4, 4))]
    assert voices.rebuild(con) == 3
    heard = [{r[0] for r in con.execute(f"SELECT voice_id FROM speech WHERE id IN ({','.join(map(str, ids))})")} for ids in lines]
    assert heard == [{1}, {2}, {3}] or heard == [{1}, {3}, {2}]
    # A name outlives its lines being transcribed afresh.
    voices.set_name(con, 1, "Dad")
    ids = ",".join(map(str, lines[0]))
    con.execute(f"INSERT INTO speech (media_id, t0, t1, text, voice, voice_model) SELECT media_id, t0, t1, text, voice, voice_model FROM speech WHERE id IN ({ids})")
    con.execute(f"DELETE FROM speech WHERE id IN ({ids})")
    voices.rebuild(con)
    assert con.execute("SELECT COUNT(*) FROM speech WHERE speaker = 'Dad'").fetchone()[0] == 21


def test_prints_from_an_older_model_are_made_again_and_names_kept(film, monkeypatch):  # noqa: F811
    from avd import speech

    proj, con, first = film
    rng = np.random.default_rng(6)
    con.execute("DELETE FROM speech")
    away = con.execute("INSERT INTO media (path, kind, size, mtime, missing) SELECT path || '.away', kind, size, mtime, 1 FROM media WHERE id = ?", (first,)).lastrowid
    here = _say(con, first, rng.normal(size=256), 5, 0.0, rng, None)
    gone = _say(con, away, rng.normal(size=256), 5, 0.0, rng, None)
    for voice_id, name, ids in ((1, "Dad", here), (2, "Gran", gone)):
        con.execute("INSERT INTO voices (id, name, suggested, camera) VALUES (?, ?, 0, ?)", (voice_id, name, int(name == "Dad")))
        con.executemany("UPDATE speech SET voice_id = ?, speaker = ? WHERE id = ?", [(voice_id, name, i) for i in ids])
    centre = rng.normal(size=256)  # the new model hears Dad quite differently
    fresh = lambda part: (lambda v: (v / np.linalg.norm(v)).astype(np.float32))(centre + rng.normal(size=256))  # noqa: E731
    monkeypatch.setattr(voices, "voiceprint", fresh)
    monkeypatch.setattr(speech, "decode_audio", lambda path: np.zeros(16000 * 60, dtype=np.float32))
    who = lambda: {(r["name"], r["camera"], r["n"]) for r in con.execute(  # noqa: E731
        "SELECT v.name, v.camera, COUNT(*) AS n FROM voices v JOIN speech s ON s.voice_id = v.id AND s.speaker = v.name GROUP BY v.id")}
    assert voices.embed(con) == 5  # only those whose file is here
    assert voices.rebuild(con) == 2
    assert who() == {("Dad", 1, 5), ("Gran", 0, 5)}  # Gran's lines keep her name though they can't be heard again yet
    voices.rebuild(con)
    assert who() == {("Dad", 1, 5), ("Gran", 0, 5)}
    con.execute("UPDATE media SET missing = 0 WHERE id = ?", (away,))  # the drive is back
    centre = rng.normal(size=256)
    assert voices.embed(con) == 5 and voices.rebuild(con) == 2
    assert who() == {("Dad", 1, 5), ("Gran", 0, 5)}
    assert voices.embed(con) == 0  # and nothing is done twice


def test_the_director_is_told_the_mood_and_the_cast(film):  # noqa: F811
    proj, con, first = film
    for pid, (name, tier, hidden) in enumerate([("Mia", "star", 0), ("Anna", "costar", 0), ("Grandma", "character", 0),
                                                 ("Waiter", "extra", 0), ("Stranger", "star", 1), ("Neighbour", None, 0)], start=1):
        con.execute("INSERT INTO people (id, name, tier, hidden, n_faces, n_media) VALUES (?, ?, ?, ?, 5, 1)", (pid, name, tier, hidden))
    proj.settings.update(brief="Birthdays matter.", mood="Warm and nostalgic")
    text = director._brief(proj.settings, con)
    assert "Birthdays matter." in text and "Warm and nostalgic" in text
    assert "Stars (the film is about them): Mia." in text and "Co-stars: Anna." in text and "Supporting characters: Grandma." in text
    assert "Stranger" not in text and "Neighbour" not in text  # hidden people and unranked names are not cast
    assert director._brief({"brief": "", "mood": ""}) == ""


def test_the_voice_behind_the_camera_is_never_taken_for_someone_in_shot(film):  # noqa: F811
    proj, con, first = film
    rng = np.random.default_rng(4)
    centres = rng.normal(size=(2, 256))
    con.execute("DELETE FROM speech")
    con.execute("INSERT INTO people (id, name, n_faces, n_media) VALUES (1, 'Robin', 9, 1)")
    for i in range(12):
        who = i % 2  # Dad films and talks while Robin, the only one in shot, says nothing; a second voice off screen
        v = centres[who] + 0.3 * rng.normal(size=256)
        text = "Look at the paper!" if who == 0 else "Hello"
        con.execute("INSERT INTO speech (media_id, t0, t1, text, voice, voice_model) VALUES (?, ?, ?, ?, ?, ?)",
                    (first, i * 10.0, i * 10.0 + 2.0, text, (v / np.linalg.norm(v)).astype(np.float32).tobytes(), voices.PRINT_MODEL))
        if who == 0:
            con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, person_id) VALUES (?, ?, 0, 0, .1, .1, .9, 80, 1)", (first, i * 10.0 + 1.0))
    db.mark_done(con, first, "describe")
    con.commit()
    voices.rebuild(con)
    dad = lambda: con.execute("SELECT v.* FROM voices v JOIN speech s ON s.voice_id = v.id WHERE s.text = 'Look at the paper!' LIMIT 1").fetchone()  # noqa: E731
    v = dad()
    assert v["name"] == "Robin" and v["suggested"] == 1  # the old mistake: the one on screen gets the words
    voices.set_camera(con, v["id"], True)
    v = dad()
    assert v["name"] is None and v["camera"] == 1  # the guess is dropped
    assert not db.is_done(con, first, "describe")  # to be watched again with the right idea
    voices.set_name(con, v["id"], "Dad")
    voices.rebuild(con)
    v = dad()
    assert (v["name"], v["camera"], v["suggested"]) == ("Dad", 1, 0)  # remembered through regrouping

    media = con.execute("SELECT m.* FROM media m WHERE id = ?", (first,)).fetchone()
    text = understand.jobs_for(con, proj.root, media)[0]["text"]
    assert '(Dad, behind the camera) "Look at the paper!"' in text and "behind the camera" in text.split("Speech heard")[0]
    told = "\n".join(d.text for d in director.dossiers(con, proj.root))
    assert "Dad, behind the camera: Look at the paper!" in told  # the planner hears it the same way

    # Grandma filmed this one instead: Dad is in front of the camera, and her words are from behind it.
    voices.set_filmed_by(con, [first], "Grandma")
    s = voices.Speakers(con)
    assert s.label(first, v["id"], "Dad") == "Dad"
    assert s.label(first, None, "Grandma") == "Grandma, behind the camera"
    media = con.execute("SELECT m.* FROM media m WHERE id = ?", (first,)).fetchone()
    text = understand.jobs_for(con, proj.root, media)[0]["text"]
    assert "Filmed by Grandma" in text and '(Dad) "Look at the paper!"' in text
