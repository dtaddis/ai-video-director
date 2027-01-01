"""A story cut piece by piece by the model: a timed log in, an exact cut out, and junk kept out of it."""
import json
import math

import pytest
from fastapi.testclient import TestClient

from avd import cutting, edit, eyes, llm, revise, script
from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)


def word_list(*timed):
    return json.dumps([[a, b, w, 0.9] for a, b, w in timed])


@pytest.fixture
def story(film):  # noqa: F811
    """Two takes: the first opens with the person filming calling "Action!"."""
    proj, con, first = film
    second = con.execute("SELECT id FROM media WHERE kind = 'video' AND id != ? ORDER BY id", (first,)).fetchone()[0]
    con.execute("DELETE FROM speech")
    for mid, t0, t1, text, who, words in (
            (first, 0.2, 4.0, "Action! What's that?", None, word_list((0.2, 0.7, "Action!"), (1.5, 2.0, "What's"), (2.0, 2.6, "that?"))),
            (first, 4.5, 6.0, "Try that again.", "Sam", word_list((4.5, 4.9, "Try"), (4.9, 5.4, "that"), (5.4, 6.0, "again."))),
            (second, 1.0, 3.0, "Take me home!", "Ann", word_list((1.0, 1.5, "Take"), (1.5, 2.0, "me"), (2.0, 3.0, "home!")))):
        con.execute("INSERT INTO speech (media_id, t0, t1, text, language, avg_logprob, no_speech_prob, words, speaker) VALUES (?, ?, ?, ?, 'en', -0.2, 0.01, ?, ?)",
                    (mid, t0, t1, text, words, who))
    con.execute("INSERT INTO people (id, name) VALUES (1, 'Ann')")
    con.execute("INSERT INTO faces (media_id, person_id, t) VALUES (?, 1, 1.0)", (second,))
    con.commit()
    proj.settings.update(telling="story", target_minutes=0.08, start_card=False, end_card=False)
    proj.save()
    return proj, con, first, second


def piece(clip, start, end, sound="own", **more):
    return {"clip": f"v{clip}", "start": start, "end": end, "sound": sound, "cutaways": [], "title": "A piece", "why": "It moves the story on.",
            "chapter": "", **more}


def editor(cuts, asked, kinds=()):
    """Stands in for the planning model: `cuts` is what it answers each time it is asked for the film."""
    left = list(cuts)

    def chat(ep, system, user, images=None, schema=None, **kw):
        if images:
            return "She stands still."  # the vision model, looking at frames
        asked.append((system, user, images))
        if schema is cutting.LINES_SCHEMA:
            return {"lines": [{"line": n, "says": "", "thinking": "", "kind": k} for n, k in kinds]}
        assert schema is cutting.CUT_SCHEMA
        return {"approach": "Built it from the best take.", "outline": "Someone sees something.", "cuts": left.pop(0) if len(left) > 1 else left[0]}
    return chat


def test_the_film_is_exactly_the_cut_the_model_wrote(story, monkeypatch):
    proj, con, first, second = story
    asked = []
    final = [piece(second, 0.9, 3.2, chapter="Home"), piece(first, 1.4, 2.7), piece(second, 5.0, 5.6, "music_only")]
    monkeypatch.setattr(llm, "chat", editor([[piece(first, 0.0, 7.0), piece(second, 0.9, 3.2)], final], asked, [("L3", "about_filming")]))
    result = script.write(con, proj.settings, "A story.")
    assert result["exact"] and [c["title"] for c in result["chapters"]] == ["Home"]
    items = edit.build(con, proj.root, proj.settings)
    # In its order, to the instant, one clip twice, a piece of half a second, and nothing added.
    assert [(c.media_id, c.src_in, c.src_out, c.sound) for c in items] == [(second, 0.9, 3.2, None), (first, 1.4, 2.7, None), (second, 5.0, 5.6, "muted")]
    assert [r["media_id"] for r in edit.load(con)] == [second, first, second]

    lines, log, review = (user for _, user, _ in asked)
    assert "L1 0.20-0.70 said (voice not recognised): Action!" in lines and "L2 1.50-2.60" in lines  # a sentence each, with its own times
    assert "0.20-0.70 NOT FILM, said" in log and "4.50-6.00 NOT FILM, said (Sam, never seen in the picture): Try that again." in log
    assert "1.00-3.00 said (Ann): Take me home!" in log
    played = review.split("Here is your cut as it would play")[1]
    assert "hears voice not recognised: What's that?" in played and "Action!" not in played and "Try that again" not in played

    n = len(asked)
    script.write(con, proj.settings, "A story.")
    assert len(asked) == n  # remembered, so running it again costs nothing

    client = TestClient(create_app(proj.root.parent, proj))
    full = client.get("/api/script/full").json()
    assert full["script"]["exact"] and [s["passage"]["why"] for s in full["shots"]] == ["It moves the story on."] * 3
    assert client.get("/api/edit").json()["script"]["chapters"][0]["item"] == edit.load(con)[0]["id"]


def test_action_goes_even_if_the_model_misses_it(story, monkeypatch):
    proj, con, first, second = story
    monkeypatch.setattr(llm, "chat", editor([[piece(first, 0.0, 4.2), piece(second, 0.9, 3.2)]], [], [("L1", "film")]))
    script.write(con, proj.settings, "A story.")
    start = edit.build(con, proj.root, proj.settings)[0].src_in
    assert 0.7 <= start <= 1.5


def test_lines_are_cut_from_the_start_the_end_and_the_middle():
    words = {1: [(0.0, 0.5, "Action!"), (1.0, 2.0, "Hello"), (3.0, 4.0, "wait"), (5.0, 6.0, "goodbye"), (8.0, 9.0, "Cut!")]}
    off = {1: [{"t0": a, "t1": b, "text": w} for a, b, w in (words[1][0], words[1][2], words[1][4])]}
    cover = {"media_id": 2, "src_in": 0.0, "src_out": 0.5, "at": 5.2}
    p = {"media_id": 1, "a": 0.0, "b": 9.5, "sound": "own", "covers": [cover], "title": "", "why": "", "chapter": "One"}
    out = cutting.without([p], off, words)
    assert [(q["a"], q["b"], q["chapter"]) for q in out] == [(0.6, 2.95, "One"), (4.1, 7.95, "")]
    assert out[0]["covers"] == [] and out[1]["covers"][0]["at"] == pytest.approx(1.1)  # the cutaway stays with its words
    assert cutting.without([{**p, "sound": "music_only"}], off, words)[0]["b"] == 9.5  # not heard, so nothing to take out


def test_times_are_kept_unless_they_slice_a_word():
    words = [(1.0, 1.4, "Hello"), (2.0, 6.0, "mistimed")]
    assert cutting.span(words, 0.7, 1.9, 10) == (0.7, 1.9)
    assert cutting.span(words, 1.1, 5.0, 10) == (1.0, 5.0)  # to the nearer edge of a word; a word four seconds long is not one
    assert cutting.span(words, -3, 99, 10) == (0.0, 10)
    assert cutting.span(words, 4.0, 4.1, 10) is None


def test_an_unusable_answer_falls_back_to_whole_passages(story, monkeypatch):
    proj, con, first, second = story

    def chat(ep, system, user, images=None, schema=None, **kw):
        if images:
            return "She stands still."
        if schema is cutting.CUT_SCHEMA:
            return {"approach": "", "outline": "", "cuts": [piece(999, 0, 3)]}
        if schema is script.PART_SCHEMA:
            return {"scene": "", "passages": [{"start": "L1", "end": "L1", "topic": "A look", "summary": "", "rating": 4, "show": []}]}
        return {"lines": [], "outline": "x", "approach": "", "script": [w for w in user.split() if w.startswith("p1.")], "chapters": [], "reasons": []}

    monkeypatch.setattr(llm, "chat", chat)
    result = script.write(con, proj.settings, "A story.")
    assert not result.get("exact") and result["passages"] and "could not be cut shot by shot" in result["problem"]


def test_shots_placed_and_removed_by_hand_are_respected(story, monkeypatch):
    proj, con, first, second = story
    asked = []
    cuts = [[piece(second, 1.0, 3.2), piece(first, 1.4, 2.7), piece(second, 5.0, 7.0)]]
    monkeypatch.setattr(llm, "chat", editor(cuts, asked))
    con.execute("INSERT INTO edit_items (pos, media_id, role, src_in, src_out, manual, order_at) VALUES (0, ?, 'talk', 1.2, 3.0, 1, '2020-01-01T00:00:00')", (first,))
    con.execute("INSERT INTO edit_rejects (media_id, src_in, src_out) VALUES (?, 5.0, 7.0)", (second,))
    con.commit()
    script.write(con, proj.settings, "A story.")
    assert f"v{first} 1.20-3.00" in asked[1][0] and f"v{second} 5.00-7.00" in asked[1][0]
    items = edit.build(con, proj.root, proj.settings)
    assert [(c.media_id, c.src_in, c.src_out) for c in items] == [(second, 1.0, 3.2), (first, 1.2, 3.0)]  # yours, where the model placed it


def test_a_long_library_is_still_read_in_parts(story):
    proj, con, first, second = story
    ep = llm.endpoint(proj.settings, "planner")
    assert cutting.fits(con, proj.settings, ep)
    con.execute("UPDATE media SET duration = 4000 WHERE id = ?", (first,))
    assert not cutting.fits(con, proj.settings, ep)


def test_this_computer_watches_and_the_planner_reads(story, monkeypatch):
    """The planner may be in the cloud: it is never given a picture, only the log written here."""
    proj, con, first, second = story
    monkeypatch.setattr(llm, "cloud_key", lambda provider: "k")
    proj.settings.update(planner_provider="openai", openai_model="gpt-6.3-astra")
    planner, eye = [], []
    plan = editor([[piece(second, 0.9, 3.2), piece(first, 1.4, 2.7)]], [])

    def chat(ep, system, user, images=None, schema=None, **kw):
        if images:
            assert ep.is_local  # every picture stays here
            eye.append(user)
            return "0.0s: She stands still.\n**1.8s**: A blue light crosses the sky,\nfrom left to right."
        assert ep.provider == "openai"
        planner.append((system, user))
        if schema is revise.SCHEMA:
            return {"summary": "", "unmet": [], "changes": []}
        return plan(ep, system, user, images, schema, **kw)

    monkeypatch.setattr(llm, "chat", chat)
    notes = []
    script.write(con, proj.settings, "A story.", note=notes.append)
    assert [s.split(",")[0] for s, _ in planner] == ["You are the assistant editor of a film", "You are the editor of a film", "You are the editor of a film"]
    assert "  1.8 seen: A blue light crosses the sky, from left to right." in planner[1][1]
    assert "sees A blue light crosses" in planner[2][1]  # and when its cut is played back
    assert any("watched all" in n for n in notes)
    looks = len(eye)
    seconds = [r["duration"] for r in cutting.footage(con)]
    assert looks == sum(math.ceil(s / eyes.SPAN) for s in seconds)  # every second, once

    # A change asked for later is told all of it, and nothing is looked at again.
    edit.build(con, proj.root, proj.settings)
    planner.clear()
    revise.revise(con, proj.settings, "Start when the light crosses")
    assert "1.8 seen: A blue light" in planner[0][1] and len(eye) == looks


def test_a_log_is_read_whatever_it_looks_like():
    text = "Here is the log:\n- 1.2s: He waves.\n2.0s - 2.5s: He falls\nonto the grass.\n3s – He lies still.\n99.0s: Late."
    assert eyes.entries(text, 1.0, 5.0) == [{"t": 1.2, "what": "He waves."}, {"t": 2.0, "what": "He falls onto the grass."},
                                            {"t": 3.0, "what": "He lies still."}, {"t": 5.0, "what": "Late."}]
    assert eyes.entries("Nothing to see.", 0, 5) == []
    stuck = "\n".join(f"{k}.0s: She laughs, head tilted down." for k in range(4)) + "\n4.0s: She lifts a cup."
    assert [x["t"] for x in eyes.entries(stuck, 0, 5)] == [0.0, 4.0]


def test_a_look_that_fails_does_not_stop_the_film(story, monkeypatch):
    proj, con, first, second = story

    def broken(*a, **kw):
        raise llm.LLMError("busy")

    monkeypatch.setattr(llm, "chat", broken)
    did = eyes.watch(con, proj.settings, cutting.footage(con))
    assert did["looks"] == did["failed"] > 0 and not eyes.watched(con)
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: "0.5s: She smiles.")
    assert eyes.watch(con, proj.settings, cutting.footage(con)) == {"looks": did["looks"], "failed": 0}  # tried again next time
    assert eyes.watch(con, proj.settings, cutting.footage(con))["looks"] == 0


def test_a_film_that_runs_too_long_says_so(story, monkeypatch):
    proj, con, first, second = story
    proj.settings["target_minutes"] = 0.05
    asked = []
    monkeypatch.setattr(llm, "chat", editor([[piece(first, 1.4, 7.0), piece(second, 0.9, 7.0)]], asked))
    result = script.write(con, proj.settings, "A story.")
    assert "could not get the film down" in result["problem"]
    assert len(asked) == 2 + cutting.REVIEWS and "too long" in asked[-1][1]  # sorted, cut, and sent back twice


def test_a_cutaway_never_leaves_a_flash_of_the_shot_beneath():
    def cover(at, seconds):
        return {"media_id": 2, "src_in": 0.0, "src_out": seconds, "at": at}

    p = {"media_id": 1, "a": 0.1, "b": 5.6, "sound": "own", "title": "", "why": "", "chapter": ""}
    out = cutting.without([{**p, "covers": [cover(0.1, 1.0), cover(3.8, 1.671)]}], {}, {1: [(1.0, 2.0, "What's")]})[0]
    assert out["covers"][0]["at"] == 0.0 and out["b"] == pytest.approx(0.1 + 3.8 + 1.671)
    out = cutting.without([{**p, "covers": [cover(3.8, 1.671)]}], {}, {1: [(5.4, 5.6, "sky")]})[0]
    assert out["b"] == 5.6  # a word is still being said
