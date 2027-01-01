"""The edit: which moments make the film, in what order, and for how long.

Two steps. `candidates` proposes moments worth using: stretches of speech cut on
sentence boundaries, steady well-lit stretches of video, and photos. `plan` then
shares the film's running time out across the events filmed and fills each share
with the best candidates, mixing speech, video over music, and photos.

Shots are chosen for what happens in them. Where the vision model looked closely at a clip,
its moments (an action and the reaction to it, cut as an editor would) come first; elsewhere,
the instants where a reaction can be heard or something moves; then plain stretches scored on
what analysis measured (sharpness, who is in shot, how clearly someone speaks). Steadiness only
rules out footage too shaky to watch: a present being opened is rarely filmed on a tripod."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import db, people

PAD_IN, PAD_OUT = 0.25, 0.4  # breathing room around speech, seconds
TALK_GAP = 0.8  # pauses shorter than this stay inside one spoken moment
TALK_MAX = 12.0
BROLL_LEN = 4.0
SHORTEST = 0.5  # seconds: a shot needs to last at least this long
EDGE = 0.5  # skip the wobble at the very start and end of a recording


@dataclass
class Candidate:
    media_id: int
    role: str  # 'talk' | 'broll' | 'photo'
    src_in: float
    src_out: float
    score: float
    when: str
    event_id: int | None
    locked: bool = False  # you pinned it or set its trim: it must be used
    manual: bool = False  # you adjusted this item in the edit; keep it exactly
    text: str = ""  # for speech: the words said, used to avoid showing the same line twice
    anchor: str | None = None  # 'start' or 'end': opens or closes the film whatever its date
    order_at: str | None = None  # set when you slide a shot along the timeline: it sorts as if taken then
    # Pictures cut to while this shot's sound carries on: [{media_id, src_in, src_out, at}], `at`
    # being seconds into this shot. How a long explanation shows what it is talking about.
    covers: list = field(default_factory=list)
    moment: str = ""  # what happens, beat by beat, when the shot was cut around a moment
    sound: str | None = None  # your choice for its sound: None follows the film's mix, or 'muted' | 'mixed' | 'alone'
    mic: str | None = None  # whose sound: None is whichever is clearer, or 'camera' | 'recorder' (see recorder)

    @property
    def seconds(self) -> float:
        return self.src_out - self.src_in


# ---------------------------------------------------------------- candidates

def _spans_overlap(a0: float, a1: float, spans: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for b0, b1 in spans)


def talk_groups(segments: list[sqlite3.Row], duration: float) -> list[tuple[float, float, float, int]]:
    """Spoken moments as (start, end, confidence, word count), padded and never cutting a word."""
    spoken = []
    for s in segments:
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0:
            continue  # probably not speech at all
        words = json.loads(s["words"] or "[]")
        if words:
            spoken.append((words[0][0], words[-1][1], [w[3] for w in words]))
        else:
            spoken.append((s["t0"], s["t1"], [0.5]))
    groups: list[list] = []
    for start, end, probs in sorted(spoken):
        if groups and start - groups[-1][1] < TALK_GAP and end - groups[-1][0] <= TALK_MAX:
            groups[-1][1] = max(groups[-1][1], end)
            groups[-1][2].extend(probs)
        else:
            groups.append([start, end, list(probs)])
    out = []
    for start, end, probs in groups:
        t0, t1 = max(0.0, start - PAD_IN), min(duration, end + PAD_OUT)
        if t1 - t0 >= 1.2:
            out.append((t0, t1, float(np.mean(probs)), len(probs)))
    return out


def broll_windows(sig, duration: float, cuts: list[float], speech: list[tuple[float, float]]) -> list[dict]:
    """Steady, sharp stretches of a recording, scored but not yet chosen between."""
    t = sig["t"]
    if len(t) < 4 or duration < 2.0:
        return []
    sparse = "jitter" in sig  # a quick scan: samples seconds apart, each measured over one frame
    rate = float(sig["rate"]) if sparse else 1.0 / max(1e-3, float(np.median(np.diff(t))))
    shift = sig["shift"]
    speed = np.hypot(shift[:, 0], shift[:, 1]) * rate  # frame-widths per second
    if sparse:
        jitter = np.asarray(sig["jitter"], dtype=float)
    else:
        jitter = np.zeros(len(t))
        jitter[1:] = np.hypot(*np.diff(shift, axis=0).T) * rate
    usable = duration - 2 * EDGE
    if usable < 1.5:
        return []
    length = min(BROLL_LEN, usable)
    starts = np.arange(EDGE, duration - EDGE - length + 1e-6, 1.0) if usable > length else [EDGE]
    out = []
    for s in starts:
        e = s + length
        mask = (t >= s) & (t < e)
        if mask.sum() < (2 if sparse else 3) or any(s < c < e for c in cuts):
            continue
        brightness = float(sig["brightness"][mask].mean())
        # Only real shake counts against a stretch: a camera following the action is fine.
        usable = 1.0 / (1.0 + (float(jitter[mask].mean()) / 0.15) ** 2)
        whip = float(np.percentile(speed[mask], 90)) > 2.5  # a whip pan: nothing can be seen
        if usable < 0.3 or whip:
            continue
        out.append({
            "t0": float(s), "t1": float(e), "sharpness": float(np.median(sig["sharpness"][mask])),
            "steady": usable, "light": 1.0 if 40 < brightness < 220 else 0.5,
            "talk": _spans_overlap(s, e, speech),
        })
    return out


def _who(faces: list[tuple[float, float]], t0: float, t1: float) -> float:
    """How much the people in shot matter, 0 to 1."""
    seen = [w for t, w in faces if t0 - 1.0 <= t <= t1 + 1.0]
    if not seen:
        return 0.15
    return min(1.0, max(seen) + (0.1 if sum(w >= 0.85 for w in seen) >= 2 else 0.0))  # two leads together is better still


def candidates(con: sqlite3.Connection, root: Path) -> list[Candidate]:
    from . import moments, sounds, understand

    media = con.execute(
        f"""SELECT m.*, v.sharpness, v.cuts, v.signals FROM media m JOIN visual v ON v.media_id = m.id
            WHERE {db.ACTIVE} AND (m.choice IS NULL OR m.choice != 'exclude') ORDER BY m.captured_at, m.id"""
    ).fetchall()
    speech: dict[int, list] = {}
    for s in con.execute("SELECT * FROM speech ORDER BY media_id, t0"):
        speech.setdefault(s["media_id"], []).append(s)
    faces: dict[int, list[tuple[float, float]]] = {}
    for f in con.execute(
        "SELECT f.media_id, f.t, f.embedding IS NOT NULL AS known, p.tier, p.name, p.hidden "
        "FROM faces f LEFT JOIN people p ON p.id = f.person_id"
    ):
        faces.setdefault(f["media_id"], []).append((f["t"], people.weight(f["tier"], f["name"], f["hidden"], bool(f["known"]))))
    rejects: dict[int, list[tuple[float, float]]] = {}
    for r in con.execute("SELECT media_id, src_in, src_out FROM edit_rejects"):
        rejects.setdefault(r["media_id"], []).append((r["src_in"], r["src_out"]))

    def rank_of(values: list[float]):
        ordered = np.sort(np.array(values or [0.0]))
        return lambda x: float(np.searchsorted(ordered, x or 0.0)) / max(1, len(ordered))

    cut = moments.shots_for(con)
    heard_of: dict[int, list] = {}
    for r in con.execute("SELECT media_id, t0, t1, label, score FROM sounds ORDER BY media_id, t0"):
        heard_of.setdefault(r["media_id"], []).append(r)
    described = understand.for_media(con)

    video_rank = rank_of([m["sharpness"] for m in media if m["kind"] == "video"])
    photo_rank = rank_of([m["sharpness"] for m in media if m["kind"] == "photo"])

    out: list[Candidate] = []
    for m in media:
        mid, when, event = m["id"], m["captured_at"], m["event_id"]
        seen = faces.get(mid, [])
        pinned = m["choice"] == "pin"
        rejected = rejects.get(mid, [])

        if m["kind"] == "photo":
            if "screenshot" in Path(m["path"]).name.lower() or rejected:
                continue
            megapixels = (m["width"] or 0) * (m["height"] or 0) / 1e6
            score = 0.35 * photo_rank(m["sharpness"]) + 0.5 * _who(seen, 0, 0) + (0.15 if megapixels >= 6 else 0.0)
            if m["origin"] == "whatsapp":
                score *= 0.85  # as for video: your own photos first
            out.append(Candidate(mid, "photo", 0.0, 0.0, score + (2.0 if pinned else 0.0), when, event, locked=pinned))
            continue

        duration = m["duration"] or 0.0
        if duration < 1.5:
            continue
        said = speech.get(mid, [])
        spoken_spans = [(s["t0"], s["t1"]) for s in said]
        sharp = video_rank(m["sharpness"])

        if m["trim_in"] is not None or m["trim_out"] is not None:
            # You marked the part to use: that is the candidate, exactly.
            t0, t1 = m["trim_in"] or 0.0, m["trim_out"] if m["trim_out"] is not None else duration
            role = "talk" if _spans_overlap(t0, t1, spoken_spans) > 0.4 * (t1 - t0) else "broll"
            out.append(Candidate(mid, role, t0, min(t1, duration), 3.0, when, event, locked=True))
            continue

        found: list[Candidate] = []
        taken: list[tuple[float, float]] = []
        # Moments the vision model looked at closely, cut around the action and the reaction.
        for s in cut.get(mid, []):
            score = (0.45 + 0.4 * s.strength / 5 + 0.15 * ("reaction" in s.kinds)) * (0.8 + 0.2 * _who(seen, s.src_in, s.src_out))
            found.append(Candidate(mid, "talk" if s.heard else "broll", s.src_in, s.src_out, score, when, event, moment=s.label,
                                   text=" ".join(x["text"].strip() for x in said if x["t1"] > s.src_in and x["t0"] < s.src_out) if s.heard else ""))
            taken.append((s.src_in, s.src_out))
        if mid not in cut:
            # Not looked at closely: cut on the instants where something can be heard or seen happening.
            info = described.get(mid) or {}
            for i in moments.instants(m, root, heard_of.get(mid, []), info.get("parts", []), m["signals"])[:3]:
                if i.score < 0.8 or _spans_overlap(i.t - 1.5, i.t + 3.0, taken) > 0:
                    continue
                a, b = max(0.0, i.t - 1.5), min(duration, i.t + 3.0)
                if b - a < 2.0:
                    continue
                score = (0.3 + 0.3 * min(1.0, i.score / 1.6) + 0.25 * _who(seen, a, b) + 0.15 * sharp)
                found.append(Candidate(mid, "broll", a, b, score, when, event, moment="around " + ", ".join(i.why)))
                taken.append((a, b))
        for t0, t1, confidence, words in talk_groups(said, duration):
            if _spans_overlap(t0, t1, taken) > 0.5 * (t1 - t0):
                continue  # already in a moment
            fit = 1.0 if 2.5 <= t1 - t0 <= 9.0 else 0.8
            score = (0.45 * confidence * min(1.0, words / 4) + 0.35 * _who(seen, t0, t1) + 0.2 * sharp) * fit
            words = " ".join(s["text"].strip() for s in said if s["t1"] > t0 and s["t0"] < t1)
            found.append(Candidate(mid, "talk", t0, t1, score, when, event, text=words))

        if m["signals"] and (root / m["signals"]).exists():
            sig = np.load(root / m["signals"])
            windows = broll_windows(sig, duration, json.loads(m["cuts"] or "[]"), spoken_spans)
            scored = []
            for w in windows:
                score = (0.35 * video_rank(w["sharpness"]) + 0.1 * w["steady"] + 0.45 * _who(seen, w["t0"], w["t1"])) * w["light"] * 0.9
                if w["talk"] > 0.5:
                    score *= 0.7  # the sound is turned down here, and silent talking looks odd
                scored.append((score, w))
            for score, w in sorted(scored, key=lambda sw: -sw[0]):
                if _spans_overlap(w["t0"], w["t1"], taken) > 0:
                    continue
                taken.append((w["t0"], w["t1"]))
                found.append(Candidate(mid, "broll", w["t0"], w["t1"], score, when, event))

        # Prefer your own footage: clips that arrived through a messaging app are small,
        # heavily compressed, and sometimes forwards rather than their own footage.
        handicap = (0.85 if m["origin"] == "whatsapp" else 1.0) * (0.85 if min(m["width"] or 0, m["height"] or 0) < 700 else 1.0)
        for c in found:
            c.score *= handicap
        found = [c for c in found if _spans_overlap(c.src_in, c.src_out, rejected) < 0.5 * c.seconds]
        # A long recording should not flood the pool: keep its best few moments.
        keep = 4 + int(min(duration, 600) // 60)
        found = sorted(found, key=lambda c: -c.score)[:keep]
        if pinned and found:
            best = max(found, key=lambda c: c.score)
            best.locked, best.score = True, best.score + 2.0
        out.extend(found)
    return out


# ---------------------------------------------------------------- planning

def cards_seconds(settings: dict) -> float:
    """Running time taken by the title cards that are switched on."""
    return ((float(settings["start_card_seconds"]) if settings.get("start_card") else 0.0)
            + (float(settings["end_card_seconds"]) if settings.get("end_card") else 0.0))


def _budgets(weights: dict, total: float, max_share: float, floor: float) -> dict:
    """Share `total` seconds out in proportion to weight, capping any one event and
    dropping events whose share would be too short to show anything. With only a few events the
    cap rises to twice an equal share: a film shot in one afternoon is all one event."""
    live = dict(weights)
    for _ in range(20):
        if not live:
            return {}
        scale = total / sum(live.values())
        shares = {k: w * scale for k, w in live.items()}
        small = [k for k, s in shares.items() if s < floor]
        if small and len(small) < len(live):
            # Drop the weakest half of the too-small events and try again.
            for k in sorted(small, key=lambda k: live[k])[: max(1, len(small) // 2)]:
                del live[k]
            continue
        break
    cap = max(max_share, min(1.0, 2.0 / len(live))) * total
    for _ in range(5):
        over = {k: s for k, s in shares.items() if s > cap}
        if not over:
            break
        spare = sum(s - cap for s in over.values())
        under = {k: s for k, s in shares.items() if s < cap}
        for k in over:
            shares[k] = cap
        if not under:
            break
        grow = spare / sum(under.values())
        for k in under:
            shares[k] *= 1 + grow
    return shares


def plan(cands: list[Candidate], settings: dict, keep: list[Candidate] | None = None,
         event_weights: dict | None = None) -> list[Candidate]:
    """Choose and order the moments that make the film.

    The events each get a share of the running time. Speech and photos are then
    chosen across all of them, best first, up to their share of the film, so the mix
    comes out right overall rather than event by event. Video over music fills what is
    left of each event's share."""
    photo_len = float(settings["photo_seconds"])
    target = float(settings["target_minutes"]) * 60 - cards_seconds(settings)
    for c in cands:
        if c.role == "photo":
            c.src_out = photo_len
    chosen: list[Candidate] = list(keep or [])

    def clashes(c: Candidate) -> bool:
        same = [p for p in chosen if p.media_id == c.media_id]
        if c.role == "photo":
            return bool(same)
        if len(c.text) > 12 and any(p.text == c.text for p in chosen):
            return True  # the same words from another copy of the clip
        return len(same) >= 3 or any(min(c.src_out, p.src_out) - max(c.src_in, p.src_in) > -2.0 for p in same)

    for c in sorted((c for c in cands if c.locked), key=lambda c: -c.score):
        if not clashes(c):
            chosen.append(c)
    pool = [c for c in cands if not c.locked and not clashes(c)]

    by_event: dict = {}
    for c in pool:
        by_event.setdefault(c.event_id, []).append(c)
    for group in by_event.values():
        group.sort(key=lambda c: -c.score)
    if event_weights:
        # The director decided each event's share. Events it never saw are minor ones; an
        # event with very little material cannot fill a big share, so it is scaled down.
        weights = {e: max(0.02, (event_weights.get(e, 0.4) / 10) ** 1.5) * min(1.0, len(group) / 3) ** 0.5
                   for e, group in by_event.items() if event_weights.get(e, 0.4) > 0}
        by_event = {e: group for e, group in by_event.items() if e in weights}
        pool = [c for c in pool if c.event_id in weights]
    else:
        weights = {e: sum(c.score for c in group[:12]) ** 0.8 for e, group in by_event.items()}
    spent: dict = {}  # seconds used per event
    role_spent = {"talk": 0.0, "photo": 0.0, "broll": 0.0}
    for c in chosen:
        role_spent[c.role] += c.seconds

    def add(c: Candidate) -> None:
        chosen.append(c)
        spent[c.event_id] = spent.get(c.event_id, 0.0) + c.seconds
        role_spent[c.role] += c.seconds

    def shorten(c: Candidate, seconds: float) -> None:
        if c.moment:  # keep the start: the setup and the action come first
            c.src_out = c.src_in + seconds
            return
        mid = (c.src_in + c.src_out) / 2  # keep the middle of the steady stretch
        c.src_in, c.src_out = mid - seconds / 2, mid + seconds / 2

    def fill(event, room: float) -> float:
        """Use up an event's remaining time with video over music, best first.
        Returns the time it could not use, which the caller passes on to the next event."""
        for c in by_event[event]:
            if room < 2.0:
                break
            if c.role != "broll" or c in chosen or clashes(c):
                continue
            # Stronger shots are held longer; a moment plays as it was cut, if there is room.
            want = c.seconds if c.moment else min(c.seconds, 2.6 + 1.6 * min(1.0, c.score))
            length = min(room, c.seconds) if room - want < 2.0 else want
            if c.moment and length < min(c.seconds, 3.0):
                continue  # too little room to show a moment properly
            shorten(c, length)
            add(c)
            room -= length
        return room

    first_seen = {e: min(c.when for c in group) for e, group in by_event.items()}

    budgets = _budgets(weights, target - sum(role_spent.values()), float(settings["max_event_share"]), 2.0)
    role_target = {"talk": float(settings["speech_share"]) * target, "photo": float(settings["photo_share"]) * target}
    for role, event_cap in (("talk", 0.6), ("photo", 0.4)):
        in_event: dict = {}
        for c in sorted((c for c in pool if c.role == role), key=lambda c: -c.score):
            if role_spent[role] >= role_target[role]:
                break
            budget = budgets.get(c.event_id, 0.0)
            # One event must not be all talk or all photos, nor run far past its share.
            if (budget <= 0 or clashes(c) or spent.get(c.event_id, 0.0) + c.seconds > budget * 1.25 + 1.0
                    or in_event.get(c.event_id, 0.0) + c.seconds > max(event_cap * budget, c.seconds)):
                continue
            add(c)
            in_event[c.event_id] = in_event.get(c.event_id, 0.0) + c.seconds
    carry = 0.0  # seconds one event could not use (or overran) roll on to the next
    for event in sorted(budgets, key=first_seen.get):
        carry = max(-4.0, min(8.0, fill(event, budgets[event] - spent.get(event, 0.0) + carry)))

    for _ in range(3):  # hand unused time to events that still have something to show
        remaining = target - sum(role_spent.values())
        left = {e: w for e, w in weights.items() if any(c.role == "broll" and c not in chosen and not clashes(c) for c in by_event[e])}
        if remaining < 2.0 or not left:
            break
        extras = _budgets(left, remaining, float(settings["max_event_share"]), 2.0)
        carry = 0.0
        for event in sorted(extras, key=first_seen.get):
            carry = max(0.0, min(8.0, fill(event, extras[event] + carry)))

    # A small library can run out of video before the film is full. Rather than come up
    # short, use the best of whatever is left, whatever kind it is.
    remaining = target - sum(role_spent.values())
    for c in sorted((c for c in pool if c not in chosen), key=lambda c: -c.score):
        if remaining < 2.0:
            break
        if clashes(c):
            continue
        if c.role == "broll":
            shorten(c, min(c.seconds, remaining))
        elif c.seconds > remaining + 1.0:
            continue
        add(c)
        remaining -= c.seconds

    chosen.sort(key=order_key)
    return chosen


COVER_LEN = 4.0  # seconds of a cutaway
FIRST_COVER = 3.0  # let the speaker be seen before cutting away
COVER_GAP = 3.0  # and seen again between cutaways
COVER_NEAR = 15 * 60  # seconds: footage filmed this close in time may illustrate what is said


def _seconds_apart(a: str, b: str) -> float:
    from datetime import datetime

    return abs((datetime.fromisoformat(a) - datetime.fromisoformat(b)).total_seconds())


def plan_story(passages: list, cands: list[Candidate], settings: dict, keep: list[Candidate] | None = None,
               media: dict | None = None) -> list[Candidate]:
    """Lay the film out from a script: each passage whole, in the script's order, with cutaways to
    the pictures it talks about, and short sequences of video over music between passages to
    carry the story from one place to the next. `media` gives each file's duration, for
    cutaways to clips that offered no steady stretch of their own."""
    media = media or {}
    target = float(settings["target_minutes"]) * 60 - cards_seconds(settings)
    chosen: list[Candidate] = list(keep or [])
    used: dict[int, list[tuple[float, float]]] = {}

    def take(mid: int, a: float, b: float) -> None:
        used.setdefault(mid, []).append((a - 0.5, b + 0.5))

    def free(mid: int, a: float, b: float) -> bool:
        return _spans_overlap(a, b, used.get(mid, [])) <= 0.0

    for c in chosen:
        take(c.media_id, c.src_in, c.src_out)
        for cv in c.covers:
            take(cv["media_id"], cv["src_in"], cv["src_out"])
    # Pictures to cut to: stretches without speech, and moments (a reaction you hear plays with its sound).
    broll = sorted((c for c in cands if c.role == "broll" or c.moment), key=lambda c: -c.score)
    by_media: dict[int, list[Candidate]] = {}
    for c in broll:
        by_media.setdefault(c.media_id, []).append(c)

    def window(mid: int, length: float) -> tuple[float, float] | None:
        """The best unused stretch of a clip, `length` long."""
        for c in sorted(by_media.get(mid, []), key=lambda c: (not c.moment, -c.score)):
            if c.moment:  # cut to the moment as it starts: the action, then the reaction
                a, b = c.src_in, min(c.src_out, c.src_in + max(length, min(c.seconds, length + 2.0)))
                if b - a >= 2.0 and free(mid, a, b):
                    return a, b
            elif c.seconds >= length - 0.5:
                mid_t = (c.src_in + c.src_out) / 2
                a, b = max(c.src_in, mid_t - length / 2), min(c.src_out, mid_t + length / 2)
                if free(mid, a, b):
                    return a, b
        duration = media.get(mid, {}).get("duration") or 0.0
        if not by_media.get(mid) and duration >= length + 1.0:
            a = duration / 2 - length / 2
            if free(mid, a, a + length):
                return a, a + length
        return None

    talks: list[Candidate] = []
    for p in passages:
        if not free(p.media_id, p.src_in, p.src_out):
            continue  # you already have this stretch in the film
        if getattr(p, "kind", "talk") == "moment":
            # A moment the script chose: played as cut, with its own sound when there is a reaction to hear.
            c = Candidate(p.media_id, "talk" if p.heard else "broll", p.src_in, p.src_out, 1.0 + p.rating / 5, p.when, p.event_id,
                          text=p.text, moment=p.summary)
            take(c.media_id, c.src_in, c.src_out)
            talks.append(c)
            continue
        c = Candidate(p.media_id, "talk", p.src_in, p.src_out, 1.0 + p.rating / 5, p.when, p.event_id, text=p.text)
        take(c.media_id, c.src_in, c.src_out)
        talks.append(c)
        # Cutaways: first to the clips the script named, then, for a long passage, to whatever
        # steady footage was filmed nearby, so a long explanation is not one unbroken shot.
        slots = []
        at = FIRST_COVER
        while at + COVER_LEN <= c.seconds - 1.5:
            slots.append(at)
            at += COVER_LEN + COVER_GAP
        sources = [m for m in p.show if m != p.media_id]
        if c.seconds >= 20:
            near = [b.media_id for b in broll if b.media_id != p.media_id and _seconds_apart(b.when, p.when) <= COVER_NEAR]
            sources += [m for m in dict.fromkeys(near) if m not in sources][: max(0, len(slots) // 2 - len(sources))]
        if not slots or not sources:
            continue
        # Spread the cutaways through the passage rather than bunching them at its start.
        n = min(len(slots), len(sources))
        step = len(slots) / n
        for k, mid in enumerate(sources[:n]):
            span = window(mid, COVER_LEN)
            room = c.seconds - slots[int(k * step)] - 1.0
            if span is None or room < 2.0:
                continue
            span = (span[0], min(span[1], span[0] + room))
            take(mid, *span)
            c.covers.append({"media_id": mid, "src_in": round(span[0], 3), "src_out": round(span[1], 3), "at": round(slots[int(k * step)], 3)})
        c.covers.sort(key=lambda cv: cv["at"])

    # Between passages: pictures over music, longer where the story moves on further.
    spent = sum(c.seconds for c in chosen) + sum(c.seconds for c in talks)
    spare = max(0.0, target - spent)
    gaps = len(talks) + 1
    weights = []
    for i in range(gaps):
        if i == 0:
            weights.append(2.0)  # the opening sets the scene
        elif i == gaps - 1:
            weights.append(1.2)
        else:
            moved = _seconds_apart(talks[i - 1].when, talks[i].when)
            weights.append(0.4 + min(1.6, moved / 1200))
    total_w = sum(weights) or 1.0

    def interlude(pool: list[Candidate], seconds: float, cap: float) -> list[Candidate]:
        seconds = min(seconds, cap)
        picked: list[Candidate] = []
        for b in pool:
            if seconds < 2.0:
                break
            if b.moment and b.seconds <= seconds + 1.0:
                # A moment keeps its cut: in on the setup, out once the reaction has played.
                a, e = b.src_in, b.src_out
                if not free(b.media_id, a, e):
                    continue
                take(b.media_id, a, e)
                picked.append(Candidate(b.media_id, b.role, a, e, b.score, b.when, b.event_id, text=b.text, moment=b.moment))
                seconds -= b.seconds
                continue
            if b.role != "broll":
                continue
            want = min(b.seconds, 2.6 + 1.6 * min(1.0, b.score))
            length = min(seconds, b.seconds) if seconds - want < 2.0 else want
            mid_t = (b.src_in + b.src_out) / 2
            a, e = mid_t - length / 2, mid_t + length / 2
            if not free(b.media_id, a, e):
                continue
            take(b.media_id, a, e)
            picked.append(Candidate(b.media_id, "broll", a, e, b.score, b.when, b.event_id, moment=b.moment))
            seconds -= length
        return sorted(picked, key=lambda c: (c.when, c.media_id, c.src_in))

    seq: list[Candidate] = []
    for i in range(gaps):
        room = spare * weights[i] / total_w
        if i == 0:
            first = talks[0].when if talks else None
            pool = [b for b in broll if first is None or b.when <= first or _seconds_apart(b.when, first) <= 600]
        elif i == gaps - 1:
            pool = [b for b in broll if b.when >= talks[-1].when or _seconds_apart(b.when, talks[-1].when) <= 600]
        else:
            a, z = talks[i - 1].when, talks[i].when
            if z >= a:
                pool = [b for b in broll if a <= b.when <= z or min(_seconds_apart(b.when, a), _seconds_apart(b.when, z)) <= 120]
            else:  # the script went back in time: show where the next passage happens
                pool = [b for b in broll if _seconds_apart(b.when, z) <= 1200]
        seq.extend(interlude(pool, room, 30.0 if i == 0 else 20.0))
        if i < len(talks):
            seq.append(talks[i])

    # The film plays in the script's order: each shot sorts as if taken just after the one before.
    from datetime import datetime, timedelta

    last = None
    for c in seq:
        t = datetime.fromisoformat(c.when)
        if last is not None and t <= last:
            t = last + timedelta(milliseconds=1)
        c.order_at = t.isoformat(timespec="microseconds")
        last = t
    chosen.extend(seq)
    chosen.sort(key=order_key)
    return chosen


def plan_exact(passages: list, base: str, keep: list[Candidate] | None = None) -> list[Candidate]:
    """The film exactly as the model cut it (see cutting): every piece as it is, in its order, with
    nothing added. A piece you have since changed by hand is there already, as you left it."""
    from .cutting import slot

    chosen: list[Candidate] = list(keep or [])
    for k, p in enumerate(passages):
        if p is None or any(c.media_id == p.media_id and min(c.src_out, p.src_out) - max(c.src_in, p.src_in) > 0.5 * min(c.seconds, p.seconds)
                            for c in keep or []):
            continue
        chosen.append(Candidate(p.media_id, "talk" if p.heard else "broll", p.src_in, p.src_out, 2.0, p.when, p.event_id, text=p.text,
                                order_at=slot(base, k), covers=list(p.covers), moment=p.summary if p.kind == "moment" else "", sound=p.sound))
    chosen.sort(key=order_key)
    return chosen


def order_key(c) -> tuple:
    """Film order: the shot you chose to open with, then everything by date, then the one you chose to close with."""
    anchor = c.anchor if isinstance(c, Candidate) else c["anchor"]
    when = (c.order_at or c.when) if isinstance(c, Candidate) else (c["order_at"] or c["captured_at"])
    media_id, src_in = (c.media_id, c.src_in) if isinstance(c, Candidate) else (c["media_id"], c["src_in"])
    return ({"start": 0, "end": 2}.get(anchor, 1), when, media_id, src_in)


# ---------------------------------------------------------------- storage

def save(con: sqlite3.Connection, items: list[Candidate]) -> None:
    con.execute("DELETE FROM edit_items")
    con.executemany(
        "INSERT INTO edit_items (pos, media_id, role, src_in, src_out, event_id, score, manual, anchor, order_at, covers, moment, sound, mic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(i, c.media_id, c.role, c.src_in, c.src_out, c.event_id, c.score, int(c.manual), c.anchor, c.order_at,
          json.dumps(c.covers) if c.covers else None, c.moment or None, c.sound, c.mic) for i, c in enumerate(items)],
    )
    con.commit()


def covers_of(row) -> list[dict]:
    """A saved shot's cutaways, kept within the shot."""
    try:
        covers = json.loads(row["covers"] or "[]")
    except (ValueError, IndexError, KeyError):
        return []
    length = row["src_out"] - row["src_in"]
    return [c for c in covers if 0 <= c["at"] < length - 0.2]


def cut_off(words: list[tuple[float, float, str]], a: float, b: float) -> bool:
    """Would playing a..b of a recording cut someone off: start or stop in the middle of what
    they are saying? A whole remark inside the stretch is fine to hear."""
    from .script import _ends

    inside = [k for k, w in enumerate(words) if w[1] > a + 0.05 and w[0] < b - 0.05]
    if not inside:
        return False
    first, last = inside[0], inside[-1]
    return (words[first][0] < a - 0.02 or words[last][1] > b + 0.02  # a word sliced through
            or (first > 0 and not _ends(words, first - 1)) or not _ends(words, last))


def quiet_ids(con: sqlite3.Connection, rows) -> set[int]:
    """Pictures-over-music shots whose own sound would cut someone off mid-sentence: in those,
    only the music is heard. Fragments of talk under music sound like a mistake."""
    from .script import clip_words

    want = {r["media_id"] for r in rows if r["role"] == "broll" and r["kind"] == "video"}
    if not want:
        return set()
    lines: dict[int, list] = {}
    marks = ",".join("?" * len(want))
    for s in con.execute(f"SELECT * FROM speech WHERE media_id IN ({marks}) ORDER BY media_id, t0", tuple(want)):
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0:
            continue
        lines.setdefault(s["media_id"], []).append(s)
    words = {mid: clip_words(ls) for mid, ls in lines.items()}
    return {r["id"] for r in rows if r["media_id"] in want and r["role"] == "broll" and cut_off(words.get(r["media_id"], []), r["src_in"], r["src_out"])}


SOUNDS = ("muted", "mixed", "alone")  # the choices you can make for a shot's sound


def hearing(con: sqlite3.Connection, rows, settings: dict, quiet: set[int] | None = None) -> dict[int, str]:
    """How each shot is heard, by id:
    'talk'  -- speech, levelled, with the music dipped beneath;
    'mixed' -- its own sound at a steady level, mixed with the music;
    'alone' -- its own sound at full level, the music faded out around it;
    'muted' -- only the music (and every photo, and video without sound).
    Your choice for a shot comes first. Otherwise speech is heard, and pictures-over-music shots
    take turns at being mixed in until they fill about `mixed_share` of the film: shots with
    something worth hearing first (laughter, cheering, singing, a splash), then the rest in film
    order; one that would cut someone off mid-sentence stays muted. Worked out afresh each time,
    so moving the share changes the film without rebuilding it."""
    from . import sounds

    quiet = quiet if quiet is not None else quiet_ids(con, rows)
    out: dict[int, str] = {}
    for r in rows:
        audible = r["kind"] == "video" and bool(r["has_audio"])
        choice = r["sound"] if r["sound"] in SOUNDS and audible else None
        if not audible or choice == "muted" or (choice is None and r["role"] == "broll"):
            out[r["id"]] = "muted"
        elif choice == "alone":
            out[r["id"]] = "alone"
        else:  # speech, or video you chose to hear with the music
            out[r["id"]] = "talk" if r["role"] == "talk" else "mixed"
    total = sum(r["src_out"] - r["src_in"] for r in rows) or 1.0
    want = float(settings.get("mixed_share") or 0.0) * total
    want -= sum(r["src_out"] - r["src_in"] for r in rows if r["sound"] == "mixed" and out[r["id"]] == "mixed")  # yours count too
    able = [r for r in rows if r["role"] == "broll" and r["kind"] == "video" and r["has_audio"]
            and r["id"] not in quiet and r["sound"] not in SOUNDS]
    if want <= 0.5 or not able:
        return out
    heard: dict[int, list] = {}
    marks = ",".join("?" * len({r["media_id"] for r in able}))
    for s in con.execute(f"SELECT media_id, t0, t1, label, score FROM sounds WHERE media_id IN ({marks})", tuple({r["media_id"] for r in able})):
        heard.setdefault(s["media_id"], []).append(s)

    def worth(r) -> float:
        score = 0.0
        for s in heard.get(r["media_id"], []):
            if s["t1"] > r["src_in"] and s["t0"] < r["src_out"]:
                score += 2.0 if s["label"] in sounds.REACTION_WORDS else 1.5 if s["label"] in sounds.ACTIONS.values() else 0.5
        return score + (1.0 if (r["moment"] or "") and not (r["moment"] or "").startswith("around ") else 0.0)

    got = 0.0
    for r in sorted(able, key=lambda r: (-worth(r), r["pos"])):
        if got >= want - 0.5:  # near enough: half a second over is better than a shot short
            break
        out[r["id"]] = "mixed"
        got += r["src_out"] - r["src_in"]
    return out


def load(con: sqlite3.Connection) -> list[sqlite3.Row]:
    """The current edit, in order, joined with what is needed to show or render it."""
    return con.execute(
        """SELECT e.*, m.path, m.kind, m.captured_at, m.duration AS media_duration, m.width, m.height, m.fps,
                  m.rotation, m.has_audio, m.log, m.look
           FROM edit_items e JOIN media m ON m.id = e.media_id ORDER BY e.pos"""
    ).fetchall()


def build(con: sqlite3.Connection, root: Path, settings: dict) -> list[Candidate]:
    """Plan the film afresh, keeping every item you adjusted by hand."""
    kept = [
        Candidate(r["media_id"], r["role"], r["src_in"], r["src_out"], r["score"] or 3.0, r["captured_at"], r["event_id"],
                  locked=True, manual=True, anchor=r["anchor"], order_at=r["order_at"], covers=covers_of(r), moment=r["moment"] or "",
                  sound=r["sound"], mic=r["mic"])
        for r in load(con) if r["manual"]
    ]
    from . import director, script  # here, not at the top: they build on this module

    cands = candidates(con, root)
    g = director.guidance(con)
    if g:
        cands = director.apply(cands, g)
    written = script.load(con) if settings.get("telling") == "story" else None
    if written and written["passages"]:
        rejected = {r["media_id"]: [] for r in con.execute("SELECT media_id FROM edit_rejects")}
        for r in con.execute("SELECT media_id, src_in, src_out FROM edit_rejects"):
            rejected[r["media_id"]].append((r["src_in"], r["src_out"]))
        def wanted(p) -> bool:
            return _spans_overlap(p.src_in, p.src_out, rejected.get(p.media_id, [])) < 0.5 * p.seconds

        if written.get("exact"):
            items = plan_exact([p if wanted(p) else None for p in written["passages"]], written["base"], kept)
            save(con, items)
            return items
        passages = [p for p in written["passages"] if wanted(p)]
        durations = {r["id"]: {"duration": r["duration"]} for r in con.execute(f"SELECT id, duration FROM media m WHERE kind = 'video' AND {db.ACTIVE} AND (choice IS NULL OR choice != 'exclude')")}
        items = plan_story(passages, cands, settings, keep=kept, media=durations)
    else:
        items = plan(cands, settings, keep=kept, event_weights=g["weights"] if g and g["weights"] else None)
    save(con, items)
    return items


def stats(rows: list) -> dict:
    seconds = {"talk": 0.0, "broll": 0.0, "photo": 0.0}
    for r in rows:
        seconds[r["role"]] += r["src_out"] - r["src_in"]
    total = sum(seconds.values())
    return {"items": len(rows), "seconds": total, "talk": seconds["talk"], "broll": seconds["broll"], "photo": seconds["photo"]}


def reorder(con: sqlite3.Connection) -> None:
    """Renumber the film after an item was added, or was made the opening or closing shot."""
    rows = sorted(load(con), key=order_key)
    con.executemany("UPDATE edit_items SET pos = ? WHERE id = ?", [(i, r["id"]) for i, r in enumerate(rows)])
    con.commit()


def set_lock(con: sqlite3.Connection, item_id: int, locked: bool | None = None, anchor: str | None = "keep") -> None:
    """Lock or unlock a shot, or make it the film's opening ('start') or closing ('end') shot.
    Only one shot can hold each of those places; taking a place locks the shot."""
    if anchor != "keep":
        if anchor in ("start", "end"):
            con.execute("UPDATE edit_items SET anchor = NULL WHERE anchor = ?", (anchor,))
            con.execute("UPDATE edit_items SET anchor = ?, manual = 1 WHERE id = ?", (anchor, item_id))
        else:
            con.execute("UPDATE edit_items SET anchor = NULL WHERE id = ?", (item_id,))
    if locked is not None:
        con.execute("UPDATE edit_items SET manual = ? WHERE id = ?", (int(locked), item_id))
        if not locked:
            con.execute("UPDATE edit_items SET anchor = NULL WHERE id = ?", (item_id,))
    reorder(con)


def add_media(con: sqlite3.Connection, settings: dict, media_id: int, span: tuple[float, float] | None = None) -> int | None:
    """Put a file into the film now, locked. A photo goes in whole; a video contributes `span`
    (seconds into it) when given, else the part you marked, or a few seconds around the moment
    the vision model found best. Returns the new item's id."""
    m = con.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
    if m is None:
        return None
    if m["kind"] == "photo":
        role, t0, t1 = "photo", 0.0, float(settings["photo_seconds"])
    else:
        duration = m["duration"] or 0.0
        if span is not None:
            t0, t1 = span
        elif m["trim_in"] is not None or m["trim_out"] is not None:
            t0, t1 = m["trim_in"] or 0.0, m["trim_out"] if m["trim_out"] is not None else duration
        else:
            best = None
            for r in con.execute("SELECT t0, data FROM described WHERE media_id = ? ORDER BY t0", (media_id,)):
                data = json.loads(r["data"])
                if best is None or data.get("interest", 0) > best[1]:
                    best = (float(data.get("best_moment") or 0.0) , data.get("interest", 0))
            centre = best[0] if best and 0 < best[0] < duration else duration / 2
            t0 = max(0.0, min(centre - BROLL_LEN / 2, duration - BROLL_LEN))
            t1 = min(duration, t0 + BROLL_LEN)
        said = con.execute("SELECT COALESCE(SUM(MIN(t1, ?) - MAX(t0, ?)), 0) FROM speech WHERE media_id = ? AND t1 > ? AND t0 < ?",
                           (t1, t0, media_id, t0, t1)).fetchone()[0]
        role = "talk" if said > 0.4 * (t1 - t0) else "broll"
    cur = con.execute("INSERT INTO edit_items (pos, media_id, role, src_in, src_out, event_id, score, manual) VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                      (10 ** 6, media_id, role, t0, t1, m["event_id"], 3.0))
    con.execute("UPDATE media SET choice = 'pin' WHERE id = ?", (media_id,))
    reorder(con)
    return cur.lastrowid


def remove(con: sqlite3.Connection, item_id: int, never: bool = False) -> bool:
    """Take a shot out of the film and remember not to offer that moment again; with `never`,
    leave its file out of the film for good. False if the shot is not in the film."""
    row = con.execute("SELECT * FROM edit_items WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        return False
    con.execute("INSERT INTO edit_rejects (media_id, src_in, src_out) VALUES (?, ?, ?)", (row["media_id"], row["src_in"], row["src_out"]))
    con.execute("DELETE FROM edit_items WHERE id = ?", (item_id,))
    if never:
        con.execute("UPDATE media SET choice = 'exclude' WHERE id = ?", (row["media_id"],))
        con.execute("DELETE FROM edit_items WHERE media_id = ?", (row["media_id"],))
    con.commit()
    return True


def trim(con: sqlite3.Connection, item_id: int, src_in: float, src_out: float) -> None:
    """Change the part of its file a shot plays, and lock it. Its cutaways stay with the words
    they cover when the start moves."""
    row = con.execute("SELECT src_in, covers FROM edit_items WHERE id = ?", (item_id,)).fetchone()
    shift = row["src_in"] - src_in
    covers = [{**cv, "at": round(cv["at"] + shift, 3)} for cv in json.loads(row["covers"] or "[]")]
    covers = [cv for cv in covers if 0 <= cv["at"] < src_out - src_in - 0.5]
    con.execute("UPDATE edit_items SET src_in = ?, src_out = ?, manual = 1, covers = ? WHERE id = ?",
                (src_in, src_out, json.dumps(covers) if covers else None, item_id))
    con.commit()


def duplicate(con: sqlite3.Connection, item_id: int) -> int | None:
    """Put a copy of a shot just in front of it, so two parts of one clip can be used: trim each
    to its part. Both are locked, so rebuilding keeps them. The opening or closing place stays
    with the original; a copy of the opening shot follows it. Returns the copy's id."""
    rows = load(con)
    src = next((r for r in rows if r["id"] == item_id), None)
    if src is None:
        return None
    cur = con.execute(
        "INSERT INTO edit_items (pos, media_id, role, src_in, src_out, event_id, score, manual, anchor, order_at, covers, moment, sound, mic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL, ?, ?, ?, ?, ?)",
        (src["pos"], src["media_id"], src["role"], src["src_in"], src["src_out"], src["event_id"], src["score"],
         src["order_at"], src["covers"], src["moment"], src["sound"], src["mic"]))
    copy = cur.lastrowid
    con.execute("UPDATE edit_items SET manual = 1 WHERE id = ?", (item_id,))
    # Where it goes among the shots that have no fixed place.
    free = [r for r in rows if not r["anchor"]]
    if src["anchor"] == "start":
        to = 0
    elif src["anchor"] == "end":
        to = len(free)
    else:
        to = next(k for k, r in enumerate(free) if r["id"] == item_id)
    move(con, copy, to)
    reorder(con)  # also when there was nothing to slide it between
    return copy


def move(con: sqlite3.Connection, item_id: int, to_index: int) -> None:
    """Slide a shot to another place in the film. It is locked there: it now sorts as if it had
    been taken between its new neighbours, so rebuilding the film keeps it where you put it."""
    from datetime import datetime, timedelta

    rows = [r for r in load(con) if not r["anchor"]]
    mover = next((r for r in rows if r["id"] == item_id), None)
    if mover is None:
        return
    others = [r for r in rows if r["id"] != item_id]
    to_index = max(0, min(to_index, len(others)))

    def at(r) -> datetime:
        return datetime.fromisoformat(r["order_at"] or r["captured_at"])

    before = at(others[to_index - 1]) if to_index > 0 else None
    after = at(others[to_index]) if to_index < len(others) else None
    if before is None and after is None:
        return
    if before is None:
        when = after - timedelta(seconds=1)
    elif after is None:
        when = before + timedelta(seconds=1)
    else:
        when = before + min((after - before) / 2, timedelta(seconds=1)) if after > before else before + timedelta(microseconds=1)
    con.execute("UPDATE edit_items SET order_at = ?, manual = 1 WHERE id = ?", (when.isoformat(timespec="microseconds"), item_id))
    reorder(con)
