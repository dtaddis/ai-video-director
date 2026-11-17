"""Group detected faces into people, and keep names stable across re-runs."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

MIN_CLUSTER = 3  # fewer sightings than this is treated as a passer-by
# How much someone matters to the film, most to least, and what that is worth when
# moments are scored. Someone you named but did not rank sits between character and extra.
TIERS = ("star", "costar", "character", "extra")
TIER_WEIGHT = {"star": 1.0, "costar": 0.85, "character": 0.65, "extra": 0.3}
NAMED_WEIGHT, UNKNOWN_WEIGHT, HIDDEN_WEIGHT = 0.5, 0.45, 0.2


def weight(tier: str | None, name: str | None, hidden: int | None, known: bool = True) -> float:
    """What a face in shot is worth: by tier if you ranked the person, less if you only
    named them, a little for a stranger, least for someone you hid."""
    if hidden:
        return HIDDEN_WEIGHT
    if tier in TIER_WEIGHT:
        return TIER_WEIGHT[tier]
    if name:
        return NAMED_WEIGHT
    return UNKNOWN_WEIGHT if known else 0.4


def best_tier(tiers) -> str | None:
    ranked = [t for t in tiers if t in TIERS]
    return min(ranked, key=TIERS.index) if ranked else None
NAME_CARRY = 0.6  # centroid similarity needed to inherit an existing name and flags


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def cluster(embeddings: np.ndarray, quality: np.ndarray, match: float) -> np.ndarray:
    """Greedy centroid clustering on cosine similarity. Returns a label per face, -1 for unassigned.
    Best-quality faces seed the clusters; a second pass reassigns every face to its nearest
    centroid and merges clusters that turned out to be the same person."""
    n = len(embeddings)
    if n == 0:
        return np.zeros(0, dtype=int)
    emb = _unit(embeddings.astype(np.float32))
    sums: list[np.ndarray] = []
    for i in np.argsort(-quality):
        if sums:
            sims = _unit(np.array(sums)) @ emb[i]
            best = int(np.argmax(sims))
            if sims[best] >= match:
                sums[best] = sums[best] + emb[i]
                continue
        sums.append(emb[i].copy())
    cents = _unit(np.array(sums))

    # Merge centroids that are clearly the same person (union-find over a similarity graph).
    parent = list(range(len(cents)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    close = np.argwhere(np.triu(cents @ cents.T, k=1) >= match + 0.1)
    for a, b in close:
        parent[find(int(a))] = find(int(b))
    roots = sorted({find(i) for i in range(len(cents))})
    merged = _unit(np.array([sum(sums[i] for i in range(len(cents)) if find(i) == r) for r in roots]))

    sims = emb @ merged.T
    labels = np.argmax(sims, axis=1)
    labels[sims[np.arange(n), labels] < match] = -1
    for lab in np.unique(labels[labels >= 0]):
        if np.sum(labels == lab) < MIN_CLUSTER:
            labels[labels == lab] = -1
    return labels


TRACK_GAP = 2.6  # seconds: faces this close in time, in the same place in the picture, are one person moving
GOOD_PX = 48  # faces at least this big have embeddings good enough to group on; smaller ones join afterwards
MAX_TRACKS = 12000  # grouping compares every track with every other: this many is about 600 MB


def _frame_key(r) -> tuple:
    return (r["media_id"], round(r["t"], 2))


def tracks(rows: list, unit: np.ndarray, labels: list[str | None]) -> list[list[int]]:
    """Follow faces through each recording: a face continues a track if it is in nearly the same
    place, a similar size, and looks alike, a moment after the track's last face. A face you
    labelled never joins a track labelled as someone else."""
    by_media: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_media.setdefault(r["media_id"], []).append(i)
    out: list[list[int]] = []
    for idx in by_media.values():
        idx.sort(key=lambda i: rows[i]["t"])
        open_: list[list[int]] = []
        times = sorted({rows[i]["t"] for i in idx})
        at = {t: [i for i in idx if rows[i]["t"] == t] for t in times}
        for t in times:
            live = [tr for tr in open_ if t - rows[tr[-1]]["t"] <= TRACK_GAP]
            pairs = []
            for i in at[t]:
                a = rows[i]
                for k, tr in enumerate(live):
                    b = rows[tr[-1]]
                    if b["t"] >= t:
                        continue
                    near = abs((a["x"] + a["w"] / 2) - (b["x"] + b["w"] / 2)) < 1.2 * max(a["w"], b["w"]) and \
                        abs((a["y"] + a["h"] / 2) - (b["y"] + b["h"] / 2)) < 1.2 * max(a["h"], b["h"])
                    ratio = a["w"] / max(1e-6, b["w"])
                    sim = float(unit[i] @ unit[tr[-1]])
                    lab = {labels[j] for j in tr if labels[j]}
                    clash = labels[i] and lab and labels[i] not in lab
                    if near and 0.6 < ratio < 1.7 and sim > 0.3 and not clash:
                        pairs.append((sim, i, k))
            taken_f, taken_t = set(), set()
            for sim, i, k in sorted(pairs, reverse=True):
                if i in taken_f or k in taken_t:
                    continue
                live[k].append(i)
                taken_f.add(i)
                taken_t.add(k)
            for i in at[t]:
                if i not in taken_f:
                    tr = [i]
                    open_.append(tr)
                    out.append(tr)
    return out


def cluster_tracks(vecs: np.ndarray, weights: np.ndarray, frames: list[set], labels: list[str | None], match: float) -> list[int]:
    """Average-linkage grouping of tracks, joining the most alike first and stopping below `match`.
    Two tracks seen in the same frame are different people, and so are tracks you labelled
    differently; tracks you labelled the same are one person whatever they look like.
    Returns a group number per track."""
    n = len(vecs)
    if n == 0:
        return []
    sim = (vecs @ vecs.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)
    frame_of: dict = {}
    for i, fs in enumerate(frames):
        for f in fs:
            frame_of.setdefault(f, []).append(i)
    for group in frame_of.values():
        for a in group:
            for b in group:
                if a != b:
                    sim[a, b] = -np.inf
    by_label: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab:
            by_label.setdefault(lab, []).append(i)
    labelled = [i for i in range(n) if labels[i]]
    for a in labelled:
        for b in labelled:
            if labels[a] != labels[b]:
                sim[a, b] = -np.inf
    size = weights.astype(np.float64).copy()
    alive = np.ones(n, dtype=bool)
    group = list(range(n))
    members = {i: [i] for i in range(n)}

    def merge(a: int, b: int) -> None:
        row = (size[a] * sim[a] + size[b] * sim[b]) / (size[a] + size[b])
        row[np.isneginf(sim[a]) | np.isneginf(sim[b])] = -np.inf  # a clash with either is a clash with both
        sim[a, :] = row
        sim[:, a] = row
        sim[a, a] = -np.inf
        sim[b, :] = -np.inf
        sim[:, b] = -np.inf
        size[a] += size[b]
        alive[b] = False
        members[a].extend(members.pop(b))

    for idx in by_label.values():  # what you said goes first
        head = idx[0]
        for other in idx[1:]:
            if alive[other] and other != head:
                merge(head, other)
    best = np.argmax(sim, axis=1)
    while True:
        rows = np.flatnonzero(alive)
        if len(rows) < 2:
            break
        vals = sim[rows, best[rows]]
        k = int(np.argmax(vals))
        if not vals[k] >= match:
            break
        a, b = int(rows[k]), int(best[rows[k]])
        merge(a, b)
        stale = np.flatnonzero(alive & ((best == a) | (best == b)))
        for r in stale:
            best[r] = int(np.argmax(sim[r]))
        others = np.flatnonzero(alive)
        better = sim[others, a] > sim[others, best[others]]
        best[others[better]] = a
        best[a] = int(np.argmax(sim[a]))
    for head, idx in members.items():
        for i in idx:
            group[i] = head
    return group


def group_faces(rows: list, emb: np.ndarray, labels: list[str | None], match: float) -> np.ndarray:
    """A person number per face (-1 for nobody in particular). Clear faces are followed into tracks
    and the tracks grouped; small or blurred faces then join the person they most resemble,
    when they clearly do and that person is not already elsewhere in the same frame."""
    unit = _unit(emb.astype(np.float32))
    good = [i for i, r in enumerate(rows) if (r["size_px"] or 0) >= GOOD_PX and (r["score"] or 0) >= 0.75 or labels[i]]
    sub = [rows[i] for i in good]
    trs = [[good[j] for j in tr] for tr in tracks(sub, unit[good], [labels[i] for i in good])]
    if len(trs) > MAX_TRACKS:  # keep memory in bounds: the longest tracks are grouped, the rest join afterwards
        trs = sorted(trs, key=lambda tr: (any(labels[i] for i in tr), len(tr)), reverse=True)[:MAX_TRACKS]
    vecs = _unit(np.array([unit[tr].mean(axis=0) for tr in trs])) if trs else np.zeros((0, unit.shape[1]))
    frames = [{_frame_key(rows[i]) for i in tr} for tr in trs]
    tlabels = [next((labels[i] for i in tr if labels[i]), None) for tr in trs]
    groups = cluster_tracks(vecs, np.array([len(tr) for tr in trs], dtype=float), frames, tlabels, match)
    out = np.full(len(rows), -1, dtype=int)
    for tr, g in zip(trs, groups):
        out[tr] = g
    # The rest: join the nearest person if clearly alike.
    heads = sorted(set(groups))
    if heads:
        cents = _unit(np.array([unit[out == g].mean(axis=0) for g in heads]))
        in_frame: dict = {}
        for i in np.flatnonzero(out >= 0):
            in_frame.setdefault(_frame_key(rows[i]), set()).add(int(out[i]))
        for i in np.flatnonzero(out < 0):
            sims = cents @ unit[i]
            for k in np.argsort(-sims)[:3]:
                if sims[k] < match + 0.08:
                    break
                if heads[k] not in in_frame.get(_frame_key(rows[i]), set()):
                    out[i] = heads[k]
                    in_frame.setdefault(_frame_key(rows[i]), set()).add(heads[k])
                    break
    for g in np.unique(out[out >= 0]):  # fewer sightings than this: a passer-by
        if np.sum(out == g) < MIN_CLUSTER and not any(labels[i] for i in np.flatnonzero(out == g)):
            out[out == g] = -1
    return out


def rebuild(con: sqlite3.Connection, root: Path, match: float) -> int:
    """Regroup all identified faces and rewrite the people table, carrying names, ranks and
    'hidden' over from the groups the same faces belonged to before."""
    rows = con.execute(
        "SELECT id, media_id, t, x, y, w, h, score, size_px, embedding, person_id FROM faces WHERE embedding IS NOT NULL"
    ).fetchall()
    before = {r["id"]: (r["name"], r["tier"], r["hidden"]) for r in con.execute("SELECT id, name, tier, hidden FROM people")}
    fixed = {r["face_id"]: r["label"] for r in con.execute("SELECT face_id, label FROM face_labels")}
    con.execute("UPDATE faces SET person_id = NULL")
    con.execute("DELETE FROM people")
    if not rows:
        con.commit()
        return 0
    emb = np.array([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    quality = np.array([r["score"] * min(r["size_px"], 120) for r in rows])
    face_labels = [fixed.get(r["id"]) for r in rows]
    labels = group_faces(rows, emb, face_labels, match)
    unit = _unit(emb)

    # What each new group inherits. A group whose faces you named takes that name. Otherwise each
    # earlier group passes what you said about it to the new group holding most of its faces, and
    # also to any other group mostly made of its faces that looks like that one (a second look of
    # the same person). A name never goes to two groups seen in the same frame.
    order = sorted(np.unique(labels[labels >= 0]), key=lambda lab: -int(np.sum(labels == lab)))
    frames_of = {lab: {_frame_key(rows[i]) for i in np.flatnonzero(labels == lab)} for lab in order}
    cents = {lab: _unit(unit[labels == lab].sum(axis=0)) for lab in order}
    size_of = {lab: int(np.sum(labels == lab)) for lab in order}
    said = {pid: v for pid, v in before.items() if v[0] or v[1] or v[2]}
    overlap: dict = {}  # (earlier person, new group) -> faces in common
    for i, r in enumerate(rows):
        if r["person_id"] in said and labels[i] >= 0:
            key = (r["person_id"], int(labels[i]))
            overlap[key] = overlap.get(key, 0) + 1
    holder: dict = {}  # name (or earlier id) -> new groups given it
    given: dict = {}  # new group -> (name, tier, hidden)

    claimed: dict = {}  # new group -> the label you gave its faces; it takes no other name

    def give(lab, key, value) -> bool:
        if lab in given or claimed.get(lab, key) != key or any(frames_of[lab] & frames_of[o] for o in holder.get(key, [])):
            return False
        given[lab] = value
        holder.setdefault(key, []).append(lab)
        return True

    for lab in order:
        mine = [face_labels[i] for i in np.flatnonzero(labels == lab) if face_labels[i]]
        top = max(set(mine), key=mine.count) if mine else None
        if top:
            claimed[lab] = top
        if top and not top.startswith("~"):
            same = next((v for v in said.values() if v[0] == top), (top, None, 0))
            give(lab, top, same)
    primary: dict = {}
    for pid in sorted(said, key=lambda pid: -sum(v for (p_, _), v in overlap.items() if p_ == pid)):
        shares = sorted(((v, lab) for (p_, lab), v in overlap.items() if p_ == pid), reverse=True)
        if shares and shares[0][0] >= 3:
            lab = shares[0][1]
            key = said[pid][0] or f"#{pid}"
            if give(lab, key, said[pid]):
                primary[key] = lab
    for (pid, lab), v in sorted(overlap.items(), key=lambda kv: -kv[1]):
        key = said[pid][0] or f"#{pid}"
        main = primary.get(key)
        if main is None or lab in given or v < 3 or v < 0.6 * size_of[lab]:
            continue
        if float(cents[lab] @ cents[main]) >= match - 0.05:
            give(lab, key, said[pid])

    for person_id, lab in enumerate(order, start=1):
        idx = np.flatnonzero(labels == lab)
        centroid = _unit(unit[idx].sum(axis=0))
        name, tier, hidden = given.get(lab, (None, None, 0))
        # The exemplar is the face that best represents the cluster and is large enough to see.
        best_face = rows[int(idx[np.argmax((unit[idx] @ centroid) * np.minimum(quality[idx], 100))])]
        exemplar = _save_exemplar(con, root, person_id, best_face)
        n_media = len({rows[int(i)]["media_id"] for i in idx})
        con.execute(
            "INSERT INTO people (id, name, n_faces, n_media, centroid, exemplar, tier, is_main, hidden) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (person_id, name, len(idx), n_media, centroid.astype(np.float32).tobytes(), exemplar, tier, int(tier in ("star", "costar")), hidden),
        )
        con.executemany("UPDATE faces SET person_id = ? WHERE id = ?", [(person_id, rows[int(i)]["id"]) for i in idx])
    con.commit()
    return len(order)


def face_jpeg(con: sqlite3.Connection, root: Path, face) -> bytes | None:
    """One face cropped out of the nearest preview frame, as a small JPEG."""
    import cv2

    thumb = con.execute(
        "SELECT path FROM thumbs WHERE media_id = ? ORDER BY ABS(t - ?) LIMIT 1", (face["media_id"], face["t"])
    ).fetchone()
    if thumb is None or not (root / thumb["path"]).exists():
        return None
    img = cv2.imdecode(np.frombuffer((root / thumb["path"]).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    cx, cy = (face["x"] + face["w"] / 2) * w, (face["y"] + face["h"] / 2) * h
    half = max(face["w"] * w, face["h"] * h) * 0.8
    x0, y0, x1, y1 = (int(max(0, v)) for v in (cx - half, cy - half, cx + half, cy + half))
    crop = img[y0:min(h, y1), x0:min(w, x1)]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def _save_exemplar(con: sqlite3.Connection, root: Path, person_id: int, face: sqlite3.Row) -> str | None:
    """The face that stands for a group, saved for the People page."""
    data = face_jpeg(con, root, face)
    if data is None:
        return None
    rel = Path("cache") / "people" / f"{person_id}.jpg"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(data)
    return rel.as_posix()


def faces_of(con: sqlite3.Connection, person_ids: list[int], limit: int = 80) -> list[sqlite3.Row]:
    """A spread of a person's faces for checking them: one from each recording first, clearest first,
    then more from the same recordings, so a wrong face mixed in is likely to be among them."""
    marks = ", ".join("?" * len(person_ids))
    rows = con.execute(f"SELECT * FROM faces WHERE person_id IN ({marks}) ORDER BY score * MIN(size_px, 120) DESC", tuple(person_ids)).fetchall()
    seen: dict[int, int] = {}
    ranked = []
    for r in rows:
        k = seen.get(r["media_id"], 0)
        seen[r["media_id"]] = k + 1
        ranked.append((k, -r["score"] * min(r["size_px"], 120), r))
    ranked.sort(key=lambda x: x[:2])
    return [r for *_, r in ranked[:limit]]


def split(con: sqlite3.Connection, root: Path, match: float, keep_label: str, keep: list[int], move_label: str, move: list[int]) -> int:
    """You looked at a group's faces and said some are someone else. Both sides are remembered,
    so regrouping never puts them back together; the rest of each person's faces follow the
    ones you labelled. Returns the number of people afterwards."""
    con.executemany("INSERT OR REPLACE INTO face_labels (face_id, label) VALUES (?, ?)",
                    [(f, keep_label) for f in keep] + [(f, move_label) for f in move])
    return rebuild(con, root, match)


def new_label(con: sqlite3.Connection) -> str:
    """A label for someone not yet named, distinct from any in use."""
    used = {r["label"] for r in con.execute("SELECT DISTINCT label FROM face_labels")}
    n = 1
    while f"~{n}" in used:
        n += 1
    return f"~{n}"
