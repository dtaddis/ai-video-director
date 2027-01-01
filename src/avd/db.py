"""SQLite library: one row per media file plus everything analysis learns about it."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,              -- 'video' | 'photo'
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    quick_hash TEXT,
    fingerprint BLOB,                -- 16x16 normalised picture, for spotting copies
    captured_at TEXT,                -- local wall-clock time, ISO 8601
    date_source TEXT,                -- 'exif' | 'container' | 'filename' | 'mtime'
    origin TEXT,                     -- 'whatsapp' | 'camera' | 'unknown'
    camera TEXT,
    width INTEGER,
    height INTEGER,
    rotation INTEGER DEFAULT 0,
    duration REAL,
    fps REAL,
    has_audio INTEGER DEFAULT 0,
    lat REAL,
    lon REAL,
    duplicate_of INTEGER REFERENCES media(id),
    event_id INTEGER,
    missing INTEGER DEFAULT 0,
    error TEXT,
    choice TEXT,                     -- your decision: 'pin' (must use) | 'exclude' (never use) | NULL
    calendar INTEGER DEFAULT 0,      -- photo highlights: 1 turned on, -1 turned off, 0 as the app picks
    trim_in REAL,                    -- the part of a video you want used, in seconds
    trim_out REAL
);
CREATE TABLE IF NOT EXISTS done (
    media_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    PRIMARY KEY (media_id, stage)
);
CREATE TABLE IF NOT EXISTS failed (
    media_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY (media_id, stage)
);
CREATE TABLE IF NOT EXISTS visual (
    media_id INTEGER PRIMARY KEY,
    sharpness REAL,
    brightness REAL,
    motion REAL,                     -- camera movement, frame-widths per second
    shake REAL,                      -- jitter in that movement
    cuts TEXT,                       -- JSON list of hard-cut times
    signals TEXT                     -- path to the per-sample .npz, relative to the project
);
CREATE TABLE IF NOT EXISTS thumbs (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL,
    t REAL NOT NULL,
    path TEXT NOT NULL               -- relative to the project
);
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL,
    t REAL NOT NULL,
    x REAL, y REAL, w REAL, h REAL,  -- fractions of the upright frame
    score REAL,
    size_px REAL,
    embedding BLOB,                  -- float32[128], NULL when the face was too small
    person_id INTEGER
);
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    name TEXT,
    n_faces INTEGER,
    n_media INTEGER,
    centroid BLOB,
    exemplar TEXT,
    is_main INTEGER DEFAULT 0,       -- kept for older versions: 1 when tier is star or costar
    tier TEXT,                       -- how much this person matters: 'star' | 'costar' | 'character' | 'extra' | NULL
    hidden INTEGER DEFAULT 0         -- not a person you care about; keep out of the way
);
CREATE TABLE IF NOT EXISTS speech (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    text TEXT,
    language TEXT,
    avg_logprob REAL,
    no_speech_prob REAL,
    words TEXT                       -- JSON [[start, end, word, probability], ...]
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    t0 TEXT,
    t1 TEXT,
    n_videos INTEGER,
    n_photos INTEGER,
    video_seconds REAL,
    lat REAL,
    lon REAL,
    label TEXT
);
CREATE TABLE IF NOT EXISTS edit_items (
    id INTEGER PRIMARY KEY,
    pos INTEGER NOT NULL,            -- order in the film
    media_id INTEGER NOT NULL,
    role TEXT NOT NULL,              -- 'talk' (heard) | 'broll' (video over music) | 'photo'
    src_in REAL NOT NULL,            -- seconds into the source; photos run 0..duration shown
    src_out REAL NOT NULL,
    event_id INTEGER,
    score REAL,
    manual INTEGER DEFAULT 0,        -- locked: you adjusted or locked it, so rebuilding the edit leaves it alone
    anchor TEXT,                     -- 'start' or 'end': it opens or closes the film whatever its date
    order_at TEXT,                   -- where you slid it to on the timeline: it sorts as if taken at this time
    sound TEXT                       -- your choice for its sound: NULL follows the film's mix, 'muted', 'mixed' (with the music) or 'alone' (no music)
);
CREATE TABLE IF NOT EXISTS edit_rejects (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL,       -- a moment you removed from the edit: do not offer it again
    src_in REAL,
    src_out REAL
);
CREATE TABLE IF NOT EXISTS described (
    media_id INTEGER NOT NULL,       -- what the vision model saw: one row per photo, one per stretch of video
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    data TEXT NOT NULL,              -- JSON: summary, activity, setting, occasion, mood, kind, interest...
    model TEXT,
    PRIMARY KEY (media_id, t0)
);
CREATE TABLE IF NOT EXISTS voices (
    id INTEGER PRIMARY KEY,          -- a group of speech that sounds like one person
    name TEXT,                       -- who it is: set by you, or suggested from who is on screen
    suggested INTEGER DEFAULT 0,     -- 1 while the name is only the app's guess
    n_segments INTEGER,
    centroid BLOB,
    sample_speech INTEGER            -- a speech row to play as an example
);
CREATE TABLE IF NOT EXISTS events_ai (
    event_id INTEGER PRIMARY KEY,    -- what the planning model made of an event
    digest TEXT,                     -- fingerprint of what it was shown, to avoid asking twice
    data TEXT NOT NULL,              -- JSON: title, summary, category, importance
    weight REAL                      -- its share of the film, set when all the events are weighed up
);
CREATE TABLE IF NOT EXISTS moments_ai (
    media_id INTEGER NOT NULL,       -- the planning model's rating of one candidate moment
    role TEXT NOT NULL,
    src_in REAL NOT NULL,
    rating INTEGER NOT NULL,
    PRIMARY KEY (media_id, role, src_in)
);
CREATE TABLE IF NOT EXISTS script_ai (
    key TEXT PRIMARY KEY,            -- 'part:N' (passages found in one part), 'film' (the model's script), 'script' (the result)
    digest TEXT,                     -- fingerprint of what it was shown, to avoid asking twice
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sounds (
    media_id INTEGER NOT NULL,       -- a sound other than speech, heard from t0 to t1 (laughter, a shriek, paper tearing)
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    label TEXT NOT NULL,             -- in plain words: 'laughter', 'screaming', 'sudden loud sound'...
    score REAL                       -- how sure the sound tagger is, 0 to 1 (for a sudden sound: the jump in dB)
);
CREATE TABLE IF NOT EXISTS looks (
    media_id INTEGER NOT NULL,       -- a close look at a few seconds of video, frame by frame, by the vision model
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    data TEXT NOT NULL,              -- JSON: framing, camera, and the beats: [{t, kind, what, who, strength}]
    model TEXT,
    PRIMARY KEY (media_id, t0)
);
CREATE TABLE IF NOT EXISTS watched (
    media_id INTEGER NOT NULL,       -- what the vision model on this computer saw, watching a clip from end to end (see eyes)
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    data TEXT NOT NULL,              -- JSON: [{t, what}]
    model TEXT,
    asked TEXT,                      -- fingerprint of its instructions
    PRIMARY KEY (media_id, t0)
);
CREATE TABLE IF NOT EXISTS face_labels (
    face_id INTEGER PRIMARY KEY,     -- who you said a face is when you split a group of faces
    label TEXT NOT NULL              -- a person's name, or '~N' for someone not yet named
);
CREATE INDEX IF NOT EXISTS idx_thumbs_media ON thumbs(media_id);
CREATE INDEX IF NOT EXISTS idx_faces_media ON faces(media_id);
CREATE INDEX IF NOT EXISTS idx_speech_media ON speech(media_id);
CREATE INDEX IF NOT EXISTS idx_media_event ON media(event_id);
CREATE INDEX IF NOT EXISTS idx_sounds_media ON sounds(media_id);

CREATE TABLE IF NOT EXISTS recordings (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,       -- sound recorded separately from the video (see recorder)
    size INTEGER, mtime REAL,
    duration REAL,                   -- NULL when it is a song, or cannot be read
    rate INTEGER, channels INTEGER
);
CREATE TABLE IF NOT EXISTS recorded (
    media_id INTEGER NOT NULL,       -- a clip whose sound is also in a separate recording
    path TEXT NOT NULL,
    start REAL NOT NULL,             -- where the clip starts in the recording, in seconds; negative when the clip began first
    sure REAL,                       -- how sharply the two lock together
    t0 REAL NOT NULL,                -- where in the clip the stretch both heard starts
    levels BLOB NOT NULL,            -- uint8 (n, 8), ten a second: three speech bands and clipping, the camera's then the recording's
    PRIMARY KEY (media_id, path)
);
"""

# Media that analysis should consider: present, readable, and not a duplicate.
ACTIVE = "missing = 0 AND error IS NULL AND duplicate_of IS NULL"


# Columns added after the first release: (table, column, declaration).
MIGRATIONS = [
    ("media", "choice", "TEXT"),
    ("media", "calendar", "INTEGER DEFAULT 0"),
    ("media", "trim_in", "REAL"),
    ("media", "trim_out", "REAL"),
    ("speech", "speaker", "TEXT"),
    ("edit_items", "anchor", "TEXT"),
    ("edit_items", "order_at", "TEXT"),
    ("speech", "voice_id", "INTEGER"),
    ("speech", "voice", "BLOB"),
    ("speech", "voice_model", "TEXT"),  # which model made the voice-print: prints of different models can't be compared
    ("people", "is_main", "INTEGER DEFAULT 0"),
    ("people", "tier", "TEXT"),
    ("people", "hidden", "INTEGER DEFAULT 0"),
    ("edit_items", "covers", "TEXT"),  # JSON: pictures cut to while this shot's sound carries on
    ("edit_items", "moment", "TEXT"),
    ("edit_items", "sound", "TEXT"),  # NULL (the film's mix) | muted | mixed | alone
    ("edit_items", "mic", "TEXT"),  # NULL (whichever is clearer) | camera | recorder: whose sound is heard (see recorder)
    ("media", "log", "INTEGER"),  # 1: flat Log colour, 0: ordinary, NULL: not looked at yet (see colour)
    ("media", "look", "TEXT"),  # your choice for its colour: NULL (what was found) | log | plain
    ("visual", "detail", "TEXT"),
    ("voices", "camera", "INTEGER DEFAULT 0"),  # 1: the person filming; heard, never seen
    ("media", "filmed_by", "TEXT"),  # who held the camera, when it was not the usual person  # 'quick' when only sampled at keyframes; a deep scan looks again  # what happens in the shot, beat by beat, when it was cut around a moment
]


def connect(path: Path, init: bool = True) -> sqlite3.Connection:
    """Open the library. `init=False` skips schema creation and migration, for
    callers that open many short-lived connections to a library already set up."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")
    if init:
        con.executescript(SCHEMA)
        for table, column, decl in MIGRATIONS:
            if column not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        con.execute("UPDATE people SET tier = 'star' WHERE is_main = 1 AND tier IS NULL")  # from before tiers existed
        if "own_sound" in {r["name"] for r in con.execute("PRAGMA table_info(edit_items)")}:  # from before there were choices
            con.execute("UPDATE edit_items SET sound = 'alone', own_sound = 0 WHERE own_sound = 1")
        con.commit()
    return con


def reset_media(con: sqlite3.Connection, media_id: int) -> None:
    """Forget all analysis for a file (used when the file changed on disk)."""
    for table in ("done", "failed", "visual", "thumbs", "faces", "speech", "described", "sounds", "looks", "recorded"):
        con.execute(f"DELETE FROM {table} WHERE media_id = ?", (media_id,))


def pending(con: sqlite3.Connection, stage: str, where: str = "1", readable: bool = False) -> list[sqlite3.Row]:
    """Files still to go through a stage. `readable` leaves out those on a drive that is locked
    or unplugged, so they wait for it instead of being recorded as failures."""
    rows = con.execute(
        f"""SELECT * FROM media WHERE {ACTIVE} AND {where}
            AND id NOT IN (SELECT media_id FROM done WHERE stage = ?)
            AND id NOT IN (SELECT media_id FROM failed WHERE stage = ?)
            ORDER BY captured_at, id""",
        (stage, stage),
    ).fetchall()
    if readable:
        from .drives import drive_problem

        anchors: dict[str, bool] = {}
        for r in rows:
            anchor = Path(r["path"]).anchor
            if anchor not in anchors:
                anchors[anchor] = drive_problem(r["path"]) is None
        rows = [r for r in rows if anchors[Path(r["path"]).anchor]]
    return rows


def mark_done(con: sqlite3.Connection, media_id: int, stage: str) -> None:
    con.execute("INSERT OR IGNORE INTO done (media_id, stage) VALUES (?, ?)", (media_id, stage))


def is_done(con: sqlite3.Connection, media_id: int, stage: str) -> bool:
    return con.execute("SELECT 1 FROM done WHERE media_id = ? AND stage = ?", (media_id, stage)).fetchone() is not None


def mark_failed(con: sqlite3.Connection, media_id: int, stage: str, error: str) -> None:
    """Record that a stage failed for a file. The file stays in the library and the
    stage is skipped on later runs until failures are cleared with `analyze --retry`."""
    con.execute("INSERT OR REPLACE INTO failed (media_id, stage, error) VALUES (?, ?, ?)", (media_id, stage, error[:300]))
