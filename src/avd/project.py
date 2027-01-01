"""A project: a folder holding the config, the library database and the analysis cache."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAME = "project.json"
LAST_USED = ".last"  # in the projects folder: the name of the project worked on most recently

DEFAULT_SETTINGS = {
    "whisper_model": "auto",  # auto = large-v3-turbo on GPU, small on CPU
    "language": None,  # None = detect per clip
    "analysis_fps": 6.0,  # how often video is sampled for quality/motion signals
    "thumb_interval": 2.0,  # seconds between preview frames (also used for faces)
    "event_gap_hours": 6.0,  # a gap this long between captures starts a new event
    "face_match": 0.42,  # cosine similarity needed to join a person cluster
    "workers": 4,  # parallel video-decoding processes
    # Understanding: models served by Ollama on this computer unless you say otherwise
    "llm_url": "http://127.0.0.1:11434",
    "vision_model": "qwen3-vl:8b-instruct",  # describes what happens in clips and photos (answers directly: fast)
    "planner_model": "qwen3-vl:8b-instruct",  # reads descriptions and transcripts and plans the film (the same model: one download)
    "planner_think": None,  # False makes a "thinking" planner answer directly: much faster, slightly less careful
    "planner_url": None,  # set to an OpenAI-compatible address to plan elsewhere (text only is sent)
    "planner_api_key": None,  # or the AVD_PLANNER_KEY environment variable
    "allow_cloud_vision": False,  # pictures only ever go to this computer unless this is switched on
    "brief": "",  # in your words: who you are and what matters in this film
    "mood": "",  # the feeling you want, e.g. "Warm and nostalgic"; guides which moments are chosen
    "story": "",  # the planning model's outline of the film, written when it directs the film
    "describe_parallel": 2,  # requests sent to the model at once
    "scan_level": "quick",  # quick | standard | deep: how thoroughly the footage is gone through (see pipeline.LEVELS)
    # Only media taken between these dates (YYYY-MM-DD, inclusive) is used; empty means no limit
    "date_from": "",
    "date_to": "",
    # The film
    "target_minutes": 18.0,
    "speech_share": 0.22,  # how much of the film is people talking (music dips underneath)
    "mixed_share": 0.25,  # how much is video with its own sound mixed with the music; the rest of the video plays muted under it
    "photo_share": 0.10,
    "photo_seconds": 2.5,
    "max_event_share": 0.10,  # no single event takes more than this much of the film (more when there are only a few: see edit._budgets)
    # Sound. Loudness targets are in dB below full scale; lower numbers are quieter.
    "speech_db": -18.0,  # speech is brought up to about this level
    "music_db": -24.0,  # the music sits here, comfortably under speech
    "duck_db": -14.0,  # and dips this much further while someone is speaking
    "broll_gain_db": -6.0,  # how loud video mixed with music is, against speech: about as loud as the music
    "better_sound": True,  # use a separate recording found in the source folders where it is clearly better than the camera's own sound
    "fix_log": True,  # give flat "Log" drone footage normal colour and contrast
    # Transitions
    "event_fades": True,  # fade down and up around events that get a sequence
    "telling": "highlights",  # highlights: music-led, the best moments | story: told through what people say
    "story_share": 0.6,  # in a story, the share of the film that is people speaking
    "planner_provider": "local",  # local: a model on this computer | claude / openai: Anthropic's Claude or an OpenAI model reads the words
    "exact_cuts": True,  # in a story, the planner writes the cut piece by piece when it can take in all the footage at once (see cutting)
    "cloud_model": "claude-opus-5-5",  # which Claude plans, when planner_provider is claude
    "openai_model": "gpt-5.1",  # which OpenAI model plans, when planner_provider is openai
    "crossfades": "sometimes",  # never | sometimes | often: cross-fade between shots within an event
    # Title cards: off unless you turn them on. Empty text means the default message,
    # "Welcome to <project>" and "Thanks for watching <project>".
    "start_card": False,
    "start_text": "",
    "start_card_seconds": 5.0,
    "end_card": False,
    "end_text": "",
    "end_card_seconds": 10.0,
    "end_card_photo": True,  # show a photo on the closing card
    "end_photo": None,  # media id; None = pick a group photo automatically
    "card_font": None,  # path to an installed font file, for both title cards; None = a handwriting font if one is installed
    # The finished file
    "resolution": "1080p",  # 480p | 720p | 1080p | 1440p | 4k
    "aspect": "16:9",  # 16:9 | 9:16 | 4:3 | 16:10 | 1:1 | 21:9
    "quality": "high",  # low | medium | high | lossless
    "codec": "h264",  # h264 | hevc | av1 | mpeg4
    "frame_rate": 30,  # 24 | 25 | 30 | 50 | 60
    "file": "",  # the .avdp file this project was last saved to or opened from
    # Photo highlights: the best few photos from each period. Off unless you turn it on; nothing in the film depends on it.
    "photo_highlights": False,  # show the Photos tab
    "highlights_count": 5,
    "highlights_period": "month",  # day | week | month | year
    "highlights_moments": 20,  # how many moments of each period are offered to choose from, the best ones
    "highlights_skip": [],  # periods left out of the photo highlights, as 'month:2025-12'
    "highlights_folder": "",  # where the photo highlights were last copied to
}


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "project"


@dataclass
class Project:
    root: Path
    name: str
    sources: list[str] = field(default_factory=list)
    music: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=lambda: dict(DEFAULT_SETTINGS))

    @property
    def db_path(self) -> Path:
        return self.root / "library.db"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        data = {"name": self.name, "sources": self.sources, "music": self.music, "settings": self.settings}
        (self.root / CONFIG_NAME).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, root: Path) -> "Project":
        data = json.loads((root / CONFIG_NAME).read_text(encoding="utf-8"))
        stored = dict(data.get("settings", {}))
        if "scan_level" not in stored and "deep_scan" in stored:  # from before there were levels: a ticked Deep scan stays deep
            stored["scan_level"] = "deep" if stored["deep_scan"] else "quick"
        stored.pop("deep_scan", None)
        if "end_font" in stored:  # its old name, from when it was only for the closing card
            stored.setdefault("card_font", stored.pop("end_font"))
        settings = {**DEFAULT_SETTINGS, **stored}
        return cls(root=root, name=data["name"], sources=data.get("sources", []), music=data.get("music", []), settings=settings)


def find_project(path: Path | None, cwd: Path | None = None) -> Project:
    """Resolve which project a command refers to: an explicit path, the current
    folder, or the only project under ./projects."""
    cwd = cwd or Path.cwd()
    if path is not None:
        if not (path / CONFIG_NAME).exists():
            raise FileNotFoundError(f"No {CONFIG_NAME} in {path}")
        return Project.load(path)
    if (cwd / CONFIG_NAME).exists():
        return Project.load(cwd)
    candidates = sorted(p.parent for p in (cwd / "projects").glob(f"*/{CONFIG_NAME}"))
    if len(candidates) == 1:
        return Project.load(candidates[0])
    last = cwd / "projects" / LAST_USED
    if candidates and last.exists():  # several projects: carry on with the one used most recently
        chosen = cwd / "projects" / last.read_text(encoding="utf-8").strip()
        if chosen in candidates:
            return Project.load(chosen)
    if not candidates:
        raise FileNotFoundError('No project found. Create one with: avd new "My Video"')
    names = ", ".join(c.name for c in candidates)
    raise FileNotFoundError(f"Several projects found ({names}). Pick one with --project projects/<name>")


def remember(proj: Project) -> None:
    """Note this project as the one in use, so the app reopens it next time."""
    try:
        (proj.root.parent / LAST_USED).write_text(proj.root.name, encoding="utf-8")
    except OSError:
        pass
