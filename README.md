<p align="center">
  <img src="assets/branding/avd-logo.png" alt="AVD - AI Video Director" width="420">
</p>

# AI Video Director (AVD)

Point it at a year of family photos and videos, give it your music, and it directs a highlights film:
it watches every clip, listens to what is said, works out which days mattered, and cuts the film together.
Everything runs on your own computer. No footage, audio, transcripts or faces are uploaded.

**Status: early but complete end to end.** It ingests, analyses, has local models watch and read everything, plans a
film from that, renders it, and exports a timeline for DaVinci Resolve. Still rough: cuts are not yet timed to the
music's beat, speaker recognition is approximate, and the Resolve import has not been tested
across versions.

## What it does

- **Ingest** – scans folders, reads capture dates and GPS (EXIF, QuickTime, WhatsApp/Android filenames), sets aside
  copies, stickers and anything outside the dates you choose.
- **Analysis** – sharpness, exposure, camera motion and shake over time; faces grouped into people; speech transcribed
  with word-level timing (Whisper, on your GPU if you have one); voices grouped so transcripts say who is talking.
- **Watching** – a vision model (Qwen3-VL, through [Ollama](https://ollama.com)) looks at every clip and photo and
  notes what happens, the setting, the occasion and how interesting it is. Memes, forwards, screenshots and documents
  are recognised and left out.
- **Moments** – a frame every few seconds is not enough to catch the first rip of the wrapping paper, so the app
  looks again where it matters. A sound tagger hears laughter, shrieks, cheering, gasps, crying and paper tearing,
  each to the half second. Around those instants (and bursts of movement, and the best moment the first look saw),
  the vision model is shown frames 0.4 seconds apart and logs the beats: setup, action, reaction, payoff. Each beat
  becomes a shot cut the way an editor would: in on the setup or just before the action, out once the reaction
  has played and the laughter has died down, never in the middle of someone's sentence. A reaction you can hear plays
  with its own sound. Shots are chosen for what happens in them; steadiness only rules out footage too shaky to watch.
  For a highlights film the close look covers the most promising clips of each event; for a story film, the clips
  the script wants to show and those where people can be heard reacting. Everything here stays on your computer.
- **Scan** – everything above happens on the Scan tab, all on your computer, at one of three levels, each shown
  with how long it should take. *Quick* makes a rough cut in about half an hour: big videos are sampled at their
  keyframes every two seconds (on the graphics card's video decoder), speech and pictures are analysed at the same
  time, only the most promising clip of each event is watched and the strongest moments looked at closely.
  *Standard* samples the same way but watches every clip and photo and looks closely at the three most promising
  clips of each event. *Deep* analyses every frame and looks closely at every video: hours on a big library. Each
  builds on what a quicker one found, and the scan says as it goes what it has found.
- **Directing** – Direct, on the Film tab, only decides. A planning model reads what the scan found, as text, with
  your description of your family, the mood you want and your cast list. It names each event and says why it
  matters, picks the headline events of the year and why, rates the moments, and says which events it left out.
- **Story films** – for a tour, a documentary or a vlog, choose *A story told through what is said*. The planning
  model reads every line spoken, with its exact time, picks whole passages (an explanation from its first word to its
  last, moved onto sentence boundaries so nobody is cut off), and writes them into a script with an outline and
  chapters. Moments (the action and the reaction, logged frame by frame) are offered to the script alongside the
  passages, so the film can show an occasion instead of only talking about it. Pictures between passages never play a fragment of someone talking: where their own sound would cut
  someone off, only the music is heard. Long passages cut away to the pictures being
  talked about while the words carry on; pictures over music carry the film from one place to the next.
- **The film** – speech cut on sentence boundaries, steady video over music, photos, and optional title cards. Speech
  is levelled all the way through each shot (a far voice lifted, a shriek held back, never clipping) and the
  music dips well under it. Sliders set how much of the film is photos and how much is people talking. Events fade in and out; shots within an event
  sometimes cross-fade.
- **Output** – an MP4 at the resolution, shape (landscape, portrait, 4:3, 16:10, square), quality and codec (H.264,
  H.265, AV1, MPEG-4) you choose, and a timeline (FCPXML) that DaVinci Resolve opens with every shot still editable.

## The app

**Windows:** double-click `run.bat`. **Mac or Linux:** run `./run.sh`.

The script installs what is missing (uv, which fetches Python and the app's parts; and, if you agree, the model),
then starts the app. Run it every time: after the first run it starts at once. Or do it by hand:

```bash
uv sync
uv run avd app
```

It opens in your browser and is served only to this computer. **Quit** (top right) closes it: it offers to save first, and asks whether anything still running should finish or stop.

- **Project** – name, folders to search and the dates to use, desired length, mood, notes about your family, output
  settings, title cards, music. Press **Go** to analyse.
- **Library** – thousands of photos and videos by date or folder; hover a video to scrub through it; search file names,
  spoken words and descriptions. Mark anything *Must use* or *Don't use*, or put it straight into the film.
- **People** – name people, merge the same person's different looks, and rank them: ★ Star, ✦ Co-star,
  ● Plot character, ○ Extra. The film favours moments with the highest-ranked people. Two people seen in the same
  frame are never grouped together; if a card still holds two look-alikes, *check faces* shows its faces so you can
  tick the ones that are someone else and split them off, and the split is remembered.
  Voices are grouped too. Tick *Behind the camera* on the voice of whoever usually films: it is heard but never
  seen, so its words are never taken for someone in the picture (the app's guess for that voice is otherwise the
  person on screen). When someone else filmed a clip, say who under *Filmed by* in the clip itself.
- **Film** – press *Direct* and watch it work: the stages, each decision as it is made, and the time left. A story
  film shows its script: outline, chapters and each passage with what is said. Then render, or export for Resolve
  (cutaways go on the track above, so the speaker's shot and sound stay underneath). *Open the full script* shows the
  whole film shot by shot (what is said, what is seen, what happens in each moment, every cutaway) with the planning model's approach, its reason
  for each passage, and every passage it considered; save it as text if you like.
- **Timeline** – the film left to right, with zoom. Press *Play* (or Space) to watch it with the music, and click the time
  ruler to jump. Drag a shot to slide it earlier or later, drag its ends to trim,
  click it to lock or remove it. *Rebuild* refills the film around your changes and never brings back what you removed.
  Cutaways show as small pictures inside a shot; remove any you do not want.
- **Photos** – photo highlights: the best few photos of each day, week, month or year (five a month makes a calendar).

Keyboard in the library: arrows move, Enter opens, `M` must use, `X` don't use, `I` / `O` mark the part to use.

The same steps are commands: `new`, `add`, `music`, `go`, `direct`, `edit`, `render`, `export`, `save`, `open`,
`status`, `people`, `name`. Run `uv run avd --help`.

## Project files

A project is saved as a single `.avdp` file: an ordinary zip holding its settings, everything the app learned, and
its preview frames (not your originals, and not rendered films). While open it lives unpacked under `projects/`.
Both are git-ignored: never commit anyone's media, transcripts or face data.

## Privacy

Photos, frames and audio are only ever given to models running on this computer. The app refuses to send a picture to
any other address unless you switch that on yourself. The planning step uses text only (descriptions and transcripts);
it also runs locally by default, and can be pointed at any OpenAI-compatible service with `planner_url` in the
project's settings if you prefer a larger model and accept that text leaving your machine.

**Planning with Claude or OpenAI (optional).** In the Project tab, *Who plans the film* can be set to Claude or to
an OpenAI model. The app asks first, then sends that company the words only: transcripts, the descriptions this
computer wrote, file names, dates, the names you gave people and your notes. No photo, video, frame or sound is
ever sent; watching stays local. Either reads the whole of a long trip at once, so it can build the story across
all of it. Both packages come with the app (`anthropic`, `openai`). Each service needs its own API key: paste it in
the Project tab (kept in `~/.config/avd`, never in a project), or set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`
(for Claude, `ant auth login` also works). Claude's models are chosen from a list. For OpenAI, type any model name,
or pick one from the list OpenAI gives once a key is to hand (asking sends only the key). The service charges your
account; answers are remembered, so running Direct again costs nothing unless something changed.

## Requirements and models

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU makes transcription and the models fast;
without one, transcription falls back to the CPU.

Downloaded on first use from their official sources and cached in `~/.cache/avd`: YuNet and SFace (face detection and
recognition, from OpenCV Zoo), Whisper (via faster-whisper), a WeSpeaker voice model and the CED-mini sound tagger
(about 48 MB; both from sherpa-onnx's releases, checked against their published checksums).

For *Let it direct*, install Ollama and pull the model (about 6 GB), which both watches and plans:

```bash
ollama pull qwen3-vl:8b-instruct
```

Other models can be set per project with `vision_model` and `planner_model`. A larger planner such as `qwen3:30b`
judges events more steadily if you have the memory for it; set `planner_think` to `false` with models that reason
at length before answering, or planning a year takes hours instead of minutes.

## Development

```bash
uv run pytest
```

Tests build their own synthetic media; no real footage is needed.
