<p align="center">
  <img src="assets/branding/avd-banner.png" alt="AVD - AI Video Director" width="860">
</p>

# AI Video Director

Point it at a folder of photos and videos, give it your music, and it directs a film: it watches every
clip, listens to what is said, works out which moments matter, and cuts them together. Make a highlights film of a
party, a trip or a whole year, a story told through what people say, such as a tour or a documentary, or a short film
you acted out in the garden.

Everything runs on your own computer. Nothing is uploaded unless you choose an online planner, and that is sent only text.

![The library: every photo and video, by date](assets/screenshots/library.jpg)

**Status: early, but complete end to end.** Still rough: cuts are not yet timed to the music's beat, speaker
recognition is approximate, and the DaVinci Resolve import has not been tested across versions.

## Quick start

**Windows:** double-click `run.bat`. **Mac or Linux:** run `./run.sh`. The script installs what is missing, then opens
the app in your browser. Or do it by hand:

```bash
uv sync
uv run avd app
```

## How it works

1. **Scan** finds your photos and videos, sets aside copies, screenshots and memes, transcribes speech, groups faces
   and voices, and has a local vision model watch the clips. It looks closely at the best moments (laughter, cheering,
   the action and the reaction) so shots start and end where an editor would cut. *Quick* takes about half an hour,
   *Standard* watches everything, and *Deep* takes hours.
2. **Direct** hands all of that, as text, to a planning model. It picks the events and moments, and tells you what it
   chose, what it left out and why. A story film from up to an hour of footage is cut shot by shot, to a tenth of a
   second, from a log of who says what and when; it then plays the cut back to itself and fixes what is wrong. A
   longer library is read in parts and built from whole spoken passages.
   Sound recorded separately, on a pocket recorder or a clip-on microphone, is matched to the clips by ear: put the files
   in a source folder, and each shot uses the recording where it is clearly better than the camera. Flat "Log" drone
   footage is given normal colour.
3. **Make these changes** fine-tunes a cut you mostly like. Say what you want in plain words ("Bring back the shot of
   Sam blowing out the candles", "At 2:30, show the view from the top of the hill") and only those shots change.
   It can add, move, trim, silence or take out shots, and a request that only adds never costs
   you another shot.
4. **Render** makes an MP4 with speech levelled and music dipped under it, or exports a timeline (FCPXML) for
   DaVinci Resolve with every shot still editable.

![The script it wrote for a tour of Chernobyl](assets/screenshots/script.jpg)

## The app

![The timeline: the finished cut, shot by shot](assets/screenshots/timeline.jpg)

- **Project** – folders, dates, length, mood, notes about who is in it, music, title cards and output settings.
- **Scan** – choose a level, see how long it should take, and watch what it finds.
- **Library** – browse thousands of files, search spoken words and descriptions, mark *Must use* or *Don't use*.
- **People** – name people, merge or split look-alikes, and rank them from ★ Star to ○ Extra.
- **Film** – press *Direct*, follow each decision, ask for changes in words, read the script, then render or export.
- **Timeline** – play the film, trim, move, lock or remove shots, and *Rebuild* around your changes.
- **Photos** – the best photos of each day, week, month or year. Off until you tick it at the bottom of the Project tab.

Every step is also a command: see `uv run avd --help`.

## Privacy

Photos, frames and audio only go to models on this computer, unless you change that yourself. Planning is local too by
default. You can choose Claude or an OpenAI model to plan instead: the app asks first, then sends words only
(transcripts, descriptions, file names, dates, people's names and your notes), never a picture or a sound. The
model on this computer does all the watching and writes down what it sees. That needs your own API key, and the service charges your account.

A project saves as one `.avdp` file holding its settings, what the app learned and its preview frames, but not your
originals. These files and the `projects/` folder are git-ignored: never commit anyone's media, transcripts or face data.

## Requirements

Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) with the model that watches
and plans (about 6 GB):

```bash
ollama pull qwen3-vl:8b-instruct
```

An NVIDIA GPU makes everything much faster. The smaller models (Whisper, face, voice and sound recognition) download
on first use. A larger planner such as `qwen3:30b` judges events more steadily if you have the memory for it: set
`planner_model` in the project's settings, and `planner_think` to `false` for models that reason at length.

## Development

```bash
uv run pytest
```

Tests build their own synthetic media; no real footage is needed.

## Licence

[MIT](LICENSE)
