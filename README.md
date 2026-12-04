# 🎬 VoiceCanvas: Images + Your Voice → Narrated MP4

Turn a set of images (for example lesson slides) into a narrated MP4 video. The narration can be
**your own cloned voice**, or **your real voice recorded while the slides play**. You can add gentle background
music and a spoken closing line. Everything runs **locally on your computer** with open-source tools,
so there are no API keys, no per-use costs and no uploads.

![VoiceCanvas header](docs/images/01_header.png)

> Prepared by [linkedin.com/in/pusulurisrinivasa](https://www.linkedin.com/in/pusulurisrinivasa/) ·
> © 2026 Srinivasa Pusuluri · [License](#️-license--copyright)

---

## ✨ Features at a glance

| Feature | What you get |
|---|---|
| 🖼️ **Images → slides** | JPG, PNG, WebP or HEIC files, in upload order (drag to reorder), automatically fitted to 1080p or 720p |
| 🗣️ **Voice cloning** | Each narration line is spoken in your voice, cloned from a 6–30 s sample |
| 🧠 **Choice of engines** | XTTS-v2, Chatterbox, Chatterbox-Turbo or Chatterbox Multilingual, each labelled with its licence |
| 🎛️ **Voice lab** | Presets, sampling settings, speed, seed, voice "polish" (smoothing), noise clean-up, instant **Test voice** |
| ⏸️ **Pause after each line** | Holds each image for extra seconds after its line is spoken |
| 👋 **Closing statement** | "Thank you for watching…" in the same voice, on a generated end card or your last image |
| 🎶 **Background music** | Rain, ocean, forest, ambient pad or music box, generated locally and royalty-free, and lowered automatically while you speak |
| 🎤 **Record my own voice** | Plays a silent video with teleprompter captions while recording your mic, then lines your recording up with the video exactly |
| ⬇️ **Download** | Preview the H.264/AAC MP4 in the browser and download it |

---

## 🚀 Quick start

```bash
git clone https://github.com/srinipusuluri/VoiceCanvas.git
cd VoiceCanvas
./run.sh                      # XTTS-v2 engine
./run.sh --with-chatterbox    # also installs the MIT-licensed Chatterbox engines (one time)
```

`run.sh` creates a Python 3.11 virtual environment, installs the requirements and opens the app in your browser
(http://127.0.0.1:7860, or the next free port).

**Requirements:** macOS (Apple Silicon tested) or Linux, `python3.11` and `ffmpeg`:

```bash
brew install python@3.11 ffmpeg
```

The first run downloads the voice model (XTTS-v2 is about 1.8 GB). After that the app works offline.

---

## 📖 How each feature works

### 1. Add your images

![Add images](docs/images/02_images.png)

- Drop images in. **Slides follow the order you add them.** Drag rows in the file list to reorder them,
  or tick *Sort by filename* (natural sort, so `photo 2` comes before `photo 10`).
- The gallery shows the **final slide order**: line 1 of the narration goes with image 1, and so on.
- Photos are rotated using their EXIF data, scaled down and letterboxed to 16:9. Full-resolution phone photos and HEIC files are fine.

### 2. Your voice sample

![Voice sample](docs/images/08_voice_sample.png)

Record with the microphone or upload **6–30 seconds of clear speech** (any format: m4a, mp3, wav, webm…).
Silence at the start is trimmed, and the sample is filtered and loudness-normalised before cloning.
Chatterbox-Turbo needs a sample longer than 5 seconds.

### 3. Write the narration and set the pause

![Narration and pause](docs/images/03_narration.png)

- **One line per image.** A blank line makes a silent slide; its length is set in ⚙️ Video settings.
- The badge turns green when the number of images and lines match.
- **⏸️ Pause after each line** keeps the image on screen for that many extra seconds after the line is spoken.
- Long lines are split at sentence boundaries automatically, so no text is cut off.

### 4. Closing statement (optional)

![Closing statement](docs/images/04_closing.png)

This adds a sign-off such as *"Thank you for watching, and see you in the next video!"*, spoken in the **same
cloned voice with the same settings**. You can show it on a generated end card or keep your last image on screen:

![Generated end card](docs/images/13_end_card.jpg)

### 5. Background music

![Background music](docs/images/05_music.png)

There are five calm tracks suited to learning: 🌧️ Gentle rain, 🌊 Ocean waves, 🌲 Forest stream & birds,
🎹 Calm ambient pad and 🎵 Soft music box. They are **synthesised in code** (`music.py`) the first time the app runs,
so there is nothing to download and no copyright to worry about.

- **Preview** a track before choosing it, and set its **volume**.
- **Lower music while I speak** dips the music under your narration automatically (sidechain ducking).
- The music fades in and out and loops smoothly for any video length.

### 6. 🎛️ Voice lab: choose an engine and try variations

| XTTS-v2 settings | Chatterbox settings |
|---|---|
| ![Voice lab XTTS](docs/images/06_voice_lab_xtts.png) | ![Voice lab Chatterbox](docs/images/07_voice_lab_chatterbox.png) |

**Voice-cloning engines** (rights shown in brackets in the app):

| Engine | Rights / licence | Languages | Notes |
|---|---|---|---|
| **XTTS-v2** (Coqui) | Coqui Public Model License: **personal / non-commercial use only** | 14 | Best multilingual cloning; fast (about 2 s per sentence) |
| **Chatterbox** (Resemble AI) | **MIT**: free for any use, **commercial use allowed** | English | Very natural; emotion "exaggeration" control |
| **Chatterbox-Turbo** | **MIT**: free, commercial use allowed | English | Smallest and fastest Chatterbox model |
| **Chatterbox Multilingual** | **MIT**: free, commercial use allowed | 23 | Includes Hindi, Arabic, Chinese and Japanese |

**Settings:**

| Setting | Effect |
|---|---|
| Presets | Balanced, 🎓 Slow & clear (teaching), 🧊 Stable, 🎭 Expressive, ⚡ Brisk |
| 🌡️ Temperature | Low is calm and consistent; high is expressive and varied |
| 🐢⚡ Speed | Speaking rate (Chatterbox output is time-stretched without changing pitch) |
| 🎯 Top-p / 🔢 Top-k (XTTS) | Lower values give safer, more stable pronunciation |
| 🔁 Repetition penalty (XTTS) | Higher values mean fewer stutters and repeated sounds |
| 🧬 Sample seconds (XTTS) | How much of your recording shapes the voice style |
| 🎭 Exaggeration (Chatterbox) | Emotion intensity |
| 🧭 CFG / pace (Chatterbox) | Lower is slower and more deliberate; around 0.3 suits teaching |
| 🎲 Seed | The same seed and settings give the same take; -1 picks a random seed |
| ✨ Voice polish | Smoothing after generation: Natural, Smooth, Warm, Clear or Studio (EQ, de-esser, compressor, loudness levelling) |
| 🧹 Clean background noise | FFT noise reduction on your sample before cloning |

Press **🎧 Test voice** to hear one sentence with the current settings in a few seconds, then make the full video.
The finished-video card lists the engine, polish and seed, so you can repeat a take you liked.

### 7. Create, watch and download

![Your images and narration](docs/images/11_your_images_and_narration.png)

![Your result](docs/images/12_your_result.png)

Click **✨ Create my video**. Progress is shown for each slide, and the summary card lists the slide count, length,
size, music and voice settings. Preview the video in the page, or use **⬇️ Download MP4**.
Videos are also saved in `outputs/`, which keeps the 20 newest.

### 8. 🎤 Record my own voice (no AI voice)

![Record my own voice](docs/images/09_record_tab.png)

1. **🎞️ Make silent video** builds your slides with each line shown as a **teleprompter caption**, plus a
   "Next:" hint and a slide counter. A slide stays up long enough to read its line, plus your pause setting.

   ![Teleprompter frame](docs/images/14_teleprompter_frame.jpg)

2. **🔴 Record over video** starts a 3-2-1 countdown. The video then plays and your microphone records from the same
   moment. The app measures the small start-up delay in the browser and trims it, so your voice lines up exactly.
   When the video ends, recording continues for 5 more seconds so a last sentence isn't clipped; press **Stop** any time.
   You can also upload a narration you recorded elsewhere. Whichever take is newest, recording or upload, is used.
3. **🎬 Combine & create final MP4** puts **your whole recording** on the caption-free video:
   - If you talk past the end, the last slide is held so nothing is cut.
   - *Light clean-up* is optional. With it off, your original audio is used untouched.
   - Background music is optional, and a **sync nudge** (±500 ms) is available for fine-tuning.

---

## 🧩 How it works

```
images ──► Pillow (EXIF rotate, fit, letterbox) ──┐
narration ─► TTS engine (XTTS-v2 / Chatterbox) ───┼─► ffmpeg: one clip per slide ─► concat ─► + music (ducked) ─► MP4
your voice sample ─► ffmpeg clean-up ─────────────┘
```

| File | Role |
|---|---|
| `app.py` | Gradio UI and pipelines (AI voice and record mode) |
| `tts_engine.py` | XTTS-v2 engine, presets, text chunking, engine switching, Chatterbox client |
| `chatterbox_worker.py` | Chatterbox runs in its own environment (`.venv-chatterbox`) because it needs different torch and transformers versions |
| `video.py` | ffmpeg and Pillow helpers: clips, concat, music ducking, voice polish, end card |
| `music.py` | Procedural background music (numpy/scipy), seamless loops |
| `recorder.py` | Record mode: teleprompter, silent video, in-browser recorder (JavaScript), lining up and combining |
| `run.sh` | Creates or updates the virtual environments and launches the app |

**Options:** `XTTS_DEVICE=mps` tries the Apple GPU for XTTS (experimental). `CHATTERBOX_DEVICE=mps` does the same for Chatterbox.

**Tested versions** (macOS arm64, Python 3.11):

| Package | Version | Note |
|---|---|---|
| torch / torchaudio | 2.11 | |
| coqui-tts | 0.28 | |
| transformers | 5.2 | Newer versions break XTTS generation |
| gradio | 6.x | |
| chatterbox-tts | 0.1.7 | Installed in its own environment |

---

## ⚖️ License & copyright

**Copyright © 2026 Srinivasa Pusuluri.**

- **This project's own source code** (`*.py`, `run.sh`, docs) is released under the **[MIT License](LICENSE)**. Third-party notices are in [NOTICE](NOTICE).
- **Third-party models and libraries keep their own licences.** Using this app does **not** change them:

| Component | Licence | What it means for you |
|---|---|---|
| Coqui **XTTS-v2** model weights | [Coqui Public Model License](https://coqui.ai/cpml) | **Non-commercial use only.** Running the app with XTTS-v2 accepts the CPML (`COQUI_TOS_AGREED=1` is set for you) |
| `coqui-tts` library | MPL-2.0 | |
| **Chatterbox** models and library (Resemble AI) | MIT | Commercial use allowed. Output carries an inaudible Perth watermark |
| Gradio, PyTorch, Pillow, NumPy, SciPy | Apache-2.0 / BSD / HPND | Permissive |
| FFmpeg | LGPL/GPL (installed separately) | |
| Background music | Generated by this project's code | Covered by this project's MIT licence; no third-party audio |

**Use voice cloning responsibly.** Only clone voices you own or have explicit permission to use.
Don't use the app to impersonate or deceive anyone.

---

<p align="center">Prepared by <a href="https://www.linkedin.com/in/pusulurisrinivasa/">linkedin.com/in/pusulurisrinivasa</a></p>

---

## 📬 Connect with me

Suggestions, questions or job opportunities? Reach me on LinkedIn: **[Srinivasa Pusuluri](https://www.linkedin.com/in/pusulurisrinivasa/)**
