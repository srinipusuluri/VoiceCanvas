"""Gradio UI: images + your voice sample + narration text -> narrated MP4."""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import re
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr
from gradio import utils as gr_utils
from PIL import Image, ImageOps

import music
import recorder
import tts_engine
import video

OUTPUT_DIR = Path(__file__).parent / "outputs"
KEEP_OUTPUTS = 20
RESOLUTIONS = {"1080p": (1920, 1080), "720p": (1280, 720)}


def _natural_key(p: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(p).name)]


def order_images(paths, sort_by_name: bool) -> list[str]:
    paths = [p if isinstance(p, str) else p.name for p in (paths or [])]
    return sorted(paths, key=_natural_key) if sort_by_name else paths


def parse_narrations(text: str, n_images: int) -> tuple[list[str], list[str]]:
    lines = (text or "").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    warnings = []
    if len(lines) > n_images:
        warnings.append(f"{len(lines) - n_images} extra narration line(s) ignored.")
        lines = lines[:n_images]
    elif len(lines) < n_images:
        warnings.append(f"{n_images - len(lines)} image(s) have no narration and will be silent.")
    lines += [""] * (n_images - len(lines))
    # Lines with no letters/digits ("...", "—", emoji) would make XTTS babble: treat as blank.
    return [ln.strip() if re.search(r"\w", ln) else "" for ln in lines], warnings


def preview(paths, sort_by_name):
    ordered = order_images(paths, sort_by_name)
    items = []
    for i, p in enumerate(ordered):
        thumb = p
        if Path(p).suffix.lower() in (".heic", ".heif"):  # browsers can't show HEIC
            try:
                with Image.open(p) as im:
                    thumb = ImageOps.exif_transpose(im).convert("RGB")
                    thumb.thumbnail((400, 400))
            except Exception:
                pass
        items.append((thumb, f"{i + 1}. {Path(p).name}"))
    return items


def counter(paths, text):
    n = len(paths or [])
    m = len((text or "").rstrip().splitlines()) if (text or "").strip() else 0
    if n == 0:
        return "<div class='pill pill-idle'>📷 Add images to get started</div>"
    if n == m:
        return f"<div class='pill pill-ok'>✅ {n} images · {m} lines — perfectly matched</div>"
    return f"<div class='pill pill-warn'>⚠️ {n} images · {m} lines — one line per image</div>"


def prune_outputs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    for pattern, keep in (("*.mp4", KEEP_OUTPUTS), ("voicetest_*.wav", 10)):
        files = sorted(OUTPUT_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            old.unlink(missing_ok=True)


def stamp() -> str:
    """Unique, sortable name part: date-time plus a short random suffix."""
    return f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"


SETTING_KEYS = ["temperature", "top_p", "top_k", "repetition_penalty", "speed", "gpt_cond_len", "sound_norm_refs"]
DEFAULT_POLISH = "🎙️ Natural"
DEFAULT_OUTRO = "Thank you for watching, and see you in the next video!"
OUTRO_VISUALS = ["🎨 Thank-you end card", "🖼️ Keep last image"]
TEST_SENTENCE = "Hello! This is how my cloned voice sounds with these settings. Let's learn something new today."


def prepare_reference(voice, wd: Path, denoise: bool, engine_label=None) -> str:
    ref = str(wd / "ref.wav")
    secs = video.convert_reference_audio(voice, ref, denoise=bool(denoise))
    need = tts_engine.min_reference_seconds(engine_label)
    if secs < need:
        raise gr.Error(f"Voice sample is only {secs:.1f}s after trimming silence; this engine needs more than "
                       f"{need:.0f}s (6–30s recommended).")
    if secs < 6:
        gr.Warning(f"Voice sample is {secs:.1f}s. 6–30s of clear speech clones better.")
    return ref


def test_voice(voice, test_text, narration, lang_label, temperature, top_p, top_k, repetition_penalty,
               speed, gpt_cond_len, sound_norm_refs, seed_val, polish, denoise,
               engine_label=tts_engine.DEFAULT_ENGINE, exaggeration=0.5, cfg_weight=0.5,
               progress=gr.Progress()):
    """Speak one sentence with the current Voice-lab settings, for quick A/B comparisons."""
    if not voice:
        raise gr.Error("Upload or record your voice sample first (step 2).")
    text = (test_text or "").strip() or next(
        (ln.strip() for ln in (narration or "").splitlines() if re.search(r"\w", ln)), TEST_SENTENCE)
    settings = dict(zip(SETTING_KEYS, [temperature, top_p, top_k, repetition_penalty, speed,
                                       gpt_cond_len, sound_norm_refs]))
    settings.update(exaggeration=exaggeration, cfg_weight=cfg_weight)
    lang = tts_engine.language_code(lang_label)
    try:
        with tempfile.TemporaryDirectory(prefix="voicetest_") as work:
            wd = Path(work)
            progress(0.1, desc="Preparing your voice sample…")
            ref = prepare_reference(voice, wd, denoise, engine_label)
            progress(0.3, desc="Loading the voice engine (first use downloads the model)…")
            tts_engine.prepare(engine_label)
            progress(0.5, desc="Speaking…")
            used_seed = tts_engine.seed(int(seed_val), engine_label)
            tmp = str(wd / "test.wav")
            tts_engine.synthesize_to_wav(text, ref, lang, tmp, settings, engine_label)
            video.polish_voice(tmp, polish)
            OUTPUT_DIR.mkdir(exist_ok=True)
            out = OUTPUT_DIR / f"voicetest_{stamp()}.wav"
            shutil.move(tmp, out)
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    eng = engine_label.split(" (")[0]
    if tts_engine.engine_key(engine_label) == tts_engine.XTTS:
        knobs_txt = f"top-p {float(top_p):.2f} · top-k {int(top_k)}"
    else:
        knobs_txt = f"exaggeration {float(exaggeration):.2f} · CFG {float(cfg_weight):.2f}"
    note = (f"<div class='pill pill-idle'>🧠 {eng} · 🎲 seed {used_seed} · temp {float(temperature):.2f} · "
            f"{knobs_txt} · speed {float(speed):.2f}× · {polish}</div>")
    return str(out), note


ENGINE_NOTES = {
    "xtts": ("🟡", "Best multilingual cloning. <b>Licence: Coqui Public Model License</b>: personal, "
                  "educational and non-commercial use only; don't sell or monetize the output."),
    "cb_standard": ("🟢", "Very natural English with an emotion control. <b>Licence: MIT</b>: free for any use, "
                         "including commercial. Audio carries Resemble's inaudible Perth watermark."),
    "cb_turbo": ("🟢", "Smaller and faster English model. <b>Licence: MIT</b>: free for any use, including "
                      "commercial. Perth watermark. Exaggeration/CFG are ignored by Turbo."),
    "cb_multilingual": ("🟢", "23 languages incl. Hindi, Arabic, Chinese, Japanese. <b>Licence: MIT</b>: free for "
                             "any use, including commercial. Perth watermark."),
}


def engine_info(label):
    key = tts_engine.engine_key(label)
    icon, text = ENGINE_NOTES[key]
    extra = ""
    if key != "xtts" and not tts_engine.chatterbox_available():
        extra = " <b>⚠️ Not installed yet: run <code>./run.sh --with-chatterbox</code>.</b>"
    elif key != "xtts":
        extra = " First use downloads the model (about 1–3 GB)."
    return f"<div class='engine-note'>{icon} {text}{extra}</div>"


def on_engine_change(label, current_lang):
    is_cb = tts_engine.engine_key(label) != tts_engine.XTTS
    langs = tts_engine.languages_for(label)
    lang_value = current_lang if current_lang in langs else "English"
    return (engine_info(label), gr.update(visible=is_cb), gr.update(visible=not is_cb),
            gr.update(visible=not is_cb), gr.update(visible=not is_cb),
            gr.update(choices=langs, value=lang_value))


def apply_preset(name):
    v = tts_engine.preset_values(name)
    return [gr.update(value=v[k]) for k in SETTING_KEYS + ["exaggeration", "cfg_weight"]]


def generate(images, voice, narration, lang_label, default_secs, resolution, sort_by_name=False,
             music_label=music.NONE, music_volume=25, duck=True, pause_after=video.TAIL,
             temperature=0.75, top_p=0.85, top_k=50, repetition_penalty=5.0, speed=1.0,
             gpt_cond_len=30, sound_norm_refs=False, seed_val=1234, polish=DEFAULT_POLISH, denoise=False,
             outro_on=False, outro_text=DEFAULT_OUTRO, outro_visual=OUTRO_VISUALS[0],
             engine_label=tts_engine.DEFAULT_ENGINE, exaggeration=0.5, cfg_weight=0.5,
             progress=gr.Progress()):
    settings = dict(zip(SETTING_KEYS, [temperature, top_p, top_k, repetition_penalty, speed,
                                       gpt_cond_len, sound_norm_refs]))
    settings.update(exaggeration=exaggeration, cfg_weight=cfg_weight)
    used_seed = None
    ordered = order_images(images, sort_by_name)
    if not ordered:
        raise gr.Error("Please upload at least one image.")
    texts, warns = parse_narrations(narration, len(ordered))
    for w in warns:
        gr.Warning(w)
    outro_text = (outro_text or "").strip()
    outro = bool(outro_on) and bool(re.search(r"\w", outro_text))
    needs_voice = any(texts) or outro
    if needs_voice and not voice:
        raise gr.Error("Please upload or record a voice sample (6–30 seconds). It is needed for narration and the closing statement; untick the closing statement for a music-only video.")

    lang = tts_engine.language_code(lang_label)
    size = RESOLUTIONS.get(resolution, (1920, 1080))
    n = len(ordered)
    total_steps = 2 * n + 2 + (2 if outro else 0)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"slideshow_{stamp()}.mp4"

    try:
        with tempfile.TemporaryDirectory(prefix="slideshow_") as work:
            wd = Path(work)
            ref = None
            if needs_voice:
                progress(0, desc="Preparing your voice sample…")
                ref = prepare_reference(voice, wd, denoise, engine_label)
                progress(1 / total_steps, desc="Loading voice model (first run downloads ~1.8 GB)…")
                tts_engine.prepare(engine_label)
                used_seed = tts_engine.seed(int(seed_val), engine_label)

            clips = []
            step = 1
            for i, (img, text) in enumerate(zip(ordered, texts)):
                jpg = video.normalize_image(img, str(wd / f"img_{i:03d}.jpg"), size)
                audio, duration = None, float(default_secs)
                if text:
                    step += 1
                    progress(step / total_steps, desc=f"Speaking narration {i + 1}/{n}…")
                    audio = str(wd / f"narr_{i:03d}.wav")
                    secs = tts_engine.synthesize_to_wav(text, ref, lang, audio, settings, engine_label)
                    video.polish_voice(audio, polish)
                    duration = video.LEAD + secs + max(float(pause_after), 0.0)
                else:
                    step += 1
                step += 1
                progress(step / total_steps, desc=f"Rendering clip {i + 1}/{n}…")
                clip = str(wd / f"clip_{i:03d}.mp4")
                video.make_clip(jpg, audio, clip, duration, size)
                clips.append(clip)

            if outro:
                step += 1
                progress(step / total_steps, desc="Speaking closing statement…")
                audio = str(wd / "narr_outro.wav")
                secs = tts_engine.synthesize_to_wav(outro_text, ref, lang, audio, settings, engine_label)
                video.polish_voice(audio, polish)
                if outro_visual == OUTRO_VISUALS[1]:
                    card = str(wd / f"img_{n - 1:03d}.jpg")
                else:
                    card = video.make_end_card(outro_text, str(wd / "end_card.jpg"), size)
                clip = str(wd / "clip_outro.mp4")
                video.make_clip(card, audio, clip, video.LEAD + secs + max(float(pause_after), 1.0), size)
                clips.append(clip)

            progress((total_steps - 1) / total_steps, desc="Joining clips…")
            track = music.track_path(music_label)
            if track:
                joined = str(wd / "joined.mp4")
                video.concat_clips(clips, joined, work)
                progress((total_steps - 0.5) / total_steps, desc="Mixing background music…")
                video.add_background_music(joined, track, str(out_path),
                                           volume=float(music_volume) / 100, duck=bool(duck))
            else:
                video.concat_clips(clips, str(out_path), work)
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e

    prune_outputs()
    secs = video.media_duration(str(out_path))
    mb = out_path.stat().st_size / 1e6
    narrated = sum(1 for t in texts if t)
    summary = (
        f"<div class='done-card'>✨ <b>Your video is ready!</b><br>"
        f"<span>🖼️ {n} slides{' + outro' if outro else ''}</span><span>🗣️ {narrated} narrated</span>"
        f"<span>⏱️ {int(secs // 60)}:{int(secs % 60):02d}</span><span>📦 {mb:.1f} MB</span>"
        f"<span>🎶 {music_label if track else 'no music'}</span>"
        + (f"<span>🧠 {engine_label.split(' (')[0]} · 🎛️ {polish} · seed {used_seed}</span>"
           if used_seed is not None else "")
        + "</div>"
    )
    return str(out_path), str(out_path), summary


def music_preview(label):
    path = music.track_path(label)
    return gr.update(value=path, visible=bool(path))


# ---------------- "Record my own narration" mode ----------------

SESSIONS_DIR = OUTPUT_DIR / "record_sessions"


def make_silent(images, narration, default_secs, resolution, sort_by_name, pause_after,
                outro_on, outro_text, outro_visual, min_secs, progress=gr.Progress()):
    ordered = order_images(images, sort_by_name)
    if not ordered:
        raise gr.Error("Please upload at least one image.")
    texts, _ = parse_narrations(narration, len(ordered))
    size = RESOLUTIONS.get(resolution, (1920, 1080))
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    for old in sorted(SESSIONS_DIR.iterdir(), key=lambda q: q.stat().st_mtime, reverse=True)[5:]:
        shutil.rmtree(old, ignore_errors=True)
    sess = SESSIONS_DIR / f"session_{stamp()}"
    sess.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix="silent_") as work:
            wd = Path(work)
            slides = []
            for i, (img, text) in enumerate(zip(ordered, texts)):
                progress(i / (len(ordered) + 2), desc=f"Preparing slide {i + 1}/{len(ordered)}…")
                jpg = video.normalize_image(img, str(wd / f"img_{i:03d}.jpg"), size)
                secs = recorder.slide_seconds(text, min_secs if text else default_secs, pause_after)
                slides.append((jpg, text, secs))
            otext = (outro_text or "").strip()
            if outro_on and re.search(r"\w", otext):
                card = (slides[-1][0] if outro_visual == OUTRO_VISUALS[1]
                        else video.make_end_card(otext, str(wd / "end_card.jpg"), size))
                slides.append((card, otext, recorder.slide_seconds(otext, 3, max(float(pause_after), 1.0))))
            progress(0.9, desc="Rendering silent video + teleprompter…")
            clean, prompter = str(sess / "silent.mp4"), str(sess / "teleprompter.mp4")
            total = recorder.build_silent_videos(slides, wd, clean, prompter, size)
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    state = {"clean": clean, "prompter": prompter, "seconds": total}
    return recorder.player_html(prompter, total), state, clean, None, "", None, None


def on_recorded(evt: gr.EventData):
    data = getattr(evt, "_data", None) or {}
    path = data.get("path")
    if not path:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    upload_root = Path(gr_utils.get_upload_folder()).resolve()
    if not Path(path).resolve().is_relative_to(upload_root):
        raise gr.Error("Ignoring a recording from an unexpected location.")
    take = {"path": path, "offset": float(data.get("offset") or 0.0)}
    note = (f"<div class='pill pill-ok'>🎙️ Take saved · sync offset {take['offset'] * 1000:.0f} ms measured "
            f"· played {float(data.get('played') or 0):.1f}s</div>")
    return take, path, note, None  # clear any older uploaded file so this newest take is used


def combine(state, take, uploaded, nudge_ms, cleanup, add_music, music_label, music_volume, duck,
            progress=gr.Progress()):
    if not state or not Path(state.get("clean", "")).exists():
        raise gr.Error("Make the silent video first (step ①).")
    if uploaded:
        rec, offset, source = uploaded, 0.0, "uploaded file"
    elif take:
        rec, offset, source = take["path"], take["offset"], "browser recording"
    else:
        raise gr.Error("Record your narration over the video (step ②), or upload an audio file.")
    out_path = OUTPUT_DIR / f"my_voice_{stamp()}.mp4"
    try:
        with tempfile.TemporaryDirectory(prefix="combine_") as work:
            wd = Path(work)
            progress(0.2, desc="Lining up your voice with the video…")
            track = music.track_path(music_label) if add_music else None
            target = str(wd / "voiced.mp4") if track else str(out_path)
            info = recorder.combine_recording(state["clean"], rec, target, wd, offset, nudge_ms, bool(cleanup))
            if track:
                progress(0.7, desc="Mixing background music…")
                video.add_background_music(target, track, str(out_path),
                                           volume=float(music_volume) / 100, duck=bool(duck))
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    prune_outputs()
    secs = video.media_duration(str(out_path))
    extended = info["voice_seconds"] > info["video_seconds"] + 0.05
    summary = (
        f"<div class='done-card'>✨ <b>Your own-voice video is ready!</b><br>"
        f"<span>🎤 {source}, used in full ({info['voice_seconds']:.1f}s)</span>"
        f"<span>⏱️ {int(secs // 60)}:{int(secs % 60):02d}</span>"
        f"<span>🎯 sync: trimmed {info['trimmed_start'] * 1000:.0f} ms</span>"
        + ("<span>🖼️ last slide held longer so none of your voice is cut</span>" if extended else "")
        + f"<span>🎶 {music_label if track else 'no music'}</span></div>"
    )
    return str(out_path), str(out_path), summary


CSS = """
.gradio-container {max-width: 1200px !important; margin: auto;}
#hero {border-radius: 22px; padding: 28px 32px; color: #fff;
  background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 45%, #db2777 100%);
  box-shadow: 0 12px 40px rgba(79,70,229,.30); position: relative; overflow: hidden;}
#hero::after {content: "🎬"; position: absolute; right: 28px; top: 6px; font-size: 110px; opacity: .18;}
#hero h1 {margin: 0 0 6px; font-size: 2.1rem; color: #fff !important;}
#hero p {margin: 0; opacity: .92; font-size: 1.05rem; color: #fff !important;}
#hero .chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
#hero .chips span {background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
  padding: 4px 12px; border-radius: 999px; font-size: .85rem;}
.step {border-radius: 18px !important; padding: 6px !important;
  border: 1px solid rgba(124,58,237,.18) !important; box-shadow: 0 4px 18px rgba(0,0,0,.05);}
.step-title {font-weight: 700; font-size: 1.05rem; margin: 6px 4px 2px !important;}
.step-title .num {display: inline-flex; width: 28px; height: 28px; border-radius: 50%;
  align-items: center; justify-content: center; margin-right: 8px; color: #fff; font-size: .9rem;
  background: linear-gradient(135deg, #6366f1, #db2777);}
.hint {opacity: .7; font-size: .88rem; margin: 0 4px 6px !important;}
.pill {display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: .9rem;}
.pill-ok {background: #dcfce7; color: #166534;} .pill-warn {background: #fef3c7; color: #92400e;}
.pill-idle {background: #e0e7ff; color: #3730a3;}
#music-choices label, #preset-choices label, #engine-choices label {border-radius: 14px !important; padding: 10px 14px !important;}
#create-btn {font-size: 1.15rem !important; padding: 14px !important; border-radius: 14px !important;
  background: linear-gradient(120deg, #4f46e5, #7c3aed, #db2777) !important; border: none !important;
  box-shadow: 0 8px 24px rgba(124,58,237,.35); transition: transform .15s ease;}
#create-btn:hover {transform: translateY(-2px) scale(1.01);}
.done-card {border-radius: 16px; padding: 14px 18px; font-size: 1rem;
  background: linear-gradient(120deg, rgba(99,102,241,.12), rgba(219,39,119,.12));}
.engine-note {font-size: .88rem; padding: 8px 12px; border-radius: 12px; margin: 4px; background: rgba(124,58,237,.08);}
.done-card span {display: inline-block; margin: 8px 14px 0 0; font-size: .92rem;}
@keyframes recblink {50% {opacity: .2;}}
footer {display: none !important;}
#app-footer {text-align: center; margin: 28px 0 8px; padding: 16px; border-radius: 16px; font-size: .95rem;
  background: linear-gradient(120deg, rgba(79,70,229,.08), rgba(219,39,119,.08));}
#app-footer a {font-weight: 700; color: #7c3aed; text-decoration: none;}
#app-footer a:hover {text-decoration: underline;}
"""

FOOTER = """
<div id="app-footer">
  Prepared by <a href="https://www.linkedin.com/in/pusulurisrinivasa/" target="_blank" rel="noopener">
  linkedin.com/in/pusulurisrinivasa</a> &nbsp;·&nbsp; Built with Gradio, Coqui XTTS-v2, Chatterbox, ffmpeg &amp; Pillow
</div>
"""

HERO = """
<div id="hero">
  <h1>Images + My Voice → MP4</h1>
  <p>Turn your pictures into a narrated lesson, spoken in <b>your own cloned voice</b>, with calm background music.</p>
  <div class="chips"><span>🖼️ Up to ~10 images</span><span>🗣️ Voice cloning (XTTS-v2 · Chatterbox MIT)</span>
  <span>🎶 Built-in study music</span><span>🔒 100% local & open source</span></div>
</div>
"""


def _step(num: int, title: str, hint: str) -> None:
    gr.HTML(f"<div class='step-title'><span class='num'>{num}</span>{title}</div><p class='hint'>{hint}</p>")


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Images + My Voice → MP4", delete_cache=(3600, 86400)) as demo:
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                with gr.Group(elem_classes="step"):
                    _step(1, "Add your images", "Slides follow the order you add them. Drag files in the list to reorder; the preview shows the final order.")
                    images = gr.File(file_count="multiple", file_types=["image", ".heic", ".heif"],
                                     type="filepath", show_label=False, height=150,
                                     allow_reordering=True)
                    sort_by_name = gr.Checkbox(value=False, label="Sort by filename instead (photo 2 before photo 10)")
                    gallery = gr.Gallery(show_label=False, columns=5, height=230, object_fit="cover")
                with gr.Group(elem_classes="step"):
                    _step(2, "Record or upload your voice", "6–30 seconds of clear speech in a quiet room works best.")
                    voice = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False)
                with gr.Group(elem_classes="step"):
                    _step("🎛️", "Voice lab: try variations",
                          "Pick a preset or tweak the knobs, then press Test voice to hear one sentence before making the video.")
                    engine = gr.Radio(list(tts_engine.ENGINES), value=tts_engine.DEFAULT_ENGINE,
                                      label="🧠 Voice-cloning engine (licence / rights in brackets)",
                                      elem_id="engine-choices")
                    engine_note = gr.HTML(engine_info(tts_engine.DEFAULT_ENGINE))
                    preset = gr.Radio(list(tts_engine.PRESETS), value="⚖️ Balanced (default)", show_label=False,
                                      elem_id="preset-choices")
                    d = tts_engine.DEFAULT_SETTINGS
                    with gr.Accordion("Cloning & generation knobs", open=False):
                        with gr.Row(visible=False) as cb_row:
                            exaggeration = gr.Slider(0.0, 1.5, value=d["exaggeration"], step=0.05,
                                                     label="🎭 Exaggeration (Chatterbox)",
                                                     info="Emotion intensity: 0.5 natural, higher = more dramatic")
                            cfg_weight = gr.Slider(0.0, 1.0, value=d["cfg_weight"], step=0.05,
                                                   label="🧭 CFG / pace (Chatterbox)",
                                                   info="Lower = slower, more deliberate; ~0.3 suits teaching")
                        with gr.Row():
                            temperature = gr.Slider(0.1, 1.2, value=d["temperature"], step=0.05, label="🌡️ Temperature",
                                                    info="Low = calm & consistent · High = expressive & varied")
                            speed = gr.Slider(0.6, 1.5, value=d["speed"], step=0.05, label="🐢⚡ Speed",
                                              info="Speaking rate (1.0 = natural)")
                        with gr.Row() as xtts_row1:
                            top_p = gr.Slider(0.5, 1.0, value=d["top_p"], step=0.01, label="🎯 Top-p",
                                              info="Lower = safer, flatter delivery")
                            top_k = gr.Slider(1, 100, value=d["top_k"], step=1, label="🔢 Top-k",
                                              info="Lower = more stable pronunciation")
                        with gr.Row() as xtts_row2:
                            repetition_penalty = gr.Slider(1.0, 15.0, value=d["repetition_penalty"], step=0.5,
                                                           label="🔁 Repetition penalty",
                                                           info="Higher = fewer stutters / repeated sounds")
                            gpt_cond_len = gr.Slider(3, 30, value=d["gpt_cond_len"], step=1,
                                                     label="🧬 Sample seconds used for style",
                                                     info="How much of your recording shapes the voice style")
                        with gr.Row():
                            seed_val = gr.Number(value=1234, precision=0, label="🎲 Seed (-1 = random each time)",
                                                 info="Same seed + settings = same take")
                            sound_norm_refs = gr.Checkbox(value=d["sound_norm_refs"],
                                                          label="Normalize sample loudness before cloning")
                    with gr.Row():
                        polish = gr.Radio(list(video.VOICE_POLISH), value=DEFAULT_POLISH,
                                          label="✨ Voice polish (smoothing)")
                    denoise = gr.Checkbox(value=False, label="🧹 Clean background noise from my sample")
                    test_text = gr.Textbox(lines=1, label="Test sentence (blank = first narration line)",
                                           placeholder=TEST_SENTENCE)
                    with gr.Row():
                        test_btn = gr.Button("🎧 Test voice", variant="secondary")
                        reset_btn = gr.Button("↺ Reset to defaults", variant="secondary")
                    test_note = gr.HTML()
                    test_audio = gr.Audio(label="Test result", interactive=False, type="filepath")
            with gr.Column(scale=1):
                with gr.Group(elem_classes="step"):
                    _step(3, "Write the narration", "One line per image. Leave a line blank for a silent slide.")
                    narration = gr.Textbox(lines=9, show_label=False,
                                           placeholder="Photosynthesis turns sunlight into food for plants.\n"
                                                       "Chlorophyll in the leaves absorbs the light.\n"
                                                       "\n"
                                                       "Oxygen is released as a by-product.")
                    pause_after = gr.Slider(0, 10, value=1, step=0.5,
                                            label="⏸️ Pause after each line (seconds)",
                                            info="The image stays on screen this long after the line is read.")
                    count = gr.HTML(counter([], ""))
                with gr.Group(elem_classes="step"):
                    _step("👋", "Closing statement (optional)",
                          "Ends the video with a sign-off spoken in your cloned voice.")
                    outro_on = gr.Checkbox(value=True, label="Add a closing statement at the end")
                    outro_text = gr.Textbox(value=DEFAULT_OUTRO, lines=2, show_label=False)
                    outro_visual = gr.Radio(OUTRO_VISUALS, value=OUTRO_VISUALS[0], label="Show during the outro")
                with gr.Group(elem_classes="step"):
                    _step(4, "Pick background music", "Generated locally, royalty-free, and gentle enough for learning.")
                    music_choice = gr.Radio([music.NONE, *music.TRACKS], value="🎹 Calm ambient pad",
                                            show_label=False, elem_id="music-choices")
                    music_player = gr.Audio(value=music.track_path("🎹 Calm ambient pad"), label="Preview",
                                            interactive=False, buttons=[])
                    with gr.Row():
                        music_volume = gr.Slider(5, 80, value=25, step=5, label="Music volume %")
                        duck = gr.Checkbox(value=True, label="Lower music while I speak")

        with gr.Accordion("⚙️ Video settings", open=False):
            with gr.Row():
                lang = gr.Dropdown(list(tts_engine.LANGUAGES), value="English", label="Narration language")
                default_secs = gr.Slider(1, 15, value=4, step=0.5, label="Seconds for silent slides")
                resolution = gr.Radio(list(RESOLUTIONS), value="1080p", label="Resolution")

        with gr.Tabs():
            with gr.Tab("🤖 Cloned AI voice"):
                btn = gr.Button("✨ Create my video", variant="primary", elem_id="create-btn")
                with gr.Group(elem_classes="step"):
                    _step(5, "Watch & download", "Your MP4 appears here when it's ready.")
                    summary = gr.HTML()
                    with gr.Row():
                        out_video = gr.Video(show_label=False, height=360)
                        out_file = gr.File(label="⬇️ Download MP4")

            with gr.Tab("🎤 Record my own voice"):
                gr.HTML("<p class='hint' style='margin:8px 4px'>No AI voice here. The app makes a silent video "
                        "of your slides, you read along while it plays, and your real recording is used in full.</p>")
                rec_state = gr.State()
                take_state = gr.State()
                with gr.Group(elem_classes="step"):
                    _step("①", "Make the silent video", "Uses your images, narration text (as on-screen captions), "
                          "closing statement and settings above. Slide time grows with the length of its line.")
                    with gr.Row():
                        min_secs = gr.Slider(2, 20, value=4, step=0.5, label="Minimum seconds per narrated slide")
                        silent_btn = gr.Button("🎞️ Make silent video", variant="primary")
                with gr.Group(elem_classes="step"):
                    _step("②", "Speak while it plays",
                          "Press Record: after 3-2-1 the video plays and your mic records from the same moment. "
                          "Use headphones or a quiet room.")
                    rec_player = gr.HTML(recorder.player_html(None), html_template="${value}",
                                         css_template=recorder.RECORDER_CSS, js_on_load=recorder.RECORDER_JS)
                    take_note = gr.HTML()
                    take_audio = gr.Audio(label="Your take (raw)", type="filepath", interactive=False)
                    with gr.Accordion("Or upload a narration you recorded elsewhere", open=False):
                        uploaded_take = gr.Audio(sources=["upload"], type="filepath",
                                                 label="Audio file (starts with the first slide)")
                    silent_file = gr.File(label="⬇️ Silent video (no captions), if you want it")
                with gr.Group(elem_classes="step"):
                    _step("③", "Combine & download", "Your whole recording goes on the clean video (no captions).")
                    with gr.Row():
                        nudge = gr.Slider(-500, 500, value=0, step=10, label="Sync nudge (ms)",
                                          info="+ = voice earlier, − = voice later. Leave at 0 unless it sounds off.")
                        with gr.Column():
                            rec_cleanup = gr.Checkbox(value=False, label="🧹 Light clean-up (noise + loudness)",
                                                      info="Off = your original audio, untouched")
                            rec_music = gr.Checkbox(value=True, label="🎶 Add the background music chosen in step 4")
                    combine_btn = gr.Button("🎬 Combine & create final MP4", variant="primary", elem_id="create-btn")
                    rec_summary = gr.HTML()
                    with gr.Row():
                        rec_video = gr.Video(show_label=False, height=360)
                        rec_file = gr.File(label="⬇️ Download MP4")

        gr.HTML(FOOTER)

        images.change(preview, [images, sort_by_name], gallery)
        sort_by_name.change(preview, [images, sort_by_name], gallery)
        images.change(counter, [images, narration], count)
        narration.change(counter, [images, narration], count)
        music_choice.change(music_preview, music_choice, music_player)
        outro_on.change(lambda on: [gr.update(interactive=on), gr.update(interactive=on)],
                        outro_on, [outro_text, outro_visual])
        knobs = [temperature, top_p, top_k, repetition_penalty, speed, gpt_cond_len, sound_norm_refs]
        cb_knobs = [exaggeration, cfg_weight]
        preset.change(apply_preset, preset, [*knobs, *cb_knobs])
        engine.change(on_engine_change, [engine, lang],
                      [engine_note, cb_row, xtts_row1, xtts_row2, sound_norm_refs, lang])
        reset_btn.click(lambda: [*apply_preset("⚖️ Balanced (default)"), gr.update(value=1234),
                                 gr.update(value=DEFAULT_POLISH), gr.update(value=False),
                                 gr.update(value="⚖️ Balanced (default)")],
                        None, [*knobs, *cb_knobs, seed_val, polish, denoise, preset])
        test_btn.click(test_voice,
                       [voice, test_text, narration, lang, *knobs, seed_val, polish, denoise,
                        engine, *cb_knobs],
                       [test_audio, test_note], concurrency_id="tts")
        btn.click(generate,
                  [images, voice, narration, lang, default_secs, resolution, sort_by_name,
                   music_choice, music_volume, duck, pause_after, *knobs, seed_val, polish, denoise,
                   outro_on, outro_text, outro_visual, engine, *cb_knobs],
                  [out_video, out_file, summary], concurrency_id="tts")
        silent_btn.click(make_silent,
                         [images, narration, default_secs, resolution, sort_by_name, pause_after,
                          outro_on, outro_text, outro_visual, min_secs],
                         [rec_player, rec_state, silent_file, take_state, take_note, take_audio, uploaded_take])
        rec_player.submit(on_recorded, None, [take_state, take_audio, take_note, uploaded_take])
        uploaded_take.upload(lambda: (None, None, "<div class='pill pill-ok'>📁 Using your uploaded file</div>"),
                             None, [take_state, take_audio, take_note])
        combine_btn.click(combine,
                          [rec_state, take_state, uploaded_take, nudge, rec_cleanup, rec_music,
                           music_choice, music_volume, duck],
                          [rec_video, rec_file, rec_summary])
    return demo


THEME = gr.themes.Soft(primary_hue="violet", secondary_hue="pink", neutral_hue="slate",
                       radius_size="lg", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

if __name__ == "__main__":
    video.check_ffmpeg()
    prune_outputs()
    music.build_all()
    tts_engine.warmup_in_background()
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", inbrowser=True, theme=THEME, css=CSS,
        allowed_paths=[str(OUTPUT_DIR), str(music.MUSIC_DIR)])
