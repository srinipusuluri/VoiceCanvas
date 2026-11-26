"""'Record my own narration' mode.

1. build_silent_videos(): a clean silent MP4 plus a teleprompter copy (same timing, captions on screen).
2. The browser plays the teleprompter copy and records the mic from the same instant (RECORDER_JS),
   measuring the start latency so the take can be lined up exactly.
3. combine_recording(): puts the whole recording on the clean video (extending the last frame if
   you talked past the end), optionally with background music.
"""
from __future__ import annotations

import html
import textwrap
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw

import video

WORDS_PER_SECOND = 2.3  # relaxed teaching pace


def slide_seconds(text: str, min_secs: float, pause_after: float) -> float:
    """How long a slide stays up while you read its line."""
    words = len(text.split())
    if not words:
        return float(min_secs)
    return max(float(min_secs), words / WORDS_PER_SECOND + 0.6 + float(pause_after))


def teleprompter_image(src_jpg: str, dst: str, text: str, idx: int, total: int,
                       next_text: str | None = None, size: tuple[int, int] = (1920, 1080)) -> str:
    """Draw the line to read (and a 'next' hint) onto the full video frame."""
    w, h = size
    img = Image.new("RGBA", size, (0, 0, 0, 255))
    with Image.open(src_jpg) as im:
        im = im.convert("RGBA")
        im.thumbnail(size, Image.LANCZOS)
        img.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = video._font(max(18, int(h * 0.045)))
    small = video._font(max(14, int(h * 0.028)))
    lines = textwrap.wrap(text, width=48)[:4] if text else ["(silent slide: no narration)"]
    line_h = int(h * 0.058)
    band_h = line_h * len(lines) + int(h * 0.09)
    d.rectangle([0, h - band_h, w, h], fill=(15, 10, 40, 190))
    y = h - band_h + int(h * 0.025)
    for ln in lines:
        tw = d.textlength(ln, font=font)
        d.text(((w - tw) / 2, y), ln, font=font, fill=(255, 255, 255, 255))
        y += line_h
    if next_text:
        hint = "Next: " + (next_text[:70] + "…" if len(next_text) > 70 else next_text)
        tw = d.textlength(hint, font=small)
        d.text(((w - tw) / 2, h - int(h * 0.045)), hint, font=small, fill=(255, 255, 255, 150))
    badge = f"{idx}/{total}"
    d.rounded_rectangle([20, 20, 40 + d.textlength(badge, font=small), 30 + int(h * 0.035)],
                        radius=12, fill=(124, 58, 237, 220))
    d.text((30, 24), badge, font=small, fill=(255, 255, 255, 255))
    Image.alpha_composite(img, overlay).convert("RGB").save(dst, "JPEG", quality=92)
    return dst


def build_silent_videos(slides: list[tuple[str, str, float]], workdir: Path, clean_out: str,
                        prompter_out: str, size: tuple[int, int]) -> float:
    """slides = [(jpg, text, seconds)]. Writes both videos; returns total duration."""
    clean, prompt = [], []
    n = len(slides)
    for i, (jpg, text, secs) in enumerate(slides):
        nxt = next((t for _, t, _ in slides[i + 1:] if t), None)
        tp = teleprompter_image(jpg, str(workdir / f"tp_{i:03d}.jpg"), text, i + 1, n, nxt, size)
        c, p = str(workdir / f"silent_{i:03d}.mp4"), str(workdir / f"prompt_{i:03d}.mp4")
        video.make_clip(jpg, None, c, secs, size)
        video.make_clip(tp, None, p, secs, size)
        clean.append(c)
        prompt.append(p)
    video.concat_clips(clean, clean_out, str(workdir))
    video.concat_clips(prompt, prompter_out, str(workdir))
    return video.media_duration(clean_out)


def combine_recording(clean_video: str, recording: str, out: str, workdir: Path,
                      offset: float = 0.0, nudge_ms: float = 0.0, cleanup: bool = False) -> dict:
    """Lay the full recording over the clean video. Returns timing info."""
    start = max(0.0, float(offset) + float(nudge_ms) / 1000.0)
    lead_silence = max(0.0, -(float(offset) + float(nudge_ms) / 1000.0))
    chain = f"atrim=start={start:.3f},asetpts=PTS-STARTPTS"
    if lead_silence > 0:  # negative nudge: delay the voice instead of trimming it
        chain += f",adelay={int(lead_silence * 1000)}:all=1"
    if cleanup:
        chain += ",highpass=f=80,afftdn=nr=12:nf=-30:tn=1,loudnorm=I=-16:TP=-1.5:LRA=11"
    chain += ",aresample=48000,aformat=channel_layouts=stereo"
    voice = str(workdir / "my_voice.wav")
    # Decode to WAV first: browser recordings (webm/opus) often have no duration metadata.
    video.run_ffmpeg(["-i", recording, "-vn", "-af", chain, "-c:a", "pcm_s16le", voice])
    vdur = video.media_duration(clean_video)
    adur = video.audio_duration(voice)
    if adur > vdur + 0.05:
        # You spoke past the end: hold the last frame so none of your narration is cut.
        extra = adur - vdur + 0.5
        video.run_ffmpeg([
            "-i", clean_video, "-i", voice,
            "-filter_complex", f"[0:v]tpad=stop_mode=clone:stop_duration={extra:.3f}[v];[1:a]apad[a]",
            "-map", "[v]", "-map", "[a]", "-t", f"{adur + 0.5:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out,
        ])
        final = adur + 0.5
    else:
        video.run_ffmpeg([
            "-i", clean_video, "-i", voice,
            "-filter_complex", "[1:a]apad[a]", "-map", "0:v", "-map", "[a]", "-t", f"{vdur:.3f}",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out,
        ])
        final = vdur
    return {"voice_seconds": adur, "video_seconds": vdur, "final_seconds": final, "trimmed_start": start}


def file_url(path: str) -> str:
    return "/gradio_api/file=" + quote(str(Path(path).resolve()))


def player_html(prompter_video: str | None, seconds: float | None = None) -> str:
    if not prompter_video:
        return ("<div class='rec-empty'>① Click <b>Make silent video</b> above. Your slides will appear here "
                "with the narration as a teleprompter.</div>")
    src = html.escape(file_url(prompter_video))
    return f"""
<div class="rec-wrap">
  <div class="rec-stage">
    <video class="rec-video" src="{src}" playsinline preload="auto" controls></video>
    <div class="rec-count"></div>
  </div>
  <div class="rec-bar">
    <button class="rec-btn rec-start">🔴 Record over video</button>
    <button class="rec-btn rec-stop" disabled>⏹ Stop</button>
    <span class="rec-status">Ready. {seconds or 0:.0f}s video · press Record, wait for 3-2-1, then read the captions.</span>
  </div>
</div>"""


RECORDER_CSS = """
.rec-wrap {border-radius: 16px; overflow: hidden; background: #0f0a28;}
.rec-stage {position: relative;}
.rec-video {width: 100%; display: block; max-height: 520px; background: #000;}
.rec-count {position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
  font-size: 140px; font-weight: 800; color: #fff; background: rgba(15,10,40,.55);
  text-shadow: 0 6px 30px rgba(219,39,119,.8);}
.rec-bar {display: flex; gap: 10px; align-items: center; padding: 12px; flex-wrap: wrap;}
.rec-btn {border: none; border-radius: 12px; padding: 10px 18px; font-weight: 700; font-size: 1rem;
  cursor: pointer; color: #fff; background: linear-gradient(120deg, #dc2626, #db2777);}
.rec-stop {background: #475569;}
.rec-btn:disabled {opacity: .45; cursor: not-allowed;}
.rec-status {color: #e9e5ff; font-size: .92rem;}
.rec-live .rec-status::before {content: "● "; color: #ef4444; animation: recblink 1s infinite;}
.rec-empty {padding: 40px; text-align: center; border: 2px dashed rgba(124,58,237,.35);
  border-radius: 16px; opacity: .8;}
"""

# Runs once; uses event delegation because the inner HTML is re-rendered for each new video.
RECORDER_JS = r"""
let rec = null, stream = null, chunks = [], t0 = 0, offset = 0, stopping = false, cancelled = false, busy = false;
let graceTimer = null;
const GRACE_MS = 5000;  // keep recording after the video ends so a last sentence isn't clipped
const $ = (s) => element.querySelector(s);
const status = (m) => { const s = $('.rec-status'); if (s) s.textContent = m; };
const live = (on) => { const w = $('.rec-wrap'); if (w) w.classList.toggle('rec-live', on); };
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const buttons = (recording) => {
  const a = $('.rec-start'), b = $('.rec-stop');
  if (a) a.disabled = recording; if (b) b.disabled = !recording;
};
function releaseMic() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }
function resetUI(msg) {
  const v = $('.rec-video'); const cnt = $('.rec-count');
  if (v) { v.pause(); v.controls = true; v.muted = false; }
  if (cnt) cnt.style.display = 'none';
  live(false); buttons(false); if (msg) status(msg);
}

async function finish() {
  if (graceTimer) { clearTimeout(graceTimer); graceTimer = null; }
  if (!rec) {                       // Stop pressed during the countdown / before recording began
    cancelled = true; releaseMic(); busy = false; resetUI('Cancelled. Press Record to try again.');
    return;
  }
  if (stopping) return;
  stopping = true;
  const v = $('.rec-video');
  const played = v ? v.currentTime : 0;
  const stopped = new Promise(r => rec.addEventListener('stop', r, {once: true}));
  rec.stop();
  await stopped;
  releaseMic();
  resetUI();
  const type = rec.mimeType || 'audio/webm';
  const ext = type.includes('mp4') ? 'm4a' : (type.includes('ogg') ? 'ogg' : 'webm');
  const blob = new Blob(chunks, {type});
  rec = null; stopping = false; busy = false;
  status('Uploading your recording…');
  try {
    const up = await upload(new File([blob], 'my_narration.' + ext, {type}));
    status('✅ Take saved (' + played.toFixed(1) + 's of video). Listen below, then press Combine, or Record again.');
    trigger('submit', {path: up.path, offset: offset, played: played});
  } catch (e) { status('Upload failed: ' + e); }
}

element.addEventListener('click', async (e) => {
  if (e.target.closest('.rec-stop')) { finish(); return; }
  if (!e.target.closest('.rec-start') || busy) return;
  const v = $('.rec-video');
  if (!v) return;
  if (!window.isSecureContext || !navigator.mediaDevices) {
    status('Recording needs a secure page: open the app at http://127.0.0.1 (or https), not a LAN address.');
    return;
  }
  busy = true; cancelled = false; offset = 0;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: {
      echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
  } catch (err) { busy = false; status('Microphone blocked: allow mic access in the browser and try again.'); return; }
  buttons(true);
  v.pause(); v.currentTime = 0; v.muted = true; v.controls = false;
  const cnt = $('.rec-count');
  cnt.style.display = 'flex';
  for (const n of ['3', '2', '1']) {
    if (cancelled) return;
    cnt.textContent = n; await sleep(800);
  }
  cnt.style.display = 'none';
  if (cancelled) return;
  const types = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'];
  const mimeType = types.find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || '';
  chunks = [];
  const r = new MediaRecorder(stream, mimeType ? {mimeType} : {});
  r.ondataavailable = (ev) => { if (ev.data.size) chunks.push(ev.data); };
  const started = new Promise(res => r.addEventListener('start', res, {once: true}));
  r.start(250);
  await started;
  if (cancelled) { r.stop(); return; }   // Stop pressed while the recorder was starting
  rec = r;
  t0 = performance.now();
  try {
    const playing = new Promise(res => v.addEventListener('playing', res, {once: true}));
    await v.play();
    await playing;
  } catch (err) {
    rec = null; r.stop(); releaseMic(); busy = false;
    resetUI('Could not play the video: ' + err);
    return;
  }
  if (!rec) return;                 // stopped while starting
  offset = (performance.now() - t0) / 1000;  // recorder ran this long before frame 0 showed
  live(true);
  status('Recording… read the caption on each slide. Press Stop when you are done.');
  v.addEventListener('ended', () => {
    if (!rec) return;
    status('Video ended: finish your sentence. Stopping automatically in 5 s (or press Stop).');
    graceTimer = setTimeout(finish, GRACE_MS);
  }, {once: true});
});
"""
