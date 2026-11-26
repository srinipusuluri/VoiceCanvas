"""ffmpeg + Pillow helpers: normalize images/audio, build per-image clips, concat."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import soundfile as sf
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # HEIC support is optional
    pass

Image.MAX_IMAGE_PIXELS = 400_000_000  # allow big panoramas (we downscale immediately)

FPS = 30
LEAD = 0.3   # silence before narration starts
TAIL = 1.0   # default hold after narration ends (UI: 'Pause after each line')
FADE = 0.3


def check_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found. Install it with: brew install ffmpeg")


def run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-y", "-loglevel", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{res.stderr[-2000:]}")


def normalize_image(src: str, dst: str, size: tuple[int, int] = (1920, 1080)) -> str:
    """Apply EXIF rotation, downscale to fit the video frame, flatten to RGB, save as JPEG."""
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            # Downscale first: ffmpeg re-decodes the still for every frame.
            im.thumbnail(size, Image.LANCZOS)
            if im.mode.startswith("I"):  # 16/32-bit grayscale would clip to white
                im = im.point(lambda v: v / 256).convert("L")
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (0, 0, 0))
                bg.paste(im, mask=im.split()[-1])
                im = bg
            else:
                im = im.convert("RGB")
            im.save(dst, "JPEG", quality=95)
    except Exception as e:
        raise RuntimeError(f"Could not read image '{Path(src).name}': {e}") from e
    return dst


def audio_duration(path: str) -> float:
    return sf.info(path).duration


def convert_reference_audio(src: str, dst: str, max_seconds: int = 30, denoise: bool = False) -> float:
    """Convert any uploaded/recorded voice sample to clean mono 22.05 kHz WAV."""
    chain = "silenceremove=start_periods=1:start_threshold=-50dB,highpass=f=80"
    if denoise:  # FFT noise reduction for hum/hiss/room noise in the sample
        chain += ",afftdn=nr=12:nf=-30:tn=1"
    chain += ",loudnorm=I=-20:TP=-2"
    run_ffmpeg([
        "-i", src, "-vn", "-ac", "1", "-ar", "22050", "-t", str(max_seconds),
        "-af", chain, "-c:a", "pcm_s16le", dst,
    ])
    return audio_duration(dst)


# Post-processing "polish" applied to each generated narration line.
VOICE_POLISH = {
    "🎙️ Natural": "",
    "🪶 Smooth": "deesser=i=0.5,lowpass=f=9500,acompressor=threshold=-22dB:ratio=2.5:attack=15:release=250",
    "☕ Warm": "equalizer=f=180:t=q:w=1:g=3,equalizer=f=6500:t=q:w=1.2:g=-3,"
              "acompressor=threshold=-22dB:ratio=2:attack=20:release=250",
    "🔆 Clear": "highpass=f=100,equalizer=f=3000:t=q:w=1.2:g=3,deesser=i=0.4",
    "🎧 Studio": "highpass=f=80,equalizer=f=120:t=q:w=1:g=2,equalizer=f=3500:t=q:w=1.5:g=2,deesser=i=0.5,"
                 "acompressor=threshold=-20dB:ratio=3:attack=10:release=200,aecho=0.9:0.6:18:0.08",
}


def polish_voice(path: str, style: str) -> None:
    """Apply a polish style in place, then level the loudness so every line sounds even."""
    chain = VOICE_POLISH.get(style, "")
    chain = (chain + "," if chain else "") + "loudnorm=I=-18:TP=-1.5:LRA=11,aresample=24000"
    tmp = str(Path(path).with_suffix(".polish.wav"))
    run_ffmpeg(["-i", path, "-af", chain, "-c:a", "pcm_s16le", tmp])
    Path(tmp).replace(path)


def _vf(w: int, h: int, duration: float) -> str:
    return (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
        f"fade=t=in:st=0:d={FADE},fade=t=out:st={max(duration - FADE, 0):.3f}:d={FADE},"
        f"scale=out_range=tv,format=yuv420p"
    )


def make_clip(image: str, audio: str | None, out: str, duration: float,
              size: tuple[int, int] = (1920, 1080)) -> None:
    """Render one still image for `duration` seconds, with narration (or silence)."""
    # Whole frames only, so audio and video lengths match and concat doesn't drift.
    duration = math.ceil(duration * FPS) / FPS
    w, h = size
    if audio:
        audio_in = ["-i", audio]
        achain = f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(LEAD * 1000)}:all=1,apad[a]"
    else:
        audio_in = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        achain = "[1:a]anull[a]"
    run_ffmpeg([
        "-loop", "1", "-framerate", str(FPS), "-i", image, *audio_in,
        "-filter_complex", f"[0:v]{_vf(w, h, duration)}[v];{achain}",
        "-map", "[v]", "-map", "[a]", "-t", f"{duration:.3f}", "-r", str(FPS),
        "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        out,
    ])


_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int):
    from PIL import ImageFont
    for f in _FONT_CANDIDATES:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def make_end_card(text: str, dst: str, size: tuple[int, int] = (1920, 1080)) -> str:
    """A gradient 'thank you' card with the closing text, matching the app's colours."""
    import textwrap

    import numpy as np
    from PIL import ImageDraw, ImageFilter

    w, h = size
    x = np.linspace(0, 1, w)[None, :, None]
    y = np.linspace(0, 1, h)[:, None, None]
    t = np.clip(0.75 * x + 0.25 * y, 0, 1)
    c1, c2, c3 = np.array([79, 70, 229]), np.array([124, 58, 237]), np.array([219, 39, 119])
    grad = np.where(t < 0.5, c1 + (c2 - c1) * (t / 0.5), c2 + (c3 - c2) * ((t - 0.5) / 0.5))
    img = Image.fromarray(grad.astype("uint8"), "RGB")
    # soft glowing circles for depth
    glow = Image.new("RGBA", size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for cx, cy, r, a in [(0.15, 0.2, 0.35, 40), (0.85, 0.85, 0.4, 35), (0.75, 0.1, 0.2, 30)]:
        gd.ellipse([w * cx - h * r, h * cy - h * r, w * cx + h * r, h * cy + h * r], fill=(255, 255, 255, a))
    img = Image.alpha_composite(img.convert("RGBA"), glow.filter(ImageFilter.GaussianBlur(h // 12))).convert("RGB")

    draw = ImageDraw.Draw(img)
    title_font = _font(int(h * 0.085))
    lines = textwrap.wrap(text.strip(), width=34) or [""]
    line_h = int(h * 0.11)
    top = (h - line_h * len(lines)) // 2 - int(h * 0.03)
    for i, line in enumerate(lines):
        bw = draw.textlength(line, font=title_font)
        pos = ((w - bw) / 2, top + i * line_h)
        draw.text((pos[0] + 3, pos[1] + 4), line, font=title_font, fill=(40, 20, 80))  # shadow
        draw.text(pos, line, font=title_font, fill=(255, 255, 255))
    # small accent bar under the text
    bar_w, bar_y = int(w * 0.12), top + line_h * len(lines) + int(h * 0.03)
    draw.rounded_rectangle([(w - bar_w) / 2, bar_y, (w + bar_w) / 2, bar_y + 8], radius=4, fill=(255, 255, 255))
    img.save(dst, "JPEG", quality=95)
    return dst


def media_duration(path: str) -> float:
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(res.stdout.strip())


def add_background_music(video_in: str, music: str, out: str, volume: float = 0.35,
                         duck: bool = True) -> None:
    """Loop `music` under the video's audio, fade in/out, and dip it while the voice speaks."""
    total = media_duration(video_in)
    fade_out = min(3.0, total / 3)
    bg = (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={volume:.3f},"
          f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(total - fade_out, 0):.3f}:d={fade_out:.3f}[bg]")
    if duck:
        graph = (f"{bg};[0:a]asplit=2[voice][key];"
                 "[bg][key]sidechaincompress=threshold=0.015:ratio=6:attack=40:release=600[ducked];"
                 "[voice][ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]")
    else:
        graph = f"{bg};[0:a][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]"
    run_ffmpeg([
        "-i", video_in, "-stream_loop", "-1", "-i", music,
        "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}",
        "-movflags", "+faststart", out,
    ])


def concat_clips(clips: list[str], out: str, workdir: str) -> None:
    list_file = Path(workdir) / "list.txt"
    lines = []
    for c in clips:
        p = str(Path(c).resolve()).replace("'", "'\\''")
        lines.append(f"file '{p}'")
    list_file.write_text("\n".join(lines) + "\n")
    run_ffmpeg([
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out,
    ])
