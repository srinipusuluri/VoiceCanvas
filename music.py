"""Built-in background tracks, synthesized locally with numpy (no downloads, no licences).

Every track is generated as a seamless loop (events wrap around the end), cached as WAV
in ./music, and looped by ffmpeg to any video length.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 44100
LOOP_SECONDS = 60
MUSIC_DIR = Path(__file__).parent / "music"
CACHE_VERSION = "v2"

NONE = "🔇 No music"
TRACKS = {
    "🌧️ Gentle rain": "rain",
    "🌊 Ocean waves": "ocean",
    "🌲 Forest stream & birds": "forest",
    "🎹 Calm ambient pad": "pad",
    "🎵 Soft music box": "musicbox",
}


# ---------- helpers ----------

def _n(seconds: float) -> int:
    return int(seconds * SR)


def _filt(x: np.ndarray, kind: str, freq, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, freq, btype=kind, fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def _seamless(x: np.ndarray, n: int, xfade: float = 3.0) -> np.ndarray:
    """Turn a buffer of n + xfade samples into a seamless loop of n samples."""
    k = _n(xfade)
    out = x[:n].copy()
    ramp = np.linspace(0, 1, k)[:, None] if x.ndim == 2 else np.linspace(0, 1, k)
    out[:k] = out[:k] * ramp + x[n:n + k] * (1 - ramp)
    return out


def _add_wrapped(buf: np.ndarray, start: int, sound: np.ndarray) -> None:
    """Add `sound` into circular `buf` at `start` (wraps past the end)."""
    n = len(buf)
    idx = (start + np.arange(len(sound))) % n
    np.add.at(buf, idx, sound)


def _reverb(x: np.ndarray, rng, seconds: float = 2.5, wet: float = 0.35) -> np.ndarray:
    """Cheap circular reverb: convolve with a decaying noise tail and wrap the tail."""
    t = np.arange(_n(seconds)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-t * 3.0)
    ir /= np.sqrt(np.sum(ir ** 2))
    n = len(x)
    y = signal.fftconvolve(x, ir)
    wrapped = y[:n].copy()
    wrapped[: len(y) - n] += y[n:]
    return (1 - wet) * x + wet * wrapped


def _normalize(x: np.ndarray, rms_db: float = -20.0) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    x = x * (10 ** (rms_db / 20) / rms)
    peak = np.max(np.abs(x))
    return x / peak * 0.95 if peak > 0.95 else x


def _stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right], axis=1).astype(np.float32)


# ---------- tracks ----------

def _rain(rng) -> np.ndarray:
    n = _n(LOOP_SECONDS)
    chans = []
    for _ in range(2):
        m = n + _n(3)
        hiss = _filt(rng.standard_normal(m), "bandpass", [400, 7000]) * 0.5
        rumble = _filt(np.cumsum(rng.standard_normal(m)), "bandpass", [40, 300])
        rumble /= np.std(rumble) + 1e-9
        # slow swell in intensity
        swell = 0.8 + 0.2 * np.sin(2 * np.pi * np.arange(m) / m * 3 + rng.uniform(0, 6))
        bed = _seamless((hiss + 0.25 * rumble) * swell, n)
        # individual droplets: short, bright, decaying ticks
        drops = np.zeros(n)
        tick_t = np.arange(_n(0.03)) / SR
        for _ in range(int(LOOP_SECONDS * 35)):
            f = rng.uniform(1800, 5500)
            tick = np.sin(2 * np.pi * f * tick_t) * np.exp(-tick_t * rng.uniform(150, 300))
            _add_wrapped(drops, rng.integers(0, n), tick * rng.uniform(0.05, 0.4))
        chans.append(bed + drops)
    return _stereo(*[_normalize(c, -22) for c in chans])


def _ocean(rng) -> np.ndarray:
    n = _n(LOOP_SECONDS)
    t = np.arange(n) / SR
    # wave envelope: period divides the loop so it repeats seamlessly
    env = ((1 - np.cos(2 * np.pi * t / (LOOP_SECONDS / 7))) / 2) ** 1.6
    chans = []
    for shift in (0.0, 0.6):
        m = n + _n(3)
        brown = np.cumsum(rng.standard_normal(m))
        brown = _seamless(_filt(brown, "highpass", 30), n)
        brown /= np.std(brown) + 1e-9
        foam = _seamless(_filt(rng.standard_normal(m), "bandpass", [800, 6000]), n)
        e = np.roll(env, _n(shift))
        chans.append(brown * (0.25 + 0.75 * e) + 0.35 * foam * e ** 2)
    return _stereo(*[_normalize(c, -22) for c in chans])


def _forest(rng) -> np.ndarray:
    n = _n(LOOP_SECONDS)
    chans = []
    for _ in range(2):
        m = n + _n(3)
        water = _filt(rng.standard_normal(m), "bandpass", [300, 3500])
        burble = _filt(np.abs(rng.standard_normal(m)), "lowpass", 12)  # fast random modulation
        burble /= np.max(burble) + 1e-9
        chans.append(_seamless(water * (0.4 + burble), n) * 0.5)
    birds = np.zeros(n)
    for _ in range(18):  # occasional chirp phrases
        start = rng.integers(0, n)
        base = rng.uniform(2500, 4500)
        for k in range(rng.integers(2, 6)):
            d = rng.uniform(0.06, 0.14)
            tt = np.arange(_n(d)) / SR
            sweep = base * (1 + 0.35 * np.sin(np.pi * tt / d)) * rng.uniform(0.9, 1.1)
            chirp = np.sin(2 * np.pi * np.cumsum(sweep) / SR) * np.sin(np.pi * tt / d) ** 2
            _add_wrapped(birds, start + k * _n(d + rng.uniform(0.03, 0.1)), chirp * 0.3)
    birds = _reverb(birds, rng, 1.2, 0.3)
    pan = rng.uniform(0.3, 0.7)
    return _stereo(_normalize(chans[0] + birds * pan * 2, -22),
                   _normalize(chans[1] + birds * (1 - pan) * 2, -22))


def _note(freq: float, seconds: float, harmonics=(1.0, 0.35, 0.12), detune=0.0) -> np.ndarray:
    t = np.arange(_n(seconds)) / SR
    out = np.zeros_like(t)
    for i, a in enumerate(harmonics, start=1):
        out += a * np.sin(2 * np.pi * freq * i * (1 + detune) * t)
    return out


def _midi(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _pad(rng) -> np.ndarray:
    n = _n(LOOP_SECONDS)
    # Cmaj9 → Am7 → Fmaj7 → G6sus, 7.5 s each, two passes = 60 s
    chords = [[48, 55, 59, 62, 64], [45, 52, 55, 60, 64], [41, 48, 52, 57, 64], [43, 50, 55, 59, 62]]
    seg = LOOP_SECONDS / 8
    left, right = np.zeros(n), np.zeros(n)
    for i in range(8):
        dur = seg + 3.0  # overlap for smooth crossfades
        t = np.arange(_n(dur)) / SR
        env = np.sin(np.pi * t / dur) ** 2
        for m in chords[i % 4]:
            f = _midi(m)
            _add_wrapped(left, _n(i * seg), _note(f, dur, (1, 0.2, 0.05), -0.002) * env)
            _add_wrapped(right, _n(i * seg), _note(f, dur, (1, 0.2, 0.05), +0.002) * env)
    left = _reverb(_filt(left, "lowpass", 2500), rng, 3.0, 0.4)
    right = _reverb(_filt(right, "lowpass", 2500), rng, 3.0, 0.4)
    return _stereo(_normalize(left, -21), _normalize(right, -21))


def _musicbox(rng) -> np.ndarray:
    n = _n(LOOP_SECONDS)
    scale = [72, 74, 76, 79, 81, 84, 86, 88]  # C major pentatonic, upper register
    left, right = np.zeros(n), np.zeros(n)
    beat = 0.6
    idx = 3
    for k in range(int(LOOP_SECONDS / beat)):
        if rng.random() < 0.3:  # rests keep it airy
            continue
        idx = int(np.clip(idx + rng.choice([-2, -1, -1, 1, 1, 2]), 0, len(scale) - 1))
        f = _midi(scale[idx])
        d = 2.5
        t = np.arange(_n(d)) / SR
        tone = _note(f, d, (1.0, 0.0, 0.0)) + 0.25 * np.sin(2 * np.pi * f * 3.98 * t) * np.exp(-t * 6)
        tone *= np.exp(-t * 2.2) * np.minimum(1, t / 0.005)
        pan = rng.uniform(0.3, 0.7)
        start = _n(k * beat)
        _add_wrapped(left, start, tone * pan * 0.5)
        _add_wrapped(right, start, tone * (1 - pan) * 0.5)
    # soft bass drone under it
    def whole(f):  # whole number of cycles per loop -> no click at the seam
        return round(f * LOOP_SECONDS) / LOOP_SECONDS
    drone = 0.08 * (_note(whole(_midi(48)), LOOP_SECONDS, (1, 0.3)) + _note(whole(_midi(55)), LOOP_SECONDS, (1, 0.2)))
    left, right = left + drone, right + drone
    return _stereo(_normalize(_reverb(left, rng, 2.5, 0.45), -21),
                   _normalize(_reverb(right, rng, 2.5, 0.45), -21))


_BUILDERS = {"rain": _rain, "ocean": _ocean, "forest": _forest, "pad": _pad, "musicbox": _musicbox}


def track_path(label: str) -> str | None:
    """Return the WAV for a UI label (generating and caching it on first use), or None."""
    key = TRACKS.get(label)
    if not key:
        return None
    MUSIC_DIR.mkdir(exist_ok=True)
    path = MUSIC_DIR / f"{key}_{CACHE_VERSION}.wav"
    if not path.exists():
        rng = np.random.default_rng(sum(map(ord, key)))  # deterministic per track
        audio = _BUILDERS[key](rng)
        tmp = path.with_suffix(".tmp.wav")
        sf.write(tmp, audio, SR, subtype="PCM_16")
        tmp.replace(path)
    return str(path)


def build_all() -> None:
    for label in TRACKS:
        track_path(label)
