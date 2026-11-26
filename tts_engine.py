"""Voice-cloning TTS (Coqui XTTS-v2), loaded once and shared."""
from __future__ import annotations

import os

os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
import re
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

LANGUAGES = {
    "English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it",
    "Portuguese": "pt", "Polish": "pl", "Turkish": "tr", "Russian": "ru", "Dutch": "nl",
    "Czech": "cs", "Arabic": "ar", "Hungarian": "hu", "Hindi": "hi",
}
CHAR_LIMITS = {"en": 250, "de": 253, "fr": 273, "es": 239, "it": 213, "pt": 203, "pl": 224,
               "tr": 226, "ru": 182, "nl": 251, "cs": 186, "ar": 166, "hu": 224, "hi": 150}

# XTTS-v2 defaults (from the model config) and what the UI exposes.
DEFAULT_SETTINGS = {
    "temperature": 0.75,        # randomness/expressiveness of the voice
    "top_p": 0.85,              # nucleus sampling: lower = safer, flatter
    "top_k": 50,                # candidates per step: lower = more stable
    "repetition_penalty": 5.0,  # higher = fewer stutters/repeated sounds
    "speed": 1.0,               # speaking rate
    "gpt_cond_len": 30,         # seconds of your sample used to capture speaking style
    "sound_norm_refs": False,   # loudness-normalize the sample before cloning
    # Chatterbox-only
    "exaggeration": 0.5,        # emotion intensity
    "cfg_weight": 0.5,          # adherence/pacing: lower = slower, more deliberate
}
XTTS_KEYS = ["temperature", "top_p", "top_k", "repetition_penalty", "speed", "gpt_cond_len", "sound_norm_refs"]

PRESETS = {
    "⚖️ Balanced (default)": {},
    "🎓 Slow & clear (teaching)": {"temperature": 0.55, "top_p": 0.75, "top_k": 30, "repetition_penalty": 7.0,
                                  "speed": 0.88, "exaggeration": 0.4, "cfg_weight": 0.3},
    "🧊 Stable & consistent": {"temperature": 0.35, "top_p": 0.7, "top_k": 20, "repetition_penalty": 8.0,
                              "exaggeration": 0.35, "cfg_weight": 0.5},
    "🎭 Expressive storyteller": {"temperature": 0.9, "top_p": 0.92, "top_k": 70, "repetition_penalty": 4.0,
                                 "speed": 1.03, "exaggeration": 0.8, "cfg_weight": 0.3},
    "⚡ Brisk & energetic": {"temperature": 0.75, "top_p": 0.85, "top_k": 50, "repetition_penalty": 5.0,
                           "speed": 1.15, "exaggeration": 0.55, "cfg_weight": 0.6},
}


def preset_values(name: str) -> dict:
    return {**DEFAULT_SETTINGS, **PRESETS.get(name, {})}


def clean_settings(settings: dict | None) -> dict:
    s = {k: v for k, v in {**DEFAULT_SETTINGS, **(settings or {})}.items() if k in XTTS_KEYS}
    s["top_k"] = int(s["top_k"])
    s["gpt_cond_len"] = int(s["gpt_cond_len"])
    s["gpt_cond_chunk_len"] = min(4, s["gpt_cond_len"])  # must be <= gpt_cond_len
    s["sound_norm_refs"] = bool(s["sound_norm_refs"])
    for k in ("temperature", "top_p", "repetition_penalty", "speed"):
        s[k] = float(s[k])
    return s


_engine = None
_lock = threading.Lock()


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text into sentence-packed chunks no longer than max_chars."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    pieces: list[str] = []
    for sent in re.split(r"(?<=[.!?।])\s+|(?<=[。！？])", text):
        if len(sent) <= max_chars:
            pieces.append(sent)
            continue
        # Too long: split on clause punctuation, then on words.
        for clause in re.split(r"(?<=[,;:—])\s+", sent):
            while len(clause) > max_chars:
                cut = clause.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                pieces.append(clause[:cut].strip())
                clause = clause[cut:].strip()
            if clause:
                pieces.append(clause)
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


class XTTSEngine:
    def __init__(self, device: str | None = None):
        import torch
        from TTS.api import TTS

        self.torch = torch
        torch.set_num_threads(os.cpu_count() or 4)
        self.device = device or os.environ.get("XTTS_DEVICE", "cpu")
        self.tts = TTS(XTTS_MODEL).to(self.device)
        self.sample_rate = SAMPLE_RATE

    def synthesize(self, text: str, ref_wav: str, language: str, settings: dict | None = None) -> np.ndarray:
        kw = clean_settings(settings)
        limit = CHAR_LIMITS.get(language, 200) - 20
        gap = np.zeros(int(0.2 * self.sample_rate), dtype=np.float32)
        parts: list[np.ndarray] = []
        for chunk in chunk_text(text, limit):
            wav = self.tts.tts(text=chunk, speaker_wav=ref_wav, language=language,
                               split_sentences=False, **kw)
            if parts:
                parts.append(gap)
            parts.append(np.asarray(wav, dtype=np.float32))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def get_engine() -> XTTSEngine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = XTTSEngine()
        return _engine


def warmup_in_background() -> None:
    def _load():
        try:
            get_engine()
            print("[tts] XTTS-v2 model loaded")
        except Exception as e:  # surfaced again on first real request
            print(f"[tts] warmup failed: {e}")

    threading.Thread(target=_load, daemon=True).start()


# ---------------- engine selection ----------------
# Label shown in the UI (rights in brackets) -> engine key.
XTTS = "xtts"
ENGINES = {
    "XTTS-v2 (Coqui Public Model License: free for personal/non-commercial use only · 14 languages)": XTTS,
    "Chatterbox (MIT: free, commercial use allowed · English)": "cb_standard",
    "Chatterbox-Turbo (MIT: free, commercial use allowed · English · fastest)": "cb_turbo",
    "Chatterbox Multilingual (MIT: free, commercial use allowed · 23 languages)": "cb_multilingual",
}
DEFAULT_ENGINE = next(iter(ENGINES))
CHATTERBOX_LANGUAGES = {
    "Arabic": "ar", "Chinese": "zh", "Danish": "da", "Dutch": "nl", "English": "en", "Finnish": "fi",
    "French": "fr", "German": "de", "Greek": "el", "Hebrew": "he", "Hindi": "hi", "Italian": "it",
    "Japanese": "ja", "Korean": "ko", "Malay": "ms", "Norwegian": "no", "Polish": "pl", "Portuguese": "pt",
    "Russian": "ru", "Spanish": "es", "Swahili": "sw", "Swedish": "sv", "Turkish": "tr",
}
CHATTERBOX_LANGS = set(CHATTERBOX_LANGUAGES.values())
ALL_LANGUAGES = {**LANGUAGES, **CHATTERBOX_LANGUAGES}
WORKER_TIMEOUT = 600  # seconds for one request before the worker is considered hung


def languages_for(engine_label: str | None) -> list[str]:
    key = engine_key(engine_label)
    if key == XTTS:
        return list(LANGUAGES)
    if key == "cb_multilingual":
        return sorted(CHATTERBOX_LANGUAGES)
    return ["English"]


def language_code(label: str | None) -> str:
    return ALL_LANGUAGES.get(label or "English", "en")


def min_reference_seconds(engine_label: str | None) -> float:
    """Chatterbox-Turbo asserts the voice prompt is longer than 5 s."""
    return 5.5 if engine_key(engine_label) == "cb_turbo" else 3.0
CHATTERBOX_DEFAULTS = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}

ROOT = Path(__file__).parent
CB_PYTHON = ROOT / ".venv-chatterbox" / "bin" / "python"
CB_WORKER = ROOT / "chatterbox_worker.py"


def engine_key(label: str | None) -> str:
    return ENGINES.get(label or DEFAULT_ENGINE, label if label in ENGINES.values() else XTTS)


def chatterbox_available() -> bool:
    return CB_PYTHON.exists() and CB_WORKER.exists()


class ChatterboxClient:
    """Long-lived worker process in the Chatterbox venv; one request at a time."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _start(self):
        if not chatterbox_available():
            raise RuntimeError("Chatterbox is not installed. Run: ./run.sh --with-chatterbox")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen([str(CB_PYTHON), str(CB_WORKER)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
        ready = self.proc.stdout.readline()
        if not ready:
            raise RuntimeError("Chatterbox worker failed to start (see terminal for details).")

    def request(self, req: dict) -> dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            box: list[str] = []
            reader = threading.Thread(target=lambda: box.append(self.proc.stdout.readline()), daemon=True)
            reader.start()
            reader.join(WORKER_TIMEOUT)
            if reader.is_alive():  # hung: kill it so the queue isn't blocked forever
                self.proc.kill()
                self.proc = None
                raise RuntimeError(f"Chatterbox did not answer within {WORKER_TIMEOUT}s; the worker was restarted.")
            line = box[0] if box else ""
            if not line:
                self.proc = None
                raise RuntimeError("Chatterbox worker crashed (see terminal for details).")
            res = json.loads(line)
            if not res.get("ok"):
                raise RuntimeError(res.get("error", "Chatterbox failed"))
            return res


_chatterbox = ChatterboxClient()
_seed_value = 1234


def seed(n: int = 1234, engine: str = XTTS) -> int:
    """Seed the sampler; n < 0 picks a random seed. Returns the seed used."""
    global _seed_value
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 1234
    if n < 0:
        n = int(np.random.default_rng().integers(0, 2**31 - 1))
    _seed_value = int(n)
    if engine_key(engine) == XTTS:
        get_engine().torch.manual_seed(_seed_value)
    return _seed_value


def prepare(engine: str) -> None:
    """Load the chosen engine's model (first use downloads it)."""
    key = engine_key(engine)
    if key == XTTS:
        get_engine()
    else:
        _chatterbox.request({"cmd": "load", "variant": key.removeprefix("cb_")})


def _apply_speed(path: str, speed: float) -> None:
    """Chatterbox has no speed control, so time-stretch (pitch preserved) with ffmpeg."""
    if abs(speed - 1.0) < 0.01:
        return
    tmp = path + ".speed.wav"
    res = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-af", f"atempo={speed:.3f}", tmp],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Speed change failed: {res.stderr[-500:]}")
    os.replace(tmp, path)


def synthesize_to_wav(text: str, ref_wav: str, language: str, out_path: str,
                      settings: dict | None = None, engine: str = XTTS) -> float:
    """Synthesize `text` in the cloned voice with the chosen engine; write a WAV; return seconds."""
    key = engine_key(engine)
    if key == XTTS:
        eng = get_engine()
        audio = eng.synthesize(text, ref_wav, language, settings)
        sf.write(out_path, audio, eng.sample_rate, subtype="PCM_16")
        return len(audio) / eng.sample_rate

    variant = key.removeprefix("cb_")
    if variant != "multilingual" and language != "en":
        raise RuntimeError("This Chatterbox model speaks English only. Pick 'Chatterbox Multilingual' "
                           "or XTTS-v2 for other languages.")
    if variant == "multilingual" and language.split("-")[0] not in CHATTERBOX_LANGS:
        raise RuntimeError(f"Chatterbox Multilingual does not support '{language}'. Try XTTS-v2.")
    s = {**CHATTERBOX_DEFAULTS, **(settings or {})}
    res = _chatterbox.request({
        "cmd": "synth", "variant": variant, "chunks": chunk_text(text, 250), "ref": ref_wav,
        "out": out_path, "language": language.split("-")[0], "seed": _seed_value,
        "exaggeration": float(s["exaggeration"]), "cfg_weight": float(s["cfg_weight"]),
        "temperature": float(s["temperature"]),
    })
    _apply_speed(out_path, float(s.get("speed", 1.0)))
    return audio_seconds(out_path)


def audio_seconds(path: str) -> float:
    return sf.info(path).duration
