"""Chatterbox TTS worker (MIT licence, Resemble AI). Runs inside .venv-chatterbox.

Chatterbox pins torch/transformers versions that clash with XTTS, so the main app talks to
this process over stdin/stdout, one JSON object per line:
  -> {"cmd": "synth", "variant": "standard|turbo|multilingual", "chunks": [...], "ref": "...",
      "out": "...wav", "language": "en", "seed": 1234, "exaggeration": 0.5, "cfg_weight": 0.5,
      "temperature": 0.8}
  <- {"ok": true, "seconds": 3.2}   or   {"ok": false, "error": "..."}
Models load lazily and stay in memory.
"""
import json
import os
import sys
import traceback

# Keep stdout for the protocol only; anything libraries print goes to stderr.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

DEVICE = os.environ.get("CHATTERBOX_DEVICE", "cpu")
_models = {}


def get_model(variant: str):
    if variant not in _models:
        _models.clear()  # keep only one Chatterbox model in RAM at a time
        import gc
        gc.collect()
        if variant == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS as M
        elif variant == "multilingual":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS as M
        else:
            from chatterbox.tts import ChatterboxTTS as M
        _models[variant] = M.from_pretrained(device=DEVICE)
    return _models[variant]


def synth(req: dict) -> dict:
    variant = req.get("variant", "standard")
    model = get_model(variant)
    torch.manual_seed(int(req.get("seed", 1234)))
    kw = {"temperature": float(req.get("temperature", 0.8))}
    exaggeration = float(req.get("exaggeration", 0.5))
    if variant != "turbo":  # Turbo ignores exaggeration/CFG
        kw["exaggeration"] = exaggeration
        kw["cfg_weight"] = float(req.get("cfg_weight", 0.5))
    # Encode the reference voice once per request (not once per text chunk).
    model.prepare_conditionals(req["ref"], exaggeration=exaggeration if variant != "turbo" else 0.0)
    gap = np.zeros(int(0.2 * model.sr), dtype=np.float32)
    parts = []
    for chunk in req["chunks"]:
        if variant == "multilingual":
            wav = model.generate(chunk, language_id=req.get("language", "en"), **kw)
        else:
            wav = model.generate(chunk, **kw)
        if parts:
            parts.append(gap)
        parts.append(wav.squeeze(0).detach().cpu().numpy().astype(np.float32))
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    sf.write(req["out"], audio, model.sr, subtype="PCM_16")
    return {"ok": True, "seconds": len(audio) / model.sr}


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    _proto.write(json.dumps({"ok": True, "ready": True}) + "\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "load":
                get_model(req.get("variant", "standard"))
                res = {"ok": True}
            else:
                res = synth(req)
        except Exception as e:
            traceback.print_exc()
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        _proto.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
