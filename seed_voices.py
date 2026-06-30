"""
Generate a few original "house" voices for 12 Labs.
=====================================================
Synthetic voices produced by the model itself (no real person is cloned), each
pinned to a fixed seed so the timbre is reproducible. Saves a reference clip +
transcript to  ./voices/<name>/  as  clip.wav  +  clip.lab.

app.py copies anything in ./voices into references/ on startup, and ./voices is
tracked by git, so these ship with the repo.

Run once with seed_voices.bat (or: python seed_voices.py).
"""

import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from loguru import logger

APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)

_FS_ROOT = os.environ.get("FISH_SPEECH_ROOT")
if _FS_ROOT and _FS_ROOT not in sys.path:
    sys.path.insert(0, _FS_ROOT)

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.utils.schema import ServeTTSRequest

VOICES_DIR = APP_DIR / "voices"

REF_TEXT = (
    "Welcome to twelve labs. This is a built in voice for text to speech and "
    "voice cloning. Use it to narrate your notes, draft a commit message, or "
    "turn a quick idea into clean, shareable text."
)

# (name, seed) - different seeds give different timbres. Tweak/extend freely.
PRESETS = [
    ("aria", 7),
    ("vale", 21),
    ("knox", 99),
    ("sable", 1234),
]


def _find_checkpoint_dir():
    candidates = [APP_DIR / "checkpoints" / "s2-pro"]
    if _FS_ROOT:
        candidates.append(Path(_FS_ROOT) / "checkpoints" / "s2-pro")
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main():
    ckpt = _find_checkpoint_dir()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = torch.float32 if device == "cpu" else torch.bfloat16
    logger.info(f"Loading model on {device} to generate house voices ...")

    llama_queue = launch_thread_safe_queue(
        checkpoint_path=str(ckpt),
        device=device,
        precision=precision,
        compile=False,
    )
    decoder_model = load_decoder_model(
        config_name="modded_dac_vq",
        checkpoint_path=str(ckpt / "codec.pth"),
        device=device,
    )
    engine = TTSInferenceEngine(
        llama_queue=llama_queue,
        decoder_model=decoder_model,
        compile=False,
        precision=precision,
    )

    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    for name, seed in PRESETS:
        out = VOICES_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        logger.info(f"Generating voice '{name}' (seed={seed}) ...")

        req = ServeTTSRequest(
            text=REF_TEXT,
            references=[],
            reference_id=None,
            seed=seed,
            max_new_tokens=1024,
            chunk_length=200,
            top_p=0.8,
            repetition_penalty=1.1,
            temperature=0.8,
            format="wav",
        )

        audio = None
        for result in engine.inference(req):
            if result.code == "final":
                audio = result.audio
            elif result.code == "error":
                logger.error(f"  {name}: {result.error}")

        if audio is None:
            logger.error(f"  Failed to generate '{name}', skipping.")
            continue

        sr, data = audio
        data = np.asarray(data)
        sf.write(str(out / "clip.wav"), data, sr)
        (out / "clip.lab").write_text(REF_TEXT, encoding="utf-8")
        logger.info(f"  Saved '{name}' ({len(data) / sr:.1f}s) -> {out}")

    print("\nDone. Restart 12 Labs (start_12labs.bat) to see the new voices.")


if __name__ == "__main__":
    main()
