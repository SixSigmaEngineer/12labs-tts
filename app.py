"""
12 Labs - local Text-to-Speech, Voice Cloning and Speech-to-Text
=================================================================
A developer-friendly voice app that runs on your own machine. Three tabs:

  1. Text To Speech   - type text, pick a saved voice, use [emotion] tags
  2. Voice Cloning    - save a reference clip + transcript as a named voice
  3. Speech To Text   - transcribe audio with Whisper, save as .txt, reuse for TTS

Built on Fish-Speech / Fish Audio S2-Pro (installed as a dependency - see README).
Launch with start_12labs.bat.
"""

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import torch
from loguru import logger

# Run from this script's directory so checkpoints/ and references/ resolve here.
APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)

# Optional: point at an existing fish-speech checkout (lets you reuse its venv +
# already-downloaded model without copying anything). Set by start_12labs.bat when
# a parent .venv is detected, or export FISH_SPEECH_ROOT yourself.
_FS_ROOT = os.environ.get("FISH_SPEECH_ROOT")
if _FS_ROOT and _FS_ROOT not in sys.path:
    sys.path.insert(0, _FS_ROOT)

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

os.environ["EINX_FILTER_TRACEBACK"] = "false"


# ----------------------------------------------------------------------------
# Locate the S2-Pro checkpoint: prefer ./checkpoints, fall back to a linked
# fish-speech checkout's checkpoints.
# ----------------------------------------------------------------------------
def _find_checkpoint_dir():
    candidates = [APP_DIR / "checkpoints" / "s2-pro"]
    if _FS_ROOT:
        candidates.append(Path(_FS_ROOT) / "checkpoints" / "s2-pro")
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]  # default; loader will error clearly if it's missing


CKPT_DIR = _find_checkpoint_dir()
LLAMA_CHECKPOINT = str(CKPT_DIR)
DECODER_CHECKPOINT = str(CKPT_DIR / "codec.pth")
DECODER_CONFIG = "modded_dac_vq"

REFERENCES_DIR = Path("references")
STT_OUTPUT_DIR = Path("stt_output")
STT_OUTPUT_DIR.mkdir(exist_ok=True)

LOGO_PATH = str(APP_DIR / "assets" / "logo.png")
BUNDLED_VOICES_DIR = APP_DIR / "voices"

NO_VOICE = "(none - random / default voice)"

# Resolve compute device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
# CPU works but is slow; use full precision there for compatibility
PRECISION = torch.float32 if DEVICE == "cpu" else torch.bfloat16

# ----------------------------------------------------------------------------
# Load the engine once at startup
# ----------------------------------------------------------------------------
logger.info(f"Loading 12 Labs (S2-Pro engine) on {DEVICE} ...")
llama_queue = launch_thread_safe_queue(
    checkpoint_path=LLAMA_CHECKPOINT,
    device=DEVICE,
    precision=PRECISION,
    compile=False,
)
decoder_model = load_decoder_model(
    config_name=DECODER_CONFIG,
    checkpoint_path=DECODER_CHECKPOINT,
    device=DEVICE,
)
engine = TTSInferenceEngine(
    llama_queue=llama_queue,
    decoder_model=decoder_model,
    compile=False,
    precision=PRECISION,
)

# Warm-up so the first real request isn't slow (and confirms the model works)
logger.info("Warming up ...")
try:
    list(
        engine.inference(
            ServeTTSRequest(
                text="Hello world.",
                references=[],
                reference_id=None,
                max_new_tokens=256,
                chunk_length=200,
                top_p=0.7,
                repetition_penalty=1.2,
                temperature=0.7,
                format="wav",
            )
        )
    )
    logger.info("Warm-up complete.")
except Exception as e:
    logger.warning(f"Warm-up skipped: {e}")

# ----------------------------------------------------------------------------
# Whisper (loaded lazily on first use)
# ----------------------------------------------------------------------------
_whisper_cache = {}


def get_whisper(model_size: str):
    if model_size in _whisper_cache:
        return _whisper_cache[model_size]
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        logger.info(f"Whisper '{model_size}' loaded on CUDA.")
    except Exception as e:
        logger.warning(f"Whisper CUDA load failed ({e}); using CPU.")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        logger.info(f"Whisper '{model_size}' loaded on CPU.")
    _whisper_cache[model_size] = model
    return model


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def list_voices():
    try:
        return engine.list_reference_ids()
    except Exception as e:
        logger.warning(f"Could not list voices: {e}")
        return []


def voice_dropdown_update():
    return gr.update(choices=[NO_VOICE] + list_voices())


# ----------------------------------------------------------------------------
# 1. Text To Speech
# ----------------------------------------------------------------------------
def tts_generate(
    text, voice_id, max_new_tokens, chunk_length, top_p,
    repetition_penalty, temperature, seed, use_cache,
):
    if not text or not text.strip():
        return None, "Please enter some text."

    ref_id = None if (not voice_id or voice_id == NO_VOICE) else voice_id

    req = ServeTTSRequest(
        text=text,
        reference_id=ref_id,
        references=[],
        max_new_tokens=int(max_new_tokens),
        chunk_length=int(chunk_length),
        top_p=float(top_p),
        repetition_penalty=float(repetition_penalty),
        temperature=float(temperature),
        seed=int(seed) if seed else None,
        use_memory_cache=use_cache,
    )

    try:
        for result in engine.inference(req):
            if result.code == "final":
                return result.audio, "Done."
            if result.code == "error":
                return None, f"Error: {result.error}"
        return None, "No audio generated."
    except Exception as e:
        return None, f"Error: {e}"


# ----------------------------------------------------------------------------
# 2. Save a voice (voice cloning library)
# ----------------------------------------------------------------------------
def save_voice(name, audio_path, transcript, overwrite):
    if not name or not name.strip():
        return "Please enter a voice name.", voice_dropdown_update()
    name = name.strip()
    if not audio_path:
        return "Please upload or record a reference clip.", voice_dropdown_update()
    if not transcript or not transcript.strip():
        return (
            "Please enter the transcript (exactly what is said in the clip).",
            voice_dropdown_update(),
        )

    ref_dir = REFERENCES_DIR / name
    if ref_dir.exists():
        if overwrite:
            shutil.rmtree(ref_dir)
        else:
            return (
                f"A voice named '{name}' already exists. Tick 'Overwrite' to replace it.",
                voice_dropdown_update(),
            )

    try:
        engine.add_reference(
            id=name, wav_file_path=audio_path, reference_text=transcript.strip()
        )
    except Exception as e:
        return f"Could not save voice: {e}", voice_dropdown_update()

    return (
        f"Saved voice '{name}'. It's now in the Text To Speech dropdown.",
        voice_dropdown_update(),
    )


def delete_voice(name):
    if not name or name == NO_VOICE:
        return "Pick a voice to delete.", voice_dropdown_update()
    try:
        engine.delete_reference(name)
        return f"Deleted voice '{name}'.", voice_dropdown_update()
    except Exception as e:
        return f"Could not delete '{name}': {e}", voice_dropdown_update()


# ----------------------------------------------------------------------------
# 3. Speech To Text (Whisper)
# ----------------------------------------------------------------------------
def transcribe(audio_path, model_size, language):
    if not audio_path:
        return "", None, "Please upload or record some audio."
    try:
        model = get_whisper(model_size)
        lang = None if (not language or language == "auto") else language
        segments, info = model.transcribe(audio_path, language=lang, vad_filter=True)
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            return "", None, "No speech detected."

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = STT_OUTPUT_DIR / f"transcript_{stamp}.txt"
        out_path.write_text(text, encoding="utf-8")

        status = f"Transcribed ({info.language}). Saved to {out_path}"
        return text, str(out_path), status
    except Exception as e:
        return "", None, f"Error: {e}"


# ----------------------------------------------------------------------------
# Bundled voices: seed references/ from ./voices on startup
# ----------------------------------------------------------------------------
def seed_builtin_voices():
    """Copy any voices bundled in ./voices into references/ if missing."""
    if not BUNDLED_VOICES_DIR.exists():
        return
    REFERENCES_DIR.mkdir(exist_ok=True)
    for vdir in sorted(BUNDLED_VOICES_DIR.iterdir()):
        if not vdir.is_dir():
            continue
        has_audio = any(
            p.suffix.lower() in {".wav", ".mp3", ".flac"} for p in vdir.iterdir()
        )
        if not has_audio:
            continue
        dest = REFERENCES_DIR / vdir.name
        if dest.exists():
            continue
        try:
            shutil.copytree(vdir, dest)
            logger.info(f"Seeded built-in voice: {vdir.name}")
        except Exception as e:
            logger.warning(f"Could not seed voice {vdir.name}: {e}")


seed_builtin_voices()

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
TAGLINE = """
**12 Labs** is a developer-friendly voice-to-text app that helps you capture ideas, issues,
commits, and notes without breaking your flow. Speak your thoughts, let 12 Labs fetch the
words, and turn them into clean, GitHub-ready text.

Runs locally. The **Text To Speech** tab also supports inline emotion tags, e.g.
`[chuckle]`, `[emphasis]`, `[long pause]`, `[whisper]`, `[excited]`, `[sigh]`.
"""

with gr.Blocks(title="12 Labs") as app:
    with gr.Row():
        gr.Image(
            LOGO_PATH,
            show_label=False,
            container=False,
            height=110,
            buttons=[],
            interactive=False,
        )
    gr.Markdown(TAGLINE)

    with gr.Tabs():
        # ---------------------------------------------------------------- TTS
        with gr.Tab("Text To Speech"):
            with gr.Row():
                with gr.Column(scale=3):
                    tts_text = gr.Textbox(
                        label="Input Text",
                        placeholder="Type text here. Add tags like [chuckle] or [emphasis].",
                        lines=8,
                    )
                    with gr.Row():
                        voice_dd = gr.Dropdown(
                            label="Voice",
                            choices=[NO_VOICE] + list_voices(),
                            value=NO_VOICE,
                            scale=4,
                        )
                        refresh_btn = gr.Button("Refresh", scale=1)

                    with gr.Accordion("Advanced settings", open=False):
                        with gr.Row():
                            chunk_length = gr.Slider(
                                100, 400, 300, step=8,
                                label="Iterative Prompt Length (0=off)",
                            )
                            max_new_tokens = gr.Slider(
                                0, 2048, 1024, step=8,
                                label="Max tokens per batch (0=no limit)",
                            )
                        with gr.Row():
                            top_p = gr.Slider(0.7, 0.95, 0.8, step=0.01, label="Top-P")
                            repetition_penalty = gr.Slider(
                                0.9, 1.5, 1.1, step=0.01, label="Repetition Penalty"
                            )
                        with gr.Row():
                            temperature = gr.Slider(
                                0.7, 1.0, 0.8, step=0.01, label="Temperature"
                            )
                            seed = gr.Number(label="Seed (0 = random)", value=0)
                        use_cache = gr.Radio(
                            ["on", "off"], value="on", label="Use Memory Cache"
                        )

                with gr.Column(scale=3):
                    tts_audio = gr.Audio(label="Generated Audio", type="numpy")
                    tts_status = gr.Textbox(label="Status", interactive=False)
                    generate_btn = gr.Button("Generate", variant="primary")

            refresh_btn.click(voice_dropdown_update, None, voice_dd)
            generate_btn.click(
                tts_generate,
                [
                    tts_text, voice_dd, max_new_tokens, chunk_length, top_p,
                    repetition_penalty, temperature, seed, use_cache,
                ],
                [tts_audio, tts_status],
                concurrency_limit=1,
            )

        # -------------------------------------------------------- Voice Cloning
        with gr.Tab("Voice Cloning"):
            gr.Markdown(
                "Upload or record **10-30s** of clean speech, enter the exact transcript, "
                "and save it as a named voice. It will appear in the TTS dropdown."
            )
            with gr.Row():
                with gr.Column():
                    clone_name = gr.Textbox(
                        label="Voice name",
                        placeholder="e.g. sarah  (letters, numbers, - _ space)",
                    )
                    clone_audio = gr.Audio(label="Reference clip", type="filepath")
                    clone_text = gr.Textbox(
                        label="Transcript of the clip", lines=3,
                        placeholder="Exactly what is spoken in the clip.",
                    )
                    clone_overwrite = gr.Checkbox(label="Overwrite if it exists", value=False)
                    save_btn = gr.Button("Save voice", variant="primary")
                with gr.Column():
                    clone_status = gr.Textbox(label="Status", interactive=False)
                    gr.Markdown("**Delete a saved voice**")
                    del_dd = gr.Dropdown(
                        label="Saved voices", choices=[NO_VOICE] + list_voices(),
                        value=NO_VOICE,
                    )
                    with gr.Row():
                        del_refresh = gr.Button("Refresh")
                        del_btn = gr.Button("Delete", variant="stop")

            save_btn.click(
                save_voice,
                [clone_name, clone_audio, clone_text, clone_overwrite],
                [clone_status, voice_dd],
            ).then(voice_dropdown_update, None, del_dd)
            del_refresh.click(voice_dropdown_update, None, del_dd)
            del_btn.click(delete_voice, del_dd, [clone_status, voice_dd]).then(
                voice_dropdown_update, None, del_dd
            )

        # --------------------------------------------------------- Speech To Text
        with gr.Tab("Speech To Text"):
            gr.Markdown("Transcribe audio with Whisper. Saves a `.txt` you can reuse for TTS.")
            with gr.Row():
                with gr.Column():
                    stt_audio = gr.Audio(label="Audio to transcribe", type="filepath")
                    with gr.Row():
                        stt_model = gr.Dropdown(
                            label="Whisper model",
                            choices=["tiny", "base", "small", "medium", "large-v3"],
                            value="base",
                        )
                        stt_lang = gr.Dropdown(
                            label="Language",
                            choices=["auto", "en", "es", "fr", "de", "zh", "ja", "ko"],
                            value="auto",
                        )
                    stt_btn = gr.Button("Transcribe", variant="primary")
                with gr.Column():
                    stt_text = gr.Textbox(label="Transcript", lines=8)
                    stt_file = gr.File(label="Download .txt")
                    stt_status = gr.Textbox(label="Status", interactive=False)
                    send_to_tts = gr.Button("Send transcript to Text To Speech")
                    use_as_voice = gr.Button("Use this audio + transcript in Voice Cloning")

            stt_btn.click(
                transcribe, [stt_audio, stt_model, stt_lang],
                [stt_text, stt_file, stt_status],
            )
            send_to_tts.click(lambda t: t, stt_text, tts_text)
            use_as_voice.click(lambda a: a, stt_audio, clone_audio).then(
                lambda t: t, stt_text, clone_text
            )


if __name__ == "__main__":
    REFERENCES_DIR.mkdir(exist_ok=True)
    logger.info("Launching 12 Labs - browser opens automatically at http://127.0.0.1:7860")
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Base(),
        allowed_paths=[str(Path(LOGO_PATH).parent)],
    )
