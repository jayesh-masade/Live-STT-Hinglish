"""Small local demo for Udgam Labs' Shruti (Hindi / English / Hinglish ASR, built on Cactus Whistle).

    pip install -r requirements.txt
    python shruti_demo.py                  # web UI: record from mic or upload a file
    python shruti_demo.py clip.wav         # transcribe one file in the terminal
    python shruti_demo.py clip.wav --keywords "Udgam, Shruti"

The model (~30 MB) is downloaded from Hugging Face on first run into ./shruti_model.
"""
import argparse
import os
import tempfile
import time
from math import gcd

# The cactus-compute Python package sends anonymous usage counts by default. Off here;
# remove this line if you want the default behaviour.
os.environ.setdefault("CACTUS_TELEMETRY", "0")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = "udgamlabs/Shruti"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shruti_model")
TARGET_SR = 16000

_model = None


def get_model():
    """Download (first run only) and load Shruti once."""
    global _model
    if _model is None:
        from huggingface_hub import snapshot_download
        from cactus import Whistle

        snapshot_download(REPO, allow_patterns=["shruti.cact", "config.json"], local_dir=MODEL_DIR)
        _model = Whistle(os.path.join(MODEL_DIR, "shruti.cact"))
    return _model


def to_16k_mono(path):
    """Convert any readable audio file to a temporary 16 kHz mono WAV. Returns (path, seconds)."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    sf.write(tmp.name, audio, TARGET_SR, subtype="PCM_16")
    return tmp.name, len(audio) / TARGET_SR


def transcribe(path, language="auto", keywords=""):
    """Returns (text, details string)."""
    if not path:
        return "", "No audio provided."
    wav, seconds = to_16k_mono(path)
    try:
        kwargs = {}
        if language != "auto":
            kwargs["language"] = language
        kws = [k.strip() for k in keywords.split(",") if k.strip()]
        if kws:
            kwargs["keywords"] = kws
        model = get_model()  # first call includes the download + load time
        t0 = time.perf_counter()
        result = model.transcribe(wav, **kwargs)
        elapsed = time.perf_counter() - t0
    finally:
        os.unlink(wav)

    if isinstance(result, dict):
        text = result.get("text", "")
        detected = result.get("language", "?")
    else:
        text, detected = str(result), "?"
    details = f"language: {detected} | audio: {seconds:.1f}s | transcribed in {elapsed:.2f}s"
    return text, details


def build_ui():
    import gradio as gr

    def run(audio_path, language, keywords):
        try:
            return transcribe(audio_path, language, keywords)
        except Exception as e:  # show errors in the UI instead of a blank result
            return "", f"Error: {type(e).__name__}: {e}"

    with gr.Blocks(title="Shruti demo") as demo:
        gr.Markdown(
            "## Shruti: offline Hindi / English / Hinglish speech-to-text\n"
            "Runs locally. Hindi comes out in Devanagari, English words in lowercase Latin. "
            "The first transcription downloads the model (~30 MB)."
        )
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", format="wav",
                         label="Speak or upload audio")
        with gr.Row():
            lang = gr.Dropdown(["auto", "hi", "en"], value="auto",
                               label="Language (keep on auto for Hinglish; use en only for all-English speech)")
            kw = gr.Textbox(label="Keywords (optional, comma-separated names or terms)")
        btn = gr.Button("Transcribe", variant="primary")
        text = gr.Textbox(label="Transcript", lines=4)
        info = gr.Textbox(label="Details")
        btn.click(run, [audio, lang, kw], [text, info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Shruti Hinglish ASR demo")
    ap.add_argument("file", nargs="?", help="audio file to transcribe; omit to launch the web UI")
    ap.add_argument("--language", default="auto", choices=["auto", "hi", "en"])
    ap.add_argument("--keywords", default="", help="comma-separated names/terms to favour")
    args = ap.parse_args()

    if args.file:
        out, details = transcribe(args.file, args.language, args.keywords)
        print(out)
        print(f"[{details}]")
    else:
        build_ui().launch()

