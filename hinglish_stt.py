"""Local Hinglish speech-to-text with Bodhan AI's Indic-Transcribe Flex (mixed-script output).

    .venv/bin/python hinglish_stt.py              # web UI: live microphone + file upload
    .venv/bin/python hinglish_stt.py clip.m4a     # transcribe one file in the terminal

One-time setup:
  1. Accept the model terms at https://huggingface.co/bodhan-ai/indic-transcribe-flex
     (the weights are licence-gated), then `hf auth login` if you are not logged in.
  2. uv venv .venv --python 3.12
     uv pip install --python .venv/bin/python \
         "bodhan-genai[asr-infer] @ git+https://github.com/Bodhan-AI/bodhan_genai" gradio
  3. ffmpeg on the PATH (used to read any audio or video format).

The weights (4.9 GB) download on first run into ./indic_transcribe_flex. After that
nothing leaves this machine.

Built with Indic-Transcribe from Bodhan AI / AI4Bharat.
"""
import argparse
import html
import io
import os
import subprocess
import time

import soundfile as sf
import torch

REPO = "bodhan-ai/indic-transcribe-flex"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indic_transcribe_flex")
# The repo also holds a second 4.9 GB copy of the weights for NeMo; these are all we need.
MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors",
               "feature_extractor.safetensors", "tokenizer_*"]

# Hinglish is decoded as Hindi. The model's own language detection is right for Hindi only
# about a quarter of the time (Bodhan's measurement), and a wrong guess gives the wrong
# script, so the language is fixed here instead of detected.
LANG = "hi"
# itn=True is the "mixed script" mode: Hindi in Devanagari, English words and digits in Latin.
MIXED = dict(itn=True)

_engine = None


def clean(text):
    """In mixed mode the model writes the literal token REDACTED for silence, noise and
    sub-second fragments (measured here). It is its "no speech" answer, so drop it."""
    return " ".join(w for w in text.split() if w != "REDACTED")


def get_engine():
    """Download (first run only) and load the model once."""
    global _engine
    if _engine is None:
        from huggingface_hub import snapshot_download
        from bodhan_genai.asr import IndicASREngine

        snapshot_download(REPO, allow_patterns=MODEL_FILES, local_dir=MODEL_DIR)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _engine = IndicASREngine(MODEL_DIR, device=device, dtype=torch.bfloat16)
    return _engine


def load_audio(path):
    """Any audio/video file -> mono float32 tensor at the model's 16 kHz."""
    wav_bytes = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-f", "wav", "-"],
        capture_output=True, check=True,
    ).stdout
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    return get_engine().fe.resample(torch.from_numpy(audio), sr)


def transcribe_file(path):
    """Returns (text, details string). Audio over 45 s is split at pauses by the engine."""
    wav = load_audio(path)
    seconds = wav.numel() / 16000
    t0 = time.perf_counter()
    text = clean(get_engine().transcribe_long(wav, LANG, **MIXED))
    elapsed = time.perf_counter() - t0
    return text, f"audio: {seconds:.1f}s | transcribed in {elapsed:.2f}s ({seconds / elapsed:.1f}x real time)"


def new_live_stream(sample_rate):
    """Live transcription: the model cannot emit word by word, so speech is cut at pauses.
    Each finished phrase is decoded once (final); the phrase in progress is re-decoded
    every 1.5 s to show provisional text."""
    from bodhan_genai.asr.serving.streaming import VadStream

    engine = get_engine()

    def decode(span):
        return clean(engine.transcribe_batch([engine.fe.resample(span, sample_rate)], LANG, **MIXED)[0])

    # The stream runs at the microphone's own rate and each whole phrase is resampled once,
    # so there are no resampling seams between the half-second packets.
    return VadStream(transcribe=decode, sample_rate=sample_rate,
                     endpoint_silence_s=0.6, max_segment_s=20.0, partial_interval_s=1.5)


def build_ui():
    import gradio as gr

    def render(stream):
        if stream is None:
            return ""
        return (f"<div style='font-size:1.4em;line-height:1.6;min-height:4em'>"
                f"{html.escape(stream.committed_text)} "
                f"<span style='opacity:.5'>{html.escape(stream.provisional_text)}</span></div>")

    def on_chunk(stream, chunk):
        if chunk is None:
            return stream, render(stream)
        sr, data = chunk
        audio = torch.from_numpy(data)
        audio = audio.float() / 32768 if not audio.is_floating_point() else audio.float()
        if audio.ndim == 2:
            audio = audio.mean(dim=1)
        if stream is None:
            stream = new_live_stream(sr)
        stream.push(audio)
        return stream, render(stream)

    def on_stop(stream):
        if stream is not None:
            stream.finalize()
        return stream, render(stream)

    def on_file(path):
        if not path:
            return "", "No audio provided."
        try:
            return transcribe_file(path)
        except Exception as e:  # show errors in the UI instead of a blank result
            return "", f"Error: {type(e).__name__}: {e}"

    with gr.Blocks(title="Hinglish STT") as demo:
        gr.Markdown(
            "## Hinglish speech-to-text, fully local\n"
            "Hindi in Devanagari, English words and numbers in Latin. "
            "Built with Indic-Transcribe from Bodhan AI / AI4Bharat."
        )
        with gr.Tab("Live microphone"):
            gr.Markdown("Press record and talk. Grey text is provisional; it turns final at each pause.")
            stream = gr.State(None)
            mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Microphone")
            live = gr.HTML()
            mic.stream(on_chunk, [stream, mic], [stream, live], stream_every=0.5, show_progress="hidden")
            mic.stop_recording(on_stop, [stream], [stream, live])
            mic.start_recording(lambda: (None, ""), None, [stream, live])
        with gr.Tab("File"):
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload or record")
            btn = gr.Button("Transcribe", variant="primary")
            text = gr.Textbox(label="Transcript", lines=6)
            info = gr.Textbox(label="Details")
            btn.click(on_file, [audio], [text, info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Local Hinglish speech-to-text (Indic-Transcribe Flex)")
    ap.add_argument("file", nargs="?", help="audio file to transcribe; omit to launch the web UI")
    args = ap.parse_args()

    if args.file:
        out, details = transcribe_file(args.file)
        print(out)
        print(f"[{details}]")
    else:
        get_engine()  # load before the first request so the UI is responsive from the start
        build_ui().launch()
