"""Web UI: a live microphone tab and a file tab."""
import html
import os

import torch

from hinglish_stt.model import release_cached_memory
from hinglish_stt.transcribe import live_stream, transcribe_file

# Gradio reports usage statistics to its servers by default. This app is meant to be local only.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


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
            stream = live_stream(sr)
        stream.push(audio)
        return stream, render(stream)

    def on_stop(stream):
        if stream is not None:
            stream.finalize()
            release_cached_memory()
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
