"""Transcription: whole files, and live audio cut into phrases at pauses."""
import io
import subprocess
import time

import soundfile as sf
import torch

from hinglish_stt.model import get_engine, release_cached_memory

# Hinglish is decoded as Hindi. The model's own language detection is right for Hindi only
# about a quarter of the time (Bodhan's measurement), and a wrong guess gives the wrong
# script, so the language is fixed here instead of detected.
LANG = "hi"
# itn=True is the "mixed script" mode: Hindi in Devanagari, English words and digits in Latin.
MIXED = dict(itn=True)
# Long files are split at pauses and decoded this many pieces at a time. Measured on a
# 10-minute file (M4): 64 pieces peaks at 6.2 GB, 8 at 4.2 GB and still 33x real time;
# going lower saves no more memory.
LONG_FILE_BATCH = 8


def clean(text):
    """In mixed mode the model writes the literal token REDACTED for silence, noise and
    sub-second fragments (measured here). It is its "no speech" answer, so drop it."""
    return " ".join(w for w in text.split() if w != "REDACTED")


def load_audio(path):
    """Any audio/video file -> (mono float32 tensor, sample rate). Decoded by ffmpeg."""
    wav_bytes = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-f", "wav", "-"],
        capture_output=True, check=True,
    ).stdout
    audio, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    return torch.from_numpy(audio), sample_rate


def transcribe_file(path):
    """Returns (text, details string). Audio over 45 s is split at pauses by the engine."""
    engine = get_engine()
    wav = engine.fe.resample(*load_audio(path))
    seconds = wav.numel() / engine.fe.sample_rate
    t0 = time.perf_counter()
    text = clean(engine.transcribe_long(wav, LANG, batch_size=LONG_FILE_BATCH, **MIXED))
    elapsed = time.perf_counter() - t0
    release_cached_memory()
    return text, f"audio: {seconds:.1f}s | transcribed in {elapsed:.2f}s ({seconds / elapsed:.1f}x real time)"


def live_stream(sample_rate, decode=None):
    """Live transcription: the model cannot emit word by word, so speech is cut at pauses.
    Each finished phrase is decoded once (final); the phrase in progress is re-decoded
    every 1.5 s to show provisional text.

    `decode(span) -> str` defaults to the model; tests pass a stand-in.
    """
    from bodhan_genai.asr.serving.streaming import VadStream

    if decode is None:
        engine = get_engine()

        def decode(span):
            wav = engine.fe.resample(span, sample_rate)
            return clean(engine.transcribe_batch([wav], LANG, **MIXED)[0])

    # The stream runs at the microphone's own rate and each whole phrase is resampled once,
    # so there are no resampling seams between the half-second packets.
    return VadStream(transcribe=decode, sample_rate=sample_rate,
                     endpoint_silence_s=0.6, max_segment_s=20.0, partial_interval_s=1.5)
