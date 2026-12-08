"""Tests for the parts that do not need the 2.3 GB model."""
import math

import soundfile as sf
import torch

from hinglish_stt.transcribe import clean, live_stream, load_audio


def tone(seconds, sample_rate, amplitude=0.3):
    t = torch.arange(int(seconds * sample_rate)) / sample_rate
    return amplitude * torch.sin(2 * math.pi * 220 * t)


def test_clean_drops_the_no_speech_token():
    assert clean("REDACTED") == ""
    assert clean("मेरा order REDACTED कब आएगा") == "मेरा order कब आएगा"
    assert clean("the file was redacted") == "the file was redacted"


def test_load_audio_returns_mono_at_the_file_rate(tmp_path):
    path = tmp_path / "stereo.wav"
    stereo = torch.stack([tone(1.0, 44100), tone(1.0, 44100)], dim=1)
    sf.write(path, stereo.numpy(), 44100)

    audio, sample_rate = load_audio(str(path))

    assert sample_rate == 44100
    assert audio.shape == (44100,)
    assert audio.dtype == torch.float32


def test_live_stream_finalises_one_phrase_per_pause():
    sample_rate = 16000
    spans = []

    def decode(span):
        spans.append(span.numel() / sample_rate)
        return f"phrase{len(spans)}"

    stream = live_stream(sample_rate, decode=decode)
    stream.partial_interval_s = None  # finals only, so every decode call is one phrase
    silence = torch.randn(int(1.5 * sample_rate)) * 1e-4
    audio = torch.cat([silence, tone(3.0, sample_rate), silence, tone(2.0, sample_rate), silence])
    for start in range(0, audio.numel(), sample_rate // 2):  # half-second packets, as the UI sends
        stream.push(audio[start:start + sample_rate // 2])
    stream.finalize()

    assert stream.committed_text == "phrase1 phrase2"
    assert abs(spans[0] - 3.0) < 0.3 and abs(spans[1] - 2.0) < 0.3
