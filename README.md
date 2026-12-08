# Live-STT-Hinglish

Local speech-to-text for Hinglish (Hindi and English mixed in one sentence), with a live
microphone mode and file transcription. After the first run, nothing leaves your machine.

Hindi is written in Devanagari and English words and numbers stay in Latin, the way
Hinglish is usually typed:

```
कल office में meeting है 3 बजे please सबको inform कर देना और presentation ready रखना
```

Built with [Indic-Transcribe Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex)
from Bodhan AI / AI4Bharat, a 1.2B-parameter speech model for 27 Indian languages.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` on the PATH (reads any audio or video format)
- A Hugging Face account that has accepted the model terms (see setup)
- About 3 GB of free memory and 2.3 GB of disk (7 GB during the first run)

Developed and measured on an Apple M4 with 16 GB, using the Mac GPU. Without an Apple
GPU it falls back to CPU, which is untested.

## Setup

1. Accept the licence on the [model page](https://huggingface.co/bodhan-ai/indic-transcribe-flex)
   (access is granted automatically), then log in once:

   ```bash
   hf auth login
   ```

2. Install:

   ```bash
   git clone https://github.com/jayesh-masade/Live-STT-Hinglish.git
   cd Live-STT-Hinglish
   uv sync
   ```

The first run downloads the weights (4.9 GB), converts them to half precision (2.3 GB)
and deletes the original. They are stored in `~/.cache/hinglish-stt/`.

## Usage

```bash
uv run hinglish-stt               # web UI at http://127.0.0.1:7860
uv run hinglish-stt clip.m4a      # transcribe one file in the terminal
```

The web UI has two tabs:

- **Live microphone**: press record and talk. Grey text is provisional and turns final
  at each pause.
- **File**: upload or record a clip of any length.

## How it works

- **Language is fixed to Hindi.** The model's own language detection is right for Hindi
  only about a quarter of the time (Bodhan's measurement), and a wrong guess produces the
  wrong script.
- **Mixed-script mode** is the model's `itn` output mode.
- **Live mode is phrase by phrase.** This kind of model cannot emit text word by word, so
  speech is cut at pauses of 0.6 s. Each finished phrase is decoded once; the phrase in
  progress is re-decoded every 1.5 s for provisional text.
- **Long files** are split at pauses into pieces of up to 25 s and decoded 8 at a time.
- **No-speech filter.** In mixed mode the model writes the literal word `REDACTED` for
  silence, noise and sub-second fragments. The app drops it.

## Resource use

Measured on an Apple M4 (16 GB), peak memory of the whole process:

| Task | Peak memory | Time |
|---|---|---|
| Short clip (4-6 s) from a cold start | 2.9 GB | about 6 s, of which 3 s is loading the model |
| Short clip once the model is loaded | | 0.6-0.8 s |
| 10-minute file | 4.1 GB | 17.5 s (34x real time) |
| Web UI, idle after a request | 2.8 GB | |

What keeps this low:

- Weights are stored and run in half precision (bfloat16), which Bodhan measured as
  accuracy-neutral. Compared with loading the published fp32 file, this halves the disk
  use and cuts peak memory by 1.1 GB, with identical transcripts on the test clips.
- Long files are decoded 8 pieces at a time, not the library default of 64. On the
  10-minute file that lowers the peak from 6.2 GB to 4.1 GB, at 34x instead of 49x real
  time, with no accuracy difference beyond run-to-run noise.
- Cached GPU memory is released after each file and each live session.
- Only the files needed for inference are downloaded; the repository's second 4.9 GB
  copy of the weights (for NeMo) is skipped.

## Project layout

```
src/hinglish_stt/
  model.py        download, one-time half-precision conversion, loading
  transcribe.py   file transcription and the live phrase-by-phrase stream
  app.py          web UI
  cli.py          the hinglish-stt command
tests/            tests that run without the model
examples/shruti/  a small demo of Udgam Labs' Shruti, an earlier 30 MB model tried first
```

Run the tests with `uv run pytest`.

## Limitations

- Bodhan has published no accuracy figures for mixed-script mode and notes that it will
  occasionally get number and script choices wrong (for example `एक` written as `1`).
- Rare names and technical English words are spelt by sound.
- Not yet tested on noisy street audio, phone-call quality or overlapping speakers. The
  model is trained for one speaker at a time.
- Pauses are detected by loudness, so loud background noise can delay a phrase from
  being finalised.

## Model licence

The model is released under the
[Indic Open Model License v1.0](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md).
It allows research and commercial use with conditions, including attribution, written
permission before hosting it as a service for others, and a list of prohibited uses. Read
it before building on this. The weights are not part of this repository.
