"""Model download, one-time conversion to half precision, and loading."""
import shutil
from pathlib import Path

import torch

REPO = "bodhan-ai/indic-transcribe-flex"
MODEL_DIR = Path.home() / ".cache" / "hinglish-stt" / "indic-transcribe-flex"
# The repo also holds a second 4.9 GB copy of the weights for NeMo; these are all we need.
MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors",
               "feature_extractor.safetensors", "tokenizer_*"]

_engine = None


def _download_and_convert():
    """Fetch the published fp32 weights (4.9 GB), rewrite them as bfloat16 (2.3 GB) and
    delete the original.

    The model runs in bfloat16 either way (Bodhan measured that as accuracy-neutral), so
    keeping fp32 on disk buys nothing. Measured on an M4: loading from the bfloat16 file
    takes 3 s instead of 4 s and peaks 1.1 GB lower, with identical transcripts.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(snapshot_download(REPO, allow_patterns=MODEL_FILES, local_dir=MODEL_DIR / "fp32"))
    half = {}
    with safe_open(src / "model.safetensors", "pt") as f:
        metadata = f.metadata()
        for name in f.keys():
            tensor = f.get_tensor(name)
            half[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
    for path in src.iterdir():
        if path.is_file() and path.name != "model.safetensors":
            shutil.copy(path, MODEL_DIR)
    # The weights file is renamed into place last, so its presence means "ready to load"
    # even if an earlier run was interrupted.
    tmp = MODEL_DIR / "model.safetensors.tmp"
    save_file(half, tmp, metadata=metadata)
    tmp.rename(MODEL_DIR / "model.safetensors")
    shutil.rmtree(src)


def get_engine():
    """Load the model once. Only the first ever run touches the network."""
    global _engine
    if _engine is None:
        from bodhan_genai.asr import IndicASREngine

        if not (MODEL_DIR / "model.safetensors").exists():
            _download_and_convert()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _engine = IndicASREngine(str(MODEL_DIR), device=device, dtype=torch.bfloat16)
    return _engine


def release_cached_memory():
    """Hand GPU memory that PyTorch keeps cached after a job back to the system."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
