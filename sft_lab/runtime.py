"""Hardware selection without CUDA-only assumptions."""

import gc
import platform
from importlib.metadata import version
import torch


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dtype():
    """M4 native bf16 is fast; unsupported devices use fp32."""
    device = device_name()
    if device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float32


def environment():
    device = device_name()
    return {
        "device": device,
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "accelerate",
                "rouge-score",
            )
        },
        "base_precision": str(model_dtype()),
        "adapter_precision": "float32",
        "quantization": None,
    }


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
