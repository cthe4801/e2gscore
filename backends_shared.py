"""
backends_shared.py -- what the torch backends share: the TF32 pin, and the SHA-256 that names a weights file.

Imports without torch: each backend passes its own `torch` module in.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional


def pin_fp32(torch, device: Optional[Any] = None) -> Dict[str, Any]:
    """Turn TF32 off for cuDNN convolutions and CUDA matmuls, and return the defaults it replaced and the GPU of
    `device` (None: the current CUDA device), for the manifest.

    The configs declare fp32. TF32 keeps fp32's exponent but only 10 mantissa bits, and torch turns it on for cuDNN
    convolutions by default, so a convolutional trunk would compute something else on compute capability 8.0 and up
    with nothing in the manifest to say so. Every trunk is pinned alike, so comparing two trunks adds no hardware
    term. Call it before the model reaches the device.
    """
    found = {"cudnn_allow_tf32_default": bool(torch.backends.cudnn.allow_tf32),
             "matmul_allow_tf32_default": bool(torch.backends.cuda.matmul.allow_tf32)}
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    found["tf32_pinned_off"] = True
    dev = torch.device("cuda" if device is None else device)
    if dev.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if dev.index is None else dev.index
        capability = torch.cuda.get_device_capability(index)
        found["gpu_name"] = torch.cuda.get_device_name(index)
        found["gpu_capability"] = ".".join(str(v) for v in capability)
        found["tf32_capable"] = capability[0] >= 8
    return found


def file_sha256(path: str) -> str:
    """The SHA-256 of a file, read in 16 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()
