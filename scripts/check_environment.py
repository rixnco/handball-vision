#!/usr/bin/env python3
from __future__ import annotations

import cv2
import torch
import ultralytics


def main() -> None:
    print(f"PyTorch       : {torch.__version__}")
    print(f"CUDA PyTorch  : {torch.version.cuda}")
    print(f"CUDA dispo.   : {torch.cuda.is_available()}")
    print(f"OpenCV        : {cv2.__version__}")
    print(f"Ultralytics   : {ultralytics.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected in the container.")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU           : {torch.cuda.get_device_name(device)}")
    print(f"VRAM          : {properties.total_memory / 1024**3:.1f} Gio")
    print(f"Capability    : {properties.major}.{properties.minor}")


if __name__ == "__main__":
    main()
