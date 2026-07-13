from __future__ import annotations

import shutil
import subprocess
import sys

import cv2
import torch
import ultralytics


def first_line(command: list[str]) -> str:
    if shutil.which(command[0]) is None:
        return f"{command[0]} introuvable"

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout.strip() or result.stderr.strip()

    if not output:
        return "version inconnue"

    return output.splitlines()[0]


print("=" * 72)
print("ENVIRONNEMENT VISION CUDA")
print("=" * 72)

print(f"Python          : {sys.version.split()[0]}")
print(f"PyTorch         : {torch.__version__}")
print(f"CUDA PyTorch    : {torch.version.cuda}")
print(f"OpenCV          : {cv2.__version__}")
print(f"Ultralytics     : {ultralytics.__version__}")
print(f"FFmpeg          : {first_line(['ffmpeg', '-version'])}")
print(f"Toolkit CUDA    : {first_line(['nvcc', '--version'])}")
print(f"CUDA disponible : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise RuntimeError(
        "PyTorch ne voit pas la RTX 4090. "
        "Vérifie Docker Desktop, WSL2 et --gpus=all."
    )

device = torch.device("cuda:0")
properties = torch.cuda.get_device_properties(device)

print(f"GPU             : {torch.cuda.get_device_name(device)}")
print(f"VRAM            : {properties.total_memory / 1024**3:.1f} Gio")
print(
    f"Capability      : "
    f"{properties.major}.{properties.minor}"
)

first = torch.randn((2048, 2048), device=device)
second = torch.randn((2048, 2048), device=device)

result = first @ second
torch.cuda.synchronize()

print(f"Calcul GPU      : OK sur {result.device}")
print("=" * 72)
