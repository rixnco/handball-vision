from __future__ import annotations

import time

import torch


def main() -> None:
    print(f"PyTorch : {torch.__version__}")
    print(f"CUDA PyTorch : {torch.version.cuda}")
    print(f"CUDA disponible : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise SystemExit("Aucun GPU CUDA détecté.")

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)

    print(f"GPU : {torch.cuda.get_device_name(device)}")
    print(f"VRAM : {properties.total_memory / 1024**3:.1f} Gio")
    print(
        f"Compute capability : "
        f"{properties.major}.{properties.minor}"
    )

    size = 8192

    first = torch.randn((size, size), device=device)
    second = torch.randn((size, size), device=device)

    # Échauffement CUDA.
    _ = first @ second
    torch.cuda.synchronize()

    start = time.perf_counter()

    result = first @ second
    torch.cuda.synchronize()

    duration = time.perf_counter() - start

    print(f"Calcul terminé en {duration:.3f} seconde(s).")
    print(f"Résultat : {result.shape}")
    print(f"Périphérique : {result.device}")


if __name__ == "__main__":
    main()
