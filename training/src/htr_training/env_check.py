from __future__ import annotations

import importlib
import platform
import subprocess
import sys


REQUIRED = [
    "torch",
    "transformers",
    "accelerate",
    "jiwer",
    "cv2",
    "PIL",
    "numpy",
    "pandas",
    "yaml",
    "sklearn",
]


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    missing: list[str] = []
    for module in REQUIRED:
        try:
            imported = importlib.import_module(module)
            version = getattr(imported, "__version__", "installed")
            print(f"{module}: {version}")
        except ImportError:
            missing.append(module)
            print(f"{module}: MISSING")
    if missing:
        raise SystemExit(
            "Missing training dependencies: "
            + ", ".join(missing)
            + "\nInstall with: pip install -r training/requirements-training.txt"
        )

    import torch

    print(f"torch.version.cuda: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"CUDA available: yes")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {props.name}, VRAM={props.total_memory / 1024**3:.1f} GB")
    else:
        print("CUDA available: no")
        if torch.version.cuda is None:
            print("PyTorch appears to be a CPU-only build.")
        print("Training can run on CPU only if `training.allow_cpu: true`, but it will be very slow.")
        try:
            result = subprocess.run(
                ["nvidia-smi"],
                text=True,
                capture_output=True,
                check=False,
                timeout=10,
            )
            if result.returncode == 0:
                print("nvidia-smi is available, so reinstall a CUDA-enabled PyTorch wheel.")
            else:
                print("nvidia-smi failed. Check NVIDIA driver installation and PATH.")
        except Exception:
            print("nvidia-smi is not available. Install/update the NVIDIA driver first.")


if __name__ == "__main__":
    main()
