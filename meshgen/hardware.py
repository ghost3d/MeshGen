"""Hardware and GPU capability detection with safe caching for Blender UI."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class HardwareInfo:
    """Detected compute hardware summary."""

    os_name: str
    arch: str
    backend: str  # "CUDA", "MPS", "CPU"
    gpu_name: str
    vram_gb: float
    cuda_driver_version: str = ""
    recommended_torch_index: str = "https://download.pytorch.org/whl/cpu"

    @property
    def summary_line(self) -> str:
        if self.backend == "CUDA":
            return f"{self.gpu_name} · {self.vram_gb:.1f} GB VRAM (CUDA)"
        if self.backend == "MPS":
            return f"{self.gpu_name} (Apple Silicon MPS)"
        return f"CPU Mode ({self.arch})"


_CACHED_HW: Optional[HardwareInfo] = None


def _subprocess_kwargs() -> dict:
    kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "timeout": 4,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _detect_nvidia_gpu() -> Optional[tuple[str, float, str]]:
    """Query nvidia-smi for primary GPU name, total VRAM in GB, and CUDA version."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and os.name == "nt":
        candidate = r"C:\Windows\System32\nvidia-smi.exe"
        if os.path.isfile(candidate):
            nvidia_smi = candidate
    if not nvidia_smi:
        return None

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            **_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return None
        name = parts[0]
        vram_mb = float(parts[1])
        vram_gb = round(vram_mb / 1024.0, 1)

        cuda_ver = ""
        ver_proc = subprocess.run([nvidia_smi], **_subprocess_kwargs())
        if ver_proc.returncode == 0 and "CUDA Version:" in ver_proc.stdout:
            after = ver_proc.stdout.split("CUDA Version:", 1)[1].strip()
            cuda_ver = after.split()[0].strip()

        return name, vram_gb, cuda_ver
    except Exception:
        return None


def _select_cuda_torch_index(cuda_version: str) -> str:
    """Choose the best PyTorch CUDA wheel index for the detected driver."""
    try:
        parts = cuda_version.split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        if (major, minor) >= (12, 8):
            return "https://download.pytorch.org/whl/cu128"
        if (major, minor) >= (12, 4):
            return "https://download.pytorch.org/whl/cu124"
        if (major, minor) >= (12, 1):
            return "https://download.pytorch.org/whl/cu121"
        if (major, minor) >= (11, 8):
            return "https://download.pytorch.org/whl/cu118"
    except Exception:
        pass
    return "https://download.pytorch.org/whl/cu124"


def _detect_apple_silicon() -> Optional[str]:
    """Detect Apple Silicon GPU on macOS."""
    if platform.system() != "Darwin":
        return None
    if platform.machine().lower() in ("arm64", "aarch64"):
        return "Apple Silicon GPU"
    return None


def detect_hardware(force_refresh: bool = False) -> HardwareInfo:
    """Return cached HardwareInfo without blocking repeated UI redraws."""
    global _CACHED_HW
    if _CACHED_HW is not None and not force_refresh:
        return _CACHED_HW

    os_name = platform.system()
    arch = platform.machine()

    nvidia = _detect_nvidia_gpu()
    if nvidia is not None:
        gpu_name, vram_gb, cuda_ver = nvidia
        _CACHED_HW = HardwareInfo(
            os_name=os_name,
            arch=arch,
            backend="CUDA",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            cuda_driver_version=cuda_ver,
            recommended_torch_index=_select_cuda_torch_index(cuda_ver),
        )
        return _CACHED_HW

    apple = _detect_apple_silicon()
    if apple is not None:
        _CACHED_HW = HardwareInfo(
            os_name=os_name,
            arch=arch,
            backend="MPS",
            gpu_name=apple,
            vram_gb=16.0,
            cuda_driver_version="",
            recommended_torch_index="https://pypi.org/simple",
        )
        return _CACHED_HW

    _CACHED_HW = HardwareInfo(
        os_name=os_name,
        arch=arch,
        backend="CPU",
        gpu_name="No supported GPU detected",
        vram_gb=0.0,
        cuda_driver_version="",
        recommended_torch_index="https://download.pytorch.org/whl/cpu",
    )
    return _CACHED_HW
