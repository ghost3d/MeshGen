"""Bootstrap and manage MeshGen's isolated local Python virtual environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Allow running directly as a script inside Blender or host Python
_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from protocol import emit_error, emit_progress, emit_result  # noqa: E402


CORE_PACKAGES = [
    "huggingface_hub>=0.26.0",
    "safetensors>=0.4.5",
    "transformers>=4.46.0",
    "diffusers>=0.31.0",
    "accelerate>=1.0.0",
    "pillow>=10.4.0",
    "numpy>=1.26.0,<2.3.0",
    "scipy>=1.13.0",
    "trimesh>=4.5.0",
    "rembg>=2.0.59",
    "onnxruntime>=1.19.0",
    "tqdm>=4.66.0",
]

ENGINE_PACKAGES = {
    "hunyuan3d": {
        "pip": ["einops", "omegaconf", "opencv-python-headless", "pymeshlab", "xatlas"],
        "git": ["git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"],
    },
    "trellis2": {
        "pip": ["easydict", "imageio", "opencv-python-headless", "einops", "xatlas"],
        "git": ["git+https://github.com/microsoft/TRELLIS.2.git"],
    },
    "triposg": {
        "pip": ["einops", "scikit-image", "pymeshlab"],
        "git": ["git+https://github.com/VAST-AI-Research/TripoSG.git"],
    },
    "triposr": {
        "pip": ["einops", "omegaconf", "xatlas", "scikit-image"],
        "git": ["git+https://github.com/VAST-AI-Research/TripoSR.git"],
    },
    "ultrashape": {
        "pip": ["einops", "omegaconf", "scikit-image"],
        "git": ["git+https://github.com/PKU-YuanGroup/UltraShape-1.0.git"],
    },
}


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run_cmd(cmd: list[str], step_label: str) -> None:
    print(f"[MeshGen Setup] {step_label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip("\r\n"), flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{step_label} failed (exit code {rc}).")


def _load_meta(meta_path: Path) -> dict:
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_meta(meta_path: Path, data: dict) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def setup_core_runtime(venv_dir: Path, meta_path: Path, torch_channel: str, torch_index_url: str) -> None:
    uv_bin = shutil.which("uv")
    venv_py = _venv_python(venv_dir)

    emit_progress(5.0, "Creating isolated Python virtual environment...")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if not venv_py.is_file():
        if uv_bin:
            try:
                _run_cmd([uv_bin, "venv", "--python", "3.11", str(venv_dir)], "Create Python 3.11 venv via uv")
            except Exception:
                _run_cmd([sys.executable, "-m", "venv", str(venv_dir)], "Create Python venv")
        else:
            _run_cmd([sys.executable, "-m", "venv", str(venv_dir)], "Create Python venv")

    if not venv_py.is_file():
        raise RuntimeError(f"Virtual environment python executable missing at {venv_py}")

    def pip_install(args: list[str], label: str) -> None:
        if uv_bin:
            _run_cmd([uv_bin, "pip", "install", "--python", str(venv_py)] + args, label)
        else:
            _run_cmd([str(venv_py), "-m", "pip", "install"] + args, label)

    if not uv_bin:
        emit_progress(15.0, "Upgrading pip & build tooling...")
        _run_cmd([str(venv_py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], "Upgrade pip")

    emit_progress(28.0, f"Installing PyTorch ({torch_channel.upper()})...")
    torch_args = ["torch", "torchvision"]
    if torch_index_url and "pypi.org" not in torch_index_url:
        torch_args += ["--index-url", torch_index_url]
    pip_install(torch_args, f"Install PyTorch ({torch_channel})")

    emit_progress(65.0, "Installing Hugging Face, Diffusers, Trimesh & rembg...")
    pip_install(CORE_PACKAGES, "Install core ML packages")

    meta = _load_meta(meta_path)
    meta.update(
        {
            "core_installed": True,
            "torch_channel": torch_channel,
            "torch_index_url": torch_index_url,
            "python_executable": str(venv_py),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "installed_engines": sorted(set(meta.get("installed_engines", []))),
        }
    )
    _save_meta(meta_path, meta)

    emit_progress(100.0, "Local ML runtime ready")
    emit_result(venv_python=str(venv_py), torch_channel=torch_channel)


def install_engine_deps(venv_dir: Path, meta_path: Path, engine_family: str) -> None:
    venv_py = _venv_python(venv_dir)
    if not venv_py.is_file():
        raise RuntimeError("Local ML runtime is not installed yet. Run Install Local Runtime first.")

    spec = ENGINE_PACKAGES.get(engine_family)
    if not spec:
        raise ValueError(f"Unknown engine family: {engine_family}")

    uv_bin = shutil.which("uv")

    def pip_install(args: list[str], label: str) -> None:
        if uv_bin:
            _run_cmd([uv_bin, "pip", "install", "--python", str(venv_py)] + args, label)
        else:
            _run_cmd([str(venv_py), "-m", "pip", "install"] + args, label)

    pip_pkgs = spec.get("pip", [])
    if pip_pkgs:
        emit_progress(25.0, f"Installing {engine_family} dependencies...")
        pip_install(pip_pkgs, f"Install {engine_family} pip packages")

    git_pkgs = spec.get("git", [])
    if git_pkgs:
        git_bin = shutil.which("git")
        if not git_bin:
            raise RuntimeError(
                f"Git is required to install {engine_family} repository packages. "
                "Please install Git (https://git-scm.com/) and retry."
            )
        emit_progress(65.0, f"Installing {engine_family} inference package from GitHub...")
        pip_install(["--no-deps"] + git_pkgs, f"Install {engine_family} repository")

    meta = _load_meta(meta_path)
    engines = set(meta.get("installed_engines", []))
    engines.add(engine_family)
    meta["installed_engines"] = sorted(engines)
    meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_meta(meta_path, meta)

    emit_progress(100.0, f"{engine_family} engine ready")
    emit_result(engine_family=engine_family)


def main() -> int:
    parser = argparse.ArgumentParser(description="MeshGen isolated runtime manager")
    parser.add_argument("--venv-dir", required=True)
    parser.add_argument("--meta-path", required=True)
    parser.add_argument("--torch-channel", default="cpu")
    parser.add_argument("--torch-index-url", default="https://download.pytorch.org/whl/cpu")
    parser.add_argument("--install-engine", default="")
    args = parser.parse_args()

    try:
        venv_dir = Path(args.venv_dir)
        meta_path = Path(args.meta_path)
        if args.install_engine:
            install_engine_deps(venv_dir, meta_path, args.install_engine)
        else:
            setup_core_runtime(venv_dir, meta_path, args.torch_channel, args.torch_index_url)
        return 0
    except Exception as exc:
        emit_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
