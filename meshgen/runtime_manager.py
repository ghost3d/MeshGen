"""Isolated local Python runtime & model weight manager for MeshGen."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .constants import MODEL_BY_ID, MODEL_CATALOG, ModelSpec
from .hardware import detect_hardware


@dataclass(frozen=True)
class RuntimeStatus:
    """Snapshot of the isolated local Python ML runtime."""

    is_ready: bool
    python_executable: str
    status_label: str
    installed_engines: tuple[str, ...] = ()
    torch_channel: str = ""


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _runtime_meta_path(prefs) -> Path:
    return prefs.get_root_path() / "runtime" / "runtime_meta.json"


def read_runtime_meta(prefs) -> Dict:
    meta_path = _runtime_meta_path(prefs)
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_worker_python(prefs) -> Optional[Path]:
    """Return the Python executable to use for worker scripts, if ready."""
    custom = (prefs.custom_python_path or "").strip()
    if custom:
        p = Path(custom).expanduser()
        if p.is_file():
            return p

    venv_py = _venv_python_path(prefs.get_venv_dir())
    if venv_py.is_file():
        return venv_py
    return None


def get_runtime_status(prefs) -> RuntimeStatus:
    """Fast filesystem-only check for runtime readiness (safe inside UI draw)."""
    if prefs is None:
        return RuntimeStatus(False, "", "Preferences unavailable")

    custom = (prefs.custom_python_path or "").strip()
    if custom:
        p = Path(custom).expanduser()
        if p.is_file():
            meta = read_runtime_meta(prefs)
            engines = tuple(meta.get("installed_engines", []))
            return RuntimeStatus(True, str(p), f"Custom Python ({p.name})", engines, meta.get("torch_channel", ""))
        return RuntimeStatus(False, "", "Custom Python path not found")

    venv_py = _venv_python_path(prefs.get_venv_dir())
    meta = read_runtime_meta(prefs)
    if venv_py.is_file() and meta.get("core_installed"):
        channel = meta.get("torch_channel", "auto")
        engines = tuple(meta.get("installed_engines", []))
        return RuntimeStatus(
            True,
            str(venv_py),
            f"Ready ({channel.upper()})",
            engines,
            channel,
        )
    if venv_py.is_file():
        return RuntimeStatus(False, str(venv_py), "Incomplete Setup — Click Install Runtime")
    return RuntimeStatus(False, "", "Not Installed (Click Install Local Runtime)")


def find_bootstrap_python(prefs=None) -> Optional[str]:
    """Locate a host Python executable suitable for creating the isolated ML venv."""
    if prefs is not None:
        custom = (prefs.custom_python_path or "").strip()
        if custom and Path(custom).expanduser().is_file():
            return str(Path(custom).expanduser())

    # Prefer uv or Python 3.11 / 3.10 / 3.12 over Blender's embedded Python 3.13
    candidates: List[str] = []
    if os.name == "nt":
        for name in ("python3.11", "python3.10", "python3.12", "python"):
            found = shutil.which(name)
            if found and "WindowsApps" not in found:
                candidates.append(found)
        for ver in ("311", "310", "312"):
            for root in (
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / f"Python{ver}" / "python.exe",
                Path(f"C:/Python{ver}/python.exe"),
            ):
                if root.is_file():
                    candidates.append(str(root))
    else:
        for name in ("python3.11", "python3.10", "python3.12", "python3"):
            found = shutil.which(name)
            if found:
                candidates.append(found)

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand

    # Final fallback: Blender's bundled Python executable (always available)
    if sys.executable and os.path.isfile(sys.executable):
        return sys.executable
    return None


def get_model_dir(prefs, model_id: str) -> Path:
    return prefs.get_models_dir() / model_id


def get_model_marker_path(prefs, model_id: str) -> Path:
    return get_model_dir(prefs, model_id) / ".meshgen_complete.json"


def compute_dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    total += os.path.getsize(fpath)
                except OSError:
                    pass
    except OSError:
        return 0.0
    return round(total / (1024.0 ** 3), 2)


def is_model_installed(prefs, model_id: str) -> bool:
    if prefs is None or not model_id or model_id not in MODEL_BY_ID:
        return False
    marker = get_model_marker_path(prefs, model_id)
    if marker.is_file():
        return True
    mdir = get_model_dir(prefs, model_id)
    if mdir.is_dir():
        # Accept manually placed weights if substantial files exist
        for ext in ("*.safetensors", "*.bin", "*.pt", "*.ckpt", "*.onnx"):
            if any(mdir.rglob(ext)):
                return True
    return False


def delete_model_weights(prefs, model_id: str) -> bool:
    """Safely remove a downloaded model folder strictly inside models_dir."""
    models_root = prefs.get_models_dir().resolve()
    target = (models_root / model_id).resolve()
    if models_root not in target.parents:
        raise ValueError("Refusing to delete path outside MeshGen models directory.")
    if target.exists():
        shutil.rmtree(target, ignore_errors=False)
        return True
    return False


def resolve_torch_index(prefs) -> tuple[str, str]:
    """Return (channel_name, index_url) for PyTorch installation."""
    channel = prefs.torch_cuda_channel if prefs else "AUTO"
    if channel == "cu128":
        return "cu128", "https://download.pytorch.org/whl/cu128"
    if channel == "cu124":
        return "cu124", "https://download.pytorch.org/whl/cu124"
    if channel == "cu121":
        return "cu121", "https://download.pytorch.org/whl/cu121"
    if channel == "cpu":
        return "cpu", "https://download.pytorch.org/whl/cpu"

    hw = detect_hardware()
    if hw.backend == "CUDA":
        idx = hw.recommended_torch_index
        ch = idx.rstrip("/").split("/")[-1]
        return ch, idx
    if hw.backend == "MPS":
        return "mps", "https://pypi.org/simple"
    return "cpu", "https://download.pytorch.org/whl/cpu"


def _capability_tag(spec: ModelSpec) -> str:
    tags: List[str] = []
    if spec.supports_pbr:
        tags.append("PBR")
    elif spec.supports_texture:
        tags.append("Tex")
    if spec.supports_multiview:
        tags.append("Multi-View")
    if spec.supports_refine:
        tags.append("Refiner")
    if spec.supports_retexture:
        tags.append("Re-Tex")
    if spec.supports_cpu:
        tags.append("CPU/MPS")
    return " · ".join(tags) if tags else "Shape"


def sync_models_collection(scene, prefs) -> None:
    """Refresh scene.meshgen.models UIList items from catalog + local disk state."""
    if scene is None or not hasattr(scene, "meshgen"):
        return
    mg = scene.meshgen
    meta = read_runtime_meta(prefs) if prefs else {}
    installed_engines = set(meta.get("installed_engines", []))

    existing_selected_id = ""
    if 0 <= mg.active_model_index < len(mg.models):
        existing_selected_id = mg.models[mg.active_model_index].model_id

    mg.models.clear()
    new_index = 0
    for idx, spec in enumerate(MODEL_CATALOG):
        item = mg.models.add()
        item.model_id = spec.model_id
        item.name = spec.name
        item.short_name = spec.short_name
        item.hf_repo_id = spec.hf_repo_id
        item.size_gb = spec.size_gb
        item.min_vram_gb = spec.min_vram_gb
        item.capability_tag = _capability_tag(spec)
        if prefs is not None:
            installed = is_model_installed(prefs, spec.model_id)
            item.is_installed = installed
            item.disk_size_gb = compute_dir_size_gb(get_model_dir(prefs, spec.model_id)) if installed else 0.0
            item.is_deps_installed = spec.engine_family in installed_engines
        if spec.model_id == existing_selected_id:
            new_index = idx

    mg.active_model_index = new_index


def get_worker_script_path(script_name: str) -> Path:
    """Return absolute path to a worker script bundled inside the extension."""
    return Path(__file__).resolve().parent / "worker" / script_name


def get_history_manifest_path(prefs) -> Path:
    return prefs.get_outputs_dir() / "history.json"


def sync_history_collection(scene, prefs) -> None:
    """Load saved generation history entries into scene.meshgen.history."""
    if scene is None or not hasattr(scene, "meshgen") or prefs is None:
        return
    mg = scene.meshgen
    hist_file = get_history_manifest_path(prefs)
    mg.history.clear()
    if not hist_file.is_file():
        return
    try:
        entries = json.loads(hist_file.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(entries, list):
        return
    for entry in reversed(entries[-50:]):
        mesh_path = entry.get("mesh_path", "")
        if not mesh_path or not os.path.isfile(mesh_path):
            continue
        item = mg.history.add()
        item.name = str(entry.get("name", Path(mesh_path).stem))
        item.mesh_path = mesh_path
        item.engine_name = str(entry.get("engine_name", ""))
        item.timestamp = str(entry.get("timestamp", ""))
        item.seed = int(entry.get("seed", 0))
        item.face_count = int(entry.get("face_count", 0))


def append_history_entry(prefs, entry: Dict) -> None:
    """Append a completed asset generation record to history.json."""
    out_dir = prefs.get_outputs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_file = get_history_manifest_path(prefs)
    entries: List[Dict] = []
    if hist_file.is_file():
        try:
            loaded = json.loads(hist_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except Exception:
            entries = []
    entries.append(entry)
    entries = entries[-100:]
    hist_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def get_model_spec(model_id: str) -> Optional[ModelSpec]:
    return MODEL_BY_ID.get(model_id)
