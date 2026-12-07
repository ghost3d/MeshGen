"""AddonPreferences for MeshGen (Blender 4.2 - 5.2+ extension safe)."""

from __future__ import annotations

import os
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import AddonPreferences

from .hardware import detect_hardware


def default_storage_root() -> str:
    """Return a clean per-user local directory outside Blender's install tree."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return str(Path(base) / "MeshGen")
    if os.uname().sysname == "Darwin":  # pragma: no cover
        return str(Path.home() / "Library" / "Application Support" / "MeshGen")
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(xdg) / "meshgen")


def get_preferences(context: bpy.types.Context | None = None) -> "MeshGenPreferences | None":
    """Fetch extension preferences safely using __package__ (required by Blender 4.2+)."""
    ctx = context or bpy.context
    if ctx is None:
        return None
    addons = getattr(ctx.preferences, "addons", None)
    if addons is None:
        return None
    pkg = __package__
    if pkg in addons:
        return addons[pkg].preferences
    # Fallback for legacy or renamed package roots
    base_pkg = pkg.split(".")[-1]
    if base_pkg in addons:
        return addons[base_pkg].preferences
    return None


class MeshGenPreferences(AddonPreferences):
    """Persistent configuration stored in Blender User Preferences."""

    bl_idname = __package__

    storage_dir: StringProperty(
        name="Data Directory",
        description="Local folder for the isolated Python runtime, downloaded AI model weights, and generated assets",
        subtype="DIR_PATH",
        default=default_storage_root(),
    )

    custom_python_path: StringProperty(
        name="Custom Python (Optional)",
        description="Optional path to an existing Python 3.10-3.12 executable. Leave blank to auto-manage an isolated runtime",
        subtype="FILE_PATH",
        default="",
    )

    compute_device: EnumProperty(
        name="Compute Device",
        description="Hardware accelerator used by the local inference worker",
        items=(
            ("AUTO", "Auto-Detect", "Automatically pick CUDA GPU, Apple Silicon MPS, or CPU"),
            ("CUDA", "NVIDIA CUDA", "Force NVIDIA CUDA GPU acceleration"),
            ("MPS", "Apple Silicon (MPS)", "Force Apple Metal Performance Shaders"),
            ("CPU", "CPU Only", "Run on CPU (slow; recommended only for TripoSR)"),
        ),
        default="AUTO",
    )

    torch_cuda_channel: EnumProperty(
        name="PyTorch Wheel Channel",
        description="CUDA wheel index used when setting up the local runtime",
        items=(
            ("AUTO", "Auto (Match GPU Driver)", "Select the best CUDA or CPU wheel channel automatically"),
            ("cu128", "CUDA 12.8", "PyTorch wheels for CUDA 12.8 (RTX 50/40/30 series)"),
            ("cu124", "CUDA 12.4", "PyTorch wheels for CUDA 12.4"),
            ("cu121", "CUDA 12.1", "PyTorch wheels for CUDA 12.1"),
            ("cpu", "CPU / MPS", "Standard PyTorch without CUDA"),
        ),
        default="AUTO",
    )

    low_vram_mode: BoolProperty(
        name="Low-VRAM Offloading",
        description="Offload model stages to system RAM between steps to fit on 8-12 GB GPUs",
        default=True,
    )

    use_fp16: BoolProperty(
        name="Half Precision (FP16 / BF16)",
        description="Use 16-bit weights during inference for faster generation and ~50% lower VRAM usage",
        default=True,
    )

    huggingface_token: StringProperty(
        name="Hugging Face Token",
        description="Optional personal access token for faster downloads or gated model repositories",
        subtype="PASSWORD",
        default="",
    )

    sidebar_category: StringProperty(
        name="Sidebar Tab",
        description="N-Panel category name in the 3D Viewport",
        default="MeshGen",
    )

    def get_root_path(self) -> Path:
        raw = bpy.path.abspath(self.storage_dir) if self.storage_dir else default_storage_root()
        return Path(raw).expanduser().resolve()

    def get_venv_dir(self) -> Path:
        return self.get_root_path() / "runtime" / "venv"

    def get_models_dir(self) -> Path:
        return self.get_root_path() / "models"

    def get_outputs_dir(self) -> Path:
        return self.get_root_path() / "outputs"

    def get_logs_dir(self) -> Path:
        return self.get_root_path() / "logs"

    def draw(self, context: bpy.types.Context) -> None:
        from .runtime_manager import get_runtime_status

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        hw = detect_hardware()
        rt = get_runtime_status(self)

        # Hardware & Runtime Summary
        box = layout.box()
        col = box.column(align=True)
        row = col.row()
        row.label(text="Environment Status", icon="SYSTEM")
        row.operator("meshgen.refresh_environment", text="", icon="FILE_REFRESH")

        col.separator(factor=0.4)
        split = col.split(factor=0.35)
        split.label(text="Detected Hardware")
        split.label(text=hw.summary_line)

        split = col.split(factor=0.35)
        split.label(text="Local ML Runtime")
        icon = "CHECKMARK" if rt.is_ready else "INFO"
        split.label(text=rt.status_label, icon=icon)

        col.separator(factor=0.5)
        btn_row = col.row(align=True)
        btn_row.operator(
            "meshgen.setup_runtime",
            text="Reinstall Runtime" if rt.is_ready else "Install Local Runtime",
            icon="IMPORT",
        )
        btn_row.operator("meshgen.open_storage_dir", text="Open Data Folder", icon="FOLDER_REDIRECT")
        btn_row.operator("meshgen.open_log_file", text="View Log", icon="TEXT")

        # Storage & Paths
        layout.separator(factor=0.5)
        box = layout.box()
        box.label(text="Storage & Credentials", icon="FILE_FOLDER")
        col = box.column()
        col.prop(self, "storage_dir")
        col.prop(self, "custom_python_path")
        col.prop(self, "huggingface_token")

        # Compute & Memory
        layout.separator(factor=0.5)
        box = layout.box()
        box.label(text="Compute & Memory", icon="PREFERENCES")
        col = box.column()
        col.prop(self, "compute_device")
        col.prop(self, "torch_cuda_channel")
        col.prop(self, "low_vram_mode")
        col.prop(self, "use_fp16")
