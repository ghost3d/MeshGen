"""Blender operators for MeshGen."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import bpy
from bpy.props import StringProperty
from bpy.types import Operator

from .constants import MODEL_BY_ID
from .hardware import detect_hardware
from .job_manager import JOB_MANAGER
from .postprocess import export_active_mesh_for_worker, import_generated_mesh
from .preferences import get_preferences
from .runtime_manager import (
    append_history_entry,
    delete_model_weights,
    find_bootstrap_python,
    get_model_dir,
    get_runtime_status,
    get_worker_python,
    get_worker_script_path,
    is_model_installed,
    resolve_torch_index,
    sync_history_collection,
    sync_models_collection,
)


def _open_path_in_os(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _resolve_input_image_path(context: bpy.types.Context, prefs) -> Optional[Path]:
    """Resolve the active input image (from disk file or Blender Image datablock) to a local file."""
    mg = context.scene.meshgen
    if mg.image_source == "DATABLOCK":
        img = mg.front_image_datablock
        if img is None:
            return None
        # If backed by an existing non-packed file on disk, use it directly
        if not img.packed_file and img.filepath:
            candidate = Path(bpy.path.abspath(img.filepath))
            if candidate.is_file():
                return candidate
        # Otherwise export datablock to a clean PNG inside temp/inputs
        inputs_dir = prefs.get_outputs_dir() / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        out_png = inputs_dir / f"datablock_{int(time.time())}.png"
        orig_format = img.file_format
        try:
            img.file_format = "PNG"
            img.save_render(filepath=str(out_png), scene=context.scene)
        except Exception:
            img.filepath_raw = str(out_png)
            img.file_format = "PNG"
            img.save()
        finally:
            try:
                img.file_format = orig_format
            except Exception:
                pass
        return out_png if out_png.is_file() else None

    raw = (mg.front_image_path or "").strip()
    if not raw:
        return None
    p = Path(bpy.path.abspath(raw))
    return p if p.is_file() else None


class MESHGEN_OT_refresh_environment(Operator):
    """Refresh hardware info, local runtime state, downloaded models, and recent history"""

    bl_idname = "meshgen.refresh_environment"
    bl_label = "Refresh Environment"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context):
        detect_hardware(force_refresh=True)
        prefs = get_preferences(context)
        sync_models_collection(context.scene, prefs)
        sync_history_collection(context.scene, prefs)
        return {"FINISHED"}


class MESHGEN_OT_setup_runtime(Operator):
    """Create MeshGen's isolated local Python virtual environment and install PyTorch + core ML libraries"""

    bl_idname = "meshgen.setup_runtime"
    bl_label = "Install Local Runtime"

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "Could not access MeshGen preferences.")
            return {"CANCELLED"}

        bootstrap_py = find_bootstrap_python(prefs)
        if not bootstrap_py:
            self.report({"ERROR"}, "No Python executable found to bootstrap the isolated runtime.")
            return {"CANCELLED"}

        channel, index_url = resolve_torch_index(prefs)
        script = get_worker_script_path("setup_runtime.py")
        meta_path = prefs.get_root_path() / "runtime" / "runtime_meta.json"
        log_path = prefs.get_logs_dir() / "meshgen_setup.log"

        cmd = [
            bootstrap_py,
            str(script),
            "--venv-dir",
            str(prefs.get_venv_dir()),
            "--meta-path",
            str(meta_path),
            "--torch-channel",
            channel,
            "--torch-index-url",
            index_url,
        ]

        def _on_done(ok: bool, _payload: dict, _err: str) -> None:
            scn = getattr(bpy.context, "scene", None)
            if scn is not None:
                sync_models_collection(scn, get_preferences(bpy.context))

        ok, msg = JOB_MANAGER.start_job(
            kind="setup_runtime",
            label="Local ML Runtime Setup",
            command=cmd,
            log_path=log_path,
            on_complete=_on_done,
        )
        if not ok:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        self.report({"INFO"}, "Setting up isolated local ML runtime in background...")
        return {"FINISHED"}


class MESHGEN_OT_install_engine_deps(Operator):
    """Install engine-specific Python packages into MeshGen's isolated local runtime"""

    bl_idname = "meshgen.install_engine_deps"
    bl_label = "Install Engine Dependencies"

    model_id: StringProperty(name="Model ID", default="")

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "Preferences unavailable.")
            return {"CANCELLED"}

        rt = get_runtime_status(prefs)
        if not rt.is_ready:
            self.report({"WARNING"}, "Install the Local ML Runtime first.")
            return {"CANCELLED"}

        target_id = self.model_id
        if not target_id:
            mg = context.scene.meshgen
            if 0 <= mg.active_model_index < len(mg.models):
                target_id = mg.models[mg.active_model_index].model_id
        spec = MODEL_BY_ID.get(target_id)
        if spec is None:
            self.report({"ERROR"}, f"Unknown model: {target_id}")
            return {"CANCELLED"}

        bootstrap_py = find_bootstrap_python(prefs) or rt.python_executable
        script = get_worker_script_path("setup_runtime.py")
        meta_path = prefs.get_root_path() / "runtime" / "runtime_meta.json"
        log_path = prefs.get_logs_dir() / f"meshgen_engine_{spec.engine_family}.log"

        cmd = [
            bootstrap_py,
            str(script),
            "--venv-dir",
            str(prefs.get_venv_dir()),
            "--meta-path",
            str(meta_path),
            "--install-engine",
            spec.engine_family,
        ]

        def _on_done(ok: bool, _payload: dict, _err: str) -> None:
            scn = getattr(bpy.context, "scene", None)
            if scn is not None:
                sync_models_collection(scn, get_preferences(bpy.context))

        ok, msg = JOB_MANAGER.start_job(
            kind="install_engine",
            label=f"Install {spec.short_name} Dependencies",
            command=cmd,
            log_path=log_path,
            on_complete=_on_done,
        )
        if not ok:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        return {"FINISHED"}


class MESHGEN_OT_download_model(Operator):
    """Download open-source 3D AI model weights locally from Hugging Face Hub"""

    bl_idname = "meshgen.download_model"
    bl_label = "Download Model"

    model_id: StringProperty(name="Model ID", default="")

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "Preferences unavailable.")
            return {"CANCELLED"}

        worker_py = get_worker_python(prefs)
        rt = get_runtime_status(prefs)
        if not rt.is_ready or worker_py is None:
            self.report({"WARNING"}, "Install the Local ML Runtime first before downloading models.")
            return {"CANCELLED"}

        target_id = self.model_id
        if not target_id:
            mg = context.scene.meshgen
            if 0 <= mg.active_model_index < len(mg.models):
                target_id = mg.models[mg.active_model_index].model_id
        spec = MODEL_BY_ID.get(target_id)
        if spec is None:
            self.report({"ERROR"}, f"Unknown model: {target_id}")
            return {"CANCELLED"}

        script = get_worker_script_path("download_model.py")
        target_dir = get_model_dir(prefs, spec.model_id)
        log_path = prefs.get_logs_dir() / f"meshgen_download_{spec.model_id}.log"

        cmd = [
            str(worker_py),
            str(script),
            "--model-id",
            spec.model_id,
            "--repo-id",
            spec.hf_repo_id,
            "--target-dir",
            str(target_dir),
            "--hf-token",
            prefs.huggingface_token or "",
        ]

        env_overrides = {}
        if prefs.huggingface_token:
            env_overrides["HF_TOKEN"] = prefs.huggingface_token

        def _on_done(ok: bool, _payload: dict, _err: str) -> None:
            scn = getattr(bpy.context, "scene", None)
            if scn is not None:
                sync_models_collection(scn, get_preferences(bpy.context))

        ok, msg = JOB_MANAGER.start_job(
            kind="download_model",
            label=f"Download {spec.short_name}",
            command=cmd,
            log_path=log_path,
            env_overrides=env_overrides,
            on_complete=_on_done,
        )
        if not ok:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        self.report({"INFO"}, f"Downloading {spec.name} ({spec.size_gb:.1f} GB)...")
        return {"FINISHED"}


class MESHGEN_OT_delete_model(Operator):
    """Delete locally cached weights for the selected 3D AI model"""

    bl_idname = "meshgen.delete_model"
    bl_label = "Delete Local Model Weights"
    bl_options = {"INTERNAL"}

    model_id: StringProperty(name="Model ID", default="")

    def invoke(self, context: bpy.types.Context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            return {"CANCELLED"}

        target_id = self.model_id
        if not target_id:
            mg = context.scene.meshgen
            if 0 <= mg.active_model_index < len(mg.models):
                target_id = mg.models[mg.active_model_index].model_id
        if not target_id or target_id not in MODEL_BY_ID:
            return {"CANCELLED"}

        try:
            removed = delete_model_weights(prefs, target_id)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        sync_models_collection(context.scene, prefs)
        if removed:
            self.report({"INFO"}, f"Deleted local weights for {MODEL_BY_ID[target_id].short_name}.")
        else:
            self.report({"INFO"}, "No local weights found to delete.")
        return {"FINISHED"}


class MESHGEN_OT_capture_viewport(Operator):
    """Capture the current 3D Viewport as a clean PNG and use it as the input image"""

    bl_idname = "meshgen.capture_viewport"
    bl_label = "Capture Viewport"

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "Preferences unavailable.")
            return {"CANCELLED"}

        cap_dir = prefs.get_outputs_dir() / "captures"
        cap_dir.mkdir(parents=True, exist_ok=True)
        out_path = cap_dir / f"viewport_{time.strftime('%Y%m%d_%H%M%S')}.png"

        scene = context.scene
        render = scene.render
        prev_path = render.filepath
        prev_fmt = render.image_settings.file_format
        prev_trans = render.film_transparent

        try:
            render.filepath = str(out_path)
            render.image_settings.file_format = "PNG"
            render.film_transparent = True
            bpy.ops.render.opengl(write_still=True)
        except Exception as exc:
            self.report({"ERROR"}, f"Viewport capture failed: {exc}")
            return {"CANCELLED"}
        finally:
            render.filepath = prev_path
            render.image_settings.file_format = prev_fmt
            render.film_transparent = prev_trans

        if out_path.is_file():
            mg = scene.meshgen
            mg.image_source = "FILE"
            mg.front_image_path = str(out_path)
            self.report({"INFO"}, f"Captured viewport to {out_path.name}")
            return {"FINISHED"}

        self.report({"WARNING"}, "Viewport capture did not produce an image.")
        return {"CANCELLED"}


def _launch_inference_job(
    operator: Operator,
    context: bpy.types.Context,
    *,
    mode: str,
    model_id: str,
    input_mesh_path: Optional[Path] = None,
) -> set[str]:
    prefs = get_preferences(context)
    if prefs is None:
        operator.report({"ERROR"}, "Preferences unavailable.")
        return {"CANCELLED"}

    worker_py = get_worker_python(prefs)
    rt = get_runtime_status(prefs)
    if not rt.is_ready or worker_py is None:
        operator.report({"WARNING"}, "Local ML runtime is not installed. Click 'Install Local Runtime' first.")
        return {"CANCELLED"}

    spec = MODEL_BY_ID.get(model_id)
    if spec is None:
        operator.report({"ERROR"}, f"Unknown engine: {model_id}")
        return {"CANCELLED"}

    if not is_model_installed(prefs, spec.model_id):
        operator.report(
            {"WARNING"},
            f"{spec.short_name} weights are not downloaded yet. Click Download in Local Models first.",
        )
        return {"CANCELLED"}

    front_path = _resolve_input_image_path(context, prefs)
    if front_path is None:
        operator.report({"WARNING"}, "Select a valid Front reference image first.")
        return {"CANCELLED"}

    mg = context.scene.meshgen
    seed = random.randint(1, 2147483646) if mg.randomize_seed else int(mg.seed)
    mg.seed = seed

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    stem = front_path.stem[:32]
    safe_stem = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in stem).strip("_") or "asset"
    asset_name = f"{safe_stem}_{spec.short_name.replace(' ', '')}_{timestamp}"

    out_dir = prefs.get_outputs_dir() / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_mesh_path = out_dir / f"{asset_name}.glb"

    job_dir = prefs.get_outputs_dir() / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_json_path = job_dir / f"job_{timestamp}.json"

    job_payload = {
        "mode": mode,
        "engine_family": spec.engine_family,
        "model_id": spec.model_id,
        "hf_repo_id": spec.hf_repo_id,
        "model_dir": str(get_model_dir(prefs, spec.model_id)),
        "front_image_path": str(front_path),
        "back_image_path": bpy.path.abspath(mg.back_image_path) if (mg.use_multiview and spec.supports_multiview) else "",
        "left_image_path": bpy.path.abspath(mg.left_image_path) if (mg.use_multiview and spec.supports_multiview) else "",
        "right_image_path": bpy.path.abspath(mg.right_image_path) if (mg.use_multiview and spec.supports_multiview) else "",
        "input_mesh_path": str(input_mesh_path) if input_mesh_path else "",
        "output_mesh_path": str(output_mesh_path),
        "compute_device": prefs.compute_device,
        "low_vram": prefs.low_vram_mode,
        "use_fp16": prefs.use_fp16,
        "remove_background": mg.remove_background,
        "seed": seed,
        "inference_steps": int(mg.inference_steps),
        "guidance_scale": float(mg.guidance_scale),
        "octree_resolution": int(mg.octree_resolution),
        "target_faces": int(mg.target_faces),
        "generate_textures": bool(mg.generate_textures and (spec.supports_texture or spec.supports_pbr)),
        "texture_resolution": int(mg.texture_resolution),
        "refine_strength": float(mg.refine_strength),
        "keep_uvs": bool(mg.retexture_keep_uvs),
    }
    job_json_path.write_text(json.dumps(job_payload, indent=2), encoding="utf-8")

    infer_script = get_worker_script_path("infer.py")
    log_path = prefs.get_logs_dir() / "meshgen_latest.log"
    cmd = [str(worker_py), str(infer_script), "--job-json", str(job_json_path)]

    # Capture post-processing choices so callback runs cleanly
    post_opts = {
        "asset_name": asset_name,
        "auto_center": bool(mg.auto_center),
        "normalize_scale": bool(mg.normalize_scale),
        "target_size_m": float(mg.target_size_m),
        "shade_smooth": bool(mg.shade_smooth),
        "apply_blender_decimate": bool(mg.apply_blender_decimate),
        "target_faces": int(mg.target_faces),
        "apply_quad_remesh": bool(mg.apply_quad_remesh),
        "remesh_voxel_size": float(mg.remesh_voxel_size),
        "collection_name": str(mg.import_collection),
    }

    def _on_done(ok: bool, result: dict, err: str) -> None:
        if not ok:
            return
        mesh_file = result.get("mesh_path") or str(output_mesh_path)
        ctx = bpy.context
        if ctx is None or not os.path.isfile(mesh_file):
            return
        _objs, faces = import_generated_mesh(ctx, mesh_file, **post_opts)
        p = get_preferences(ctx)
        if p is not None:
            append_history_entry(
                p,
                {
                    "name": asset_name,
                    "mesh_path": mesh_file,
                    "engine_name": spec.short_name,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M"),
                    "seed": seed,
                    "face_count": faces or int(result.get("face_count", 0)),
                },
            )
            sync_history_collection(ctx.scene, p)

    label_prefix = {"generate": "Generate", "refine": "Refine", "retexture": "Re-Texture"}.get(mode, "Process")
    ok, msg = JOB_MANAGER.start_job(
        kind=mode,
        label=f"{label_prefix} ({spec.short_name})",
        command=cmd,
        log_path=log_path,
        on_complete=_on_done,
    )
    if not ok:
        operator.report({"WARNING"}, msg)
        return {"CANCELLED"}

    return {"FINISHED"}


class MESHGEN_OT_generate(Operator):
    """Generate a 3D mesh locally from the selected input image(s)"""

    bl_idname = "meshgen.generate"
    bl_label = "Generate 3D Mesh"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene is not None and hasattr(context.scene, "meshgen") and not context.scene.meshgen.is_busy

    def execute(self, context: bpy.types.Context):
        mg = context.scene.meshgen
        return _launch_inference_job(self, context, mode="generate", model_id=mg.engine)


class MESHGEN_OT_refine_mesh(Operator):
    """Refine fine geometric detail on the active selected mesh using a reference image"""

    bl_idname = "meshgen.refine_mesh"
    bl_label = "Refine Selected Mesh"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return (
            obj is not None
            and obj.type == "MESH"
            and hasattr(context.scene, "meshgen")
            and not context.scene.meshgen.is_busy
        )

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        tmp_mesh = prefs.get_outputs_dir() / "jobs" / f"refine_src_{int(time.time())}.glb"
        try:
            export_active_mesh_for_worker(context, tmp_mesh)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        mg = context.scene.meshgen
        return _launch_inference_job(
            self,
            context,
            mode="refine",
            model_id=mg.refiner_engine,
            input_mesh_path=tmp_mesh,
        )


class MESHGEN_OT_retexture_mesh(Operator):
    """Synthesize new local PBR textures onto the active selected mesh using a reference image"""

    bl_idname = "meshgen.retexture_mesh"
    bl_label = "Re-Texture Selected Mesh"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return (
            obj is not None
            and obj.type == "MESH"
            and hasattr(context.scene, "meshgen")
            and not context.scene.meshgen.is_busy
        )

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        tmp_mesh = prefs.get_outputs_dir() / "jobs" / f"retex_src_{int(time.time())}.glb"
        try:
            export_active_mesh_for_worker(context, tmp_mesh)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        mg = context.scene.meshgen
        return _launch_inference_job(
            self,
            context,
            mode="retexture",
            model_id=mg.retexture_engine,
            input_mesh_path=tmp_mesh,
        )


class MESHGEN_OT_cancel_job(Operator):
    """Cancel the currently running background generation or download"""

    bl_idname = "meshgen.cancel_job"
    bl_label = "Cancel Task"

    def execute(self, context: bpy.types.Context):
        if JOB_MANAGER.cancel_job():
            self.report({"INFO"}, "Cancelling active MeshGen task...")
        return {"FINISHED"}


class MESHGEN_OT_clear_error(Operator):
    """Dismiss the last error banner"""

    bl_idname = "meshgen.clear_error"
    bl_label = "Dismiss Error"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context):
        context.scene.meshgen.last_error = ""
        return {"FINISHED"}


class MESHGEN_OT_import_history(Operator):
    """Import the selected asset from local generation history"""

    bl_idname = "meshgen.import_history"
    bl_label = "Import Asset"

    def execute(self, context: bpy.types.Context):
        mg = context.scene.meshgen
        if not (0 <= mg.active_history_index < len(mg.history)):
            self.report({"WARNING"}, "Select a history entry first.")
            return {"CANCELLED"}
        item = mg.history[mg.active_history_index]
        try:
            import_generated_mesh(
                context,
                item.mesh_path,
                asset_name=item.name,
                auto_center=mg.auto_center,
                normalize_scale=mg.normalize_scale,
                target_size_m=mg.target_size_m,
                shade_smooth=mg.shade_smooth,
                collection_name=mg.import_collection,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MESHGEN_OT_open_preferences(Operator):
    """Open MeshGen extension preferences"""

    bl_idname = "meshgen.open_preferences"
    bl_label = "MeshGen Preferences"

    def execute(self, context: bpy.types.Context):
        bpy.ops.preferences.addon_show(module=__package__)
        return {"FINISHED"}


class MESHGEN_OT_open_storage_dir(Operator):
    """Open MeshGen's local data directory in the system file manager"""

    bl_idname = "meshgen.open_storage_dir"
    bl_label = "Open Data Folder"

    subfolder: StringProperty(name="Subfolder", default="")

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        target = prefs.get_root_path() / self.subfolder if self.subfolder else prefs.get_root_path()
        target.mkdir(parents=True, exist_ok=True)
        try:
            _open_path_in_os(target)
        except Exception as exc:
            self.report({"ERROR"}, f"Could not open folder: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class MESHGEN_OT_open_log_file(Operator):
    """Open the most recent worker log file for diagnostics"""

    bl_idname = "meshgen.open_log_file"
    bl_label = "View Worker Log"

    def execute(self, context: bpy.types.Context):
        prefs = get_preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        logs_dir = prefs.get_logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        candidates = sorted(logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            self.report({"INFO"}, "No worker logs recorded yet.")
            return {"CANCELLED"}
        try:
            _open_path_in_os(candidates[0])
        except Exception as exc:
            self.report({"ERROR"}, f"Could not open log file: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


OPERATOR_CLASSES = (
    MESHGEN_OT_refresh_environment,
    MESHGEN_OT_setup_runtime,
    MESHGEN_OT_install_engine_deps,
    MESHGEN_OT_download_model,
    MESHGEN_OT_delete_model,
    MESHGEN_OT_capture_viewport,
    MESHGEN_OT_generate,
    MESHGEN_OT_refine_mesh,
    MESHGEN_OT_retexture_mesh,
    MESHGEN_OT_cancel_job,
    MESHGEN_OT_clear_error,
    MESHGEN_OT_import_history,
    MESHGEN_OT_open_preferences,
    MESHGEN_OT_open_storage_dir,
    MESHGEN_OT_open_log_file,
)
