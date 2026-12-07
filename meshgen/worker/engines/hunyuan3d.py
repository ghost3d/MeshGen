"""Tencent Hunyuan3D 2.0 / 2.1 / 2mv / 2mini local inference adapter."""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


# Preferred shape subfolder names per model_id
_PREFERRED_SHAPE_SUBFOLDERS = {
    "hunyuan3d_2_1": ("hunyuan3d-dit-v2-1",),
    "hunyuan3d_2_mv": ("hunyuan3d-dit-v2-mv", "hunyuan3d-dit-v2-mv-turbo", "hunyuan3d-dit-v2-mv-fast"),
    "hunyuan3d_2_mini": ("hunyuan3d-dit-v2-mini", "hunyuan3d-dit-v2-mini-turbo", "hunyuan3d-dit-v2-mini-fast"),
}

_PREFERRED_PAINT_SUBFOLDERS = {
    "hunyuan3d_2_1": ("hunyuan3d-paintpbr-v2-1", "hunyuan3d-paint-v2-1"),
    "hunyuan3d_2_mv": ("hunyuan3d-paint-v2-0", "hunyuan3d-paint-v2-0-turbo"),
}


def _detect_subfolder(model_dir: Path, preferred: tuple[str, ...], prefix: str) -> str:
    """Detect the actual Hugging Face checkpoint subfolder inside a local model directory."""
    if model_dir.is_dir():
        for name in preferred:
            cand = model_dir / name
            if cand.is_dir() and any(cand.iterdir()):
                return name
        for child in sorted(model_dir.iterdir()):
            if child.is_dir() and child.name.startswith(prefix) and any(child.iterdir()):
                return child.name
    return preferred[0] if preferred else f"{prefix}v2-0"


def _detect_checkpoint_options(model_dir: Path, subfolder: str) -> Tuple[bool, Optional[str]]:
    """Inspect model_dir/subfolder to pick matching (use_safetensors, variant) for local weights."""
    sub_dir = model_dir / subfolder
    if sub_dir.is_dir():
        if (sub_dir / "model.fp16.safetensors").is_file():
            return True, "fp16"
        if (sub_dir / "model.safetensors").is_file():
            return True, None
        if (sub_dir / "model.fp16.ckpt").is_file():
            return False, "fp16"
        if (sub_dir / "model.ckpt").is_file():
            return False, None
        st_files = list(sub_dir.glob("*.safetensors"))
        if st_files:
            return True, ("fp16" if any(".fp16." in f.name for f in st_files) else None)
        ckpt_files = list(sub_dir.glob("*.ckpt")) + list(sub_dir.glob("*.pt")) + list(sub_dir.glob("*.bin"))
        if ckpt_files:
            return False, ("fp16" if any(".fp16." in f.name for f in ckpt_files) else None)
    return False, "fp16"


def _call_with_supported_kwargs(fn, *args, **kwargs):
    """Filter kwargs against fn's signature so we stay compatible across hy3dgen / hy3dshape releases."""
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return fn(*args, **kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return fn(*args, **filtered)
    except (ValueError, TypeError):
        return fn(*args, **kwargs)


_DINOV2_KEY_REMAP = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
)


@contextlib.contextmanager
def _dinov2_state_dict_compat():
    """Remap transformers 4.x DINOv2 attention keys to transformers 5.x names during checkpoint load."""
    import torch

    orig_load_state_dict = torch.nn.Module.load_state_dict

    def _compat_load_state_dict(self, state_dict, strict=True, assign=False):
        if isinstance(state_dict, dict) and state_dict:
            has_old = any(".attention.attention.query." in k for k in state_dict.keys())
            if has_old:
                model_keys = set(self.state_dict().keys())
                expects_new = any(".attention.q_proj." in k for k in model_keys)
                if expects_new:
                    remapped = {}
                    for k, v in state_dict.items():
                        new_k = k
                        for old_frag, new_frag in _DINOV2_KEY_REMAP:
                            if old_frag in new_k:
                                new_k = new_k.replace(old_frag, new_frag)
                                break
                        remapped[new_k] = v
                    state_dict = remapped
        return orig_load_state_dict(self, state_dict, strict=strict, assign=assign)

    torch.nn.Module.load_state_dict = _compat_load_state_dict
    try:
        yield
    finally:
        torch.nn.Module.load_state_dict = orig_load_state_dict


def _ensure_hy3d21_paths() -> None:
    """Ensure Hunyuan3D-2.1's nested hy3dshape/ and hy3dpaint/ directories are on sys.path without root shadowing."""
    repos_root = Path(sys.prefix).resolve().parent / "repos"
    repo_dir = repos_root / "Hunyuan3D-2.1"
    if not repo_dir.is_dir():
        return

    # Remove repo root if present in sys.path so its `hy3dshape/` folder doesn't shadow `hy3dshape/hy3dshape/`
    root_norm = str(repo_dir.resolve()).lower()
    sys.path[:] = [p for p in sys.path if str(Path(p).resolve()).lower() != root_norm]

    for sub in ("hy3dpaint", "hy3dshape"):
        sub_dir = repo_dir / sub
        if sub_dir.is_dir():
            sub_str = str(sub_dir.resolve())
            if sub_str not in sys.path:
                sys.path.insert(0, sub_str)


class Hunyuan3DAdapter(BaseEngineAdapter):
    """Runs Hunyuan3D 2.0 / 2.1 / 2mv / 2mini shape generation and PBR painting locally."""

    def _import_shapegen(self, model_id: str):
        _ensure_hy3d21_paths()

        # Hunyuan3D-2.1 uses the upgraded `hy3dshape` package
        if model_id == "hunyuan3d_2_1":
            try:
                from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

                return Hunyuan3DDiTFlowMatchingPipeline, "hy3dshape"
            except ImportError as exc:
                raise RuntimeError(
                    "Hunyuan3D 2.1 requires the 'hy3dshape' package from Tencent-Hunyuan/Hunyuan3D-2.1. "
                    "Open 'Local Models & Runtime', select Hunyuan 2.1, and click 'Install / Update Deps' "
                    "(or switch the engine dropdown to Hunyuan 2 MV)."
                ) from exc

        # Hunyuan3D-2.0 / 2mv / 2mini use `hy3dgen`
        try:
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

            return Hunyuan3DDiTFlowMatchingPipeline, "hy3dgen"
        except ImportError:
            try:
                from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

                return Hunyuan3DDiTFlowMatchingPipeline, "hy3dshape"
            except ImportError as exc:
                raise RuntimeError(
                    "Hunyuan3D package ('hy3dgen') is not installed in MeshGen's local runtime. "
                    "Open 'Local Models & Runtime' and click 'Install Deps' for Hunyuan3D."
                ) from exc

    def _import_texgen(self, model_id: str):
        candidates = (
            ("textureGenPipeline", "Hunyuan3DPaintPipeline"),
            ("hy3dgen.texgen", "Hunyuan3DPaintPipeline"),
            ("hy3dgen.texturing", "Hunyuan3DPaintPipeline"),
        )
        for module_name, attr_name in candidates:
            try:
                mod = __import__(module_name, fromlist=[attr_name])
                if hasattr(mod, attr_name):
                    return getattr(mod, attr_name), module_name
            except ImportError:
                continue
        return None, ""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        import torch

        pipeline_cls, backend_pkg = self._import_shapegen(ctx.model_id)
        source = ctx.resolved_model_source()
        preferred = _PREFERRED_SHAPE_SUBFOLDERS.get(ctx.model_id, ("hunyuan3d-dit-v2-0",))
        subfolder = _detect_subfolder(ctx.model_dir, preferred, "hunyuan3d-dit-")
        use_safetensors, variant = _detect_checkpoint_options(ctx.model_dir, subfolder)

        if not use_safetensors:
            # PyTorch 2.6+ defaults torch.load to weights_only=True, which breaks official .ckpt checkpoints
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        emit_progress(15.0, f"Loading {ctx.model_id} ({subfolder})...")
        run_dtype = torch.float16 if (ctx.device == "cuda" and ctx.torch_dtype in (torch.float16, torch.bfloat16)) else ctx.torch_dtype
        load_kwargs = {
            "subfolder": subfolder,
            "use_safetensors": use_safetensors,
            "device": ctx.device,
            "dtype": run_dtype,
            "torch_dtype": run_dtype,
        }
        if variant is not None:
            load_kwargs["variant"] = variant

        with _dinov2_state_dict_compat():
            pipe = _call_with_supported_kwargs(pipeline_cls.from_pretrained, source, **load_kwargs)
        if hasattr(pipe, "to"):
            try:
                pipe.to(ctx.device)
            except Exception:
                pass

        # Build single-view or multi-view conditioning input
        if ctx.model_id == "hunyuan3d_2_mv":
            image_input = {"front": ctx.front_image}
            if ctx.extra_views:
                image_input.update(ctx.extra_views)
        else:
            image_input = ctx.front_image

        generator = torch.Generator(device=ctx.device).manual_seed(ctx.seed)

        total_steps = max(1, ctx.inference_steps)

        def _step_callback(step_idx, _t, _outputs):
            pct = 25.0 + (float(step_idx + 1) / float(total_steps)) * 35.0
            emit_progress(min(60.0, pct), f"Diffusion step {step_idx + 1}/{total_steps}...")

        emit_progress(25.0, f"Synthesizing 3D geometry ({total_steps} steps, res={ctx.octree_resolution})...")
        call_kwargs = {
            "image": image_input,
            "num_inference_steps": total_steps,
            "guidance_scale": ctx.guidance_scale,
            "octree_resolution": ctx.octree_resolution,
            "generator": generator,
            "output_type": "trimesh",
            "callback": _step_callback,
            "callback_steps": 1,
        }
        result = _call_with_supported_kwargs(pipe, **call_kwargs)
        mesh = result[0] if isinstance(result, (list, tuple)) else result

        # Release shape pipeline VRAM before optional decimation / PBR painting
        if ctx.low_vram:
            del pipe
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(62.0, f"Optimizing mesh topology (~{ctx.target_faces:,} faces)...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        if ctx.generate_textures and ctx.model_id in ("hunyuan3d_2_1", "hunyuan3d_2_mv"):
            mesh = self._try_paint_mesh(ctx, mesh, start_pct=70.0)

        emit_progress(95.0, "Exporting GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)

    def retexture(self, ctx: EngineContext) -> Dict[str, int]:
        import trimesh

        if ctx.input_mesh_path is None or not ctx.input_mesh_path.is_file():
            raise FileNotFoundError("Exported Blender mesh is required for re-texturing.")

        emit_progress(15.0, "Loading selected mesh for PBR re-texturing...")
        mesh = trimesh.load(str(ctx.input_mesh_path), force="mesh")
        textured = self._paint_mesh_strict(ctx, mesh, start_pct=25.0)

        emit_progress(95.0, "Exporting re-textured GLB asset...")
        textured.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(textured)

    def _try_paint_mesh(self, ctx: EngineContext, mesh, start_pct: float = 70.0):
        """Run PBR painting, falling back gracefully to geometry-only if optional CUDA rasterizer isn't built."""
        try:
            return self._paint_mesh_strict(ctx, mesh, start_pct=start_pct)
        except Exception as exc:
            print(
                f"[MeshGen] Texture synthesis skipped (exporting clean geometry mesh): {exc}",
                flush=True,
            )
            emit_progress(90.0, "Texture pass unavailable (missing CUDA rasterizer) — exporting geometry...")
            return mesh

    def _paint_mesh_strict(self, ctx: EngineContext, mesh, start_pct: float = 70.0):
        paint_cls, module_name = self._import_texgen(ctx.model_id)
        if paint_cls is None:
            raise RuntimeError(
                "Hunyuan3D texture painting module is not installed (requires custom_rasterizer & differentiable_renderer)."
            )

        source = ctx.resolved_model_source()
        preferred = _PREFERRED_PAINT_SUBFOLDERS.get(ctx.model_id, ("hunyuan3d-paint-v2-0",))
        subfolder = _detect_subfolder(ctx.model_dir, preferred, "hunyuan3d-paint")

        # Only run if the paint subfolder actually exists locally (e.g. 2mv is shape-only)
        if ctx.model_dir.is_dir() and not (ctx.model_dir / subfolder).is_dir():
            raise RuntimeError(f"Model '{ctx.model_id}' does not include local paint weights ({subfolder}).")

        emit_progress(start_pct, f"Loading Hunyuan3D paint pipeline ({subfolder})...")

        if module_name == "textureGenPipeline":
            # Hunyuan3D-2.1 hy3dpaint interface
            from textureGenPipeline import Hunyuan3DPaintConfig

            conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=min(768, max(512, ctx.texture_resolution // 4)))
            paint_pipe = paint_cls(conf)
            tmp_in = ctx.output_mesh_path.with_suffix(".untextured.glb")
            tmp_img = ctx.output_mesh_path.with_suffix(".ref.png")
            mesh.export(str(tmp_in))
            ctx.front_image.save(str(tmp_img))
            emit_progress(start_pct + 12.0, "Baking PBR textures (Hunyuan3D 2.1)...")
            out_path = paint_pipe(
                mesh_path=str(tmp_in),
                image_path=str(tmp_img),
                output_mesh_path=str(ctx.output_mesh_path),
            )
            import trimesh

            textured = trimesh.load(str(out_path))
            del paint_pipe
            free_vram()
            return textured

        paint_pipe = _call_with_supported_kwargs(
            paint_cls.from_pretrained,
            source,
            subfolder=subfolder,
            device=ctx.device,
        )
        if hasattr(paint_pipe, "to"):
            try:
                paint_pipe.to(ctx.device)
            except Exception:
                pass

        emit_progress(start_pct + 12.0, f"Baking {ctx.texture_resolution}px PBR textures...")
        textured_mesh = _call_with_supported_kwargs(
            paint_pipe,
            mesh=mesh,
            image=ctx.front_image,
            resolution=ctx.texture_resolution,
            enable_pbr=(ctx.model_id == "hunyuan3d_2_1"),
            keep_uvs=ctx.keep_uvs,
        )
        del paint_pipe
        free_vram()
        return textured_mesh
