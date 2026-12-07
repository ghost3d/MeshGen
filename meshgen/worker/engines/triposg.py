"""VAST-AI TripoSG rectified-flow Image-to-3D local inference adapter."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from typing import Dict

from PIL import Image

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


def _ensure_triposg_path() -> None:
    repo_dir = Path(sys.prefix).resolve().parent / "repos" / "TripoSG"
    if repo_dir.is_dir():
        repo_str = str(repo_dir.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)


def _ensure_diso_or_fallback() -> bool:
    """Return True if native CUDA `diso` is available; otherwise register a stub so TripoSG can use marching_cubes."""
    if importlib.util.find_spec("diso") is not None:
        return True

    if "diso" not in sys.modules:
        stub = types.ModuleType("diso")
        stub.__spec__ = importlib.machinery.ModuleSpec("diso", loader=None)

        class _DiffDMCStub:
            def __init__(self, *args, **kwargs):
                pass

            def to(self, *args, **kwargs):
                return self

            def __call__(self, *args, **kwargs):
                raise RuntimeError("diso DiffDMC is unavailable; use use_flash_decoder=False.")

        stub.DiffDMC = _DiffDMCStub  # type: ignore[attr-defined]
        sys.modules["diso"] = stub
    return False


def _patch_diffusers_compat() -> None:
    """Restore diffusers.models.normalization.LayerNorm removed in diffusers 0.34+."""
    import torch.nn as nn
    import diffusers.models.normalization as diffusers_norm

    if not hasattr(diffusers_norm, "LayerNorm"):
        diffusers_norm.LayerNorm = nn.LayerNorm


class TripoSGAdapter(BaseEngineAdapter):
    """Runs VAST-AI/TripoSG locally for crisp rectified-flow geometry generation."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        import torch
        import trimesh

        _ensure_triposg_path()
        _patch_diffusers_compat()
        has_diso = _ensure_diso_or_fallback()
        source = ctx.resolved_model_source()

        emit_progress(12.0, "Loading TripoSG rectified-flow pipeline...")
        try:
            import triposg.schedulers.scheduling_rectified_flow  # noqa: F401
            from triposg.pipelines.pipeline_triposg import TripoSGPipeline
        except ImportError as exc:
            raise RuntimeError(
                f"TripoSG dependency missing ({exc}). "
                "Open 'Local Models & Runtime', select TripoSG, and click 'Update Deps'."
            ) from exc

        run_dtype = torch.float16 if (ctx.device == "cuda" and ctx.torch_dtype in (torch.float16, torch.bfloat16)) else ctx.torch_dtype
        pipe = TripoSGPipeline.from_pretrained(source).to(ctx.device, dtype=run_dtype)

        # TripoSG's DINOv2 BitImageProcessor expects a white-background RGB image
        rgba = ctx.front_image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")

        generator = torch.Generator(device=ctx.device).manual_seed(ctx.seed)
        total_steps = max(1, ctx.inference_steps)

        def _on_step_end(_pipe, step_idx, _t, callback_kwargs):
            pct = 20.0 + (float(step_idx + 1) / float(total_steps)) * 50.0
            emit_progress(min(70.0, pct), f"TripoSG diffusion step {step_idx + 1}/{total_steps}...")
            return callback_kwargs

        emit_progress(20.0, f"Generating 3D geometry ({total_steps} steps)...")
        call_kwargs = {
            "image": rgb,
            "generator": generator,
            "num_inference_steps": total_steps,
            "guidance_scale": ctx.guidance_scale,
            "use_flash_decoder": has_diso,
            "callback_on_step_end": _on_step_end,
        }
        if not has_diso:
            # Map octree_resolution cleanly to hierarchical octree depths (7=128, 8=256, 9=512)
            depth = 9 if ctx.octree_resolution >= 384 else 8
            call_kwargs["dense_octree_depth"] = min(8, depth)
            call_kwargs["hierarchical_octree_depth"] = depth

        outputs = pipe(**call_kwargs)

        emit_progress(76.0, "Extracting mesh from TripoSG output...")
        if hasattr(outputs, "meshes") and outputs.meshes:
            mesh = outputs.meshes[0]
        elif hasattr(outputs, "samples") and outputs.samples:
            sample = outputs.samples[0]
            if isinstance(sample, (tuple, list)) and len(sample) >= 2:
                verts, faces = sample[0], sample[1]
                mesh = trimesh.Trimesh(vertices=verts.astype("float32"), faces=faces.astype("int32"))
            else:
                mesh = sample
        else:
            mesh = outputs[0]

        if ctx.low_vram:
            del pipe
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(84.0, f"Decimating mesh to ~{ctx.target_faces:,} faces...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        emit_progress(95.0, "Exporting GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)
