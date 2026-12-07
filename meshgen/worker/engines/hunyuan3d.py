"""Tencent Hunyuan3D 2.0 / 2.1 / 2mv / 2mini local inference adapter."""

from __future__ import annotations

from typing import Dict

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


class Hunyuan3DAdapter(BaseEngineAdapter):
    """Runs Hunyuan3D shape generation (single & multi-view) and PBR texture painting locally."""

    def _import_shapegen(self):
        try:
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

            return Hunyuan3DDiTFlowMatchingPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Hunyuan3D package ('hy3dgen') is not installed in MeshGen's local runtime. "
                "Open 'Local Models & Runtime' and click 'Install Engine Dependencies' for Hunyuan3D."
            ) from exc

    def _import_texgen(self):
        for module_name in ("hy3dgen.texgen", "hy3dgen.texturing"):
            try:
                mod = __import__(module_name, fromlist=["Hunyuan3DPaintPipeline"])
                if hasattr(mod, "Hunyuan3DPaintPipeline"):
                    return getattr(mod, "Hunyuan3DPaintPipeline")
            except ImportError:
                continue
        raise RuntimeError(
            "Hunyuan3D texture painting module (Hunyuan3DPaintPipeline) is not available. "
            "Install Hunyuan3D 2.1 engine dependencies (and custom rasterizer if building PBR textures)."
        )

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        import torch

        Hunyuan3DDiTFlowMatchingPipeline = self._import_shapegen()
        source = ctx.resolved_model_source()

        emit_progress(15.0, f"Loading {ctx.model_id} shape pipeline...")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            source,
            torch_dtype=ctx.torch_dtype,
        )
        pipe.to(ctx.device)

        # Build single-view or multi-view conditioning input
        if ctx.model_id == "hunyuan3d_2_mv" and ctx.extra_views:
            image_input = {"front": ctx.front_image}
            image_input.update(ctx.extra_views)
        else:
            image_input = ctx.front_image

        generator = torch.Generator(device=ctx.device).manual_seed(ctx.seed)

        emit_progress(35.0, "Synthesizing 3D shape geometry (DiT Flow Matching)...")
        call_kwargs = {
            "image": image_input,
            "num_inference_steps": ctx.inference_steps,
            "guidance_scale": ctx.guidance_scale,
            "octree_resolution": ctx.octree_resolution,
            "generator": generator,
            "output_type": "trimesh",
        }
        result = pipe(**call_kwargs)
        mesh = result[0] if isinstance(result, (list, tuple)) else result

        # Release shape pipeline VRAM before optional decimation / PBR painting
        if ctx.low_vram:
            del pipe
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(62.0, f"Optimizing mesh topology (~{ctx.target_faces:,} faces)...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        if ctx.generate_textures and ctx.model_id in ("hunyuan3d_2_1", "hunyuan3d_2_mv"):
            mesh = self._paint_mesh(ctx, mesh, start_pct=70.0)

        emit_progress(95.0, "Exporting GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)

    def retexture(self, ctx: EngineContext) -> Dict[str, int]:
        import trimesh

        if ctx.input_mesh_path is None or not ctx.input_mesh_path.is_file():
            raise FileNotFoundError("Exported Blender mesh is required for re-texturing.")

        emit_progress(15.0, "Loading selected mesh for PBR re-texturing...")
        mesh = trimesh.load(str(ctx.input_mesh_path), force="mesh")
        textured = self._paint_mesh(ctx, mesh, start_pct=25.0)

        emit_progress(95.0, "Exporting re-textured GLB asset...")
        textured.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(textured)

    def _paint_mesh(self, ctx: EngineContext, mesh, start_pct: float = 70.0):
        Hunyuan3DPaintPipeline = self._import_texgen()
        source = ctx.resolved_model_source()

        emit_progress(start_pct, "Loading Hunyuan3D PBR texture pipeline...")
        paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(source)
        if hasattr(paint_pipe, "to"):
            paint_pipe.to(ctx.device)

        emit_progress(start_pct + 12.0, f"Baking {ctx.texture_resolution}px PBR textures...")
        paint_kwargs = {"mesh": mesh, "image": ctx.front_image}
        # Pass optional kwargs only if supported by the installed version of hy3dgen
        try:
            import inspect

            sig = inspect.signature(paint_pipe.__call__)
            if "resolution" in sig.parameters:
                paint_kwargs["resolution"] = ctx.texture_resolution
            if "enable_pbr" in sig.parameters:
                paint_kwargs["enable_pbr"] = ctx.model_id == "hunyuan3d_2_1"
            if "keep_uvs" in sig.parameters:
                paint_kwargs["keep_uvs"] = ctx.keep_uvs
        except Exception:
            pass

        textured_mesh = paint_pipe(**paint_kwargs)
        del paint_pipe
        free_vram()
        return textured_mesh
