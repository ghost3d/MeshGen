"""PKU UltraShape 1.0 local coarse-to-fine geometry refinement adapter."""

from __future__ import annotations

from typing import Dict

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


class UltraShapeAdapter(BaseEngineAdapter):
    """Refines geometric detail on an existing coarse Blender mesh using a reference image."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        raise RuntimeError(
            "UltraShape 1.0 is a geometry refiner. Select a mesh in the 3D Viewport and use 'Refine Geometry'."
        )

    def refine(self, ctx: EngineContext) -> Dict[str, int]:
        import torch
        import trimesh

        if ctx.input_mesh_path is None or not ctx.input_mesh_path.is_file():
            raise FileNotFoundError("Select and export a coarse mesh before running UltraShape refinement.")

        try:
            from ultrashape.pipelines import UltraShapeRefinePipeline
        except ImportError as exc:
            raise RuntimeError(
                "UltraShape 1.0 package is not installed in MeshGen's local runtime. "
                "Open 'Local Models & Runtime' and click 'Install Engine Dependencies' for UltraShape 1.0."
            ) from exc

        source = ctx.resolved_model_source()
        emit_progress(18.0, "Loading UltraShape 1.0 geometric refiner...")
        pipe = UltraShapeRefinePipeline.from_pretrained(source, torch_dtype=ctx.torch_dtype)
        pipe.to(ctx.device)

        emit_progress(35.0, "Loading coarse Blender mesh...")
        coarse_mesh = trimesh.load(str(ctx.input_mesh_path), force="mesh")
        generator = torch.Generator(device=ctx.device).manual_seed(ctx.seed)

        emit_progress(55.0, f"Refining fine surface detail ({ctx.inference_steps} steps)...")
        refined = pipe(
            image=ctx.front_image,
            mesh=coarse_mesh,
            strength=ctx.refine_strength,
            num_inference_steps=ctx.inference_steps,
            guidance_scale=ctx.guidance_scale,
            octree_resolution=ctx.octree_resolution,
            generator=generator,
        )
        mesh = refined[0] if isinstance(refined, (list, tuple)) else refined

        if ctx.low_vram:
            del pipe
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(85.0, f"Optimizing mesh to ~{ctx.target_faces:,} faces...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        emit_progress(95.0, "Exporting refined GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)
