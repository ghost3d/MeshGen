"""Stability AI / VAST-AI TripoSR fast low-VRAM / MPS / CPU local adapter."""

from __future__ import annotations

from typing import Dict

from PIL import Image

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


class TripoSRAdapter(BaseEngineAdapter):
    """Runs TripoSR single-pass feedforward Image-to-3D (fast on 6GB GPUs, MPS, or CPU)."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        import torch

        try:
            from tsr.system import TSR
        except ImportError as exc:
            raise RuntimeError(
                "TripoSR ('tsr') is not installed in MeshGen's local runtime. "
                "Open 'Local Models & Runtime' and click 'Install Engine Dependencies' for TripoSR."
            ) from exc

        source = ctx.resolved_model_source()
        emit_progress(18.0, "Loading TripoSR model...")
        model = TSR.from_pretrained(
            source,
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(8192)
        model.to(ctx.device)

        # TripoSR expects RGB with neutral gray background around the segmented foreground
        rgba = ctx.front_image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")

        emit_progress(45.0, "Encoding image to 3D triplane...")
        with torch.no_grad():
            scene_codes = model([rgb], device=ctx.device)

        emit_progress(72.0, f"Extracting marching-cubes mesh (res={ctx.octree_resolution})...")
        meshes = model.extract_mesh(
            scene_codes,
            has_vertex_color=True,
            resolution=min(512, max(128, ctx.octree_resolution)),
        )
        mesh = meshes[0]

        if ctx.low_vram:
            del model, scene_codes
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(86.0, f"Optimizing mesh to ~{ctx.target_faces:,} faces...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        emit_progress(95.0, "Exporting GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)
