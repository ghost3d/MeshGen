"""VAST-AI TripoSG rectified-flow Image-to-3D local inference adapter."""

from __future__ import annotations

from typing import Dict

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram


class TripoSGAdapter(BaseEngineAdapter):
    """Runs VAST-AI/TripoSG locally for crisp rectified-flow geometry generation."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        import torch
        import trimesh

        source = ctx.resolved_model_source()
        pipe = None

        emit_progress(15.0, "Loading TripoSG rectified-flow pipeline...")
        try:
            from triposg.pipelines.pipeline_triposg import TripoSGPipeline

            pipe = TripoSGPipeline.from_pretrained(source).to(ctx.device, dtype=ctx.torch_dtype)
        except ImportError:
            try:
                from diffusers import DiffusionPipeline

                pipe = DiffusionPipeline.from_pretrained(
                    source,
                    torch_dtype=ctx.torch_dtype,
                    trust_remote_code=True,
                ).to(ctx.device)
            except Exception as exc:
                raise RuntimeError(
                    "TripoSG pipeline is not installed in MeshGen's local runtime. "
                    "Open 'Local Models & Runtime' and click 'Install Engine Dependencies' for TripoSG."
                ) from exc

        generator = torch.Generator(device=ctx.device).manual_seed(ctx.seed)

        emit_progress(45.0, f"Generating 3D geometry ({ctx.inference_steps} steps)...")
        outputs = pipe(
            image=ctx.front_image,
            generator=generator,
            num_inference_steps=ctx.inference_steps,
            guidance_scale=ctx.guidance_scale,
        )

        # Official TripoSG returns outputs.samples[0] = (vertices, faces) or a Trimesh
        if hasattr(outputs, "samples") and outputs.samples:
            sample = outputs.samples[0]
            if isinstance(sample, (tuple, list)) and len(sample) >= 2:
                verts, faces = sample[0], sample[1]
                mesh = trimesh.Trimesh(vertices=verts.astype("float32"), faces=faces.astype("int32"))
            else:
                mesh = sample
        elif hasattr(outputs, "meshes") and outputs.meshes:
            mesh = outputs.meshes[0]
        else:
            mesh = outputs[0]

        if ctx.low_vram:
            del pipe
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(80.0, f"Decimating mesh to ~{ctx.target_faces:,} faces...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        emit_progress(95.0, "Exporting GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)
