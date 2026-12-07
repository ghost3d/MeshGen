"""Microsoft TRELLIS.2 (4B O-Voxel PBR) & TRELLIS Gen-1 local inference adapter."""

from __future__ import annotations

from typing import Dict

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, extract_mesh_stats, free_vram


class Trellis2Adapter(BaseEngineAdapter):
    """Runs Microsoft TRELLIS.2-4B native O-Voxel PBR generation locally."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        source = ctx.resolved_model_source()

        # Prefer TRELLIS.2 pipeline (microsoft/TRELLIS.2-4B + o_voxel)
        try:
            from trellis2.pipelines import Trellis2ImageTo3DPipeline
            import o_voxel

            emit_progress(15.0, "Loading TRELLIS.2-4B O-Voxel pipeline...")
            pipeline = Trellis2ImageTo3DPipeline.from_pretrained(source)
            if ctx.device == "cuda":
                pipeline.cuda()
            else:
                pipeline.to(ctx.device)

            emit_progress(40.0, "Running TRELLIS.2 structured latent & O-Voxel synthesis...")
            run_kwargs = {"seed": ctx.seed}
            try:
                import inspect

                sig = inspect.signature(pipeline.run)
                if "sparse_structure_sampler_params" in sig.parameters:
                    run_kwargs["sparse_structure_sampler_params"] = {
                        "steps": ctx.inference_steps,
                        "cfg_strength": ctx.guidance_scale,
                    }
            except Exception:
                pass

            outputs = pipeline.run(ctx.front_image, **run_kwargs)
            mesh = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            if ctx.low_vram:
                del pipeline
                free_vram()

            emit_progress(75.0, f"Baking {ctx.texture_resolution}px PBR textures via o_voxel...")
            decimation = ctx.target_faces if ctx.target_faces > 0 else 150000
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=int(decimation),
                texture_size=int(ctx.texture_resolution if ctx.generate_textures else 1024),
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                verbose=False,
            )

            emit_progress(95.0, "Exporting PBR GLB mesh...")
            glb.export(str(ctx.output_mesh_path))
            return extract_mesh_stats(glb)
        except ImportError:
            pass

        # Clean fallback if user installed TRELLIS v1 (trellis.pipelines)
        try:
            from trellis.pipelines import TrellisImageTo3DPipeline
            from trellis.utils import postprocessing_utils

            emit_progress(15.0, "Loading TRELLIS Image-to-3D pipeline...")
            pipeline = TrellisImageTo3DPipeline.from_pretrained(source)
            pipeline.cuda()

            emit_progress(45.0, "Generating 3D representation...")
            outputs = pipeline.run(ctx.front_image, seed=ctx.seed)

            emit_progress(78.0, "Extracting textured GLB mesh...")
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.95,
                texture_size=int(ctx.texture_resolution if ctx.generate_textures else 1024),
            )
            emit_progress(95.0, "Exporting GLB mesh...")
            glb.export(str(ctx.output_mesh_path))
            return extract_mesh_stats(glb)
        except ImportError as exc:
            raise RuntimeError(
                "TRELLIS.2 ('trellis2' & 'o_voxel') is not installed in MeshGen's local runtime. "
                "Open 'Local Models & Runtime' and install TRELLIS.2 engine dependencies."
            ) from exc
