"""PKU UltraShape 1.0 local coarse-to-fine geometry refinement adapter."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Dict

import numpy as np

from protocol import emit_progress

from .base import BaseEngineAdapter, EngineContext, decimate_trimesh, extract_mesh_stats, free_vram
from .hunyuan3d import _dinov2_state_dict_compat


def _find_ultrashape_repo() -> Path:
    repo_dir = Path(sys.prefix).resolve().parent / "repos" / "UltraShape-1.0"
    if repo_dir.is_dir():
        repo_str = str(repo_dir.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
    return repo_dir


def _ensure_flash_attn_or_sdpa_fallback() -> None:
    """Provide a PyTorch SDPA fallback for flash_attn.flash_attn_varlen_func on Windows."""
    if importlib.util.find_spec("flash_attn") is not None:
        return
    if "flash_attn" in sys.modules:
        return

    import torch
    import torch.nn.functional as F

    stub = types.ModuleType("flash_attn")
    stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)

    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        # q: [total_q, h, d], k: [total_k, h, d], v: [total_k, h, d]
        outputs = []
        batch = len(cu_seqlens_q) - 1
        for i in range(batch):
            qs = int(cu_seqlens_q[i].item())
            qe = int(cu_seqlens_q[i + 1].item())
            ks = int(cu_seqlens_k[i].item())
            ke = int(cu_seqlens_k[i + 1].item())
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
            oi = F.scaled_dot_product_attention(
                qi,
                ki,
                vi,
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
            outputs.append(oi.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)

    stub.flash_attn_varlen_func = flash_attn_varlen_func  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = stub


def _ensure_cubvh_or_stub() -> bool:
    """Return True if native cubvh CUDA extension is installed; otherwise install an import stub."""
    if importlib.util.find_spec("cubvh") is not None:
        return True
    if "cubvh" not in sys.modules:
        stub = types.ModuleType("cubvh")
        stub.__spec__ = importlib.machinery.ModuleSpec("cubvh", loader=None)

        def _missing_sparse_mc(*args, **kwargs):
            raise RuntimeError("cubvh is not installed; using skimage marching_cubes fallback instead.")

        stub.sparse_marching_cubes = _missing_sparse_mc  # type: ignore[attr-defined]
        sys.modules["cubvh"] = stub
    return False


def _find_checkpoint(model_dir: Path) -> Path:
    preferred = model_dir / "ultrashape_v1.pt"
    if preferred.is_file():
        return preferred
    for pattern in ("*.pt", "*.ckpt", "*.safetensors", "*.bin"):
        matches = sorted(model_dir.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No UltraShape checkpoint (.pt) found in {model_dir}. "
        "Open 'Local Models & Runtime' and click 'Download Weights' for UltraShape 1.0."
    )


class UltraShapeAdapter(BaseEngineAdapter):
    """Refines geometric detail on an existing coarse Blender mesh using a reference image."""

    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        raise RuntimeError(
            "UltraShape 1.0 is a geometry refiner. Select a mesh in the 3D Viewport and use 'Refine Selected Mesh'."
        )

    def refine(self, ctx: EngineContext) -> Dict[str, int]:
        import torch
        from omegaconf import OmegaConf
        from skimage import measure

        if ctx.input_mesh_path is None or not ctx.input_mesh_path.is_file():
            raise FileNotFoundError("Select and export a coarse mesh before running UltraShape refinement.")

        repo_dir = _find_ultrashape_repo()
        if not repo_dir.is_dir():
            raise RuntimeError(
                "UltraShape 1.0 source repository is not installed. "
                "Open 'Local Models & Runtime', select UltraShape 1.0, and click 'Install Deps'."
            )

        # Import diffusers & transformers BEFORE installing flash_attn stub so they see flash_attn as absent
        import diffusers  # noqa: F401
        import transformers  # noqa: F401

        _ensure_flash_attn_or_sdpa_fallback()
        has_cubvh = _ensure_cubvh_or_stub()

        try:
            from ultrashape.models.autoencoders.surface_extractors import SurfaceExtractor
            from ultrashape.pipelines import UltraShapePipeline
            from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
            from ultrashape.utils import voxelize_from_point
            from ultrashape.utils.misc import instantiate_from_config
        except ImportError as exc:
            raise RuntimeError(
                f"UltraShape 1.0 dependency missing ({exc}). "
                "Open 'Local Models & Runtime', select UltraShape 1.0, and click 'Update Deps'."
            ) from exc

        config_path = repo_dir / "configs" / "infer_dit_refine.yaml"
        if not config_path.is_file():
            yamls = sorted((repo_dir / "configs").glob("*.yaml")) if (repo_dir / "configs").is_dir() else []
            if not yamls:
                raise FileNotFoundError(f"UltraShape config not found in {repo_dir / 'configs'}")
            config_path = yamls[0]

        ckpt_path = _find_checkpoint(ctx.model_dir)
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        emit_progress(12.0, "Loading UltraShape 1.0 config & components...")
        config = OmegaConf.load(str(config_path))
        vae = instantiate_from_config(config.model.params.vae_config)
        dit = instantiate_from_config(config.model.params.dit_cfg)
        conditioner = instantiate_from_config(config.model.params.conditioner_config)
        scheduler = instantiate_from_config(config.model.params.scheduler_cfg)
        image_processor = instantiate_from_config(config.model.params.image_processor_cfg)

        emit_progress(20.0, f"Loading weights from {ckpt_path.name}...")
        weights = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        vae.load_state_dict(weights["vae"], strict=True)
        dit.load_state_dict(weights["dit"], strict=True)
        with _dinov2_state_dict_compat():
            conditioner.load_state_dict(weights["conditioner"], strict=True)
        del weights
        free_vram()

        device = torch.device(ctx.device)
        vae.eval().to(device)
        dit.eval().to(device)
        conditioner.eval().to(device)

        if hasattr(vae, "enable_flashvdm_decoder"):
            vae.enable_flashvdm_decoder()

        if not has_cubvh:
            class _SkimageMCSurfaceExtractor(SurfaceExtractor):
                def run(self, grid_logit, *, mc_level, bounds, octree_resolution, **kwargs):
                    grid_np = grid_logit.detach().float().cpu().numpy()
                    valid_mask = ~np.isnan(grid_np)
                    grid_clean = np.nan_to_num(grid_np, nan=-10.0)
                    vertices, faces, _normals, _ = measure.marching_cubes(
                        grid_clean,
                        float(mc_level),
                        method="lewiner",
                        mask=valid_mask,
                    )
                    grid_size, bbox_min, bbox_size = self._compute_box_stat(bounds, octree_resolution)
                    vertices = vertices / np.array(grid_size, dtype=np.float32) * bbox_size + bbox_min
                    return vertices, faces

            vae.surface_extractor = _SkimageMCSurfaceExtractor()

        pipeline = UltraShapePipeline(
            vae=vae,
            model=dit,
            scheduler=scheduler,
            conditioner=conditioner,
            image_processor=image_processor,
            device=ctx.device,
            dtype=torch.bfloat16 if (ctx.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
        )
        if ctx.low_vram and hasattr(pipeline, "enable_model_cpu_offload"):
            try:
                pipeline.enable_model_cpu_offload()
            except Exception:
                pass

        token_num = int(getattr(config.model.params.vae_config.params, "num_latents", 32768))
        voxel_res = int(getattr(config.model.params.vae_config.params, "voxel_query_res", 128))

        emit_progress(32.0, "Sampling & voxelizing selected Blender mesh...")
        loader = SharpEdgeSurfaceLoader(num_sharp_points=204800, num_uniform_points=204800)
        surface = loader(str(ctx.input_mesh_path), normalize_scale=0.99).to(device, dtype=torch.float16)
        pc = surface[:, :, :3]
        _, voxel_idx = voxelize_from_point(pc, token_num, resolution=voxel_res)

        total_steps = max(1, ctx.inference_steps)
        generator = torch.Generator(device=device).manual_seed(ctx.seed)

        def _step_callback(step_idx, _t, _outputs):
            pct = 40.0 + (float(step_idx + 1) / float(total_steps)) * 40.0
            emit_progress(min(80.0, pct), f"UltraShape refinement step {step_idx + 1}/{total_steps}...")

        # Cap skimage CPU marching cubes resolution reasonably if cubvh isn't present to avoid huge RAM spikes
        octree_res = int(ctx.octree_resolution)
        if not has_cubvh and octree_res > 512:
            octree_res = 512

        emit_progress(40.0, f"Refining fine surface detail ({total_steps} steps, res={octree_res})...")
        autocast_dtype = torch.bfloat16 if (ctx.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.autocast(device_type="cuda" if ctx.device == "cuda" else "cpu", dtype=autocast_dtype):
            meshes, _ = pipeline(
                image=ctx.front_image,
                voxel_cond=voxel_idx,
                generator=generator,
                box_v=1.0,
                mc_level=0.0,
                octree_resolution=octree_res,
                num_inference_steps=total_steps,
                guidance_scale=ctx.guidance_scale,
                num_chunks=8000,
                callback=_step_callback,
                callback_steps=1,
            )

        mesh = meshes[0] if isinstance(meshes, (list, tuple)) else meshes
        if mesh is None:
            raise RuntimeError("UltraShape returned an empty mesh during surface extraction.")

        if ctx.low_vram:
            del pipeline, vae, dit, conditioner
            free_vram()

        if ctx.target_faces > 0:
            emit_progress(88.0, f"Optimizing refined mesh (~{ctx.target_faces:,} faces)...")
            mesh = decimate_trimesh(mesh, ctx.target_faces)

        emit_progress(95.0, "Exporting refined GLB mesh...")
        mesh.export(str(ctx.output_mesh_path))
        return extract_mesh_stats(mesh)
