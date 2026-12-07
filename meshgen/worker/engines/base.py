"""Base adapter interface and shared image/mesh utilities for local 3D AI engines."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image


@dataclass
class EngineContext:
    """Parameters passed into a local 3D AI engine adapter."""

    mode: str
    model_id: str
    hf_repo_id: str
    model_dir: Path
    output_mesh_path: Path
    front_image: Image.Image
    extra_views: Dict[str, Image.Image] = field(default_factory=dict)
    input_mesh_path: Optional[Path] = None
    device: str = "cuda"
    torch_dtype: Any = None
    low_vram: bool = True
    seed: int = 42
    inference_steps: int = 30
    guidance_scale: float = 5.5
    octree_resolution: int = 384
    target_faces: int = 50000
    generate_textures: bool = True
    texture_resolution: int = 2048
    refine_strength: float = 0.65
    keep_uvs: bool = True

    def resolved_model_source(self) -> str:
        """Prefer local downloaded directory so inference works 100% offline."""
        if self.model_dir.is_dir() and any(self.model_dir.iterdir()):
            return str(self.model_dir)
        return self.hf_repo_id


def resolve_device_and_dtype(preferred_device: str = "AUTO", use_fp16: bool = True):
    """Resolve PyTorch device string and optimal floating-point dtype."""
    import torch

    pref = (preferred_device or "AUTO").upper()
    if pref == "CUDA" or (pref == "AUTO" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA GPU.")
        if use_fp16:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        return "cuda", dtype

    if pref == "MPS" or (pref == "AUTO" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        dtype = torch.float16 if use_fp16 else torch.float32
        return "mps", dtype

    return "cpu", torch.float32


def preprocess_input_image(image_path: Path, remove_bg: bool = True, padding_ratio: float = 0.85) -> Image.Image:
    """Load an image, optionally remove background locally with rembg, and center foreground in a square RGBA frame."""
    img = Image.open(image_path).convert("RGBA")

    has_meaningful_alpha = False
    alpha = img.getchannel("A")
    extrema = alpha.getextrema()
    if extrema and extrema[0] < 250:
        has_meaningful_alpha = True

    if remove_bg and not has_meaningful_alpha:
        try:
            from rembg import remove

            img = remove(img).convert("RGBA")
        except Exception as exc:
            print(f"[MeshGen] Background removal fallback (keeping original image): {exc}", flush=True)

    # Crop tightly to non-transparent foreground and pad into a clean square canvas
    bbox = img.getchannel("A").getbbox()
    if bbox is not None:
        cropped = img.crop(bbox)
        cw, ch = cropped.size
        side = max(cw, ch)
        canvas_size = max(512, int(round(side / max(0.5, padding_ratio))))
        scale = (canvas_size * padding_ratio) / float(side)
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        canvas.paste(resized, ((canvas_size - new_w) // 2, (canvas_size - new_h) // 2), resized)
        return canvas

    return img


def free_vram() -> None:
    """Release unused GPU memory between multi-stage pipelines."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def decimate_trimesh(mesh, target_faces: int):
    """Optionally reduce triangle count cleanly if target_faces > 0."""
    if target_faces <= 0 or not hasattr(mesh, "faces") or len(mesh.faces) <= target_faces:
        return mesh

    try:
        import pymeshlab
        import trimesh

        ms = pymeshlab.MeshSet()
        v = mesh.vertices
        f = mesh.faces
        pm = pymeshlab.Mesh(v, f)
        ms.add_mesh(pm)
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces), preserveboundary=True)
        out_pm = ms.current_mesh()
        return trimesh.Trimesh(vertices=out_pm.vertex_matrix(), faces=out_pm.face_matrix(), process=False)
    except Exception:
        try:
            return mesh.simplify_quadric_decimation(face_count=int(target_faces))
        except Exception:
            return mesh


def extract_mesh_stats(mesh) -> Dict[str, int]:
    """Return face_count and vertex_count from a trimesh Mesh or Scene."""
    try:
        import trimesh

        if isinstance(mesh, trimesh.Scene):
            faces = sum(len(g.faces) for g in mesh.geometry.values() if hasattr(g, "faces"))
            verts = sum(len(g.vertices) for g in mesh.geometry.values() if hasattr(g, "vertices"))
            return {"face_count": int(faces), "vertex_count": int(verts)}
        faces = len(mesh.faces) if hasattr(mesh, "faces") else 0
        verts = len(mesh.vertices) if hasattr(mesh, "vertices") else 0
        return {"face_count": int(faces), "vertex_count": int(verts)}
    except Exception:
        return {"face_count": 0, "vertex_count": 0}


class BaseEngineAdapter(ABC):
    """Interface implemented by every local 3D AI model adapter."""

    @abstractmethod
    def generate(self, ctx: EngineContext) -> Dict[str, int]:
        """Run Image-to-3D generation and write ctx.output_mesh_path."""

    def refine(self, ctx: EngineContext) -> Dict[str, int]:
        raise NotImplementedError(f"{ctx.model_id} does not support geometry refinement.")

    def retexture(self, ctx: EngineContext) -> Dict[str, int]:
        raise NotImplementedError(f"{ctx.model_id} does not support mesh re-texturing.")
