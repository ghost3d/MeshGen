"""Constants, paths, and local 3D AI model catalog for MeshGen."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

ADDON_DISPLAY_NAME = "MeshGen"
ADDON_VERSION = (1, 0, 10)
DEFAULT_COLLECTION_NAME = "MeshGen_Assets"
EVENT_PREFIX = "MESHGEN_EVENT:"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a locally downloadable open-source 3D AI model."""

    model_id: str
    name: str
    short_name: str
    engine_family: str
    hf_repo_id: str
    description: str
    size_gb: float
    min_vram_gb: int
    recommended_vram_gb: int
    supports_multiview: bool = False
    supports_pbr: bool = False
    supports_texture: bool = False
    supports_retexture: bool = False
    supports_refine: bool = False
    supports_cpu: bool = False
    supports_mps: bool = False
    default_steps: int = 30
    default_octree_res: int = 384
    default_guidance: float = 5.5
    pip_packages: Tuple[str, ...] = field(default_factory=tuple)
    git_packages: Tuple[str, ...] = field(default_factory=tuple)
    license_name: str = "Open Weights"
    hf_url: str = ""


MODEL_CATALOG: Tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="hunyuan3d_2_1",
        name="Hunyuan3D 2.1 (Shape + PBR)",
        short_name="Hunyuan 2.1",
        engine_family="hunyuan3d",
        hf_repo_id="tencent/Hunyuan3D-2.1",
        description="Production shape + native PBR textures (Albedo, Roughness, Metallic, Normal). Also powers mesh re-texturing.",
        size_gb=14.5,
        min_vram_gb=10,
        recommended_vram_gb=20,
        supports_multiview=False,
        supports_pbr=True,
        supports_texture=True,
        supports_retexture=True,
        supports_refine=False,
        supports_cpu=False,
        supports_mps=False,
        default_steps=30,
        default_octree_res=384,
        default_guidance=5.5,
        pip_packages=("einops", "omegaconf", "opencv-python-headless", "pymeshlab", "xatlas"),
        git_packages=("git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git",),
        license_name="Hunyuan Community",
        hf_url="https://huggingface.co/tencent/Hunyuan3D-2.1",
    ),
    ModelSpec(
        model_id="trellis_2_4b",
        name="TRELLIS.2 4B (O-Voxel PBR)",
        short_name="TRELLIS.2 4B",
        engine_family="trellis2",
        hf_repo_id="microsoft/TRELLIS.2-4B",
        description="Flagship sparse O-Voxel generator with full PBR materials, open surfaces, and up to 4K baked textures.",
        size_gb=16.8,
        min_vram_gb=16,
        recommended_vram_gb=24,
        supports_multiview=False,
        supports_pbr=True,
        supports_texture=True,
        supports_retexture=False,
        supports_refine=False,
        supports_cpu=False,
        supports_mps=False,
        default_steps=12,
        default_octree_res=512,
        default_guidance=7.5,
        pip_packages=("easydict", "imageio", "opencv-python-headless", "einops", "xatlas"),
        git_packages=("git+https://github.com/microsoft/TRELLIS.2.git",),
        license_name="MIT",
        hf_url="https://huggingface.co/microsoft/TRELLIS.2-4B",
    ),
    ModelSpec(
        model_id="hunyuan3d_2_mv",
        name="Hunyuan3D 2.0 Multi-View",
        short_name="Hunyuan 2 MV",
        engine_family="hunyuan3d",
        hf_repo_id="tencent/Hunyuan3D-2mv",
        description="Multi-view DiT shape reconstruction accepting Front, Back, Left, and Right reference views.",
        size_gb=9.6,
        min_vram_gb=10,
        recommended_vram_gb=16,
        supports_multiview=True,
        supports_pbr=False,
        supports_texture=True,
        supports_retexture=False,
        supports_refine=False,
        supports_cpu=False,
        supports_mps=False,
        default_steps=30,
        default_octree_res=384,
        default_guidance=5.5,
        pip_packages=("einops", "omegaconf", "opencv-python-headless", "pymeshlab", "xatlas"),
        git_packages=("git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",),
        license_name="Hunyuan Community",
        hf_url="https://huggingface.co/tencent/Hunyuan3D-2mv",
    ),
    ModelSpec(
        model_id="hunyuan3d_2_mini",
        name="Hunyuan3D 2.0 Mini (Fast 8GB)",
        short_name="Hunyuan Mini",
        engine_family="hunyuan3d",
        hf_repo_id="tencent/Hunyuan3D-2mini",
        description="Compact 0.6B flow-matching shape generator tuned for 6-8 GB GPUs and rapid iteration.",
        size_gb=3.2,
        min_vram_gb=6,
        recommended_vram_gb=8,
        supports_multiview=False,
        supports_pbr=False,
        supports_texture=False,
        supports_retexture=False,
        supports_refine=False,
        supports_cpu=False,
        supports_mps=True,
        default_steps=20,
        default_octree_res=256,
        default_guidance=5.0,
        pip_packages=("einops", "omegaconf", "opencv-python-headless"),
        git_packages=("git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",),
        license_name="Hunyuan Community",
        hf_url="https://huggingface.co/tencent/Hunyuan3D-2mini",
    ),
    ModelSpec(
        model_id="triposg",
        name="TripoSG (Rectified Flow)",
        short_name="TripoSG",
        engine_family="triposg",
        hf_repo_id="VAST-AI/TripoSG",
        description="High-fidelity rectified flow geometry generator for photos, concept art, and stylized illustrations.",
        size_gb=5.4,
        min_vram_gb=8,
        recommended_vram_gb=12,
        supports_multiview=False,
        supports_pbr=False,
        supports_texture=False,
        supports_retexture=False,
        supports_refine=False,
        supports_cpu=False,
        supports_mps=True,
        default_steps=50,
        default_octree_res=384,
        default_guidance=7.0,
        pip_packages=("einops", "scikit-image", "pymeshlab"),
        git_packages=("git+https://github.com/VAST-AI-Research/TripoSG.git",),
        license_name="MIT",
        hf_url="https://huggingface.co/VAST-AI/TripoSG",
    ),
    ModelSpec(
        model_id="triposr",
        name="TripoSR (Ultra-Fast / Low VRAM)",
        short_name="TripoSR",
        engine_family="triposr",
        hf_repo_id="stabilityai/TripoSR",
        description="Feedforward single-pass generator (<5s on GPU). Runs on 6 GB GPUs, Apple Silicon MPS, or CPU.",
        size_gb=1.7,
        min_vram_gb=4,
        recommended_vram_gb=6,
        supports_multiview=False,
        supports_pbr=False,
        supports_texture=True,
        supports_retexture=False,
        supports_refine=False,
        supports_cpu=True,
        supports_mps=True,
        default_steps=1,
        default_octree_res=256,
        default_guidance=1.0,
        pip_packages=("einops", "omegaconf", "xatlas", "moderngl", "scikit-image"),
        git_packages=("git+https://github.com/VAST-AI-Research/TripoSR.git",),
        license_name="MIT",
        hf_url="https://huggingface.co/stabilityai/TripoSR",
    ),
    ModelSpec(
        model_id="ultrashape_1",
        name="UltraShape 1.0 (Geometry Refiner)",
        short_name="UltraShape 1.0",
        engine_family="ultrashape",
        hf_repo_id="infinith/UltraShape",
        description="Coarse-to-fine geometric detail refiner. Enhances sharp surface detail on any selected Blender mesh.",
        size_gb=6.1,
        min_vram_gb=12,
        recommended_vram_gb=16,
        supports_multiview=False,
        supports_pbr=False,
        supports_texture=False,
        supports_retexture=False,
        supports_refine=True,
        supports_cpu=False,
        supports_mps=True,
        default_steps=25,
        default_octree_res=512,
        default_guidance=6.0,
        pip_packages=("einops", "omegaconf", "scikit-image"),
        git_packages=("git+https://github.com/PKU-YuanGroup/UltraShape-1.0.git",),
        license_name="Apache-2.0",
        hf_url="https://huggingface.co/infinith/UltraShape",
    ),
)

MODEL_BY_ID: Dict[str, ModelSpec] = {m.model_id: m for m in MODEL_CATALOG}

GENERATION_ENGINE_IDS: Tuple[str, ...] = tuple(
    m.model_id for m in MODEL_CATALOG if not m.supports_refine
)

REFINER_ENGINE_IDS: Tuple[str, ...] = tuple(
    m.model_id for m in MODEL_CATALOG if m.supports_refine
)

RETEXTURE_ENGINE_IDS: Tuple[str, ...] = tuple(
    m.model_id for m in MODEL_CATALOG if m.supports_retexture
)

CORE_PIP_PACKAGES: Tuple[str, ...] = (
    "huggingface_hub>=0.26.0",
    "safetensors>=0.4.5",
    "transformers>=4.46.0",
    "diffusers>=0.31.0",
    "accelerate>=1.0.0",
    "pillow>=10.4.0",
    "numpy>=1.26.0,<2.3.0",
    "scipy>=1.13.0",
    "trimesh>=4.5.0",
    "rembg>=2.0.59",
    "onnxruntime>=1.19.0",
    "tqdm>=4.66.0",
)

QUALITY_PRESETS: Dict[str, Dict[str, int]] = {
    "DRAFT": {
        "inference_steps": 15,
        "octree_resolution": 256,
        "target_faces": 20000,
        "texture_resolution": 1024,
    },
    "STANDARD": {
        "inference_steps": 30,
        "octree_resolution": 384,
        "target_faces": 50000,
        "texture_resolution": 2048,
    },
    "PRODUCTION": {
        "inference_steps": 50,
        "octree_resolution": 512,
        "target_faces": 150000,
        "texture_resolution": 4096,
    },
}

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tga",
    ".tif",
    ".tiff",
)


def get_generation_engine_enum_items() -> Tuple[Tuple[str, str, str], ...]:
    """Return Blender EnumProperty items for generation models."""
    items: List[Tuple[str, str, str]] = []
    for spec in MODEL_CATALOG:
        if spec.supports_refine:
            continue
        badge = f"{spec.min_vram_gb}GB+"
        if spec.supports_pbr:
            badge += " · PBR"
        elif spec.supports_multiview:
            badge += " · Multi-View"
        label = f"{spec.short_name} ({badge})"
        items.append((spec.model_id, label, spec.description))
    return tuple(items)


def get_refiner_engine_enum_items() -> Tuple[Tuple[str, str, str], ...]:
    """Return Blender EnumProperty items for geometry refiner models."""
    return tuple(
        (spec.model_id, f"{spec.short_name} ({spec.min_vram_gb}GB+)", spec.description)
        for spec in MODEL_CATALOG
        if spec.supports_refine
    )


def get_retexture_engine_enum_items() -> Tuple[Tuple[str, str, str], ...]:
    """Return Blender EnumProperty items for mesh re-texturing models."""
    return tuple(
        (spec.model_id, f"{spec.short_name} ({spec.min_vram_gb}GB+ · PBR)", spec.description)
        for spec in MODEL_CATALOG
        if spec.supports_retexture
    )


# Persistent static tuples kept alive for Blender RNA EnumProperty safety
GENERATION_ENGINE_ENUM_ITEMS: Tuple[Tuple[str, str, str], ...] = get_generation_engine_enum_items()
REFINER_ENGINE_ENUM_ITEMS: Tuple[Tuple[str, str, str], ...] = get_refiner_engine_enum_items()
RETEXTURE_ENGINE_ENUM_ITEMS: Tuple[Tuple[str, str, str], ...] = get_retexture_engine_enum_items()
