"""Scene properties, UIList items, and preset callbacks for MeshGen."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from .constants import (
    DEFAULT_COLLECTION_NAME,
    GENERATION_ENGINE_ENUM_ITEMS,
    MODEL_BY_ID,
    QUALITY_PRESETS,
    REFINER_ENGINE_ENUM_ITEMS,
    RETEXTURE_ENGINE_ENUM_ITEMS,
)


def _on_quality_preset_change(self, context) -> None:
    preset = QUALITY_PRESETS.get(self.quality_preset)
    if not preset:
        return
    self.inference_steps = preset["inference_steps"]
    self.octree_resolution = preset["octree_resolution"]
    self.target_faces = preset["target_faces"]
    self.texture_resolution = str(preset["texture_resolution"])


def _on_engine_change(self, context) -> None:
    spec = MODEL_BY_ID.get(self.engine)
    if spec is None:
        return
    if self.quality_preset == "CUSTOM":
        return
    self.inference_steps = spec.default_steps
    self.octree_resolution = spec.default_octree_res
    self.guidance_scale = spec.default_guidance
    if not spec.supports_texture and not spec.supports_pbr:
        self.generate_textures = False


def _on_front_image_path_change(self, context) -> None:
    """Auto-load preview datablock when user selects a file from disk."""
    path = bpy.path.abspath(self.front_image_path).strip()
    if not path:
        return
    try:
        img = bpy.data.images.load(path, check_existing=True)
        img.preview_ensure()
        self.front_image_datablock = img
    except Exception:
        pass


class MeshGenModelItem(PropertyGroup):
    """Cached local status entry for a downloadable 3D AI model."""

    model_id: StringProperty(name="Model ID")
    name: StringProperty(name="Name")
    short_name: StringProperty(name="Short Name")
    hf_repo_id: StringProperty(name="Hugging Face Repo")
    size_gb: FloatProperty(name="Expected Size (GB)", default=0.0)
    disk_size_gb: FloatProperty(name="On-Disk Size (GB)", default=0.0)
    min_vram_gb: IntProperty(name="Min VRAM (GB)", default=8)
    is_installed: BoolProperty(name="Installed", default=False)
    is_deps_installed: BoolProperty(name="Dependencies Installed", default=False)
    capability_tag: StringProperty(name="Capabilities", default="")


class MeshGenHistoryItem(PropertyGroup):
    """Entry for a previously generated local 3D asset."""

    name: StringProperty(name="Asset Name")
    mesh_path: StringProperty(name="Mesh Path", subtype="FILE_PATH")
    engine_name: StringProperty(name="Engine")
    timestamp: StringProperty(name="Timestamp")
    seed: IntProperty(name="Seed", default=0)
    face_count: IntProperty(name="Faces", default=0)


class MeshGenSceneSettings(PropertyGroup):
    """All MeshGen settings stored cleanly per Scene."""

    # --- Engine Selection ---
    engine: EnumProperty(
        name="Engine",
        description="Local 3D AI model used for Image-to-3D generation",
        items=GENERATION_ENGINE_ENUM_ITEMS,
        default="hunyuan3d_2_1",
        update=_on_engine_change,
    )

    # --- Input Image Source ---
    image_source: EnumProperty(
        name="Source",
        description="Choose how to supply the primary input image",
        items=(
            ("FILE", "Image File", "Select an image file from disk", "FILE_IMAGE", 0),
            ("DATABLOCK", "Blender Image", "Use an image already loaded in Blender", "IMAGE_DATA", 1),
        ),
        default="FILE",
    )

    front_image_path: StringProperty(
        name="Front Image",
        description="Primary reference image (PNG, JPG, WebP) to reconstruct into 3D",
        subtype="FILE_PATH",
        default="",
        update=_on_front_image_path_change,
    )

    front_image_datablock: PointerProperty(
        name="Image",
        description="Loaded Blender image datablock used as input",
        type=bpy.types.Image,
    )

    show_image_preview: BoolProperty(
        name="Show Preview",
        description="Display a compact thumbnail preview of the input image",
        default=True,
    )

    # --- Multi-View Inputs (for Hunyuan3D-2mv etc.) ---
    use_multiview: BoolProperty(
        name="Multi-View Input",
        description="Provide additional Back, Left, and Right views for higher geometric accuracy",
        default=False,
    )
    back_image_path: StringProperty(
        name="Back",
        description="Optional back-view reference image",
        subtype="FILE_PATH",
        default="",
    )
    left_image_path: StringProperty(
        name="Left",
        description="Optional left-side reference image",
        subtype="FILE_PATH",
        default="",
    )
    right_image_path: StringProperty(
        name="Right",
        description="Optional right-side reference image",
        subtype="FILE_PATH",
        default="",
    )

    # --- Generation Parameters ---
    quality_preset: EnumProperty(
        name="Preset",
        description="Quick quality balance between speed, VRAM, and geometric fidelity",
        items=(
            ("DRAFT", "Draft", "Fast preview mesh (~20k faces, 1K texture)"),
            ("STANDARD", "Standard", "Balanced production quality (~50k faces, 2K texture)"),
            ("PRODUCTION", "Production", "Maximum detail (~150k faces, 4K texture)"),
            ("CUSTOM", "Custom", "Manually configured parameters"),
        ),
        default="STANDARD",
        update=_on_quality_preset_change,
    )

    remove_background: BoolProperty(
        name="Remove Background",
        description="Automatically isolate the foreground subject using local U2-Net / rembg before 3D generation",
        default=True,
    )

    inference_steps: IntProperty(
        name="Steps",
        description="Number of diffusion / flow-matching denoising steps",
        default=30,
        min=1,
        max=100,
    )

    guidance_scale: FloatProperty(
        name="Guidance",
        description="Classifier-free guidance strength toward the reference image",
        default=5.5,
        min=1.0,
        max=15.0,
        step=10,
        precision=1,
    )

    octree_resolution: IntProperty(
        name="Grid Resolution",
        description="Voxel / octree extraction resolution (higher = sharper geometry, more VRAM)",
        default=384,
        min=128,
        max=1024,
        step=64,
    )

    target_faces: IntProperty(
        name="Target Faces",
        description="Target triangle/face budget after mesh extraction (0 keeps raw density)",
        default=50000,
        min=0,
        max=1000000,
        step=5000,
    )

    randomize_seed: BoolProperty(
        name="Random Seed",
        description="Generate a new random seed on every run",
        default=True,
    )

    seed: IntProperty(
        name="Seed",
        description="Deterministic random seed for repeatable 3D generation",
        default=42,
        min=0,
        max=2147483647,
    )

    # --- Texture & PBR Settings ---
    generate_textures: BoolProperty(
        name="Generate PBR Textures",
        description="Run texture synthesis to bake Base Color, Roughness, Metallic, and Normal maps",
        default=True,
    )

    texture_resolution: EnumProperty(
        name="Texture Size",
        description="Baked texture map resolution",
        items=(
            ("512", "512 px", "Fast preview textures"),
            ("1024", "1K (1024 px)", "Lightweight game-ready textures"),
            ("2048", "2K (2048 px)", "Standard studio textures"),
            ("4096", "4K (4096 px)", "High-resolution hero asset textures"),
        ),
        default="2048",
    )

    # --- Post-Processing & Scene Import ---
    auto_center: BoolProperty(
        name="Center & Ground",
        description="Center generated mesh horizontally at origin and rest bottom on Z = 0",
        default=True,
    )

    normalize_scale: BoolProperty(
        name="Normalize Scale",
        description="Scale imported asset so its largest dimension matches Target Size",
        default=True,
    )

    target_size_m: FloatProperty(
        name="Target Size",
        description="Maximum bounding-box dimension in meters after import",
        default=1.0,
        min=0.05,
        max=100.0,
        unit="LENGTH",
    )

    shade_smooth: BoolProperty(
        name="Shade Smooth",
        description="Apply smooth shading to the imported mesh",
        default=True,
    )

    apply_blender_decimate: BoolProperty(
        name="Blender Decimate",
        description="Optionally add a non-destructive Decimate modifier if the mesh exceeds Target Faces",
        default=False,
    )

    apply_quad_remesh: BoolProperty(
        name="Voxel Remesh",
        description="Apply a clean Voxel Remesh pass after import (untoggles texture preservation)",
        default=False,
    )

    remesh_voxel_size: FloatProperty(
        name="Voxel Size",
        description="Voxel size used when Voxel Remesh is enabled",
        default=0.01,
        min=0.001,
        max=0.25,
        unit="LENGTH",
    )

    import_collection: StringProperty(
        name="Collection",
        description="Target Blender Collection for generated 3D assets",
        default=DEFAULT_COLLECTION_NAME,
    )

    # --- Refine & Re-Texture Active Mesh ---
    refiner_engine: EnumProperty(
        name="Detail Engine",
        description="Local model used to refine geometric detail on the selected mesh",
        items=REFINER_ENGINE_ENUM_ITEMS,
        default="ultrashape_1",
    )

    retexture_engine: EnumProperty(
        name="Texture Engine",
        description="Local model used to synthesize PBR textures onto the selected mesh",
        items=RETEXTURE_ENGINE_ENUM_ITEMS,
        default="hunyuan3d_2_1",
    )

    refine_strength: FloatProperty(
        name="Detail Strength",
        description="Strength of geometric refinement relative to the existing mesh",
        default=0.65,
        min=0.1,
        max=1.0,
        subtype="FACTOR",
    )

    retexture_keep_uvs: BoolProperty(
        name="Preserve Existing UVs",
        description="Keep the mesh's existing UV map when re-texturing instead of auto-unwrapping",
        default=True,
    )

    # --- Live Asynchronous Job State (Read-Only UI Mirror) ---
    is_busy: BoolProperty(name="Busy", default=False)
    active_job_kind: StringProperty(name="Job Kind", default="")
    active_job_label: StringProperty(name="Job Label", default="")
    progress: FloatProperty(
        name="Progress",
        default=0.0,
        min=0.0,
        max=100.0,
        subtype="PERCENTAGE",
    )
    status_message: StringProperty(name="Status", default="Idle")
    last_error: StringProperty(name="Last Error", default="")

    # --- Collections for UILists ---
    models: CollectionProperty(type=MeshGenModelItem)
    active_model_index: IntProperty(name="Selected Model", default=0)

    history: CollectionProperty(type=MeshGenHistoryItem)
    active_history_index: IntProperty(name="Selected History", default=0)
