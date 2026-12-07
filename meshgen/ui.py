"""Clean, native-style Blender N-Panel UI for MeshGen (Blender 4.2 - 5.2+)."""

from __future__ import annotations

import bpy
from bpy.types import Panel, UIList

from .constants import MODEL_BY_ID
from .hardware import detect_hardware
from .preferences import get_preferences
from .runtime_manager import get_runtime_status, is_model_installed


class MESHGEN_UL_models(UIList):
    """Compact native list of locally downloadable 3D AI models."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            status_icon = "CHECKMARK" if item.is_installed else "IMPORT"
            row.label(text=item.short_name, icon=status_icon)

            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            size_text = f"{item.disk_size_gb:.1f} GB" if item.is_installed and item.disk_size_gb > 0 else f"~{item.size_gb:.1f} GB"
            sub.label(text=f"{item.min_vram_gb}GB+ · {size_text}")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.short_name, icon="MESH_CUBE")


class MESHGEN_UL_history(UIList):
    """Compact list of recently generated local 3D assets."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=item.name, icon="OUTLINER_OB_MESH")
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            faces_str = f"{item.face_count:,}f" if item.face_count > 0 else ""
            sub.label(text=f"{item.engine_name} {faces_str}".strip())
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name, icon="OUTLINER_OB_MESH")


class _MeshGenPanelBase(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MeshGen"


class MESHGEN_PT_main(_MeshGenPanelBase):
    """Primary Image-to-3D workspace panel."""

    bl_idname = "MESHGEN_PT_main"
    bl_label = "MeshGen"

    def draw_header(self, context: bpy.types.Context) -> None:
        self.layout.label(text="", icon="MESH_ICOSPHERE")

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        mg = context.scene.meshgen
        prefs = get_preferences(context)
        rt = get_runtime_status(prefs)
        hw = detect_hardware()
        spec = MODEL_BY_ID.get(mg.engine)
        model_ready = is_model_installed(prefs, mg.engine) if prefs else False

        # --- Engine Selector Row (Compact Native Toolbar) ---
        row = layout.row(align=True)
        row.prop(mg, "engine", text="")
        if model_ready:
            row.label(text="", icon="CHECKMARK")
        else:
            op = row.operator("meshgen.download_model", text="", icon="IMPORT")
            op.model_id = mg.engine
        row.operator("meshgen.open_preferences", text="", icon="PREFERENCES")

        # --- Contextual Setup / VRAM Notice (Unobtrusive) ---
        if not rt.is_ready:
            box = layout.box()
            col = box.column(align=True)
            col.label(text="Local ML runtime not installed", icon="INFO")
            col.operator("meshgen.setup_runtime", text="Install Local Runtime", icon="IMPORT")
        elif spec is not None and not model_ready:
            row = layout.row(align=True)
            row.label(text=f"Weights not downloaded (~{spec.size_gb:.1f} GB)", icon="INFO")
            op = row.operator("meshgen.download_model", text="Download", icon="IMPORT")
            op.model_id = spec.model_id
        elif spec is not None and hw.backend == "CUDA" and hw.vram_gb > 0 and hw.vram_gb < spec.min_vram_gb:
            row = layout.row()
            row.label(
                text=f"Needs ~{spec.min_vram_gb} GB VRAM (detected {hw.vram_gb:.1f} GB)",
                icon="ERROR",
            )

        # --- Input Image Section ---
        layout.separator(factor=0.35)
        src_row = layout.row(align=True)
        src_row.prop(mg, "image_source", expand=True)
        src_row.operator("meshgen.capture_viewport", text="", icon="RENDER_STILL")
        src_row.prop(mg, "show_image_preview", text="", icon="HIDE_OFF" if mg.show_image_preview else "HIDE_ON")

        if mg.image_source == "FILE":
            layout.prop(mg, "front_image_path", text="")
        else:
            layout.template_ID(mg, "front_image_datablock", open="image.open")

        # Compact inline thumbnail preview (cleanly bounded)
        preview_img = mg.front_image_datablock
        if mg.show_image_preview and preview_img is not None:
            preview = preview_img.preview
            if preview is not None and preview.icon_id:
                box = layout.box()
                box.template_icon(icon_value=preview.icon_id, scale=5.0)

        # Optional Multi-View Inputs (only when engine supports multi-view)
        if spec is not None and spec.supports_multiview:
            col = layout.column(align=True)
            col.prop(mg, "use_multiview")
            if mg.use_multiview:
                sub = col.column(align=True)
                sub.use_property_split = True
                sub.use_property_decorate = False
                sub.prop(mg, "back_image_path")
                sub.prop(mg, "left_image_path")
                sub.prop(mg, "right_image_path")

        # --- Primary Action & Live Progress ---
        layout.separator(factor=0.5)
        if mg.is_busy:
            box = layout.box()
            col = box.column(align=True)
            top = col.row(align=True)
            top.label(text=mg.active_job_label or "Processing...", icon="SORTTIME")
            top.operator("meshgen.cancel_job", text="", icon="X")
            col.prop(mg, "progress", text=mg.status_message or "Working...", slider=True)
        else:
            row = layout.row(align=True)
            row.scale_y = 1.25  # Subtle native primary-action emphasis (no oversized buttons)
            row.enabled = rt.is_ready and model_ready
            row.operator("meshgen.generate", text="Generate 3D Mesh", icon="MESH_CUBE")

        # --- Inline Error Banner (Dismissible) ---
        if mg.last_error:
            err_box = layout.box()
            err_row = err_box.row(align=True)
            err_row.alert = True
            err_row.label(text=mg.last_error[:68], icon="ERROR")
            err_row.operator("meshgen.open_log_file", text="", icon="TEXT")
            err_row.operator("meshgen.clear_error", text="", icon="X")


class MESHGEN_PT_settings(_MeshGenPanelBase):
    """Geometry, sampling, seed, and PBR texture controls."""

    bl_idname = "MESHGEN_PT_settings"
    bl_parent_id = "MESHGEN_PT_main"
    bl_label = "Generation Settings"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        mg = context.scene.meshgen
        spec = MODEL_BY_ID.get(mg.engine)

        col = layout.column(align=True)
        col.prop(mg, "quality_preset")
        col.prop(mg, "remove_background")

        layout.separator(factor=0.3)
        col = layout.column(align=True)
        col.prop(mg, "inference_steps")
        col.prop(mg, "guidance_scale")
        col.prop(mg, "octree_resolution")
        col.prop(mg, "target_faces")

        seed_row = layout.row(align=True)
        seed_col = seed_row.column(align=True)
        seed_col.enabled = not mg.randomize_seed
        seed_col.prop(mg, "seed")
        seed_row.prop(mg, "randomize_seed", text="", icon="FILE_REFRESH")

        layout.separator(factor=0.3)
        tex_supported = bool(spec and (spec.supports_texture or spec.supports_pbr))
        tex_col = layout.column(align=True)
        tex_col.enabled = tex_supported
        tex_col.prop(mg, "generate_textures")
        sub = tex_col.column(align=True)
        sub.enabled = mg.generate_textures and tex_supported
        sub.prop(mg, "texture_resolution")


class MESHGEN_PT_postprocess(_MeshGenPanelBase):
    """Scene import, grounding, scale normalization, and remesh options."""

    bl_idname = "MESHGEN_PT_postprocess"
    bl_parent_id = "MESHGEN_PT_main"
    bl_label = "Import & Post-Process"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        mg = context.scene.meshgen

        col = layout.column(align=True)
        col.prop(mg, "auto_center")
        col.prop(mg, "normalize_scale")
        sub = col.column(align=True)
        sub.enabled = mg.normalize_scale
        sub.prop(mg, "target_size_m")

        layout.separator(factor=0.3)
        col = layout.column(align=True)
        col.prop(mg, "shade_smooth")
        col.prop(mg, "apply_blender_decimate")
        col.prop(mg, "apply_quad_remesh")
        remesh_sub = col.column(align=True)
        remesh_sub.enabled = mg.apply_quad_remesh
        remesh_sub.prop(mg, "remesh_voxel_size")

        layout.separator(factor=0.3)
        layout.prop(mg, "import_collection")


class MESHGEN_PT_enhance(_MeshGenPanelBase):
    """Refine geometry detail or synthesize PBR textures on the active selected Blender mesh."""

    bl_idname = "MESHGEN_PT_enhance"
    bl_parent_id = "MESHGEN_PT_main"
    bl_label = "Refine & Re-Texture"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        mg = context.scene.meshgen
        obj = context.active_object

        info_row = layout.row()
        if obj is not None and obj.type == "MESH":
            faces = len(obj.data.polygons) if obj.data else 0
            info_row.label(text=f"Target: {obj.name} ({faces:,} faces)", icon="OUTLINER_OB_MESH")
        else:
            info_row.label(text="Select a mesh in the 3D Viewport", icon="INFO")

        # Detail Refinement (UltraShape 1.0)
        box = layout.box()
        col = box.column(align=True)
        col.prop(mg, "refiner_engine")
        col.prop(mg, "refine_strength", slider=True)
        col.separator(factor=0.3)
        col.operator("meshgen.refine_mesh", text="Refine Selected Mesh", icon="MOD_MULTIRES")

        # PBR Re-Texturing (Hunyuan3D 2.1)
        box = layout.box()
        col = box.column(align=True)
        col.prop(mg, "retexture_engine")
        col.prop(mg, "retexture_keep_uvs")
        col.separator(factor=0.3)
        col.operator("meshgen.retexture_mesh", text="Re-Texture Selected Mesh", icon="SHADING_TEXTURE")


class MESHGEN_PT_models(_MeshGenPanelBase):
    """Local model weights downloader and isolated Python runtime status."""

    bl_idname = "MESHGEN_PT_models"
    bl_parent_id = "MESHGEN_PT_main"
    bl_label = "Local Models & Runtime"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        mg = context.scene.meshgen
        prefs = get_preferences(context)
        rt = get_runtime_status(prefs)
        hw = detect_hardware()

        # Compact Runtime & Hardware Header
        box = layout.box()
        col = box.column(align=True)
        row = col.row(align=True)
        row.label(text=hw.summary_line, icon="SYSTEM")
        row.operator("meshgen.refresh_environment", text="", icon="FILE_REFRESH")

        row2 = col.row(align=True)
        row2.label(text=f"Runtime: {rt.status_label}", icon="CHECKMARK" if rt.is_ready else "INFO")
        if not rt.is_ready:
            row2.operator("meshgen.setup_runtime", text="Install", icon="IMPORT")

        # Model Catalog UIList
        layout.template_list(
            "MESHGEN_UL_models",
            "",
            mg,
            "models",
            mg,
            "active_model_index",
            rows=5,
        )

        # Selected Model Details & Actions
        if 0 <= mg.active_model_index < len(mg.models):
            item = mg.models[mg.active_model_index]
            spec = MODEL_BY_ID.get(item.model_id)

            act_row = layout.row(align=True)
            act_row.enabled = not mg.is_busy
            dl_op = act_row.operator(
                "meshgen.download_model",
                text="Verify / Update" if item.is_installed else "Download Weights",
                icon="IMPORT",
            )
            dl_op.model_id = item.model_id

            dep_op = act_row.operator(
                "meshgen.install_engine_deps",
                text="Update Deps" if item.is_deps_installed else "Install Deps",
                icon="CHECKMARK" if item.is_deps_installed else "PACKAGE",
            )
            dep_op.model_id = item.model_id

            del_sub = act_row.row(align=True)
            del_sub.enabled = item.is_installed and not mg.is_busy
            del_op = del_sub.operator("meshgen.delete_model", text="", icon="TRASH")
            del_op.model_id = item.model_id

            if spec is not None:
                info = layout.column(align=True)
                info.scale_y = 0.85
                info.label(text=f"{spec.hf_repo_id} · {item.capability_tag}")
                info.label(text=f"License: {spec.license_name} · Rec. VRAM: {spec.recommended_vram_gb} GB")

        footer = layout.row(align=True)
        op_dir = footer.operator("meshgen.open_storage_dir", text="Models Folder", icon="FOLDER_REDIRECT")
        op_dir.subfolder = "models"
        footer.operator("meshgen.open_log_file", text="View Log", icon="TEXT")


class MESHGEN_PT_history(_MeshGenPanelBase):
    """Recently generated local 3D assets."""

    bl_idname = "MESHGEN_PT_history"
    bl_parent_id = "MESHGEN_PT_main"
    bl_label = "Recent Assets"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        mg = context.scene.meshgen

        if len(mg.history) == 0:
            layout.label(text="No generated assets yet.", icon="INFO")
            return

        layout.template_list(
            "MESHGEN_UL_history",
            "",
            mg,
            "history",
            mg,
            "active_history_index",
            rows=4,
        )

        row = layout.row(align=True)
        row.operator("meshgen.import_history", text="Import Selected", icon="IMPORT")
        op_dir = row.operator("meshgen.open_storage_dir", text="", icon="FOLDER_REDIRECT")
        op_dir.subfolder = "outputs"


UI_CLASSES = (
    MESHGEN_UL_models,
    MESHGEN_UL_history,
    MESHGEN_PT_main,
    MESHGEN_PT_settings,
    MESHGEN_PT_postprocess,
    MESHGEN_PT_enhance,
    MESHGEN_PT_models,
    MESHGEN_PT_history,
)
