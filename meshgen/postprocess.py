"""Mesh import, scene organization, normalization, and export helpers for Blender 4.2 - 5.2+."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import bpy
from mathutils import Vector

from .constants import DEFAULT_COLLECTION_NAME


def _get_or_create_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    col_name = (name or DEFAULT_COLLECTION_NAME).strip() or DEFAULT_COLLECTION_NAME
    collection = bpy.data.collections.get(col_name)
    if collection is None:
        collection = bpy.data.collections.new(col_name)
        scene.collection.children.link(collection)
    elif collection.name not in scene.collection.children:
        # Ensure it's linked somewhere inside this scene
        linked_names = {c.name for c in scene.collection.children_recursive}
        if collection.name not in linked_names:
            scene.collection.children.link(collection)
    return collection


def _move_to_collection(obj: bpy.types.Object, target_col: bpy.types.Collection) -> None:
    if target_col not in obj.users_collection:
        target_col.objects.link(obj)
    for col in list(obj.users_collection):
        if col != target_col:
            col.objects.unlink(obj)


def _world_bounds(objects: List[bpy.types.Object]) -> Optional[Tuple[Vector, Vector]]:
    mesh_objs = [o for o in objects if o.type == "MESH" and o.data is not None]
    if not mesh_objs:
        return None
    min_co = Vector((float("inf"), float("inf"), float("inf")))
    max_co = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in mesh_objs:
        for corner in obj.bound_box:
            world_pt = obj.matrix_world @ Vector(corner)
            min_co.x = min(min_co.x, world_pt.x)
            min_co.y = min(min_co.y, world_pt.y)
            min_co.z = min(min_co.z, world_pt.z)
            max_co.x = max(max_co.x, world_pt.x)
            max_co.y = max(max_co.y, world_pt.y)
            max_co.z = max(max_co.z, world_pt.z)
    if min_co.x == float("inf"):
        return None
    return min_co, max_co


def _set_smooth_shading(mesh_obj: bpy.types.Object, smooth: bool) -> None:
    mesh = mesh_obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
    mesh.update()


def import_generated_mesh(
    context: bpy.types.Context,
    mesh_path: str,
    *,
    asset_name: Optional[str] = None,
    auto_center: bool = True,
    normalize_scale: bool = True,
    target_size_m: float = 1.0,
    shade_smooth: bool = True,
    apply_blender_decimate: bool = False,
    target_faces: int = 50000,
    apply_quad_remesh: bool = False,
    remesh_voxel_size: float = 0.01,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Tuple[List[bpy.types.Object], int]:
    """Import a generated 3D asset into Blender and apply clean studio post-processing."""
    if not mesh_path or not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"Generated mesh file not found: {mesh_path}")

    scene = context.scene
    ext = Path(mesh_path).suffix.lower()

    before_objs = set(bpy.data.objects)

    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=mesh_path)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=mesh_path)
        else:
            bpy.ops.import_scene.obj(filepath=mesh_path)
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=mesh_path)
        else:
            raise RuntimeError("PLY importer is not available in this Blender build.")
    else:
        raise ValueError(f"Unsupported mesh format: {ext}")

    imported = [o for o in bpy.data.objects if o not in before_objs]
    if not imported:
        raise RuntimeError("Mesh import completed but no objects were created.")

    target_col = _get_or_create_collection(scene, collection_name)
    for obj in imported:
        _move_to_collection(obj, target_col)

    mesh_objs = [o for o in imported if o.type == "MESH"]
    roots = [o for o in imported if o.parent is None]

    # Rename cleanly
    base_name = asset_name or Path(mesh_path).stem
    if len(mesh_objs) == 1:
        mesh_objs[0].name = base_name
        if mesh_objs[0].data is not None:
            mesh_objs[0].data.name = f"{base_name}_Mesh"
    elif roots:
        roots[0].name = base_name

    # Force depsgraph update so matrix_world and bound_box are accurate
    context.view_layer.update()

    # Normalize Scale
    bounds = _world_bounds(mesh_objs)
    if normalize_scale and bounds is not None and target_size_m > 0:
        min_co, max_co = bounds
        dims = max_co - min_co
        max_dim = max(dims.x, dims.y, dims.z)
        if max_dim > 1e-6:
            scale_factor = target_size_m / max_dim
            for root in roots:
                root.scale = root.scale * scale_factor
            context.view_layer.update()
            bounds = _world_bounds(mesh_objs)

    # Center horizontally at X=0, Y=0 and rest cleanly on floor Z=0
    if auto_center and bounds is not None:
        min_co, max_co = bounds
        center_x = (min_co.x + max_co.x) * 0.5
        center_y = (min_co.y + max_co.y) * 0.5
        offset = Vector((-center_x, -center_y, -min_co.z))
        for root in roots:
            root.location = root.location + offset
        context.view_layer.update()

    # Shading & Optional Modifiers
    total_faces = 0
    for obj in mesh_objs:
        _set_smooth_shading(obj, shade_smooth)
        poly_count = len(obj.data.polygons)
        total_faces += poly_count

        if apply_quad_remesh and remesh_voxel_size > 0:
            remesh_mod = obj.modifiers.new(name="MeshGen_Remesh", type="REMESH")
            remesh_mod.mode = "VOXEL"
            remesh_mod.voxel_size = remesh_voxel_size
            remesh_mod.use_smooth_shade = shade_smooth

        if apply_blender_decimate and target_faces > 0 and poly_count > target_faces:
            ratio = max(0.02, min(1.0, float(target_faces) / float(poly_count)))
            dec_mod = obj.modifiers.new(name="MeshGen_Decimate", type="DECIMATE")
            dec_mod.decimate_type = "COLLAPSE"
            dec_mod.ratio = ratio

    # Select imported objects cleanly
    for obj in list(context.selected_objects):
        obj.select_set(False)
    for obj in imported:
        obj.select_set(True)
    if mesh_objs:
        context.view_layer.objects.active = mesh_objs[0]
    elif roots:
        context.view_layer.objects.active = roots[0]

    return imported, total_faces


def export_active_mesh_for_worker(context: bpy.types.Context, export_path: Path) -> Path:
    """Export the active selected mesh object as a clean GLB for local refine / re-texture."""
    obj = context.active_object
    if obj is None or obj.type != "MESH":
        raise RuntimeError("Select a Mesh object in the 3D Viewport first.")

    export_path.parent.mkdir(parents=True, exist_ok=True)
    prev_selected = list(context.selected_objects)
    prev_active = context.active_object

    try:
        for o in prev_selected:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        bpy.ops.export_scene.gltf(
            filepath=str(export_path),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_texcoords=True,
            export_normals=True,
            export_materials="NONE",
        )
    finally:
        for o in list(context.selected_objects):
            o.select_set(False)
        for o in prev_selected:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

    if not export_path.is_file():
        raise RuntimeError("Failed to export selected mesh for processing.")
    return export_path
