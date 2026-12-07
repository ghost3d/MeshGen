"""MeshGen — Local AI Image-to-3D Extension for Blender 4.2 - 5.2+."""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent
from bpy.props import PointerProperty

from .job_manager import JOB_MANAGER
from .operators import OPERATOR_CLASSES
from .preferences import MeshGenPreferences, get_preferences
from .properties import MeshGenHistoryItem, MeshGenModelItem, MeshGenSceneSettings
from .runtime_manager import sync_history_collection, sync_models_collection
from .ui import UI_CLASSES

# Backward-compatibility metadata (Blender 4.2+ uses blender_manifest.toml)
bl_info = {
    "name": "MeshGen — Local AI Image-to-3D",
    "author": "Michael Kirylo",
    "version": (1, 0, 10),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > MeshGen",
    "description": "Generate PBR 3D meshes locally inside Blender using Hunyuan3D, TRELLIS.2, TripoSG, TripoSR, and UltraShape.",
    "category": "3D View",
}

_CLASSES = (
    MeshGenModelItem,
    MeshGenHistoryItem,
    MeshGenSceneSettings,
    MeshGenPreferences,
    *OPERATOR_CLASSES,
    *UI_CLASSES,
)


def _initial_sync_timer() -> None:
    """Populate model catalog and recent history cleanly once Blender context is ready."""
    scene = getattr(bpy.context, "scene", None)
    if scene is not None and hasattr(scene, "meshgen"):
        prefs = get_preferences(bpy.context)
        sync_models_collection(scene, prefs)
        sync_history_collection(scene, prefs)
    return None


@persistent
def _on_load_post(_dummy) -> None:
    scene = getattr(bpy.context, "scene", None)
    if scene is not None and hasattr(scene, "meshgen"):
        prefs = get_preferences(bpy.context)
        sync_models_collection(scene, prefs)
        sync_history_collection(scene, prefs)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.meshgen = PointerProperty(type=MeshGenSceneSettings)

    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)

    bpy.app.timers.register(_initial_sync_timer, first_interval=0.25)


def unregister() -> None:
    JOB_MANAGER.shutdown()

    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)

    if hasattr(bpy.types.Scene, "meshgen"):
        del bpy.types.Scene.meshgen

    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
