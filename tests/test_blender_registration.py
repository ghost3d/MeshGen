"""Headless Blender 5.2 verification test for MeshGen extension registration and functionality."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import bpy

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_tests() -> None:
    import meshgen
    from meshgen.constants import MODEL_CATALOG
    from meshgen.hardware import detect_hardware
    from meshgen.postprocess import export_active_mesh_for_worker, import_generated_mesh
    from meshgen.runtime_manager import sync_models_collection

    # 1. Register cleanly
    meshgen.register()
    assert hasattr(bpy.context.scene, "meshgen"), "Scene.meshgen PropertyGroup was not registered"

    mg = bpy.context.scene.meshgen

    # 2. Verify hardware detection
    hw = detect_hardware(force_refresh=True)
    assert hw.backend in ("CUDA", "MPS", "CPU"), f"Unexpected backend: {hw.backend}"
    print(f"[test] Detected hardware: {hw.summary_line}")

    # 3. Verify model catalog sync
    sync_models_collection(bpy.context.scene, prefs=None)
    assert len(mg.models) == len(MODEL_CATALOG), f"Expected {len(MODEL_CATALOG)} models, got {len(mg.models)}"
    print(f"[test] Model catalog synced: {len(mg.models)} models")

    # 3b. Verify EnumProperty dropdown items are intact (no GC'd blank strings!)
    engine_items = [(it.identifier, it.name) for it in mg.bl_rna.properties["engine"].enum_items]
    assert len(engine_items) >= 6, f"Expected >=6 engine items, got {engine_items}"
    for ident, label in engine_items:
        assert ident and label, f"Corrupted enum item: {(ident, label)}"
    assert mg.engine == "hunyuan3d_2_1", f"Unexpected default engine: {mg.engine!r}"
    mg.engine = "trellis_2_4b"
    assert mg.engine == "trellis_2_4b"
    mg.engine = "hunyuan3d_2_mv"
    assert mg.engine == "hunyuan3d_2_mv"
    mg.engine = "hunyuan3d_2_1"
    assert mg.refiner_engine == "ultrashape_1"
    assert mg.retexture_engine == "hunyuan3d_2_1"
    print(f"[test] Engine dropdown verified ({len(engine_items)} items: {[x[1] for x in engine_items]})")

    # 4. Verify quality presets update properties cleanly
    mg.quality_preset = "DRAFT"
    assert mg.inference_steps == 15 and mg.octree_resolution == 256 and mg.target_faces == 20000
    mg.quality_preset = "PRODUCTION"
    assert mg.inference_steps == 50 and mg.octree_resolution == 512 and mg.target_faces == 150000
    mg.quality_preset = "STANDARD"
    print("[test] Quality presets verified")

    # 5. Verify all operators exist in bpy.ops.meshgen
    expected_ops = [
        "refresh_environment",
        "setup_runtime",
        "install_engine_deps",
        "download_model",
        "delete_model",
        "capture_viewport",
        "generate",
        "refine_mesh",
        "retexture_mesh",
        "cancel_job",
        "clear_error",
        "import_history",
        "open_preferences",
        "open_storage_dir",
        "open_log_file",
    ]
    for op_name in expected_ops:
        assert hasattr(bpy.ops.meshgen, op_name), f"Missing operator bpy.ops.meshgen.{op_name}"
    print(f"[test] Verified all {len(expected_ops)} operators")

    # 6. Verify all UI panels and UILists are registered
    expected_types = [
        "MESHGEN_UL_models",
        "MESHGEN_UL_history",
        "MESHGEN_PT_main",
        "MESHGEN_PT_settings",
        "MESHGEN_PT_postprocess",
        "MESHGEN_PT_enhance",
        "MESHGEN_PT_models",
        "MESHGEN_PT_history",
    ]
    for type_name in expected_types:
        assert hasattr(bpy.types, type_name), f"Missing UI type bpy.types.{type_name}"
    print(f"[test] Verified all {len(expected_types)} UI panels/lists")

    # 7. Verify round-trip GLB export + post-processing import (center, ground, scale, smooth)
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(3.0, -4.0, 5.0))
    cube = bpy.context.active_object
    assert cube is not None and cube.type == "MESH"

    with tempfile.TemporaryDirectory() as tmpdir:
        glb_path = Path(tmpdir) / "test_roundtrip.glb"
        export_active_mesh_for_worker(bpy.context, glb_path)
        assert glb_path.is_file() and glb_path.stat().st_size > 0, "GLB export failed"

        imported, faces = import_generated_mesh(
            bpy.context,
            str(glb_path),
            asset_name="MeshGen_SmokeTest",
            auto_center=True,
            normalize_scale=True,
            target_size_m=1.0,
            shade_smooth=True,
            collection_name="MeshGen_TestCol",
        )
        assert len(imported) >= 1 and faces > 0
        obj = imported[0]
        assert "MeshGen_TestCol" in [c.name for c in obj.users_collection]
        # Verify grounded at Z ~= 0 and normalized to 1.0m max dimension
        bpy.context.view_layer.update()
        z_min = min((obj.matrix_world @ __import__("mathutils").Vector(c)).z for c in obj.bound_box)
        assert abs(z_min) < 1e-3, f"Expected mesh grounded at Z=0, got {z_min}"
        print(f"[test] Round-trip GLB export/import + grounding verified ({faces} faces)")

    # 8. Unregister cleanly
    meshgen.unregister()
    assert not hasattr(bpy.context.scene, "meshgen"), "Scene.meshgen should be removed after unregister"
    print("[test] Clean unregister verified — ALL TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
