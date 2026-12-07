"""Unified local inference worker executed inside MeshGen's isolated Python venv."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from engines import get_adapter  # noqa: E402
from engines.base import EngineContext, preprocess_input_image, resolve_device_and_dtype  # noqa: E402
from protocol import emit_error, emit_progress, emit_result  # noqa: E402


def run_job(job_data: dict) -> None:
    mode = job_data.get("mode", "generate")  # generate | refine | retexture
    engine_family = job_data["engine_family"]
    model_id = job_data["model_id"]
    model_dir = Path(job_data["model_dir"])
    output_mesh_path = Path(job_data["output_mesh_path"])
    output_mesh_path.parent.mkdir(parents=True, exist_ok=True)

    emit_progress(3.0, "Initializing local compute device...")
    device, torch_dtype = resolve_device_and_dtype(
        preferred_device=job_data.get("compute_device", "AUTO"),
        use_fp16=bool(job_data.get("use_fp16", True)),
    )

    emit_progress(8.0, "Preparing input image(s)...")
    remove_bg = bool(job_data.get("remove_background", True))
    front_path = Path(job_data["front_image_path"])
    if not front_path.is_file():
        raise FileNotFoundError(f"Input image not found: {front_path}")

    front_image = preprocess_input_image(front_path, remove_bg=remove_bg)

    extra_views = {}
    for view_key in ("back", "left", "right"):
        raw_path = job_data.get(f"{view_key}_image_path") or ""
        if raw_path and Path(raw_path).is_file():
            extra_views[view_key] = preprocess_input_image(Path(raw_path), remove_bg=remove_bg)

    ctx = EngineContext(
        mode=mode,
        model_id=model_id,
        hf_repo_id=job_data.get("hf_repo_id", ""),
        model_dir=model_dir,
        output_mesh_path=output_mesh_path,
        front_image=front_image,
        extra_views=extra_views,
        input_mesh_path=Path(job_data["input_mesh_path"]) if job_data.get("input_mesh_path") else None,
        device=device,
        torch_dtype=torch_dtype,
        low_vram=bool(job_data.get("low_vram", True)),
        seed=int(job_data.get("seed", 42)),
        inference_steps=int(job_data.get("inference_steps", 30)),
        guidance_scale=float(job_data.get("guidance_scale", 5.5)),
        octree_resolution=int(job_data.get("octree_resolution", 384)),
        target_faces=int(job_data.get("target_faces", 50000)),
        generate_textures=bool(job_data.get("generate_textures", True)),
        texture_resolution=int(job_data.get("texture_resolution", 2048)),
        refine_strength=float(job_data.get("refine_strength", 0.65)),
        keep_uvs=bool(job_data.get("keep_uvs", True)),
    )

    adapter = get_adapter(engine_family)
    if mode == "generate":
        stats = adapter.generate(ctx)
    elif mode == "refine":
        stats = adapter.refine(ctx)
    elif mode == "retexture":
        stats = adapter.retexture(ctx)
    else:
        raise ValueError(f"Unsupported inference mode: {mode}")

    if not output_mesh_path.is_file():
        raise RuntimeError(f"Engine finished without writing output mesh to {output_mesh_path}")

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    emit_progress(100.0, "Asset ready — importing into Blender...")
    emit_result(
        mesh_path=str(output_mesh_path),
        model_id=model_id,
        seed=ctx.seed,
        face_count=int(stats.get("face_count", 0)),
        vertex_count=int(stats.get("vertex_count", 0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="MeshGen local 3D inference worker")
    parser.add_argument("--job-json", required=True, help="Path to JSON job configuration file")
    args = parser.parse_args()

    try:
        job_path = Path(args.job_json)
        job_data = json.loads(job_path.read_text(encoding="utf-8"))
        run_job(job_data)
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
