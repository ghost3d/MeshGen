"""Download local 3D AI model weights from Hugging Face Hub with live Blender progress."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from protocol import emit_error, emit_progress, emit_result  # noqa: E402


def _build_tqdm_class(repo_id: str):
    """Create a tqdm-compatible progress reporter that emits MESHGEN_EVENT JSON lines."""
    from tqdm.auto import tqdm as base_tqdm

    class MeshGenTqdm(base_tqdm):
        _last_emit = 0.0

        def display(self, msg=None, pos=None):
            now = time.monotonic()
            if now - self._last_emit < 0.25 and self.n < (self.total or 1):
                return
            self._last_emit = now
            desc = (self.desc or repo_id).strip()
            if self.total and self.total > 0:
                pct = min(98.0, max(2.0, (float(self.n) / float(self.total)) * 96.0 + 2.0))
                if self.unit == "B" or self.total > 10_000_000:
                    done_mb = self.n / (1024 * 1024)
                    tot_mb = self.total / (1024 * 1024)
                    emit_progress(pct, f"Downloading {desc} ({done_mb:.0f} / {tot_mb:.0f} MB)")
                else:
                    emit_progress(pct, f"Fetching {desc} ({int(self.n)}/{int(self.total)})")
            else:
                emit_progress(15.0, f"Downloading {desc}...")

    return MeshGenTqdm


def download_model(model_id: str, repo_id: str, target_dir: Path, hf_token: str) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed in the local runtime. Run Install Local Runtime first."
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token.strip() or os.environ.get("HF_TOKEN") or None

    emit_progress(2.0, f"Connecting to Hugging Face ({repo_id})...")
    tqdm_cls = _build_tqdm_class(repo_id)

    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        token=token,
        tqdm_class=tqdm_cls,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
    )

    marker = target_dir / ".meshgen_complete.json"
    marker.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "hf_repo_id": repo_id,
                "local_dir": str(local_path),
                "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    emit_progress(100.0, f"Downloaded {model_id}")
    emit_result(model_id=model_id, local_dir=str(target_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description="MeshGen Hugging Face model downloader")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--hf-token", default="")
    args = parser.parse_args()

    try:
        download_model(args.model_id, args.repo_id, Path(args.target_dir), args.hf_token)
        return 0
    except Exception as exc:
        emit_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
