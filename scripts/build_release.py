"""Build and validate a Blender 4.2 - 5.2+ / Superhive Market release zip for MeshGen."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT_DIR / "meshgen"
DIST_DIR = ROOT_DIR / "dist"
def _read_manifest_version() -> str:
    text = (EXT_DIR / "blender_manifest.toml").read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("version") and "=" in line:
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "1.0.0"


OUTPUT_ZIP = DIST_DIR / f"meshgen-{_read_manifest_version()}.zip"

EXCLUDE_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".log"}
EXCLUDE_NAMES = {".DS_Store", "Thumbs.db"}


def find_blender_executable() -> str | None:
    """Locate Blender 4.2+ / 5.x executable on Windows, macOS, or Linux."""
    env_blender = os.environ.get("BLENDER_EXECUTABLE")
    if env_blender and os.path.isfile(env_blender):
        return env_blender

    which_blender = shutil.which("blender")
    if which_blender:
        return which_blender

    if os.name == "nt":
        bf_root = Path(r"C:\Program Files\Blender Foundation")
        if bf_root.is_dir():
            candidates = sorted(bf_root.glob("Blender */blender.exe"), reverse=True)
            if candidates:
                return str(candidates[0])
    return None


def build_with_blender(blender_exe: str) -> bool:
    """Use Blender's official extension builder and validator."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    build_cmd = [
        blender_exe,
        "--command",
        "extension",
        "build",
        "--source-dir",
        str(EXT_DIR),
        "--output-filepath",
        str(OUTPUT_ZIP),
    ]
    print(f"[build] Running: {' '.join(build_cmd)}")
    proc = subprocess.run(build_cmd, text=True, capture_output=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        return False

    val_cmd = [
        blender_exe,
        "--command",
        "extension",
        "validate",
        str(OUTPUT_ZIP),
    ]
    print(f"[validate] Running: {' '.join(val_cmd)}")
    val_proc = subprocess.run(val_cmd, text=True, capture_output=True)
    print(val_proc.stdout)
    if val_proc.stderr:
        print(val_proc.stderr, file=sys.stderr)
    return val_proc.returncode == 0


def build_zip_fallback() -> None:
    """Fallback pure-Python zip creation placing blender_manifest.toml at archive root."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(EXT_DIR.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(EXT_DIR)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.name in EXCLUDE_NAMES or path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            zf.write(path, arcname=rel.as_posix())


def main() -> int:
    if not (EXT_DIR / "blender_manifest.toml").is_file():
        print("Error: meshgen/blender_manifest.toml not found.", file=sys.stderr)
        return 1

    blender_exe = find_blender_executable()
    if blender_exe:
        ok = build_with_blender(blender_exe)
        if not ok:
            print("Blender extension build/validation failed.", file=sys.stderr)
            return 1
    else:
        print("Blender CLI not found; building zip via Python zipfile fallback...")
        build_zip_fallback()

    size_kb = OUTPUT_ZIP.stat().st_size / 1024.0
    print(f"[done] Built {OUTPUT_ZIP} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
