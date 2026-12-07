# MeshGen — Local AI Image-to-3D for Blender

**MeshGen** is a native-feeling Blender 4.2 – 5.2+ extension that turns 2D reference images (or viewport captures) into clean, grounded, textured 3D meshes **100% locally on your own hardware** — no subscriptions, no cloud credits, and no cluttered oversized UI.

## Key Features

- **100% Local & Private:** Runs in an isolated local Python virtual environment outside Blender's embedded Python (so it stays compatible across Blender 4.2, 4.3, 4.4, 4.5, 5.0, 5.1, and 5.2+ LTS).
- **Latest Open-Source 3D AI Models (On-Demand Local Downloads):**
  - **Hunyuan3D 2.1 (Shape + PBR):** High-fidelity geometry + native PBR textures (Albedo, Roughness, Metallic, Normal) and mesh re-texturing.
  - **TRELLIS.2 4B (O-Voxel PBR):** Flagship sparse O-Voxel PBR generation with clean handling of open geometry and up to 4K baked maps.
  - **Hunyuan3D 2.0 Multi-View:** Accepts Front + optional Back, Left, and Right views for 360° reconstruction.
  - **Hunyuan3D 2.0 Mini:** Fast 0.6B generator tailored for 6–8 GB GPUs.
  - **TripoSG:** Crisp rectified-flow shape generation for photos, concept art, and illustrations.
  - **TripoSR:** Ultra-fast (<5s) feedforward mesh generation supporting 6 GB GPUs, Apple Silicon MPS, and CPU fallback.
  - **UltraShape 1.0:** Dedicated coarse-to-fine geometry detail refiner for any selected Blender mesh.
- **Native Studio Blender UI:** Standard Blender panel density, aligned `use_property_split` layouts, collapsible sub-panels, compact `UIList` model & asset managers, live non-blocking progress bar, and instant viewport capture.
- **Built-in Post-Processing:** Automatic background removal (`rembg`), centering & floor grounding (`Z = 0`), scale normalization, smooth shading, optional Decimate / Voxel Remesh, and dedicated asset collection organization.

## Installation (Blender 4.2 – 5.2+)

1. Open Blender and go to **Edit > Preferences > Get Extensions** (or **Add-ons**).
2. Drag and drop `meshgen-1.0.0.zip` directly into Blender (or click the dropdown arrow in the top-right of Extensions > **Install from Disk...**).
3. Open the 3D Viewport sidebar (`N` key) and select the **MeshGen** tab.
4. Click **Install Local Runtime** to provision the isolated PyTorch + ML virtual environment automatically.
5. Expand **Local Models & Runtime**, select any model, and click **Download Weights** + **Install Deps**.

## Building a Superhive / Blender Market Release Package

Run the automated packager script (uses `blender --command extension build` and `validate` when Blender is installed):

```powershell
python scripts/build_release.py
```

The validated marketplace package is written to `dist/meshgen-1.0.0.zip`.

Before publishing to Superhive / Blender Market, update `maintainer`, `website`, and `copyright` in `meshgen/blender_manifest.toml` and `bl_info` in `meshgen/__init__.py` with your studio name and support email.
