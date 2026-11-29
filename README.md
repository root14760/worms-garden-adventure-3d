# Worm's Garden Adventure 3D (`GEIAL31L-B2a`)

A 3D maze adventure game built from scratch on a custom **NumPy vectorized software rasterizer** in Python and Pygame—without OpenGL or external 3D rendering engines.

## Key Features
- **3D Software Rasterization Pipeline**: Full `Model -> View -> Projection -> NDC -> Screen` matrix transformations, Sutherland-Hodgman view-space near-plane clipping, signed-area back-face culling, separable 1D-to-2D barycentric interpolation, and Z-buffer depth testing.
- **Spatial & Batching Optimizations**: Contiguous collinear maze wall merging, 49-ray 2D DDA grid occlusion culling, coarse-Z bounding-box early rejection, and single-draw-call mesh batching for water ripples and 3D particles.
- **Dual Projection & 4 Camera Presets**: Seamless switching between **Perspective** and **Orthographic** projections (`P`) with preserved target scale, 4 camera views (`1`–`4` / `V`), and a real-time 3D orthographic minimap.
- **5 Playable 3D Articulated Heroes (`C`)**: Switch between **Worm**, **Robot**, **Tank**, **Dragon**, and **UFO**, featuring hierarchical joint animations and unique Right-Click combat abilities (Tank Cannon Shell, Dragon Fire Breath, UFO Converging Laser) that phase patrolling crows.
- **Finish Sanctuary & Interactive Mechanics**: Collect 4 spatially dispersed apples to light the resonance pedestals, unlock the energy laser gate, and trigger celebratory corner cannons.
- **Part B Graphics Extensions & Debug Overlays**: Fixed-point 2x2 bilinear texture filtering (`T`), Z-buffer atmospheric depth fog (`G`), wireframe (`F1`), face normals (`F2`), linearized depth buffer (`F3`), and ground collision footprints (`F4`).

## Project Structure
- `2D3D.py`: Main 3D software rendering engine, procedural geometry/texture generators, physics, and gameplay loop.
- `test_graphics.py`: Automated unit test suite verifying 3D transformation matrices, near-plane clipping, and collision logic.

## Setup & Run
1. Install required dependencies:
   ```bash
   pip install pygame numpy pillow
   ```
2. Run the automated verification tests:
   ```bash
   python test_graphics.py
   ```
3. Launch the game:
   ```bash
   python 2D3D.py
   ```

## Controls
| Key / Input | Action |
| :--- | :--- |
| `W A S D` / `Arrow Keys` | Move / Turn |
| `SPACE` | Jump (Explicit Euler vertical physics with input buffering) |
| `Right Click (RMB)` | Hero special attack (Tank Shell / Fire Breath / UFO Laser) |
| `Left Click (LMB)` / `F` | Launch 3D fireworks (raycasted onto ground plane) |
| `1`–`4` / `V` | Switch camera presets (Follow / Elevated / 1st-Person / Behind) |
| `Q` / `E`, `I` / `K`, `Mouse Wheel` | Orbit yaw, elevation pitch, and zoom |
| `C` | Switch 3D protagonist model |
| `P` | Toggle Perspective / Orthographic projection |
| `T` | Toggle Nearest-Neighbor / Bilinear texture filtering |
| `G` | Toggle Z-Buffer atmospheric depth fog |
| `F1` / `F2` / `F3` / `F4` | Debug views: Wireframe / Face Normals / Z-Depth / Colliders |
| `F5` / `F12` / `R` | Cycle internal resolution / Save screenshot / Reset level |
