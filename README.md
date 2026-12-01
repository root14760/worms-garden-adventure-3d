# Worm's Garden Adventure 3D 

A 3D maze adventure game built from scratch in Python using a **custom vectorized NumPy software rasterizer**, **Pygame**, and **Pillow**. Features five articulated 3D playable characters with unique combat abilities, five camera presets (including a centered full-garden overview), perspective/orthographic projection toggling, procedural 32×32 textures with pre-baked lighting LUTs, and real-time debug visualization modes.

---

## Key Features

### 1. Custom 3D Software Rasterization Pipeline (`2D3D.py`)
- **Vectorized Perspective-Correct Rasterizer**: Full 3D transformation pipeline (`Model -> View -> Clip -> NDC -> Screen`) implemented in pure NumPy using separable 1D-to-2D barycentric interpolation and Z-buffer depth testing.
- **View-Space Near-Plane Clipping**: Sutherland–Hodgman polygon clipping against `z = -NEAR_PLANE` prevents geometric inversion when approaching walls or entities.
- **Procedural Textures & Lighting**: 32×32 procedural textures generated via Pillow (stone bricks, grass blades, crimson-gold sanctuary carpet, rippling water, checkered finish flag) with pre-baked 16-level directional shading LUTs.
- **Graphics Extensions & Debug Views**:
  - **Texture Filtering (`T`)**: Toggle between Nearest-Neighbor and Fixed-Point Bilinear filtering.
  - **Atmospheric Depth Fog (`G`)**: Linearized Z-buffer distance fog synchronized across perspective and orthographic modes.
  - **Debug Overlays (`F1`–`F4`)**: Wireframe mesh (`F1`), RGB World-Space Face Normals (`F2`), Linearized Z-Buffer Depth Map (`F3`), and 3D Ground Collision Footprints (`F4`).
- **Performance Optimizations**: Collinear maze wall merging, view-cone + bounding-sphere frustum culling, 2D DDA grid raycasting occlusion culling, coarse-Z bounding-box early rejection, batched draw calls for water holes and 3D particles, and 4 internal resolution presets (`F5`).

### 2. Multi-View Camera & Projection System
- **Projection Toggle (`P`)**: Seamlessly switch between **Perspective** and **Orthographic** projection while preserving camera aim distance.
- **5 Camera Presets (`1`–`5` or `V`)**:
  1. **`1: FOLLOW`** — 360° Orbit 3rd-Person Follow Camera (`Q`/`E` orbit, `I`/`K` pitch, Mouse Wheel zoom).
  2. **`2: ELEVATED`** — Clamped Elevated Garden Overview (automatically keeps the view framed inside maze bounds to eliminate empty sky margins near outer walls).
  3. **`3: 1ST-PERSON`** — Immersive 1st-Person maze view with 2D DDA wall occlusion culling.
  4. **`4: BEHIND`** — Fixed Behind-the-Back 3rd-Person chase camera.
  5. **`5: CENTER` *(Default)*** — Symmetrical Centered Garden Overview framing the entire maze and east Finish Sanctuary cleanly in the viewport.
- **Live 3D Orthographic Minimap**: Real-time top-right 1:1 orthographic radar showing walls, apples, crows, and a 3D directional hero beacon.

### 3. Gameplay, Playable Heroes & Finish Sanctuary
- **5 Articulated 3D Protagonists (`C` to switch)** with Right-Click (`RMB`) combat abilities:
  - **WORM**: 4-segment undulating Garden Worm.
  - **ROBOT**: Hovering Mecha Cube-Bot with swinging arms and glowing visor.
  - **TANK**: Tracked Mini Tank with rotating turret, barrel recoil, and 3D cannon shells (`RMB`).
  - **DRAGON**: Mini Fire Dragon with flapping wings, articulated tail flame, and forward fire breath (`RMB`).
  - **UFO**: Alien Saucer with 6 orbiting energy orbs that converge into a forward laser beam (`RMB`).
- **Objective & Sanctuary Mechanics**:
  - Collect all **4 spatially dispersed apples** (3 Red Apples + 1 Gold Apple) to light the **4 Resonance Pedestals** and deactivate the **Energy Laser Gate** guarding the east **Finish Sanctuary**.
  - Jump (`SPACE`, explicit Euler physics with input buffering) over rippling water holes and patrolling crows, or stun crows (`RMB`) into a temporary phased state to pass safely.
  - Reach the checkered flag inside the Finish Sanctuary to trigger twin corner celebration cannons firing 3D fireworks and advance to the next level.

---

## Controls

| Key / Input | Action |
| :--- | :--- |
| **`W A S D` / Arrow Keys** | Move / Steer character |
| **`SPACE`** | Jump (Explicit Euler vertical physics + input buffer) |
| **`RMB` (Right Click)** | Trigger hero combat attack (Tank Shell / Fire Breath / UFO Laser) |
| **`LMB` (Left Click) / `F`** | Launch 3D fireworks at cursor raycast position / hero position |
| **`C`** | Switch playable 3D character (`WORM`, `ROBOT`, `TANK`, `DRAGON`, `UFO`) |
| **`1` – `5` / `V`** | Switch camera presets (`FOLLOW`, `ELEVATED`, `1ST-PERSON`, `BEHIND`, `CENTER`) |
| **`Q` / `E`** | Orbit camera azimuth (or turn hero in 1st-Person / Behind view) |
| **`I` / `K`** | Adjust camera pitch elevation |
| **`Mouse Wheel` / `-` / `=`** | Zoom camera in / out |
| **`P`** | Toggle Perspective / Orthographic projection |
| **`T`** | Toggle Nearest-Neighbor / Bilinear texture filtering |
| **`G`** | Toggle Z-Buffer atmospheric depth fog |
| **`F1` / `F2` / `F3` / `F4`** | Toggle Wireframe / Normals / Z-Depth / Collision Footprints debug views |
| **`F5`** | Cycle internal render resolution (`FAST`, `BALANCED`, `HIGH`, `NATIVE`) |
| **`F12`** | Save screenshot to `screenshots/` |
| **`R` / `ESC`** | Reset level & score / Quit |

---

## Installation & Running

### Prerequisites
- Python 3.9+
- Dependencies: `pygame`, `numpy`, `pillow`

```bash
pip install pygame numpy pillow
```

### Run the Game

```bash
python 2D3D.py
```

### Run Automated Unit Tests

```bash
python -m unittest test_graphics.py -v
```

---

## Project Structure

```text
├── 2D3D.py            # Main 3D software rasterizer engine, camera system, physics & gameplay
├── test_graphics.py   # Automated unit tests for 3D matrices, clipping, collisions & rasterizer
├── Project_Report.pdf # Project report and visual verification screenshots
└── README.md          # Project documentation and controls guide
```
