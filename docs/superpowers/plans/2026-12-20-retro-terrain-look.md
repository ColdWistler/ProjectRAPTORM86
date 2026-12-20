# Retro Terrain Look + Basic Water (v0.5.0 Plan 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give Plan 1's finite world a coherent **"clean pixelated" retro look** — a procedural low-res texture atlas, a terrain splat shader blended by slope/altitude/moisture, and a basic water plane for ocean/lakes — verified headless for compilation/load and **visually by user smoke-test** (headless Godot can't render 3D).

**Architecture:** Godot/GDScript + `.gdshader` only, layered **on top of** Plan 1's unchanged height/water data. A GDScript generator builds low-res pixel `ImageTexture`s (Nearest filtering); a spatial **splat shader** samples + blends them across terrain chunks via world-space projection (replacing the `vertex_color_use_as_albedo` `StandardMaterial3D`); a **water plane** at `water_level` renders ocean/lake surfaces with a pixelated shader. No Rust, no network, no binary-asset dependency (textures are procedural, generated in code).

**Tech Stack:** Godot 4.8, GDScript, `.gdshader` (`shader_type spatial`), runtime-generated `ImageTexture` (Nearest).

**Spec:** `docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md` (§3 retro pixelated textures; §2 water rendering). **Deferred to Plan 3:** river ribbons (above-sea-level rivers), shoreline foam, and world-shape tuning (I2 river density, I4 `shore_t` default) — those need water on screen to tune against.

## Global Constraints

- **Offline-only.** Textures are procedural (generated in code / shader); no downloads, no binary-asset dependency, no runtime network.
- **MIT-clean.** No GPL code linked.
- **"Clean pixelated," not PS1.** Low-res Nearest-filtered textures; **no** affine warp, vertex jitter, or dithered fog (user's explicit choice). Terrain, runways, and landing cues must stay **readable**.
- **Don't regress Plan 1.** Height data (`sample_height`), water queries (`is_water`/`water_depth`), and terrain generation are unchanged — Plan 2 is the render layer above them. `validate_terrain.gd` must still pass.
- **Performance.** Splat blending (6 tiles + noise) must not stall the chunk streamer; keep within the existing per-frame budgets.
- **Verification split:** headless checks prove *compile + load + no errors + suite green*; **aesthetic quality is user-verified** via smoke-test (run `godot --path godot`, Terrain preview / Generate & launch, describe or screenshot). Every visual task ends with a smoke-test checkpoint the human runs.

## Review Focus

Failure modes the spec implies that headless tests can't catch — each gets a user smoke-test checkpoint in the owning task.

1. **Terrain becomes unreadable** — the splat muddles slopes, runways, or landing cues. Expected: clean, legible pixelated terrain. → Task 2 + 4 checkpoints.
2. **Water-plane artifacts** — z-fighting with terrain, water covering dry land, or missing where ocean/lakes should be. → Task 3 + 4.
3. **Degenerate textures** — flat color, heavy aliasing, visible seams/repeat tiling. → Task 1 + 4.
4. **Shader cost** — splat blend stalls streaming or tanks FPS. → Task 2 budget note + Task 4.
5. **Preview vs flight mismatch** — the Terrain-tab preview looks different from the launched flight world. → Task 4.

---

### Task 1: Procedural pixel-texture atlas

**Files:**
- Create: `godot/scripts/terrain/texture_atlas.gd` (`class_name TerrainTextureAtlas`, reached via preload like erosion/hydrology — headless runs don't register new `class_name`s)
- Test: `godot/tests/validate_textures.gd` (new headless SceneTree script)

**Interfaces:**
- Produces (Task 2 consumes): `static func make_atlas(seed: int = 1337) -> Dictionary` returning `{ "grass": ImageTexture, "rock": ImageTexture, "sand": ImageTexture, "snow": ImageTexture, "dirt": ImageTexture, "seabed": ImageTexture }`. Each is a small (default 16×16) `ImageTexture`, **Nearest** filter, no mipmaps, deterministic from `seed`.
- A `const TILE := 16` (pixel size) and per-tile base colors live here; Task 2's shader samples these textures.

- [ ] **Step 1: Write the failing test** — `validate_textures.gd` builds the atlas, asserts every tile exists, is `TILE×TILE`, is non-uniform (has pixel variation — not a flat color), and is deterministic (same seed ⇒ identical pixels; different seed ⇒ different).

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_textures.gd` → FAIL (atlas not implemented). Use a feature-presence guard so the red is a clean `_fail`, not a member-not-found hang (same GDScript pattern as Plan 1).

- [ ] **Step 3: Implement `texture_atlas.gd`** — for each tile, fill a `Image.create(TILE, TILE, ...)` with a base color + deterministic per-pixel variation (a seeded hash/noise on pixel coords, like `cartoon_sky.gdshader`'s `hash`). Wrap into `ImageTexture.create_from_image(...)`, set `ImageTexture.FLAG_FILTER` off (Nearest) + no mipmaps. Colors: grass green, rock grey, sand tan, snow white, dirt brown, seabed dark blue-grey. Exact palettes are a builder call (constraint: distinct, readable, retro-muted).

- [ ] **Step 4: Run to verify it passes** — `validate_textures.gd` → PASS.

- [ ] **Step 5: Visual checkpoint (user)** — none yet (textures aren't on terrain until Task 2). 

- [ ] **Step 6: Commit** — `git add godot/scripts/terrain/texture_atlas.gd godot/tests/validate_textures.gd` ; `git commit -m "feat(terrain): procedural pixel-texture atlas for retro splat"`.

---

### Task 2: Terrain splat shader

**Files:**
- Create: `godot/shaders/terrain_splat.gdshader` (`shader_type spatial`)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_material` becomes a `ShaderMaterial` using the splat shader + the atlas textures; ~lines 165/192-195/522)
- Test: extend `godot/tests/validate_terrain.gd` (shader compiles + material applies) 

**Interfaces:**
- Consumes: Task 1's `TerrainTextureAtlas.make_atlas()` (six `ImageTexture`s as shader uniform samplers).
- Produces: a splat `ShaderMaterial` assigned to `terrain_generator._material`, so every chunk renders with blended pixel tiles. Shader uniforms: the six `sampler2D` tiles + tunables (`tile_world_size`, `rock_slope`, `snow_altitude`, `sand_altitude`, `moisture_scale`).

- [ ] **Step 1: Write the failing test** — extend `validate_terrain.gd`: after `_ready`, assert `_material` is a `ShaderMaterial` whose shader loads/compiles, and that the six tile uniforms are bound to `ImageTexture`s. Guard for clean red.

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_terrain.gd` → FAIL (material still `StandardMaterial3D`).

- [ ] **Step 3: Implement the splat shader** — `shader_type spatial`. In the fragment: compute world-space UV (`(MODEL_MATRIX * VERTEX).xz / tile_world_size`), slope (`1.0 - NORMAL.y`), altitude (world Y), moisture (low-freq noise). Derive splat weights: steep → rock; high → snow; low/near-water → sand; seabed (below `water_level`) → seabed; else grass/dirt by moisture. Sample the six tiles (Nearest) and blend by weights → `ALBEDO`. Keep it branch-light (6 samples + mix) for the streaming budget. Builder call: exact weight curves.

- [ ] **Step 4: Apply the material** — in `terrain_generator.gd`, replace the `StandardMaterial3D` (`_material`) with a `ShaderMaterial` loading `terrain_splat.gdshader`, binding the atlas textures from `TerrainTextureAtlas.make_atlas(noise_seed)`. Chunks pick it up via the existing `chunk.material = _material` (line ~522). Preserve `vertex_color` fallback only if the shader is unavailable.

- [ ] **Step 5: Run to verify it passes** — `validate_terrain.gd` → PASS (material is a compiled ShaderMaterial with bound textures). Also confirm `validate_textures.gd` still passes.

- [ ] **Step 6: Visual checkpoint (user)** — run `godot --path godot` → Terrain tab. Confirm: terrain shows **clean pixelated** grass/rock/sand/snow; slopes read as rock; peaks as snow; **no muddiness, no seams, runways still legible**. Report back; iterate on weight curves/palette if it reads wrong.

- [ ] **Step 7: Commit** — `git add godot/shaders/terrain_splat.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): pixelated splat shader for retro terrain look"`.

---

### Task 3: Basic water plane (ocean + lakes)

**Files:**
- Create: `godot/shaders/water_pixel.gdshader` (`shader_type spatial`, transparent)
- Create: `godot/scripts/terrain/water_surface.gd` (builds a large plane at `water_level` + assigns the water shader) — or a scene node the flight sim/preview instantiates
- Modify: `godot/scripts/flight_sim.gd` + `godot/scripts/main_menu.gd` preview (instantiate the water surface) 
- Test: extend `godot/tests/validate_terrain.gd` (water plane exists at `water_level`, shader compiles)

**Interfaces:**
- Consumes: Plan 1's `water_level` (the plane sits at that Y); terrain (the plane is occluded by land above `water_level` via depth test).
- Produces: a water surface node (PlaneMesh sized ~3× `world_size`, centered at origin, Y = `water_level`) with a pixelated, semi-transparent water shader. Ocean/lakes show where terrain < `water_level`.

- [ ] **Step 1: Write the failing test** — assert a water-surface node exists, is at Y ≈ `water_level`, spans the world, and its shader compiles. Guard for clean red.

- [ ] **Step 2: Run to verify it fails** — → FAIL (no water surface yet).

- [ ] **Step 3: Implement the water shader + surface** — `water_pixel.gdshader`: pixelated blue-teal albedo (low-res noise or quantized UVs), semi-transparent (`ALPHA`), slight animated normal/UV scroll (retro, subtle), **no foam yet** (Plan 3). `water_surface.gd`: build a `PlaneMesh` (~3× `world_size`), position Y = `water_level`, assign the shader (transparent, depth-test on so land occludes it). Instantiate it in `flight_sim.gd` (with the terrain) and the menu preview.

- [ ] **Step 4: Run to verify it passes** — `validate_terrain.gd` → PASS.

- [ ] **Step 5: Visual checkpoint (user)** — run the sim. Confirm: **ocean/lakes render as water** at the right level; **no z-fighting**, water doesn't cover dry land, horizon reads OK. Report; iterate on color/opacity/scroll.

- [ ] **Step 6: Commit** — `git add godot/shaders/water_pixel.gdshader godot/scripts/terrain/water_surface.gd godot/scripts/flight_sim.gd godot/scripts/main_menu.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): basic pixelated water plane for ocean and lakes"`.

---

### Task 4: Integration + visual smoke-test pass

**Files:**
- Modify: `godot/scripts/main_menu.gd` (preview uses the splat material + water), `godot/scripts/flight_sim.gd` (flight world uses them), any wiring gaps
- Test: `godot/tests/validate_terrain.gd` + `validate_textures.gd` green; headless scene-load check

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: a coherent retro world in both the Terrain preview and the launched flight sim.

- [ ] **Step 1: Headless integration check** — confirm both validate scripts pass and the flight_sim scene loads headless without script/shader errors (`godot --headless --path godot --quit-after 2` or the existing scene-load validation if present).

- [ ] **Step 2: Wire preview == flight** — ensure the Terrain-tab preview and the launched flight world use the **same** splat material + water surface (Review Focus #5). Fix any divergence.

- [ ] **Step 3: Visual smoke-test pass (user)** — the user runs `godot --path godot`: Terrain preview (orbit) + Generate & launch (fly over the world, toward the airport). Check all five Review Focus items (readable terrain, water artifacts, texture quality, no streaming stall, preview==flight). Report findings; iterate.

- [ ] **Step 4: Perf sanity** — confirm no frame stall on launch / while streaming (the splat shader + water plane shouldn't regress the streamer). Note FPS subjectively.

- [ ] **Step 5: Commit** — any integration fixes; `git commit -m "feat(terrain): integrate retro look into preview + flight sim"`.

---

## Done when

- `validate_terrain.gd` + `validate_textures.gd` pass headless; flight_sim scene loads without errors.
- The user smoke-tests confirm: **clean pixelated terrain** (readable slopes/runways), **ocean/lakes render as water** without artifacts, **preview matches flight**, **no streaming stall**.
- Plan 1's height/water data is unchanged (terrain logic tests still green).
- River ribbons, foam, and world-shape tuning are explicitly **not** in this plan (Plan 3).

## Left to the builder

- Exact tile palettes, splat weight curves, `tile_world_size`, moisture noise frequency.
- Water color/opacity/scroll specifics.
- Whether textures are runtime `ImageTexture`s (preferred — no binaries) vs. a committed generated PNG atlas; this plan assumes runtime generation.
- PlaneMesh sizing/tiling for the water horizon.

## Notes for Plan 3

- **River ribbons:** above-`water_level` rivers need per-river water surfaces (the global plane only covers ocean/lakes). Consume Plan 1's hydrology accumulation to place ribbons; tune river density (I2) here.
- **Foam:** shoreline foam where water meets land (water_depth gradient).
- **World tuning:** `shore_t` default + river density (I4/I2) tuned against the rendered look.