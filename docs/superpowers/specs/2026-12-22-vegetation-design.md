# Biome-driven vegetation — Design

**Date:** 2026-12-22
**Status:** Approved without review pause (user directive: "continue without
approval now for everything" — the brainstorming gate is lifted by opt-out;
every how-decision below is the builder's call, stated explicitly)
**Branch:** `feat/v0.5.0-terrain-world`
**Series:** v0.5.0 spec §4 (vegetation), the next chunk after physical water.
**Spec:** `docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md` §4

## Intent and why

The world has eroded mountains, carved rivers, physical water, and a retro
pixelated look — but the land is bare. §4 of the v0.5.0 spec calls for
**biome-driven vegetation**: "conifers at altitude/cold, broadleaf in temperate
lowlands, clustering by the moisture channel; nothing on steep slopes, above the
snow line, or below `water_level`. Forests read as forests." This is visual-only
in 0.5.0 (no tree collision — "now it would tank framerate for little gain"),
seeded-deterministic, offline, and retro-styled to match the clean-pixelated
terrain.

## Goals

- **Biome-driven placement, not random scatter**: species chosen by altitude +
  moisture + slope; density scales with biome suitability so forests read as
  forests (dense temperate moisture, sparse alpine/arid).
- **Hard exclusions**: nothing below `water_level`, on steep slopes, or above
  the snow line.
- **sculta-authored low-poly meshes** (conifer / broadleaf / shrub / rock),
  committed `.glb` + a build step, lint-clean, MIT-clean boundary (sculta is a
  build-time tool only).
- **Instanced + distance-culled**: `MultiMeshInstance3D` per chunk per mesh
  variant, following the existing chunk LOD streaming; the smoke MultiMesh
  (`wind_tunnel.gd`) is the in-repo pattern.
- **Seed-deterministic**: same seed ⇒ identical vegetation (no global RNG).
- **Feature-flagged + tunable**: `vegetation_enabled` / `vegetation_density`
  exports, persisted through the existing `_TerrainSettingKeys` carry
  (`flight_sim.gd` is stash-safe; `main_menu.gd` is OFF-LIMITS — user-stashed).

## Non-goals / anti-goals

- **No tree collision** in 0.5.0 (visual-only; spec §4 explicit).
- **No temperature/climate simulation** — biome is a function of altitude +
  moisture + slope, not a physical climate model.
- **No new shader work** beyond a simple retro material for the props; the
  terrain splat atlas and water shaders are untouched.
- **No `main_menu.gd` edits** (user-stashed); UI knobs ride the existing
  generator-export → `_TerrainSettingKeys` → root-metadata carry only.
- **Not PS1**: clean low-poly, flat-shaded, readable at distance — no affine
  warping / vertex jitter / dither.
- **No real-world biome/DEM data** (offline-only).

## Constraints

- Offline-only; seed-deterministic; MIT-clean (sculta = build-time tool, only
  committed `.glb`/outputs link in; no sculta code in any crate/script).
- Godot 4.8; the Rust workspace is NOT touched by this plan (vegetation is
  Godot-side visual; no collision → no flight_core change).
- Bounded cost: placement is per-chunk at build time (seeded scatter over a
  bounded candidate set), instanced via MultiMesh, distance-culled by chunk
  LOD; no per-frame scatter.
- `main_menu.gd` untouched; `flight_sim.gd` stash-safe.

## Approaches considered

| Area | Options | Pick & why |
|------|---------|-----------|
| **Placement** | (A) per-chunk MultiMesh scatter hooked into `TerrainChunk.build()` · (B) one global instancer · (C) billboard/impostor trees | **(A).** Matches the existing chunk LOD streaming + the in-repo smoke MultiMesh pattern; per-chunk nodes cull/rebuild for free with the chunk. (B) fights streaming; (C) doesn't "read as forests" at this scale and breaks the clean-3D retro look. |
| **Biome signal** | (A) moisture noise + altitude + slope · (B) physical temperature model · (C) external biome/DEM data | **(A).** The spec names exactly these channels; moisture = a second low-frequency `TerrainNoise` instance (deterministic, free). (B) is overkill for visual placement; (C) violates offline-only. |
| **Meshes** | (A) sculta polyhedral `.glb` · (B) hand-authored Blender · (C) downloaded packs | **(A).** Offline, agent-authorable, parametric, MIT-clean, retro-consistent. (B) isn't agent/offline-friendly; (C) risks licensing. |
| **Variants per chunk** | (A) one `MultiMeshInstance3D` per mesh variant per chunk · (B) single MultiMesh with baked variety | **(A).** Godot MultiMesh carries one mesh; per-variant nodes are the clean fit (≤4 nodes/chunk, culled with the chunk). |

## Design

### Meshes (sculta build-time)

`tools/vegetation/*.sculta` author low-poly, flat-shaded, Z-up, metre-scale
variants (sculta 0.4.7 Sculta-Pipe): **conifer** (stacked `cone` tiers + `cyl`
trunk, 2 variants), **broadleaf** (`icosphere`/`sphere` canopy + `cyl` trunk,
1–2 variants), **shrub** (small `icosphere`, 1–2), **rock** (deformed
`icosphere`/`box`, 1–2). `scripts/build_vegetation.sh` runs
`sculta eval --strict --out godot/assets/vegetation/<name>.glb <script>` per
asset (+ `sculta lint` clean, a `--render` PNG per asset for the commit record).
`.glb` + scripts committed; the sim never calls sculta at runtime. Vertex
colours / `mat` carry the retro palette (evergreen / autumn / dry-grass / stone).

### Biome channels (deterministic)

- **Moisture**: a second `TerrainNoise` instance, low frequency (large scale,
  1–2 octaves), deterministic from `noise_seed` — a smooth `[0,1]` wetness field.
- **Altitude**: `sample_height(x, z)` (the eroded/carved surface).
- **Slope**: gradient magnitude from finite differences of the pipeline heights
  (or `TerrainGenerator`'s existing slope signal if present).
- **Biome classify** `f(altitude, moisture, slope)`: conifer above a cold/altitude
  threshold; broadleaf in temperate moist lowlands; shrub in temperate-dry /
  transitional; rock/scree on steep or alpine-barren cells. Exclusions first:
  `altitude < water_level` → none; `slope > SLOPE_MAX` → none;
  `altitude > SNOW_LINE` → none (or sparse hardy conifer just below it).

### Placement (per chunk, seeded)

`TerrainChunk.build()` gains a vegetation layer: a seeded jittered-grid scatter
over the chunk footprint (RNG seeded from `world_cell` + `noise_seed` — no global
RNG), each candidate tested by the biome rules, variant + density chosen by
biome suitability, transform jittered (yaw + uniform scale). Collected into one
`MultiMeshInstance3D` per variant per chunk (`TRANSFORM_3D`, `custom_aabb` =
chunk bounds). Density scales with `vegetation_density` × biome suitability.
Vegetation rebuilds with the chunk (LOD streaming culls it for free); far/low
chunks may scatter fewer candidates (LOD-scaled density) to bound build cost.

### Material, flag, persistence

A shared retro `StandardMaterial3D` (flat-shaded, `vertex_color_use_as_albedo`
or the prop vertex colours, roughness 1.0) — no new shader. `vegetation_enabled`
(default true) + `vegetation_density` (default ~1.0) `@export`s on the generator,
mirrored into `flight_sim.gd` `_TerrainSettingKeys` for the relaunch carry.
`main_menu.gd` is NOT touched (the knobs ride the existing carry; the Terrain
tab UI for them is a §8 concern once the stash pops).

## The how-decisions (builder's calls, stated)

1. **Per-variant MultiMesh nodes** (≤4/chunk), not a baked single mesh — Godot
   MultiMesh carries one mesh; per-variant nodes cull with the chunk.
2. **Moisture = a second low-frequency `TerrainNoise`** (not a new noise type) —
   deterministic, reuses the seeded noise infra, matches "moisture = low-freq
   noise channel."
3. **Scatter = seeded jittered grid per chunk** (not Poisson-disk) — simpler,
   deterministic, bounded; clustering emerges from the moisture-scaled density.
4. **LOD-scaled density** — far chunks scatter fewer candidates (bounds build
   cost; distant forests still read).
5. **Retro flat-shaded `StandardMaterial3D`** with prop vertex colours — no new
   shader, matches the clean-pixelated look.
6. **Build step = `scripts/build_vegetation.sh`** (sibling of the planned
   `build_props.sh`), `sculta eval --strict` + `lint` + a `--render` PNG per
   asset committed for the record.
7. **No collision** (visual-only) — so this plan touches NO Rust; the §6
   collision plan may add tree collision later if ever wanted.

## Left to the builder

- Exact variant counts/shape (cone tiers, canopy radii), the biome thresholds
  (cold altitude, snow line, SLOPE_MAX, density curves), scatter candidate count
  per chunk — pin from measurement + the user's visual checkpoint, ledger.
- The precise chunk-build hook (whether vegetation is a child node built in
  `TerrainChunk.build()` or a generator-side layer) — pin during planning.
- Whether the build step lives in a new `build_vegetation.sh` or folds into the
  §5 `build_props.sh` when that lands (keep separate for now — self-contained).

## Verification

- `sculta lint` clean on every `.sculta`; `.glb` + render PNGs committed.
- Godot headless: new `validate_vegetation.gd` — placement deterministic (same
  seed ⇒ identical transforms), exclusions hold (no instance below
  `water_level` / above `SNOW_LINE` / on slope > `SLOPE_MAX`), density scales
  with `vegetation_density` and biome (a moist temperate chunk denser than an
  arid one), MultiMesh counts match, `vegetation_enabled=false` ⇒ zero
  instances. The six existing suites + both scene loads stay green.
- Manual smoke (user): forests read as forests (dense temperate, sparse alpine),
  nothing floating on water / steep slopes / snow, no framerate cliff, console
  clean.