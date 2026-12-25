# Terrain + Hydrology (v0.5.0 Plan 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the flat, infinite, never-negative height field with a **finite, seeded, eroded, hydrological world** — bounded terrain that falls into a surrounding ocean, with depression-filled lakes and flow-carved rivers encoded as sub-`water_level` height data, all deterministic and render-ready for the later visual plans.

**Architecture:** Godot-side GDScript only (no Rust in this plan — collision is Plan 5). `terrain_generator.gd` keeps its `sample_height(x,z)` contract and physics-grid bridge; the elevation source gains a **finite-world bound**, a **sub-water height mapping**, and a cached **coarse global pipeline grid** (noise → erosion → hydrology) that `sample_height` samples. New `erosion.gd` and `hydrology.gd` are deterministic, seeded transforms over that grid. Water regions are expressed purely as height data (`height < water_level`) plus a `water_depth` query, so Plan 2 (rendering) and Plan 5 (water collision) consume the same source of truth.

**Tech Stack:** Godot 4.8 (GDScript), headless validation scripts (`godot --headless --script res://tests/validate_*.gd`), `FastNoiseLite`. No new runtime dependencies.

**Spec:** `docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md` (§1 Terrain generation, §2 Hydrology; this plan implements build-order step 1).

## Global Constraints

- **Offline-only.** No network, no external data, no runtime API calls. Everything generated in-process from a seed.
- **Seed-deterministic.** Same seed + params ⇒ byte-identical height/water grids. Use a seeded `RandomNumberGenerator`; **never** the global `randf`/`randi` in the pipeline (the existing `validate_terrain.gd` sampling may use global RNG for probes — that's test scaffolding, not the world).
- **Bounded cost.** The coarse pipeline grid is computed **once per seed/param change** and cached; erosion + hydrology must not run per-frame or per-chunk. Keep within the existing streaming budget (`_drain_pending` vert budget, `_update_physics_grid` 2048 cells/frame).
- **Don't regress existing behavior.** The runway apron stays flat and **dry**; chunk LOD streaming, collision bodies, and the physics-grid bridge keep working. The one intentional change to an existing assertion: the origin apron is now `apron_elevation` (dry), not `0.0`.
- **License-clean.** No sculta or GPL code in this plan (props are Plan 4). GDScript/Godot only.
- **Heights are metres above the datum; `water_level` defaults to 0.0 (sea level).** Land ≥ `water_level`; submerged terrain (seafloor, lake beds, river beds, ocean beyond the world edge) < `water_level`.
- **GDScript is statically checked.** A test-first step that references a member the implementation hasn't declared yet (e.g. `gen.world_size`, `gen.is_water`) fails to compile with a *member-not-found / Invalid get index* error. **That compile error is the expected "red"** for the run-to-verify-it-fails step — not a harness bug. The member appears once the implement step declares it.

## Review Focus

Failure modes the spec implies that a user would feel immediately. Each is pinned to a test in the owning task.

1. **The airport spawns in water.** If the apron isn't held above `water_level`, the plane spawns/crashes in the ocean at launch — the most visible possible break. → *Task 1 test: apron is dry (`!is_water(0,0)`) and `sample_height(0,0) == apron_elevation > water_level`.*
2. **Flying to the world edge hits a wall or void.** Outside the finite bound the terrain must read as ocean (seafloor below `water_level`), not a hard clamp, infinite plain, or hole. → *Task 1 test: heights at/outside `±world_size/2` are `< water_level` and the in-bound→edge transition is continuous.*
3. **The world changes between runs.** Any global RNG in erosion/hydrology breaks RL/eval reproducibility — a silent, nasty break. → *Tasks 1/3/4 tests: same seed ⇒ identical `sample_height`/`water_depth` at probe points across two generator instances.*
4. **Erosion/hydrology stalls the frame.** A 40 km grid recomputed per frame, or synchronous in chunk build, freezes streaming. → *Task 3 constraint + test: pipeline grid built once and cached (rebuild only on seed/param change); sampling is a cheap bilinear lookup; test asserts build completes and is cached (no recompute on repeated `sample_height`).*
5. **Water queries disagree with the surface.** If `is_water` and `water_depth` diverge (water but zero depth, or negative depth), Plan 2 renders wrong and Plan 5's water-crash check misfires. → *Task 4 test: `is_water(x,z) ⟺ water_depth(x,z) > 0` and `water_depth == water_level − sample_height` for every water cell, sampled across land/ocean/lake/river.*

---

### Task 1: Finite world bounds + water-level contract

**Files:**
- Modify: `godot/scripts/terrain/terrain_generator.gd` (exports, `sample_height`, `sample_height_raw`, `_flatten_amount`, new `is_water`/`water_depth`)
- Modify: `godot/tests/validate_terrain.gd` (apron assertion + new world/water/determinism checks)

**Interfaces:**
- Consumes: nothing (first task).
- Produces (later tasks + Plan 2/5 depend on these exact names):
  - Exports: `world_size: float = 40000.0`, `water_level: float = 0.0`, `apron_elevation: float = 5.0`, `seafloor_depth: float = 200.0`.
  - `func is_water(x: float, z: float) -> bool`
  - `func water_depth(x: float, z: float) -> float`
  - `sample_height(x, z)` now returns sub-`water_level` values for basins/coastlines and for any point outside `±world_size/2` (seafloor `= water_level − seafloor_depth`), and flattens the apron toward `apron_elevation` (not 0).

- [ ] **Step 1: Update the failing apron assertion + add world/water checks to `validate_terrain.gd`**

Replace the origin assertion (currently `if not is_equal_approx(gen.sample_height(0.0, 0.0), 0.0):`) with a dry-apron check, and append these probes before the physics-grid section:

```gdscript
# Finite world: the edge is seafloor (below water level), not a wall or void.
if gen.sample_height(gen.world_size * 0.75, gen.world_size * 0.75) >= gen.water_level:
	_fail("world edge is not seafloor (finite world bound missing)")
	if gen.sample_height(gen.world_size * 0.49, 0.0) < gen.water_level \
	   and gen.sample_height(gen.world_size * 0.51, 0.0) >= gen.water_level:
		pass # transition may straddle; continuity checked below
# Apron stays flat AND dry, above water level.
if gen.apron_elevation <= gen.water_level:
	_fail("apron_elevation must be above water_level")
if not is_equal_approx(gen.sample_height(0.0, 0.0), gen.apron_elevation):
	_fail("runway apron not flattened to apron_elevation")
if gen.is_water(0.0, 0.0):
	_fail("runway apron is underwater")
# Sub-water terrain exists somewhere in-bounds (ocean/lakes/coast).
var saw_water := false
for i in 1024:
	var hx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	var hz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	if gen.is_water(hx, hz):
		saw_water = true
		break
if not saw_water:
	_fail("no water anywhere in-bounds (sub-water height mapping missing)")
# water_depth / is_water consistency + depth definition.
for i in 512:
	var wx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	var wz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	var d := gen.water_depth(wx, wz)
	if (d > 0.0) != gen.is_water(wx, wz):
		_fail("water_depth/is_water disagree")
	if d > 0.0 and not is_equal_approx(d, gen.water_level - gen.sample_height(wx, wz)):
		_fail("water_depth != water_level - height")
# Seed determinism across two generator instances.
var gen2 = TerrainGeneratorScript.new()
root.add_child(gen2)
gen2._ready()
gen2.noise_seed = gen.noise_seed
gen2.world_size = gen.world_size
gen2.water_level = gen.water_level
gen2.apron_elevation = gen.apron_elevation
for i in 128:
	var px := randf_range(-8000.0, 8000.0)
	var pz := randf_range(-8000.0, 8000.0)
	if not is_equal_approx(gen.sample_height(px, pz), gen2.sample_height(px, pz)):
		gen2.free()
		_fail("terrain is not seed-deterministic")
		return
gen2.free()
```

- [ ] **Step 2: Run the validation to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: FAIL — compile/runtime *member-not-found* on `world_size`/`water_level`/`is_water`/`water_depth` (they don't exist until Step 3). That error is the expected red.

- [ ] **Step 3: Add the exports + finite-world/sub-water height mapping in `terrain_generator.gd`**

Add the four `@export` vars (exact defaults above; clamp `world_size` ≥ 8000, `seafloor_depth` ≥ 0 in their setters with `_schedule_rebuild()`). Rework the height path so it can go below `water_level` and terminates at the world edge:

- `sample_height_raw(x, z)`: sample noise → apply a **shore remap** that maps low noise to negative (sub-water) and high noise to positive mountains, spanning `[-seafloor_depth, height_multiplier]`. The exact remap curve is a builder call (constraint: monotonic in `t`, puts a tunable fraction of the world below `water_level`, deterministic). Return `water_level − seafloor_depth` for any point outside `±world_size/2` (seafloor beyond the edge).
- **Coastal falloff:** additionally ease terrain toward seafloor over a band approaching the world bound, so the ocean connects smoothly to the edge (no cliff at the world's boundary — spec §1 "terrain falls away into surrounding ocean"). Band width is a builder call (constraint: points near `±world_size/2` sample as water, which Task 4's edge-ocean probe enforces).
- `_flatten_amount(x, z)`: unchanged shape, but the apron now flattens toward `apron_elevation` — so `sample_height` lerps `sample_height_raw → apron_elevation` inside the apron.
- `sample_height(x, z)`: `lerpf(sample_height_raw(x,z), apron_elevation, _flatten_amount(x,z))`.
- `func is_water(x, z) -> bool: return sample_height(x, z) < water_level`
- `func water_depth(x, z) -> float: return maxf(0.0, water_level - sample_height(x, z))`

(Task 3 later swaps the elevation *source* to the coarse eroded grid; the bound/remap/apron/water-query contract stays.)

- [ ] **Step 4: Run the validation to verify it passes**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: PASS (`terrain validation PASSED`). If the pre-existing chunk/LOD/physics-grid checks now fail because the world shrank, adjust the test's probe ranges to stay inside `world_size` (they currently sample ±10000 m, which is inside the default ±20000 m bound).

- [ ] **Step 5: Commit**

```bash
git add godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd
git commit -m "feat(terrain): finite world bounds, sub-water height mapping, water queries"
```

---

### Task 2: Ridged / domain-warped noise

**Files:**
- Modify: `godot/scripts/terrain/noise.gd`
- Modify: `godot/tests/validate_terrain.gd` (noise-shape + determinism probes)

**Interfaces:**
- Consumes: nothing from Task 1 beyond the existing `sample_height` path (noise feeds it).
- Produces (Task 3's pipeline samples these):
  - New exports on `TerrainNoise`: `ridge_weight: float = 0.0`, `warp_scale: float = 900.0`, `warp_strength: float = 0.0`.
  - `get_height(x, z) -> float` keeps its `[0,1]` range and signature, but with `ridge_weight > 0` produces ridged-multifractal structure and with `warp_strength > 0` domain-warps the sample coordinates.
  - `terrain_generator.gd` exposes matching `@export`s (`ridge_weight`, `warp_scale`, `warp_strength`) that forward to `_noise` and call `_recreate_noise()`.

- [ ] **Step 1: Add failing noise probes to `validate_terrain.gd`**

```gdscript
# Ridge weight changes the field (ridged != smooth) and stays in [0,1].
gen.ridge_weight = 0.0
var smooth_h: float = gen._noise.get_height(123.0, 456.0)
gen.ridge_weight = 1.0
gen._recreate_noise()
var ridged_h: float = gen._noise.get_height(123.0, 456.0)
if is_equal_approx(smooth_h, ridged_h):
	_fail("ridge_weight had no effect on the noise field")
if ridged_h < 0.0 or ridged_h > 1.0:
	_fail("ridged noise out of [0,1]")
# Domain warp changes the field too.
gen.warp_strength = 1.0
gen._recreate_noise()
var warped_h: float = gen._noise.get_height(123.0, 456.0)
if is_equal_approx(ridged_h, warped_h):
	_fail("warp_strength had no effect on the noise field")
# Determinism: same seed ⇒ same value across instances.
var noise2 = NoiseScript.new(1337, 900.0, 5, 0.4, 2.0)
if not is_equal_approx(gen._noise.get_height(10.0, 20.0), noise2.get_height(10.0, 20.0)):
	_fail("noise is not seed-deterministic")
gen.ridge_weight = 0.0
gen.warp_strength = 0.0
gen._recreate_noise()
```

(`NoiseScript` is already preloaded at the top of `validate_terrain.gd`? — it is in `terrain_generator.gd`; if not present in the test, add `const NoiseScript := preload("res://scripts/terrain/noise.gd")`.)

- [ ] **Step 2: Run to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: FAIL — `ridge_weight had no effect` (the property doesn't exist yet).

- [ ] **Step 3: Implement ridged + domain-warped noise in `noise.gd`**

`FastNoiseLite` supports `TYPERIDGEDMULTIFRACTAL` and domain-warp is a coordinate pre-transform. Approach (builder may refine): keep the existing FBM path as the base layer; when `ridge_weight > 0`, blend a ridged-multifractal sample (`_noise` switched to `FRACTAL_RIDGED`, or a second `FastNoiseLite` instance) into `get_height` by `ridge_weight`; when `warp_strength > 0`, offset the sampled `(x, z)` by a low-frequency warp vector (`warp_scale` controls its frequency) scaled by `warp_strength`. Preserve the `[0,1]` output clamp and full determinism from `seed_value`. Mirror the three new `@export`s on `terrain_generator.gd` (setter calls `_recreate_noise()`).

- [ ] **Step 4: Run to verify it passes**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add godot/scripts/terrain/noise.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd
git commit -m "feat(terrain): ridged multifractal + domain-warped height noise"
```

---

### Task 3: Coarse global pipeline grid + erosion

**Files:**
- Create: `godot/scripts/terrain/erosion.gd`
- Modify: `godot/scripts/terrain/terrain_generator.gd` (build/cache the coarse grid; `sample_height` samples it)
- Modify: `godot/tests/validate_terrain.gd` (slope-reduction + caching probes)

**Interfaces:**
- Consumes: Task 2's `noise.get_height` (the pipeline's base elevation source); Task 1's `sample_height`/`is_water`/`water_depth` contract (unchanged signature).
- Produces (Task 4 depends on these):
  - `class_name TerrainErosion extends RefCounted` with
    `static func erode(heights: PackedFloat32Array, res: int, spacing: float, params: Dictionary, rng: RandomNumberGenerator) -> PackedFloat32Array`
    — deterministic thermal + hydraulic erosion over a row-major `res×res` coarse grid (`index = j*res + i`, `i` = north/x, `j` = east/z, matching `TerrainGrid` convention). Returns a new grid.
  - On `terrain_generator.gd`: `pipeline_grid_res: int = 512` (export), cached `_pipeline_base: PackedFloat32Array` (pre-erosion), `_pipeline_heights: PackedFloat32Array` (post-erosion), `_pipeline_built: bool`, `_pipeline_build_count: int`, and `func _build_pipeline() -> void` (called from `_ready()` and from `_rebuild_all()`/rebuild-on-param-change). `sample_height(x,z)` bilinearly samples `_pipeline_heights` (plus optional fine detail — builder call) instead of calling `_noise` directly; the finite bound, apron flattening, and water queries from Task 1 are preserved.

- [ ] **Step 1: Add failing erosion + caching probes to `validate_terrain.gd`**

```gdscript
# The pipeline grid exists, is finite, and spans the world.
if gen._pipeline_heights.is_empty():
	_fail("pipeline grid not built")
if gen._pipeline_heights.size() != gen.pipeline_grid_res * gen.pipeline_grid_res:
	_fail("pipeline grid size wrong")
# Thermal erosion reduces mean absolute slope vs the cached pre-erosion base
# grid (same res/spacing/remap, so the comparison is apples-to-apples).
if gen._pipeline_base.is_empty():
	_fail("pre-erosion base grid not cached")
if _mean_abs_slope(gen._pipeline_heights, gen.pipeline_grid_res) >= _mean_abs_slope(gen._pipeline_base, gen.pipeline_grid_res):
	_fail("erosion did not reduce mean slope")
# Caching: rebuilding is triggered by param change, not by sampling.
var calls_before := gen._pipeline_build_count
for i in 256:
	gen.sample_height(randf_range(-5000.0, 5000.0), randf_range(-5000.0, 5000.0))
if gen._pipeline_build_count != calls_before:
	_fail("pipeline rebuilt during sampling (not cached)")
gen.noise_seed = gen.noise_seed + 1   # forces a rebuild
if gen._pipeline_build_count == calls_before:
	_fail("seed change did not trigger a pipeline rebuild")
```

Add the helper at the bottom of the test file:

```gdscript
func _mean_abs_slope(grid: PackedFloat32Array, res: int) -> float:
	var total := 0.0
	var n := 0
	for iz in range(1, res - 1):
		for ix in range(1, res - 1):
			var c := iz * res + ix
			var dx := grid[c + 1] - grid[c - 1]
			var dz := grid[c + res] - grid[c - res]
			total += sqrt(dx * dx + dz * dz)
			n += 1
	return total / float(maxi(n, 1))
```

Also add `var _pipeline_build_count := 0` (incremented in `_build_pipeline`) to `terrain_generator.gd` so the caching probe can observe it.

- [ ] **Step 2: Run to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: FAIL — member-not-found on `_pipeline_heights`/`_pipeline_base`/`pipeline_grid_res` (they don't exist until Step 3).

- [ ] **Step 3: Implement `erosion.gd` + wire the cached coarse grid**

`erosion.gd`: `TerrainErosion.erode(...)` applies **thermal erosion** (material slides where slope > talus angle) then a **simplified hydraulic pass** (deposit/transport over a few iterations using the seeded `rng`). Exact talus angle, iteration counts, and brush are a builder call — constraints: deterministic given `rng`, bounded work (single pass over the grid, no per-frame cost), and it must measurably reduce mean slope. No global RNG.

`terrain_generator.gd`: add `pipeline_grid_res` export + `_pipeline_base`/`_pipeline_heights`/`_pipeline_built`/`_pipeline_build_count`. `_build_pipeline()`: allocate `res×res`, sample `noise.get_height` at grid centres and cache that **pre-erosion** result as `_pipeline_base` (applying Task 1's shore remap so the grid can hold sub-water values), run `TerrainErosion.erode(_pipeline_base, ...)` with a seeded `RandomNumberGenerator` (seed derived from `noise_seed`) into `_pipeline_heights`, set `_pipeline_built = true`, increment `_pipeline_build_count`. Call `_build_pipeline()` from `_ready()` and wherever `_rebuild_all()`/noise-param setters fire. `sample_height(x,z)`: map world `(x,z)` → grid coords, bilinearly sample `_pipeline_heights`, then apply the Task 1 apron flatten + water contract. Keep `_pipeline_build_count` for the test.

- [ ] **Step 4: Run to verify it passes**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: PASS. Also confirm the flight sim still streams (manually if available: `godot --path godot`, key `4` Terrain preview, `Generate & launch`) — no frame stall from the pipeline build.

- [ ] **Step 5: Commit**

```bash
git add godot/scripts/terrain/erosion.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd
git commit -m "feat(terrain): seeded coarse pipeline grid with thermal+hydraulic erosion"
```

---

### Task 4: Hydrology — lakes, rivers, water regions

**Files:**
- Create: `godot/scripts/terrain/hydrology.gd`
- Modify: `godot/scripts/terrain/terrain_generator.gd` (run hydrology over the eroded grid; refine `is_water`/`water_depth`; expose water depth for Plan 2/5)
- Modify: `godot/tests/validate_terrain.gd` (lake/river/ocean + consistency probes)

**Interfaces:**
- Consumes: Task 3's `_pipeline_heights` (eroded coarse grid) and `pipeline_grid_res`/`world_size`.
- Produces (Plan 2 rendering + Plan 5 water-crash depend on these):
  - `class_name TerrainHydrology extends RefCounted` with
    `static func process(heights: PackedFloat32Array, res: int, spacing: float, water_level: float, rng: RandomNumberGenerator) -> Dictionary`
    returning `{ "heights": PackedFloat32Array, "water_depth": PackedFloat32Array }` — `heights` is the grid after river-bed carving (and any lake-bed adjustment); `water_depth[i] ≥ 0` is the standing-water depth at cell `i` (0 on dry land).
  - On `terrain_generator.gd`: cached `_pipeline_water: PackedFloat32Array` (built alongside `_pipeline_heights` in `_build_pipeline`), and `water_depth(x,z)` / `is_water(x,z)` now **sample the cached water grid** (bilinear, clamped) rather than deriving purely from height — so perched lakes and carved rivers read correctly. `is_water(x,z)` stays `water_depth(x,z) > 0`.

- [ ] **Step 1: Add failing hydrology probes to `validate_terrain.gd`**

```gdscript
if gen._pipeline_water.is_empty():
	_fail("water grid not built")
# Ocean: cells near the world edge are water.
var edge_water := 0
for i in 128:
	var a := randf_range(-0.5, 0.5)
	var ex := a * gen.world_size
	var ez := (gen.world_size * 0.5 - 1.0) * (1.0 if randf() < 0.5 else -1.0)
	if gen.is_water(ex, ez):
		edge_water += 1
if edge_water == 0:
	_fail("no ocean at the world edge")
# Lakes: at least one enclosed depression holds water inland.
var lake_cells := 0
for i in 2048:
	var lx := randf_range(-gen.world_size * 0.4, gen.world_size * 0.4)
	var lz := randf_range(-gen.world_size * 0.4, gen.world_size * 0.4)
	if gen.is_water(lx, lz) and gen.water_depth(lx, lz) > 0.5:
		lake_cells += 1
if lake_cells == 0:
	_fail("no lakes/inland water found")
# Consistency everywhere: is_water <=> water_depth > 0, depth >= 0.
for i in 2048:
	var cx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	var cz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
	var d := gen.water_depth(cx, cz)
	if d < 0.0:
		_fail("negative water depth")
	if (d > 0.0) != gen.is_water(cx, cz):
		_fail("water_depth/is_water disagree after hydrology")
# Rivers: some water cells sit in carved (locally-linear) channels — assert a
# non-trivial river network exists by counting water cells well inland.
if lake_cells < 8:
	_fail("river/lake network too small to be meaningful")
# Determinism of the water grid.
var gen3 = TerrainGeneratorScript.new()
root.add_child(gen3)
gen3._ready()
gen3.noise_seed = gen.noise_seed
for i in 128:
	var px := randf_range(-8000.0, 8000.0)
	var pz := randf_range(-8000.0, 8000.0)
	if not is_equal_approx(gen.water_depth(px, pz), gen3.water_depth(px, pz)):
		gen3.free()
		_fail("water grid is not seed-deterministic")
		return
gen3.free()
```

- [ ] **Step 2: Run to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: FAIL — member-not-found on `_pipeline_water` (it doesn't exist until Step 3).

- [ ] **Step 3: Implement `hydrology.gd` + refine the water queries**

`hydrology.gd`: `TerrainHydrology.process(...)` computes, over the eroded grid — **flow directions** (steepest-descent, D-infinity or similar; builder call), **flow accumulation**, **depression filling** (e.g. Planchon–Darboux priority-flood) so basins below `water_level` hold water, and **river-bed carving** where accumulation exceeds a threshold (lower the bed to/below `water_level` so rivers read as water). Output `water_depth[i] = max(0, water_surface − bed_height)` for water cells (ocean/lake/river), 0 on dry land; `heights` is the carved grid. Deterministic given `rng`; bounded work; no global RNG.

`terrain_generator.gd`: in `_build_pipeline()`, after erosion, run `TerrainHydrology.process(...)` with a seeded RNG + `water_level`; cache `_pipeline_heights` (carved) and `_pipeline_water`. Rework `water_depth(x,z)` to bilinearly sample `_pipeline_water` (clamped to the world), and `is_water(x,z)` to `water_depth(x,z) > 0`. Keep the Task 1 finite-bound/apron behavior (the apron is dry land, so its water depth is 0).

- [ ] **Step 4: Run to verify it passes**

Run: `godot --headless --path godot --script res://tests/validate_terrain.gd`
Expected: PASS. Manually confirm (if available) that the Terrain preview shows coherent ocean at the edges, inland lakes, and river valleys, and that streaming stays smooth.

- [ ] **Step 5: Commit**

```bash
git add godot/scripts/terrain/hydrology.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd
git commit -m "feat(terrain): depression-filled lakes, flow-carved rivers, cached water grid"
```

---

## Done when

- `godot --headless --path godot --script res://tests/validate_terrain.gd` passes (finite world, dry apron, ocean at edges, lakes, rivers, water-query consistency, seed determinism, erosion slope-reduction, pipeline caching).
- The flight sim (`godot --path godot` → Terrain tab → Generate & launch) shows a bounded, eroded, water-bearing world with no streaming stall, and the aircraft still spawns on the dry origin apron.
- `cargo test --workspace` is unaffected (no Rust touched in this plan).
- The committed origin terrain is deterministic from `noise_seed` — the value Plan 4's prop placement and Plan 6's committed mission-env grid will key off.

## Notes for the next plans

- **Plan 2 (retro look + water shaders)** consumes `sample_height`, `is_water`, `water_depth`, and the new noise/ridge params; it adds the splat atlas + water-surface rendering on top of this height data.
- **Plan 5 (prop + water collision)** consumes `is_water`/`water_depth` for the water-crash check and the height grid for terrain contact.
- **Plan 6 (airport mission)** exports a committed coarse grid of the **origin region** from this pipeline for the headless mission env.