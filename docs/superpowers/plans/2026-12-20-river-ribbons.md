# River Ribbons (v0.5.0 Plan 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render rivers as visible water-surface ribbons — deterministic, retro-pixelated, generator-owned (preview == flight), causeway-damming respected.

**Architecture:** A pure/static `river_ribbons.gd` module **generates synthetic river paths** (amended 2026-12-20: seeded descent paths from highland sources with meander — the default world's archipelago drainage cannot concentrate flow into traceable rivers; see the design doc's Amendment) and builds one merged `ArrayMesh` (quads lifted above the terrain, width growing downstream, arc-length UVs). `TerrainGenerator` owns a `RiverRibbons` MeshInstance3D child (like `WaterSurface`), rebuilt at the end of every debounced `_build_pipeline()`. A sibling `river_pixel.gdshader` scrolls the retro pixel pattern along the flow direction (UV.x = arc length).

**Tech Stack:** Godot 4.8, GDScript, `.gdshader`, runtime-generated `ArrayMesh` (no binary assets).

**Spec:** `docs/superpowers/specs/2026-12-20-river-ribbons-design.md` (approved 2026-12-20; **Amendment 2026-12-20: synthetic rivers**, user decision after measurement falsified D8 tracing). Scope: rivers only — foam + ocean/world-shape tuning deferred "for now". Parent vision: `2026-12-20-terrain-world-0.5.0-design.md` §2.

## Global Constraints

- **Offline-only.** Everything generated in code from seeds; no network, no binary assets.
- **Seed-deterministic.** Same seed ⇒ identical paths and identical mesh arrays, every run.
- **MIT-clean.** No GPL code linked.
- **"Clean pixelated," not PS1.** Nearest/quantised look, no affine warp/jitter/dither; terrain + runway readability unchanged.
- **Don't regress Plan 1/2.** `validate_terrain.gd` (seeded), `validate_water.gd`, `validate_textures.gd` stay green; height/water data semantics unchanged (ribbons are a render layer above them).
- **Bounded cost.** Path generation is O(sources × max_length) inside the existing debounced pipeline; must not stall chunk streaming.
- **Causeway damming.** No river cell — and therefore no ribbon quad — inside the apron ring (`_flatten_amount > 0`).
- **No Rust changes.** Godot/GDScript/shaders only; the physics seam is untouched.
- **Headless verification pattern.** Tests are `extends SceneTree` scripts run with `godot --headless --path godot --script res://tests/<name>.gd`; guard every new member with a `get(...) == null → _fail` check (a runtime member error aborts before `quit()` and the headless run hangs until timeout); reach new `class_name` scripts via `load()`/`preload` (headless runs don't register them); avoid `:=` on dynamically-typed or generic-Array values; **Godot 4 has no `PackedBoolArray`** (use generic `Array`); `load()` on a parse-erroring script returns a broken non-null object, so guards must also cover "file exists but lacks the API" (run RED against the file absent — `Script.has_method()` does see static funcs, verified); **`ArrayMesh` normal roundtrip perturbs exact up-normals by -2^-16** (engine behaviour — compare normals with a small tolerance, never `==`); `add_surface_from_arrays` takes an **Array** indexed by `Mesh.ARRAY_*`, not a Dictionary; `RandomNumberGenerator` has **no `shuffle`** in Godot 4 (`Array.shuffle()` is unseeded — hand-roll a seeded Fisher-Yates).

## Review Focus

Failure modes the spec implies that headless tests can't fully catch — each is pinned to a task test and/or the Task 4 user checkpoint:

1. **Rivers unreadable from the air** (too thin/sparse/short to act as valley guides) → path-count/length tests (Task 1) + width-bounds tests (Task 2) + Task 4 checkpoint.
2. **Ribbons float or z-fight** against the terrain at distance → `LIFT` constant + Task 4 checkpoint (headless can't judge; keep LIFT a named tuning knob).
3. **Ribbons over the apron/runway** (causeway-damming violation) → Task 1 tests (no path cell in the ring) + Task 2 mesh test (no vertex in the ring) + Task 4 checkpoint.
4. **Generator bugs** — paths that ascend, enter water, leave the world, or loop → Task 1 property tests (strict descent, water/border/ring exclusion, termination validity) on a synthetic cone AND the real world.
5. **Ribbon build stalls streaming** → O(sources × max_length) bound + a generous time guard in `validate_rivers.gd` + Task 4 perf note.

(Determinism is pinned by Task 1's two-run equality test; preview == flight is structural — the generator owns the ribbons node exactly like the water plane.)

## File Structure

- Create `godot/scripts/terrain/river_ribbons.gd` (`class_name RiverRibbons`, reached via `load`/preload) — pure/static: `generate_rivers`, `width_at`, `cell_center`, `build_ribbon_mesh`.
- Create `godot/shaders/river_pixel.gdshader` — opaque, flow-scrolling retro pixel shader driven by arc-length UVs.
- Modify `godot/scripts/terrain/terrain_generator.gd` — `_rebuild_ribbons()` at the end of `_build_pipeline()`; own a `RiverRibbons` MeshInstance3D child; store `_river_paths` (Plan 5 input).
- Create `godot/tests/validate_rivers.gd` — synthetic-cone + real-world generator/mesh property tests.
- Modify `godot/tests/validate_terrain.gd` — generator-integration probe (ribbons node exists with a non-empty mesh; survives regenerate).

---

### Task 1: Synthetic river generator

**Files:**
- Create: `godot/scripts/terrain/river_ribbons.gd`
- Test: `godot/tests/validate_rivers.gd` (new)

**Interfaces:**
- Consumes: nothing earlier (first task).
- Produces (Tasks 2–3 rely on these exact names/signatures):
  - `RiverRibbons.generate_rivers(heights: PackedFloat32Array, water_level: float, res: int, seed_value: int, h_min: float, is_blocked: Callable, params: Dictionary = {}) -> Array` — Array of `PackedInt32Array` paths (index-space algorithm; world coords are the mesh builder's job via `cell_center`) (cell-index chains, source → mouth), deterministic. `is_blocked: Callable(cell: int) -> bool` excludes cells (the apron ring). `params` keys (all optional): `source_count` (default 48), `source_spacing` (default 8, Chebyshev distance in cells), `max_length` (default 64 cells), `meander_amp` (default 2.0, metres of jitter added to candidate scores), `turn_cost` (default 1.0, metres per radian of heading change). **No length filtering** — speckle filtering is the mesh builder's job (`MIN_REACH`).
  - Algorithm: sources = unblocked cells with `heights[i] >= h_min`, shuffled with a `RandomNumberGenerator` seeded `seed_value`, greedily accepted with spacing ≥ `source_spacing` up to `source_count`. Per source (accept order): walk up to `max_length` steps; valid steps = unblocked in-world 8-neighbours with `heights[n] < heights[cur] and heights[n] >= water_level` (never ascend, never enter water); score each valid `n` by `heights[n] + rng.randf() * meander_amp + turn_cost * angle(heading, n - cur)`; pick the lowest score; update heading. One RNG, fixed consumption order ⇒ deterministic. Strict descent ⇒ no loops. A path ends at: shore (no valid step — all lower neighbours are below `water_level`), border, sink (local minimum), blocked cell, or `max_length`.
  - `RiverRibbons.width_at(t: float) -> float` — `lerp(MIN_WIDTH, MAX_WIDTH, clampf(t, 0.0, 1.0))` (t = 0 at source → 1 at mouth).
  - `RiverRibbons.cell_center(ix: int, iz: int, res: int, world_size: float) -> Vector2` — `x = (float(ix) / float(res - 1) - 0.5) * world_size`, `z` likewise (the single grid→world mapping, shared with the mesh builder; matches `_build_pipeline`).
  - Constants: `MIN_REACH := 3`, `LIFT := 0.3`, `MIN_WIDTH := 2.0`, `MAX_WIDTH := 14.0`.

- [ ] **Step 1: Write the failing test** — `validate_rivers.gd` (`extends SceneTree`, `_init → _run.call_deferred`, `_fail`/`_pass` with quit codes, guards per Global Constraints). Sections:
  - *Guard:* `load("res://scripts/terrain/river_ribbons.gd")` null → `_fail` (runtime load; a top-level preload of a missing file breaks the test's own load).
  - *Synthetic cone:* `res := 16`, `heights[ix + iz*16] = 400.0 - 25.0 * maxi(absi(ix - 8), absi(iz - 8))`, `water_level := -1000.0`, `h_min := 300.0`, `params = {"source_count": 8, "source_spacing": 4}` → paths ≥ 1; every path strictly descends; every cell ≥ `water_level`; every path ends at a border cell (`ix` or `iz` ∈ {0, 15}) or satisfies the termination invariant (no valid next step exists).
  - *Blocked ring:* `is_blocked` = Chebyshev distance == 6 from the cone centre → no path contains a blocked cell.
  - *Determinism:* same `seed_value` twice → identical arrays; seed 1 vs seed 2 → different (chosen pair verified once, then frozen).
  - *`width_at`:* `width_at(0.0) == MIN_WIDTH`, `width_at(1.0) == MAX_WIDTH`, monotone across 0.25/0.5/0.75.
  - *Real world:* build the generator (preload `terrain_generator.gd`, `root.add_child`, `gen._ready()`, `gen._build_pipeline()`); `h_min = gen.water_level + 0.30 * gen.height_multiplier`; ring callable = cell → `gen._flatten_amount(x, z) > 0.0` via `cell_center`; `generate_rivers(gen._pipeline_heights, gen.water_level, gen.pipeline_grid_res, gen.noise_seed, h_min, callable)` → paths ≥ 1; strict descent; all cells ≥ `water_level`; no cell with `flatten > 0`; termination invariant; same-seed determinism; print path count + longest path.

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_rivers.gd` → FAIL at the guard (file absent — the superseded tracer draft is deleted before the RED run; ledger ruling). Must be a clean `_fail`, not a hang.

- [ ] **Step 3: Implement** — `river_ribbons.gd`: `generate_rivers` exactly per the interface (source candidates → seeded shuffle → greedy spacing accept → meandered descent walks), `width_at`, `cell_center`. Pure/static; no mesh; generic `Array`s for bool/float collections (no `PackedBoolArray` in Godot 4).

- [ ] **Step 4: Run to verify it passes** — `validate_rivers.gd` → PASS; also re-run `validate_terrain.gd` + `validate_water.gd` + `validate_textures.gd` (no regressions — nothing they exercise changed).

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/river_ribbons.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): synthetic river generator — seeded descent paths (Plan 3 Task 1)"`

---

### Task 2: Ribbon mesh builder

**Files:**
- Modify: `godot/scripts/terrain/river_ribbons.gd` (add `build_ribbon_mesh`)
- Test: `godot/tests/validate_rivers.gd` (extend)

**Interfaces:**
- Consumes: Task 1's `generate_rivers`, `width_at`, `cell_center`, `MIN_REACH`, `LIFT`, `MIN_WIDTH`/`MAX_WIDTH`.
- Produces (Task 3 relies on this): `RiverRibbons.build_ribbon_mesh(paths: Array, heights: PackedFloat32Array, res: int, world_size: float) -> ArrayMesh` — one merged `PRIMITIVE_TRIANGLES` surface; skips paths shorter than `MIN_REACH` (speckle filtering — `generate_rivers` returns all paths). Per path, per consecutive cell pair: one quad — endpoints offset ±width/2 along the XZ perpendicular of the segment, `width = width_at(i/(len-1))` / `width_at((i+1)/(len-1))`; `y = heights[cell] + LIFT` per endpoint; skip nothing else (generation already excluded blocked cells). Arrays: `ARRAY_VERTEX`, `ARRAY_NORMAL` (all `(0,1,0)`), `ARRAY_TEX_UV` (u = cumulative arc length in metres along the path, v = 0/1 across), `ARRAY_INDEX`. Deterministic: identical inputs ⇒ byte-identical arrays. No `apron_skip` parameter — the ring is excluded at generation; the test asserts no ring vertices.

- [ ] **Step 1: Write the failing test** — extend `validate_rivers.gd`: generate real-world paths (as in Task 1), then:
  - `build_ribbon_mesh(paths, heights, res, world_size)` → mesh non-null; from `surface_get_arrays(0)`: `verts > 0`, `verts % 4 == 0`, `idx.size() == verts / 4 * 6`, UV array present, u strictly increases along the first path's quads.
  - **Ring assertion:** no vertex with `abs(x) < 1793.0 and abs(z) < 593.0` (the apron ring interior, shrunk by `MAX_WIDTH/2` for the lateral half-width offsets of quad endpoints from allowed cell centres; ledger ruling).
  - `MIN_REACH` filter: synthetic paths `[[0], [0,1], [0,1,2,3]]` (tiny res) → only the 4-cell path produces geometry (`verts == 12`: 3 segments × 4 verts — the original brief's `8` was an arithmetic slip; ledger ruling).
  - Width bounds: `width_at` outputs across real path lengths stay within `[MIN_WIDTH, MAX_WIDTH]` (direct asserts, not via mesh).
  - Determinism: two builds → identical vertex/index arrays.
  - Time guard: `generate_rivers` + `build_ribbon_mesh` on the real world complete in < 5000 ms (generous O(n²)-canary; print the measured ms).

- [ ] **Step 2: Run to verify it fails** — → FAIL (`build_ribbon_mesh` not defined). Clean `_fail` guard.

- [ ] **Step 3: Implement** `build_ribbon_mesh` per the interface. Quad winding consistent (CCW seen from +Y) even though the shader culls nothing; merge all paths into one surface in path order.

- [ ] **Step 4: Run to verify it passes** — `validate_rivers.gd` → PASS.

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/river_ribbons.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): merged ribbon strip-mesh with downstream-widening quads (Plan 3 Task 2)"`

---

### Task 3: Ribbon shader + generator wiring

**Files:**
- Create: `godot/shaders/river_pixel.gdshader`
- Modify: `godot/scripts/terrain/terrain_generator.gd` (preload block ~line 19; `_build_pipeline` end; new fields + `_rebuild_ribbons` + `_cell_blocked`)
- Test: `godot/tests/validate_terrain.gd` (extend with the integration probe)

**Interfaces:**
- Consumes: Task 2's `build_ribbon_mesh`; Task 1's `generate_rivers`, `cell_center`.
- Produces: generator fields `_river_paths: Array` (comment: Plan 5 carving + water crash consume these), `_ribbons: MeshInstance3D` (node name `"RiverRibbons"`, child of the generator); `const RiverRibbonsScript := preload("res://scripts/terrain/river_ribbons.gd")`; `const RIVER_SHADER_PATH := "res://shaders/river_pixel.gdshader"`; `const RIVER_SOURCE_HEIGHT_FRAC := 0.30` (tuning knob: `h_min = water_level + frac * height_multiplier`); `func _cell_blocked(cell: int) -> bool` (`_flatten_amount` at `cell_center > 0`).

- [ ] **Step 1: Write the failing test** — extend `validate_terrain.gd` (after the water sync-path probe): guard `gen.get("_river_paths") == null → _fail`; force a pipeline build (`gen._build_pipeline()` if `gen._pipeline_built` is false, else rely on the existing build); assert `gen.get_node_or_null("RiverRibbons")` exists, has a `mesh` with ≥ 1 triangle, and its `material_override` is a `ShaderMaterial` whose shader loads; then `gen.regenerate(); gen._process(0.5)` (past the debounce) → ribbons still present with a non-empty mesh (rebuilt, not stale/freed).

- [ ] **Step 2: Run to verify it fails** — → FAIL (no `_river_paths` / no `RiverRibbons` node). Clean `_fail` guard, not a hang.

- [ ] **Step 3: Implement the shader** — `river_pixel.gdshader`: `shader_type spatial; render_mode cull_disabled;` (opaque — the river bed is uncarved terrain; transparency would show grass through the ribbon). Uniforms mirroring `water_pixel.gdshader`'s palette: `deep_color`, `shallow_color` (same source_color values), `pixel_world_size = 2.0` (metres per retro pixel), `scroll_speed = 2.0`. Fragment: `vec2 q = floor(vec2(UV.x - TIME * scroll_speed, UV.y) / pixel_world_size);` → the same fract-based hash as `water_pixel.gdshader` → `ALBEDO = mix(deep_color, shallow_color, n);` (no ALPHA). UVs come from the mesh (u = arc length, v = across).

- [ ] **Step 4: Implement the wiring** — in `terrain_generator.gd`: add the consts/fields above; add `_rebuild_ribbons()` called at the very end of `_build_pipeline()` (after `_pipeline_build_count += 1`): skip if the grid size doesn't match `pipeline_grid_res * pipeline_grid_res` (same fallback pattern as `water_depth`); build via exactly:
  ```gdscript
  var h_min := water_level + RIVER_SOURCE_HEIGHT_FRAC * height_multiplier
  var paths := RiverRibbonsScript.generate_rivers(_pipeline_heights, water_level, pipeline_grid_res, noise_seed, h_min, Callable(self, "_cell_blocked"))
  _river_paths = paths
  var rib_mesh := RiverRibbonsScript.build_ribbon_mesh(paths, _pipeline_heights, pipeline_grid_res, world_size)
  ```
  lazily spawn the `"RiverRibbons"` MeshInstance3D child (pattern of `_ensure_water`, but mesh-only — no separate node script); assign the `ShaderMaterial` with a `push_warning` + skip on shader-load failure (loud, matching `water_surface.gd`); comment that ribbons are generator-owned so preview == flight, and that `_river_paths` is the Plan 5 input. Teardown needs no change (child of the generator).

- [ ] **Step 5: Run to verify it passes** — `validate_terrain.gd` → PASS (with the new probe); full suite: `validate_terrain.gd`, `validate_water.gd`, `validate_textures.gd`, `validate_rivers.gd` all PASS. Also headless scene-load: `godot --headless --path godot --quit-after 3` (project) and `godot --headless --path godot res://scenes/flight_sim.tscn --quit-after 5` (the Plan-2-review recipe) — zero errors.

- [ ] **Step 6: Commit** — `git add godot/shaders/river_pixel.gdshader godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): river ribbon shader + generator-owned RiverRibbons node (Plan 3 Task 3)"`

---

### Task 4: Visual checkpoint + river tuning

**Files:**
- Modify (only if tuning says so): `godot/scripts/terrain/terrain_generator.gd` (`RIVER_SOURCE_HEIGHT_FRAC`), `godot/scripts/terrain/river_ribbons.gd` (default `params` values, `width_at` curve, `LIFT`, `MIN_REACH`)
- Test: none new — the suite stays the gate; the user's eyes are the checkpoint.

**Interfaces:**
- Consumes: Tasks 1–3 (rivers on screen in preview + flight).
- Produces: tuned defaults + ledger records of every iteration (what changed, what it looked like).

- [ ] **Step 1: Full suite green** — all four validate scripts PASS (seeded terrain is deterministic; re-run `validate_terrain.gd` twice).

- [ ] **Step 2: Visual checkpoint (user)** — `godot --path godot` → Terrain tab + Generate & launch. Check: rivers visible as blue pixelated ribbons running downhill from highlands to ocean/lakes, widening downstream, meandering; **no ribbon on the apron/runway**; no floating/z-fighting at distance; no streaming stall; console clean (shader compiles). User reports; iterate.

- [ ] **Step 3: Tuning iterations (as the user's report requires)** — knobs: river count (`source_count` 48), source altitude (`RIVER_SOURCE_HEIGHT_FRAC` 0.30), spacing (`source_spacing` 8), length (`max_length` 64), wiggle (`meander_amp` 2.0 / `turn_cost` 1.0), width curve (`width_at`), surface lift (`LIFT` 0.3), speckle (`MIN_REACH` 3). Too few/many rivers → source knobs; straight/jittery paths → meander knobs; thin/fat → width; floating/sinking → LIFT. **Every iteration is recorded in the plan ledger**: value changed → what it looked like. (The old I2 `river_threshold` item is subsumed — synthetic rivers don't use it.)

- [ ] **Step 4: Commit** — any tuning changes; `git commit -m "feat(terrain): tune river source/meander/width against the rendered look (Plan 3 Task 4)"` (skip if no changes were needed).

---

## Done when

- All four validate scripts pass headless (terrain seeded/deterministic); both scene loads clean.
- Rivers render as descending, downstream-widening, meandering ribbons in preview **and** flight (structural — one generator-owned code path), none over the apron ring.
- The user smoke-test confirms readability, no artifacts, no stalls; source/meander/width tuned with iterations recorded.
- Plan 1/2 data semantics unchanged; foam, ocean tuning, water crash, and river-bed carving remain explicitly out (Plan 5 / later).

## Notes for Plan 5 (water crash + carving)

- The generator stores `_river_paths` (Array of cell-index chains) — river-bed carving ("encode beds below `water_level` in the grid", spec §6) can incise along these paths directly.
- Synthetic rivers are **visual-only**: `is_water`/`water_depth` do not know about them (the water grid is untouched). Plan 5 decides whether river contact uses `_river_paths` + a width query or carved beds in the height grid.
- The apron-ring exclusion is enforced at generation (no path cell inside the ring) — a water-crash check built on the paths inherits the causeway-damming behaviour for free.

## Left to the builder

- Exact shuffle/greedy-accept and walk implementation details (the algorithm contract is fixed; the code is not).
- Termination-invariant helper structure in the test.
- Tuning values beyond the starting points given (all are named constants/params).