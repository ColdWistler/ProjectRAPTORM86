# River Ribbons (v0.5.0 Plan 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render rivers as visible water-surface ribbons along the existing D8 flow-accumulation paths — deterministic, retro-pixelated, generator-owned (preview == flight), with causeway damming respected.

**Architecture:** A pure/static `river_ribbons.gd` module traces river reaches from the hydrology outlet grid (claim-on-first-touch, O(n)) and builds one merged `ArrayMesh` (quads lifted above the terrain, width from flow accumulation, arc-length UVs). `TerrainGenerator` owns a `RiverRibbons` MeshInstance3D child (like `WaterSurface`), rebuilt at the end of every debounced `_build_pipeline()`. A sibling `river_pixel.gdshader` scrolls the retro pixel pattern along the flow direction (UV.x = arc length).

**Tech Stack:** Godot 4.8, GDScript, `.gdshader`, runtime-generated `ArrayMesh` (no binary assets).

**Spec:** `docs/superpowers/specs/2026-12-20-river-ribbons-design.md` (approved 2026-12-20; scope: rivers only — foam + ocean/world-shape tuning deferred "for now"). Parent vision: `docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md` §2.

## Global Constraints

- **Offline-only.** Everything generated in code from seeds; no network, no binary assets.
- **Seed-deterministic.** Same seed ⇒ identical reaches and identical mesh arrays, every run.
- **MIT-clean.** No GPL code linked.
- **"Clean pixelated," not PS1.** Nearest/quantised look, no affine warp/jitter/dither; terrain + runway readability unchanged.
- **Don't regress Plan 1/2.** `validate_terrain.gd` (seeded), `validate_water.gd`, `validate_textures.gd` stay green; height/water data semantics unchanged (ribbons are a render layer above them).
- **Bounded cost.** Trace + mesh build are one pass over river cells inside the existing debounced pipeline; must not stall chunk streaming.
- **Causeway damming.** No ribbon quad over the apron ring's lifted dry ground (`_flatten_amount > 0`).
- **No Rust changes.** Godot/GDScript/shaders only; the physics seam is untouched.
- **Headless verification pattern.** Tests are `extends SceneTree` scripts run with `godot --headless --path godot --script res://tests/<name>.gd`; guard every new member with a `get(...) == null → _fail` check (a runtime member error aborts before `quit()` and the headless run hangs until timeout); reach new `class_name` scripts via `preload` consts (headless runs don't register them); avoid `:=` on dynamically-typed or generic-Array values.

## Review Focus

Failure modes the spec implies that headless tests can't fully catch — each is pinned to a task test and/or the Task 4 user checkpoint:

1. **Rivers unreadable from the air** (too thin/sparse/short to act as valley guides) → width-bounds + reach-count tests (Tasks 1–2) + Task 4 checkpoint.
2. **Ribbons float or z-fight** against the terrain at distance → `LIFT` constant + Task 4 checkpoint (headless can't judge; keep LIFT a named tuning knob).
3. **Ribbons over the apron/runway** (causeway-damming violation) → Task 2 mesh test with an apron-skip callable + Task 4 checkpoint.
4. **Tracer bugs** — uphill reaches, mid-slope terminations, double-claimed or missed river cells → Task 1 property tests (descent / termination / exact coverage) on a synthetic grid AND the real default world.
5. **Ribbon build stalls streaming** → O(n) bound by construction + a generous time guard in `validate_rivers.gd` + Task 4 perf note.

(Determinism is pinned by Task 1's two-run equality test; preview == flight is structural — the generator owns the ribbons node exactly like the water plane.)

## File Structure

- Modify `godot/scripts/terrain/hydrology.gd` — add `river_threshold(n)` as the single source; `process()` also returns the outlet + accumulation grids and the threshold.
- Create `godot/scripts/terrain/river_ribbons.gd` (`class_name RiverRibbons`, reached via preload) — pure/static: `trace_rivers`, `width_for`, `build_ribbon_mesh`.
- Create `godot/shaders/river_pixel.gdshader` — opaque, flow-scrolling retro pixel shader driven by arc-length UVs.
- Modify `godot/scripts/terrain/terrain_generator.gd` — store the new grids; `_rebuild_ribbons()` at the end of `_build_pipeline()`; own a `RiverRibbons` MeshInstance3D child.
- Create `godot/tests/validate_rivers.gd` — synthetic-grid + real-world tracer/mesh property tests.
- Modify `godot/tests/validate_terrain.gd` — generator-integration probe (ribbons node exists with a non-empty mesh; survives regenerate).

---

### Task 1: Hydrology plumbing + river tracing

**Files:**
- Modify: `godot/scripts/terrain/hydrology.gd` (`process()` lines ~21–71; return dict line ~71)
- Create: `godot/scripts/terrain/river_ribbons.gd`
- Test: `godot/tests/validate_rivers.gd` (new)

**Interfaces:**
- Consumes: nothing earlier (first task).
- Produces (Tasks 2–3 rely on these exact names/signatures):
  - `TerrainHydrology.river_threshold(n: int) -> float` — `maxf(float(n) * 0.0009, 4.0)`; `process()` uses it internally (replacing the local `var river_threshold := ...` line).
  - `process()` return dict gains: `"outlet": PackedInt32Array`, `"accumulation": PackedFloat64Array`, `"river_threshold": float`.
  - `RiverRibbons.trace_rivers(heights: PackedFloat32Array, water_depth: PackedFloat32Array, water_level: float, outlet: PackedInt32Array) -> Array` — Array of `PackedInt32Array` reaches (cell-index chains), ordered by head-cell index; returns ALL reaches (no length filtering — speckle filtering is a rendering concern applied by Task 2's `build_ribbon_mesh`). River cell ⇔ `heights[i] >= water_level and water_depth[i] > 0.0`. Head ⇔ river cell with **no river cell flowing into it** (inflow count == 0; O(n) precompute over the outlet grid). Trace: follow `outlet` downhill; **claim-on-first-touch** — stop (without appending) at any already-claimed cell. Deterministic, O(n) (heights strictly decrease along D8 edges ⇒ no cycles; every river cell lies downstream of some head ⇒ full coverage).
  - `RiverRibbons.width_for(accum: float, threshold: float) -> float` — `clampf(2.0 + 1.6 * log(accum / threshold), 2.0, 14.0)` (natural log; `accum > threshold` on river cells by construction). Tuning knobs: the 2.0/1.6/14.0 constants.
  - Constants: `const MIN_REACH := 3`, `const LIFT := 0.3` (used by Task 2), `const MIN_WIDTH := 2.0`, `const MAX_WIDTH := 14.0`.

- [ ] **Step 1: Write the failing test** — `validate_rivers.gd` (`extends SceneTree`, `_init → _run.call_deferred`, `_fail`/`_pass` with quit codes, guards per Global Constraints). Two sections:
  - *Synthetic:* V-valley grid, `res := 8`, `heights[ix + iz*8] = abs(ix - 3.5) * 6.0 + iz * 2.0`, `water_level := -100.0`, spacing 100.0, `RandomNumberGenerator` with a fixed seed → `TerrainHydrologyScript.process(...)` → assert the dict has `outlet`/`accumulation`/`river_threshold` with `size() == 64`; `trace_rivers(...)` returns ≥ 1 reach; every reach strictly descends in `heights`; every reach's last cell has `outlet == -1` or a non-river outlet; ≥ 1 reach of length ≥ 4 (the central valley).
  - *Real world:* build the generator (preload `terrain_generator.gd`, `root.add_child`, `gen._ready()`, force `gen._build_pipeline()`), derive the river-cell set from `gen._pipeline_heights`/`_pipeline_water`/`gen.water_level`, then `RiverRibbonsScript.trace_rivers(gen._pipeline_heights, gen._pipeline_water, gen.water_level, gen._pipeline_outlet)` → assert: reaches > 0; **exact coverage** — the union of reach cells == the river-cell set, each claimed exactly once (count per cell == 1); strict descent; valid terminations; two trace runs produce identical arrays (determinism).

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_rivers.gd` → FAIL at the first guard (`river_threshold` missing / `RiverRibbons` null). Must be a clean `_fail`, not a hang.

- [ ] **Step 3: Implement** — `hydrology.gd`: add `static func river_threshold(n: int) -> float`, use it in `process()`, extend the return dict. `river_ribbons.gd`: `trace_rivers` exactly per the interface (river mask → inflow counts → heads in index order → claim-on-first-touch descent; no length filtering); `width_for` per the formula. No mesh yet.

- [ ] **Step 4: Run to verify it passes** — `validate_rivers.gd` → PASS; also re-run `validate_terrain.gd` + `validate_water.gd` (hydrology return-dict change must not break them).

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/hydrology.gd godot/scripts/terrain/river_ribbons.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): trace river reaches from the hydrology flow grid (Plan 3 Task 1)"`

---

### Task 2: Ribbon mesh builder

**Files:**
- Modify: `godot/scripts/terrain/river_ribbons.gd` (add `build_ribbon_mesh` + mesh constants)
- Test: `godot/tests/validate_rivers.gd` (extend)

**Interfaces:**
- Consumes: Task 1's `trace_rivers`, `width_for`, `LIFT`, `MIN_WIDTH`/`MAX_WIDTH`.
- Produces (Task 3 relies on this): `RiverRibbons.build_ribbon_mesh(reaches: Array, heights: PackedFloat32Array, accum: PackedFloat64Array, res: int, world_size: float, threshold: float, apron_skip: Callable) -> ArrayMesh` — one merged `PRIMITIVE_TRIANGLES` surface; skips reaches shorter than `MIN_REACH` (speckle filtering — `trace_rivers` returns all reaches). Cell → world: `x = (float(ix) / float(res - 1) - 0.5) * world_size`, `z` likewise (matches `_build_pipeline`'s mapping). Per reach, per consecutive cell pair: one quad — endpoints offset ±width/2 along the XZ perpendicular of the segment; `y = heights[cell] + LIFT`; `width = width_for(accum[cell], threshold)` per endpoint; skip the quad if `apron_skip.call(x, z) > 0.0` at **either** endpoint (`apron_skip` has signature `(x: float, z: float) -> float` — the generator passes `_flatten_amount`). Arrays: `ARRAY_VERTEX`, `ARRAY_NORMAL` (all `(0,1,0)`), `ARRAY_TEX_UV` (u = cumulative arc length in metres along the reach, v = 0/1 across), `ARRAY_INDEX`. Deterministic: identical inputs ⇒ byte-identical arrays.

- [ ] **Step 1: Write the failing test** — extend `validate_rivers.gd`: trace the real world (Task 1 section), then:
  - `build_ribbon_mesh(..., apron_skip = Callable that returns 0.0)` → mesh non-null; from `surface_get_arrays(0)`: `verts > 0`, `verts % 4 == 0`, `idx.size() == verts / 4 * 6`, UV array present, u strictly increases along the first reach's quads.
  - With an apron-skip callable returning `1.0` everywhere → `idx.size() == 0` (every quad skipped).
  - With a skip callable matching a box around the origin (`abs(x) < 2200 and abs(z) < 1000 → 1.0 else 0.0`) → no vertex inside the box (causeway damming).
  - All `width_for(a, t)` for real-world river-cell accumulations within `[MIN_WIDTH, MAX_WIDTH]`.
  - Determinism: two builds → identical vertex/index arrays.
  - Time guard: `trace_rivers` + `build_ribbon_mesh` on the real world complete in < 5000 ms (generous O(n²)-canary; print the measured ms).

- [ ] **Step 2: Run to verify it fails** — → FAIL (`build_ribbon_mesh` not defined). Clean `_fail` guard.

- [ ] **Step 3: Implement** `build_ribbon_mesh` per the interface. Quad winding consistent (CCW seen from +Y) even though the shader culls nothing; merge all reaches into one surface in reach order.

- [ ] **Step 4: Run to verify it passes** — `validate_rivers.gd` → PASS.

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/river_ribbons.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): merged ribbon strip-mesh with accumulation-scaled width (Plan 3 Task 2)"`

---

### Task 3: Ribbon shader + generator wiring

**Files:**
- Create: `godot/shaders/river_pixel.gdshader`
- Modify: `godot/scripts/terrain/terrain_generator.gd` (pipeline vars ~lines 183–188; `_build_pipeline` ~lines 343–371; preload block ~line 19)
- Test: `godot/tests/validate_terrain.gd` (extend with the integration probe)

**Interfaces:**
- Consumes: Task 2's `build_ribbon_mesh`; Task 1's new `process()` keys.
- Produces: generator fields `_pipeline_outlet: PackedInt32Array`, `_pipeline_accum: PackedFloat64Array`, `_ribbon_threshold: float`, `_ribbons: MeshInstance3D` (node name `"RiverRibbons"`, child of the generator); `const RiverRibbonsScript := preload("res://scripts/terrain/river_ribbons.gd")`; `const RIVER_SHADER_PATH := "res://shaders/river_pixel.gdshader"`.

- [ ] **Step 1: Write the failing test** — extend `validate_terrain.gd` (after the water sync-path probe): guard `gen.get("_pipeline_outlet") == null → _fail`; force a pipeline build; assert `gen.get_node_or_null("RiverRibbons")` exists, has a `mesh` with ≥ 1 triangle, and its `material_override` is a `ShaderMaterial` whose shader loads; then `gen.regenerate(); gen._process(0.5)` (past the debounce) → ribbons still present with a non-empty mesh (rebuilt, not stale/freed).

- [ ] **Step 2: Run to verify it fails** — → FAIL (no `_pipeline_outlet` / no `RiverRibbons` node). Clean `_fail` guard, not a hang.

- [ ] **Step 3: Implement the shader** — `river_pixel.gdshader`: `shader_type spatial; render_mode cull_disabled;` (opaque — the river bed is uncarved terrain; transparency would show grass through the ribbon). Uniforms mirroring `water_pixel.gdshader`'s palette: `deep_color`, `shallow_color` (same source_color values), `pixel_world_size = 2.0` (metres per retro pixel along/across the ribbon), `scroll_speed = 2.0`. Fragment: `vec2 q = floor(vec2(UV.x - TIME * scroll_speed, UV.y) / pixel_world_size);` → the same fract-based hash as `water_pixel.gdshader` → `ALBEDO = mix(deep_color, shallow_color, n);` (no ALPHA). UVs come from the mesh (u = arc length, v = across).

- [ ] **Step 4: Implement the wiring** — in `terrain_generator.gd`: store the three new grids/threshold in `_build_pipeline()` where `hydro` is unpacked; add `_rebuild_ribbons()` called at the very end of `_build_pipeline()` (after `_pipeline_build_count += 1`): skip if the grid size doesn't match `pipeline_grid_res * pipeline_grid_res` (same fallback pattern as `water_depth`); lazily spawn the `"RiverRibbons"` MeshInstance3D child (pattern of `_ensure_water`, but mesh-only — no separate node script); build via exactly:
  ```gdscript
  var reaches := RiverRibbonsScript.trace_rivers(_pipeline_heights, _pipeline_water, water_level, _pipeline_outlet)
  var rib_mesh := RiverRibbonsScript.build_ribbon_mesh(reaches, _pipeline_heights, _pipeline_accum, pipeline_grid_res, world_size, _ribbon_threshold, Callable(self, "_flatten_amount"))
  ```
  assign `ShaderMaterial` from `RIVER_SHADER_PATH` with a `push_warning` + skip on load failure (loud, matching `water_surface.gd`); comment that ribbons are generator-owned so preview == flight. Teardown needs no change (child of the generator).

- [ ] **Step 5: Run to verify it passes** — `validate_terrain.gd` → PASS (with the new probe); full suite: `validate_terrain.gd`, `validate_water.gd`, `validate_textures.gd`, `validate_rivers.gd` all PASS. Also headless scene-load: `godot --headless --path godot --quit-after 3` (project) and `godot --headless --path godot res://scenes/flight_sim.tscn --quit-after 5` (the Plan-2-review recipe) — zero errors.

- [ ] **Step 6: Commit** — `git add godot/shaders/river_pixel.gdshader godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): river ribbon shader + generator-owned RiverRibbons node (Plan 3 Task 3)"`

---

### Task 4: Visual checkpoint + river-density tuning (I2)

**Files:**
- Modify (only if tuning says so): `godot/scripts/terrain/hydrology.gd` (`river_threshold` constant `0.0009`), `godot/scripts/terrain/river_ribbons.gd` (width/log constants, `LIFT`, `MIN_REACH`)
- Test: none new — the suite stays the gate; the user's eyes are the checkpoint.

**Interfaces:**
- Consumes: Tasks 1–3 (rivers on screen in preview + flight).
- Produces: tuned defaults + ledger records of every iteration (what changed, what it looked like).

- [ ] **Step 1: Full suite green** — all four validate scripts PASS (seeded terrain is deterministic; re-run `validate_terrain.gd` twice).

- [ ] **Step 2: Visual checkpoint (user)** — `godot --path godot` → Terrain tab + Generate & launch. Check: rivers visible as blue pixelated ribbons hugging valleys, flowing downhill, widening downstream; **no ribbon on the apron/runway**; no floating/z-fighting at distance; no streaming stall; console clean (shader compiles). User reports; iterate.

- [ ] **Step 3: Tuning iterations (as the user's report requires)** — density (I2): fewer rivers → `river_threshold` 0.0009 → 0.0015; more → 0.0005 (suite + re-checkpoint after each). Thin/wide rivers: width constants in `width_for`. Floating/sinking ribbons: `LIFT`. Speckle: `MIN_REACH`. **Every iteration is recorded in the plan ledger** (`.superpowers/sdd/2026-12-20-river-ribbons/progress.md`): value changed → what it looked like.

- [ ] **Step 4: Commit** — any tuning changes; `git commit -m "feat(terrain): tune river density/width against the rendered look (Plan 3 Task 4, I2)"` (skip if no changes were needed).

---

## Done when

- All four validate scripts pass headless (terrain seeded/deterministic); both scene loads clean.
- Rivers render as descending, accumulation-scaled ribbons in preview **and** flight (structural — one generator-owned code path), none over the apron ring.
- The user smoke-test confirms readability, no artifacts, no stalls; density tuned (I2) with iterations recorded.
- Plan 1/2 data semantics unchanged; foam, ocean tuning, water crash, and river-bed carving remain explicitly out (Plan 5 / later).

## Notes for Plan 5 (water crash + carving)

- `process()` now returns the outlet + accumulation grids — river-bed carving ("encode beds below `water_level` in the grid", spec §6) can incise along the same traced paths without re-deriving them.
- `is_water`/`water_depth` already report river cells; the apron-ring fix (44a281e) keeps the causeway dry — a water-crash check built on those queries inherits both behaviours.

## Left to the builder

- Exact `ArrayMesh` array assembly details; quad-winding bookkeeping.
- Synthetic-grid expected values beyond the stated invariants (derive them from real hydrology output, assert the invariants).
- Tuning values beyond the starting points given (all are named constants).