# Physical water + river-bed carving — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native/inline — the established method for this project under the user's standing "continue without approval" directive) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make rivers sit in real carved channels and make water a physical hazard (the aircraft can no longer sink below the water surface over ocean/lakes/rivers — the spec's "invisible seafloor" fix).

**Architecture:** (1) A surgical post-pipeline incision along the traced river reaches lowers the terrain into shallow channels; the water grid is recomputed afterward by a standalone pass (no D8 re-run). (2) A new Rust `WaterGrid` (bilinear depth, mirroring `TerrainGrid`) rides the existing moving-local physics grid; the integrator's ground clamp treats the water surface (`terrain_height + depth`) as a hard floor where `depth > 0`. (3) A `configure_water`/`set_water_enabled` FFI + a parallel `_grid_water` push from the generator wire it end-to-end, feature-flagged. `WaterImpact` *termination* is deferred to §7 (mission env gets terrain there); this plan delivers the physical hazard.

**Tech Stack:** GDScript (Godot 4.8), Rust (flight_core / flight_gd, GDExtension via godot-rust `api-custom`).

**Spec:** `docs/superpowers/specs/2026-12-21-physical-water-carving-design.md`

## Global Constraints

- Offline-only; seed-deterministic (same seed ⇒ bit-identical world, channels, water grid — no global RNG, no new randomness).
- MIT-clean; no new dependencies. Godot 4.8; Rust workspace builds green (`cargo test`, `cargo clippy --workspace -- -D warnings`, `cargo fmt --check`).
- Contract-safe: the 35-channel observation layout, checkpoints, exam baselines, and the 30-scenario eval assertion are untouched.
- `godot/scripts/main_menu.gd` is user-stashed and OFF-LIMITS; `flight_sim.gd` is stash-safe.
- Bounded cost: the water-grid push rides the existing moving-local physics grid (same cadence/spacing/budget); carving is O(river cells × profile width).
- Causeway damming is inherited: no channel and no ribbon inside the apron ring; the apron stays dry.
- Every task: the six Godot headless suites (`validate_{terrain,fill,water,textures,rivers,world_shape}`) + both scene loads stay green; cargo tests green.

## Review Focus

The five input classes the spec implies that no single task's happy-path test exercises — each is pinned to the owning task's test below:

1. **Aircraft over the ocean** — a reasonable person expects to land/skim on the water surface, never to sink onto an invisible seafloor. → Task 2 integrator clamp test (rests at `terrain+depth`, not `terrain`) + Task 3 Godot push test.
2. **Aircraft over a mountain river (above sea level)** — the river must read as water (a floor exists) and the ribbon must sit in a carved channel. → Task 1 carving probes + Task 3 water-grid river-override probe.
3. **The airport apron/runway** — must never be wet and never carved (the causeway dams the river). → Task 1 ring-skip probe + Task 3 apron-dry probe.
4. **A filled basin above sea level (invisible lake)** — water is physical there (a floor exists) even though nothing is rendered. → Task 3 water-grid basin-depth probe.
5. **Integrator stability with the water floor** (spec failure condition: water collision must not destabilize the integrator) — the aircraft must come to rest on the surface, with no NaN/oscillation blow-up, and the whole path must be disableable. → Task 2 rest-and-stability test + the `water_collision_enabled` feature flag (Task 3).

**Invariant restatement (carving vs invisible plumbing):** the filling plan's
"heights bit-identical to the eroded grid" passthrough pins described FILL being
invisible. Carving is a deliberate, bounded surface refinement — the first
change that *does* move the rendered ground. So the invariant becomes: *the
eroded grid is preserved as the pipeline base; carving is the only intentional
surface modification, bounded by `CHANNEL_DEPTH` and confined to cells within
`CHANNEL_WIDTH_CELLS` of a traced reach.* Task 1 Step 5 audits `validate_terrain`'s
surface probes (CONTRACT land/max_h/islands + the passthrough pins) and restates
any strict-identity assertion to the carved-equality above; canary values that
shift are re-pinned from measurement and ledgered. The world-shape CONTRACT
assertions use wide bands (land_frac ∈ [0.20, 0.65], continent coherence, islands
≥ 2) that carving cannot move — only the printed exact values may shift.

---

### Task 1: River-bed carving (Godot hydrology + generator)

**Files:**
- Modify: `godot/scripts/terrain/hydrology.gd` (add `CHANNEL_DEPTH`, `CHANNEL_WIDTH_CELLS`, `carve_channels`, `water_depth_grid`; refactor `process` to use `water_depth_grid`)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_rebuild_ribbons` carves + recomputes water after tracing)
- Test: `godot/tests/validate_rivers.gd` (carving + water-recompute probes)

**Interfaces:**
- Consumes: `_pipeline_filled`, `_pipeline_heights`, `_pipeline_accum`, `_ribbon_threshold`, `water_level`, `pipeline_grid_res`, `_cell_blocked` (all existing generator fields); `RiverRibbons.trace_rivers` (Task 3 of the filling plan — returns the reach chains).
- Produces (later tasks / Plan 5 rely on these exact names):
  - `TerrainHydrology.CHANNEL_DEPTH := 3.0` (metres, bed below the water surface) and `CHANNEL_WIDTH_CELLS := 1` (lateral cosine-falloff radius in cells). Tuning knobs — pin from measurement, ledger.
  - `TerrainHydrology.carve_channels(heights: PackedFloat32Array, filled: PackedFloat32Array, reaches: Array, res: int, is_blocked: Callable) -> PackedFloat32Array` — returns NEW carved heights (input unchanged). For each river cell `c` in `reaches`: `bed = filled[c] - CHANNEL_DEPTH`; over the 8-neighbourhood within `CHANNEL_WIDTH_CELLS`, blend `original → bed` with a cosine falloff (1.0 at `c`, 0.0 at the radius edge) and `min()`-combine so carving never raises ground; **never carve a cell where `is_blocked.call(cell)`** (ring/apron stays put). Deterministic index math, no RNG.
  - `TerrainHydrology.water_depth_grid(filled: PackedFloat32Array, heights: PackedFloat32Array, accum: PackedFloat64Array, threshold: float, water_level: float) -> PackedFloat32Array` — the standing-water depth formula EXTRACTED verbatim from `process()` (`filled[i] - heights[i]` where `filled[i] > heights[i]`, else `water_level - heights[i]`; river override `maxf(d, 0.6 + minf(accum/threshold, 8.0) * 0.25)` where `filled[i] >= water_level and accum[i] > threshold`). `process()` calls it; the post-carve recompute calls it with the carved heights.

- [ ] **Step 1: Write the failing test** — in `validate_rivers.gd`, after the existing mesh section, add a carving section that builds the real-world pipeline, traces reaches, then:

```gdscript
# Carving: bed lowered along the longest reach; ring untouched; far cells bit-identical.
var pre_heights: PackedFloat32Array = filled.duplicate()
var ring := <the existing ring callable>
var carved = TerrainHydrologyScript.carve_channels(pre_heights, filled, reaches, gres, ring)
# (a) longest-reach centre cell is lower by ~CHANNEL_DEPTH (within falloff tolerance)
# (b) every ring cell is bit-identical pre/post
# (c) every cell OUTSIDE the carve-affected set (within CHANNEL_WIDTH_CELLS of any reach)
#     is bit-identical pre/post
# (d) two carve runs are bit-identical (determinism)
# (e) water_depth_grid(carved heights) keeps river cells wet (depth > 0)
# (f) carve time canary < 200 ms (print ms)
```

Assert each with `_fail` on violation; print `CARVE ok: ...`. (Write the assertions concretely — (a) `carved[longest[mid]] < pre_heights[longest[mid]] - 1.0`; (b)/(c) equality loops; (d) re-run compare; (e) `water_depth_grid(...)` over a known river cell `> 0`.)

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_rivers.gd` → FAIL (`carve_channels` missing / `has_method` guard). Confirm the failure is the new method, not a parse error.

- [ ] **Step 3: Implement** — add the two constants, `water_depth_grid` (move the depth block out of `process` into it; `process` returns `water_depth_grid(filled, heights, accumulation, river_thr, water_level)`), and `carve_channels` per the interface. Cosine falloff: `w = 0.5 * (1.0 + cos(PI * dist / (CHANNEL_WIDTH_CELLS + 1.0)))` for `dist` in `0..CHANNEL_WIDTH_CELLS` (Chebyshev or Euclidean cell distance — pick Euclidean, ledger it); `target = lerp(original, bed, w)`; `out[cell] = minf(out[cell], target)` accumulating over all reaches so overlapping channels take the deeper cut. Skip `is_blocked` cells entirely.

- [ ] **Step 4: Wire the generator** — in `_rebuild_ribbons` (terrain_generator.gd), after `trace_rivers` produces `reaches` and before `build_ribbon_mesh`:
```gdscript
_pipeline_heights = TerrainHydrologyScript.carve_channels(_pipeline_heights, _pipeline_filled, reaches, pipeline_grid_res, Callable(self, "_cell_blocked"))
_pipeline_water = TerrainHydrologyScript.water_depth_grid(_pipeline_filled, _pipeline_heights, _pipeline_accum, _ribbon_threshold, water_level)
```
Update the `_rebuild_ribbons` docstring (it now traces → carves → recomputes water → meshes; the ribbon mesh still rides `filled`, unchanged). Confirm `_rebuild_ribbons` is only called from `_build_pipeline` (it is — line 454).

- [ ] **Step 5: Run to verify it passes** — `validate_rivers.gd` → `CARVE ok` + `RIVERS ok`; then the full six-suite gate + both scene loads, zero errors. **Audit `validate_terrain.gd`'s surface probes:** the CONTRACT assertions (wide bands) must stay green; if a passthrough/pin asserts strict heights≡eroded identity, restate it to the carved-equality in Review Focus and re-pin any shifted canary from measurement (ledger it). Ledger the measured carve time and the pinned constants.

- [ ] **Step 6: Commit** — `git add godot/scripts/terrain/hydrology.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): river-bed carving along traced reaches + standalone water-grid recompute (physical-water Task 1)"`

---

### Task 2: WaterGrid + integrator water floor (flight_core)

**Files:**
- Create: `flight_core/src/water.rs`
- Modify: `flight_core/src/lib.rs` (`pub mod water;`)
- Modify: `flight_core/src/integrator.rs` (`step` gains `water: Option<&WaterGrid>`; clamp uses the water surface)
- Modify: `flight_core/src/simulator.rs` (`step_6dof` gains + forwards `water`)
- Modify: all `step_6dof` / `step` callers (pass `None` except the water-aware path wired in Task 3) — the compiler enumerates them
- Test: `flight_core/src/water.rs` (`#[cfg(test)]` module) + `flight_core/src/tests.rs` (clamp integration)

**Interfaces:**
- Consumes: `TerrainGrid` (the bilinear/clamp pattern to mirror — `flight_core/src/terrain.rs:51-129`); the integrator ground clamp (`integrator.rs:244-254`, `ground_z_ned` from `terrain.height`).
- Produces:
  - `pub struct WaterGrid { north0: f64, east0: f64, spacing: f64, nx: usize, nz: usize, depths: Vec<f64> }` (private fields).
  - `pub fn WaterGrid::new(north0: f64, east0: f64, spacing: f64, nx: usize, nz: usize, depths: Vec<f64>) -> Self` — mirrors `TerrainGrid::new`: assert/validate `depths.len() == nx*nz`, fall back to a safe 1×1 flat (zero-depth) grid on bad input so bad configs can't panic production.
  - `pub fn depth(&self, north: f64, east: f64) -> f64` — bilinear over the four surrounding cells, out-of-range clamped to the edge (mirror `TerrainGrid::height` exactly).
  - `pub fn is_empty(&self) -> bool`.
  - `integrator::step(..., terrain: Option<&Terrain>, water: Option<&WaterGrid>) -> [f64; 12]` and `Simulator::step_6dof(..., terrain: Option<&Terrain>, water: Option<&WaterGrid>) -> [f64; 12]` (trailing `water` param; `derivatives` is UNCHANGED — water does not affect aero, only the clamp).

- [ ] **Step 1: Write the failing test** — `water.rs` unit tests + a clamp integration test:

```rust
// WaterGrid::depth — bilinear + clamp, hand-derived literals.
// 3x3 grid, spacing 10, north0=0, east0=0, depths = [[0,1,2],[3,4,5],[6,7,8]] (row-major j*nx+i).
// depth(0,0) == 0 (corner); depth(5,5) == bilinear centre == 4; depth(-5,-5) == 0 (clamp);
// depth(100,100) == 8 (clamp to far corner).
// Clamp integration (tests.rs): a state descending over a water cell rests at
//   terrain_height + depth (the water surface), NOT at terrain_height; with
//   water=None it rests at terrain_height (historical); with depth<=0 the water
//   floor is inert (terrain clamp). A many-step descent over water comes to rest
//   with no NaN and no growing oscillation (integrator-stability pin).
```

Assert exact values; `cargo test -p flight_core water` → FAIL (no `water` module).

- [ ] **Step 2: Run to verify it fails** — `cargo test -p flight_core` → compile error / missing module. Confirm RED is the absent `WaterGrid`/`water` param, not an unrelated break.

- [ ] **Step 3: Implement** — `water.rs` (struct + `new` + `depth` + `is_empty`, mirroring `TerrainGrid`); `pub mod water;` in `lib.rs`; in `integrator.rs::step`, after computing `ground_z_ned` from terrain, if `water` is `Some` and `water.depth(pos_x, pos_y) > 0.0`, raise the effective ground to the water surface (`ground_h += depth`, i.e. `ground_z_ned = -(terrain_h + depth)`) before the `pos_z` clamp; thread `water: Option<&WaterGrid>` through `step` and `step_6dof`; update every caller to pass `None` (the compiler lists them; `AvionicsEnvironment`/RL path passes `None` — water is wired only in Task 3).

- [ ] **Step 4: Run to verify it passes** — `cargo test -p flight_core` green (new water tests + the existing 164); `cargo clippy --workspace -- -D warnings` + `cargo fmt --check` clean.

- [ ] **Step 5: Commit** — `git add flight_core/src/water.rs flight_core/src/lib.rs flight_core/src/integrator.rs flight_core/src/simulator.rs flight_core/src/tests.rs <other caller files>` ; `git commit -m "feat(core): WaterGrid + integrator water-surface floor (physical-water Task 2)"`

---

### Task 3: Water FFI + Godot water-grid push (flight_gd + Godot)

**Files:**
- Modify: `flight_gd/src/sim.rs` (`water: Option<WaterGrid>` + `water_enabled: bool` fields; `configure_water` / `set_water_enabled` `#[func]`s; pass water into both `step_6dof` calls)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_grid_water` field; `_update_physics_grid` fills it cell-for-cell with `water_depth(x, z)`; callback passes depths)
- Modify: `godot/scripts/flight_sim.gd` (`_push_physics_terrain` takes depths → `configure_water`; `@export var water_collision_enabled := true`)
- Test: `flight_gd` unit test (configure_water stores/validates) + `godot/tests/validate_water.gd` (push alignment, apron-dry, basin wet, determinism)

**Interfaces:**
- Consumes: `WaterGrid::new` (Task 2); `TerrainGenerator.water_depth(x, z)` (existing — apron-aware, river-inclusive, clamped-after-bilinear); `_update_physics_grid`'s moving-local fill loop (`_grid_heights`, budget 2048/frame, `north0/east0/spacing/_grid_n`); `flight_sim._push_physics_terrain` (the `physics_grid_callback` sink).
- Produces:
  - `FlightSimNode::configure_water(north0: f64, east0: f64, spacing: f64, nx: i64, nz: i64, depths: PackedFloat64Array)` and `set_water_enabled(enabled: bool)` (`#[func]`s mirroring `configure_terrain`/`set_terrain_enabled`); the physics step passes `Some(&self.water)` when `water_enabled` else `None`.
  - `TerrainGenerator._grid_water: PackedFloat64Array` (parallel to `_grid_heights`, same `_grid_n × _grid_n`, filled in the same loop order).
  - `flight_sim._push_physics_terrain(north0, east0, spacing, nx, nz, heights, depths)` (7th arg) and `@export var water_collision_enabled := true`.

- [ ] **Step 1: Write the failing test** — `validate_water.gd`: build the pipeline, assert (a) the physics callback delivers a `_grid_water` the same size as `_grid_heights`; (b) apron/ring cells have depth `0` (dry); (c) a known river cell and a known above-sea-level basin cell have depth `> 0` (wet — the invisible-lake acceptance); (d) two grid pushes are bit-identical (determinism). Plus a `flight_gd` Rust unit test: `configure_water` with a too-short array logs an error and leaves the prior grid intact (mirror the `configure_terrain` guard).

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_water.gd` → FAIL (`_grid_water`/`configure_water` absent). `cargo test -p flight_gd` → FAIL (no `configure_water`).

- [ ] **Step 3: Implement** — `sim.rs`: add the fields + `#[func]`s (validate `depths.len() >= nx*nz` like `configure_terrain`; store `WaterGrid::new`); compute `let water = if self.water_enabled { self.water.as_ref() } else { None };` and pass it into both `sim.step_6dof(...)` calls (replacing the `None` Task 2 left). `terrain_generator.gd`: add `_grid_water`; in the `_update_physics_grid` fill loop set `_grid_water[z*_grid_n+x] = water_depth(x, z)` beside the height; extend `physics_grid_callback.call(...)` with the depths array. `flight_sim.gd`: extend `_push_physics_terrain` to accept `depths`, call `_physics.configure_water(north0, east0, spacing, nx, nz, depths)` + `_physics.set_water_enabled(water_collision_enabled)`; add the export. The imported-GLB path (`_sample_terrain_grid`) is unchanged (no water — procedural world only).

- [ ] **Step 4: Run to verify it passes** — `cargo test -p flight_gd` + `cargo test -p flight_core` + `cargo test -p rl_agent` green (30-scenario exam assertion untouched); `cargo fmt --check` + `cargo clippy --workspace -- -D warnings` clean; six Godot suites + both scene loads green, zero errors. Ledger the measured push cost.

- [ ] **Step 5: Manual smoke (user, optional)** — `godot --path godot`, fly over the ocean: the aircraft rests/skims on the water surface (no sinking to an invisible seafloor); fly a river valley: the ribbon sits in a channel; console clean. (Non-blocking — the user can defer; the headless probes already pin the behaviour.)

- [ ] **Step 6: Commit** — `git add flight_gd/src/sim.rs godot/scripts/terrain/terrain_generator.gd godot/scripts/flight_sim.gd godot/tests/validate_water.gd <flight_gd test files>` ; `git commit -m "feat(water): configure_water FFI + Godot water-grid push, feature-flagged (physical-water Task 3)"`

---

## Done when

- River-bed carving: channels exist along the traced reaches; the apron/ring is bit-identical and dry; cells away from rivers are bit-identical; deterministic; under canary. The terrain surface differs from the eroded grid **only** by the carving (≤ `CHANNEL_DEPTH`, confined to reach-adjacent cells) — `validate_terrain`'s surface probes restated to the carved-equality and green.
- Physical water: `WaterGrid` + integrator floor land the aircraft on the water surface over ocean/lakes/basins/rivers (never the seafloor); `configure_water`/`set_water_enabled` FFI + the Godot push wire it end-to-end behind `water_collision_enabled`; the RL/avionics path is unchanged (passes `None`).
- All cargo tests + clippy + fmt green; six Godot suites + both scene loads green; the 30-scenario exam assertion and the observation contract untouched.
- `main_menu.gd` untouched.
- Ledger records every pinned constant + measurement; `WaterImpact` termination noted as deferred to §7.

## Notes for the next plans (§4 vegetation, §5/§6 props+collision, §7 airport mission)

- The water floor is independent of prop collision — §6 adds `PropBox`/`PropCylinder` + `check_prop_contacts` alongside it; the `WaterImpact` termination (design decision #7) wires into §7 when the mission env carries the water grid.
- Carving reuses the traced reaches (`_river_paths`); if a future plan re-traces rivers (e.g. after carving self-consistency), re-run `carve_channels` on the new reaches.
- The ribbon-vs-basin width mismatch (ribbon ≤14 m vs `is_water` over whole basins) stays accepted; §6/§7 may widen rendering or accept it explicitly.