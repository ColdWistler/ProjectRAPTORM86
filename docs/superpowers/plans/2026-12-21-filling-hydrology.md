# Filling Hydrology — Long Rivers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make rivers real: Planchon–Darboux depression filling removes the sink-cap, hydrology + tracing run on the filled flow network, and the continent grows ocean-reaching dendritic rivers — while the terrain surface itself stays visually identical (invisible plumbing).

**Architecture:** Pipeline becomes erosion → **fill** → hydrology-on-filled. `TerrainHydrology.fill` (binary-heap priority flood, all cells seeded, O(n log n)) produces `filled ≥ heights`; an ε-perturbed trace surface (`filled + ε·jitter(cell)`, ε = 1 mm) makes plain D8 work on the flat plateaus; `process()` runs D8/accumulation on the trace surface and computes the water grid as `max(filled, water_level) − heights` with the river-depth override. The synthetic walker retires; a resurrected `trace_rivers` (head cells, claim-on-first-touch) follows the D8 outlets; the existing merged strip-mesh builder is rewired (y = `filled + LIFT`, width = `width_for(accumulation, threshold)`).

**Tech Stack:** Godot 4.8, GDScript, runtime grids (no binary assets).

**Spec:** `docs/superpowers/specs/2026-12-21-filling-hydrology-design.md` (approved 2026-12-21, incl. the world-shape tuning carry-forward notes). Parent vision: `2026-12-20-terrain-world-0.5.0-design.md` §2. Executes AFTER the world-shape plan (closed; continent world live).

## Global Constraints

- **Offline-only, seed-deterministic, MIT-clean.** The fill heap breaks level ties by cell index; the ε-jitter is a pure index hash; same seed ⇒ identical world, fill, rivers — every run.
- **Invisible-plumbing invariant (the design's spine):** the terrain surface does NOT change. `_pipeline_heights` stays the ERODED grid (`process()` passes `heights` through); filling affects only the water grid, the traced reaches, and ribbon heights. Terrain probes (apron, edge seafloor, height range) must stay green with identical numbers where possible.
- **Don't regress.** All six validate scripts green at every task boundary (`validate_terrain`, `validate_world_shape`, `validate_water`, `validate_textures`, `validate_rivers`, `validate_fill` once created). The erosion/hydrology/ribbon/generator machinery changes ONLY as this plan states.
- **Bounded cost.** Fill is one O(n log n) pass inside the debounced pipeline; the plan carries a fill-time canary (target < 500 ms at 256², hard fail ≥ 2500 ms, measured value printed) and the existing RING_MS canary keeps guarding the total.
- **Causeway damming.** The apron-ring blocker applies to traced reaches exactly as it did to the synthetic walker (ring cells are excluded from the river mask; reaches end at the ring).
- **Stash protection.** NEVER edit `godot/scripts/main_menu.gd` (user's stash pending). `flight_sim.gd` is stash-safe (Task 4 persistence work).
- **Headless verification pattern.** SceneTree test scripts, feature-presence guards (`get(...) == null → _fail` — a runtime member error aborts before `quit()` and the run hangs), preload consts, no `:=` on dynamic/generic values, no `PackedBoolArray`, no `RNG.shuffle`, `load()`-null guards (a parse-erroring script returns broken-non-null — `has_method` sees statics), tolerant normal compares, `add_surface_from_arrays` takes an Array. After any `.godot` deletion run the editor import pass before a game launch.

## Review Focus

Failure modes the spec implies that headless tests can't fully catch — each pinned to a task test and/or the Task 4 checkpoint:

1. **The terrain surface changes** (fill leaks into `sample_height` — the world visibly reshapes when the user asked for invisible plumbing) → heights-passthrough probe (Task 2) + surviving terrain probes + Task 4 checkpoint.
2. **Water dishonesty** — filled basins above `water_level` not reporting water (Plan 5's crash check would miss them), or the restated I1 allowance losing its power to catch clamp-order regressions → basin-wetness + restated I1 probes (Task 2).
3. **Rivers don't reach the ocean** (the whole point — traced reaches that still die inland) → "≥1 reach terminates at standing water/border" + longest-reach probes (Task 3, thresholds pinned from measurement, ledgered) + Task 4 checkpoint.
4. **Causeway violation** — a ribbon over the apron/runway → tracer blocked-mask exclusion + mesh ring-box test (Task 3) + Task 4 checkpoint.
5. **Determinism or cost regressions** — heap tie-breaks, jitter, tracing order; fill/stall costs → determinism probes (Tasks 1–3) + fill canary (Task 1) + RING_MS canary (Task 2 onward).

---

### Task 1: Planchon–Darboux fill + trace surface

**Files:**
- Modify: `godot/scripts/terrain/hydrology.gd` (add `fill`, `eps_jitter`, `trace_surface`, `EPS`)
- Test: `godot/tests/validate_fill.gd` (new)

**Interfaces:**
- Consumes: nothing earlier (first task). `process()` is untouched until Task 2.
- Produces (Tasks 2–3 rely on these exact names):
  - `TerrainHydrology.fill(heights: PackedFloat32Array, water_level: float, res: int) -> PackedFloat32Array` — Planchon–Darboux-style priority flood as a **minimax (bottleneck) Dijkstra** (Task-1 ledgered ruling: the original "seed ALL cells at their heights, finalize on first pop" spec leaves pits unfilled — a pit floor is the heap minimum and finalizes before any rim can raise it). Drain set = border cells ∪ `heights < water_level`, seeded at their own heights; all others start at +INF. Pop min `(level, cell)` (ties by cell index — deterministic); finalize `filled[c] = level`; propagate to unfinalized 8-neighbours with `cand = max(max(level, water_level), heights[nb])` (drains propagate AT the water surface — inland lakes stay honest); push only when `cand < dist[nb]`. `filled[i] ≥ heights[i]`; depressions fill to the lowest spill; non-depressions pass through unchanged (invisible plumbing). Binary heap over parallel `PackedFloat64Array` (levels) + `PackedInt32Array` (cells) with an inline `(level, index)` comparator.
  - `TerrainHydrology.EPS := 0.001` (metres).
  - `TerrainHydrology.eps_jitter(i: int) -> float` — deterministic index hash in [-0.5, 0.5): `float((i * 2654435761) % 1000) / 1000.0 - 0.5` (GDScript ints are 64-bit; the product stays in range).
  - `TerrainHydrology.HEIGHT_WEIGHT := 0.0001` — ancestral-channel weight (Task-1 ledgered ruling: pure jitter sprouts ~2⁻⁸ phantom sinks per plateau cell; the ancestral term routes plateau crossings along the original eroded channels).
  - `TerrainHydrology.trace_surface(filled: PackedFloat32Array, heights: PackedFloat32Array) -> PackedFloat32Array` — `trace[i] = filled[i] + HEIGHT_WEIGHT * heights[i] + EPS * eps_jitter(i)`. Pure; float32 granularity (~6e-5 at 700 m) keeps the ±5e-4 jitter representable.

- [ ] **Step 1: Write the failing test** — `validate_fill.gd` (`extends SceneTree`, deferred `_run`, `_fail`/`_pass`; guard: `TerrainHydrologyScript.has_method("fill")` false → `_fail` — statics are visible to `has_method`, verified in Plan 3). Sections:
  - *Synthetic pit (hand-derived literal):* 8×8, `heights = 10.0` everywhere except a 2×2 pit (`ix ∈ {3,4}` → 0.0), plus an asymmetric variant where the right half (ix > 4) is 20.0 and the pit's rims are left 10 / right 20 → spill = 10. Assert: every filled cell == its hand-derived spill level (pit → 10; left → 10; right → 20); `filled[i] ≥ heights[i]` everywhere.
  - *No phantom sinks on the trace surface (amended invariant — Task-1 ruling):* on a real-ish grid (the synthetic + a seeded NoiseScript-generated 64×64 landscape above `water_level = 0`), from 64 deterministic lattice sample cells, follow strictly-lower trace-surface neighbours (lowest wins); within ≤ 2·n steps every sample ends at `trace < water_level`, OR the border, OR a trace-local-minimum on a standing-water cell (`filled > heights` — an ancestral pond, a valid lake termination). Pure-jitter routing would sprout ~2⁻⁸ phantom minima per plateau cell; the HEIGHT_WEIGHT ancestral term is what makes this invariant hold.
  - *Jitter bounds + determinism:* with zero heights, `|trace_surface(filled, zeros)[i] − filled[i]| ≤ EPS/2` for all i (isolates the jitter term); two `fill` runs on identical input → identical output; `eps_jitter` and `trace_surface` deterministic.
  - *Perf canary:* `fill` on a 256×256 seeded landscape completes < 2500 ms (print `FILL_MS=`; target < 500 ms — if the measurement lands far above target, the ledgered fallbacks are: rise-push-only seeding (already in the spec), coarser grid, or a sweep fill — decide at implementation, ledger it).

- [ ] **Step 2: Run to verify it fails** — → clean `_fail` at the `has_method("fill")` guard. Not a hang.

- [ ] **Step 3: Implement** — `fill` + `eps_jitter` + `trace_surface` + `EPS` per the interface. The heap: `sift_up`/`sift_down` over the parallel arrays; comparator `(level, cell)` lexicographic. No RNG anywhere.

- [ ] **Step 4: Run to verify it passes** — `validate_fill.gd` → PASS; re-run `validate_terrain.gd` + `validate_rivers.gd` (hydrology additions must not disturb them — `process` untouched).

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/hydrology.gd godot/tests/validate_fill.gd godot/tests/validate_fill.gd.uid` ; `git commit -m "feat(terrain): Planchon-Darboux depression fill + eps trace surface (filling Task 1)"`

---

### Task 2: Hydrology on the filled grid + honest water

**Files:**
- Modify: `godot/scripts/terrain/hydrology.gd` (`process()` rework; `river_threshold(n)` restored as a static)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_build_pipeline` stores the new grids; call site updated)
- Test: `godot/tests/validate_terrain.gd` (extend: restated I1, basin wetness, heights passthrough)

**Interfaces:**
- Consumes: Task 1's `fill`/`trace_surface`.
- Produces (Task 3 relies on these exact names):
  - `TerrainHydrology.river_threshold(n: int) -> float` — `maxf(float(n) * 0.0009, 4.0)` (restored; the I2 knob).
  - `process(heights, filled, res, _spacing, water_level, _rng) -> Dictionary` — signature GAINS `filled` as the 2nd parameter. D8 + accumulation run on `trace_surface(filled)` (computed internally). River cell ⇔ `filled[i] >= water_level and accumulation[i] > river_threshold(n)`. Water grid: `water_depth[i] = max(filled[i], water_level) − heights[i]` (UNCLENCHED, negative on dry land — the generator's clamp-after-bilinear is unchanged), then the river override `water_depth[i] = max(water_depth[i], 0.6 + min(accum/thr, 8)·0.25)` for river cells. `heights` passes through UNCHANGED. Return dict keys: `heights`, `water_depth`, `outlet`, `accumulation`, `river_threshold` (the latter three were reverted in the synthetic pivot — they return, now consumed).
  - Generator fields: `_pipeline_filled: PackedFloat32Array`, `_pipeline_outlet: PackedInt32Array`, `_pipeline_accum: PackedFloat64Array`, `_ribbon_threshold: float` — stored in `_build_pipeline` from the hydro dict.

- [ ] **Step 1: Write the failing test** — extend `validate_terrain.gd`:
  - Guard: `gen.get("_pipeline_filled") == null → _fail("filling plumbing missing (Task 2)")`.
  - *Heights passthrough (the invisible-plumbing invariant):* `_pipeline_filled ≥ _pipeline_heights` elementwise over the grid (fill only adds); the SHAPE/CONTRACT probe numbers stay at their measured pre-fill world-shape values within tolerance (land ≈ 0.359 ± 0.01, max_h ≈ 647 ± 5) — if fill leaked into `_pipeline_heights` these shift. (Passthrough is also structural: `process()` returns the `heights` argument unchanged.)
  - *Restated I1:* allowance becomes `max(0, max(f_bilinear, water_level) − sample_height) + 3.0` with `f_bilinear = _sample_grid(_pipeline_filled, x, z)` — the clamp-order bug class stays caught (a 20 m phantom still fails); basin water is now legal.
  - *Basin wetness:* count grid cells with `filled − heights ≥ 1.0 and heights ≥ water_level and _flatten_amount == 0` (above-sea-level basins OUTSIDE the apron ring — a ring basin is zeroed by the flatten lerp and would false-fail); assert ≥ 16 (pinned from measurement, ledgered) AND for 32 of them: `water_depth` sampled at their world position > 0.5 (the standing water is real).
  - *Consistency:* existing `water_depth/is_water` agreement probes unchanged and green.

- [ ] **Step 2: Run to verify it fails** — → clean `_fail` at the `_pipeline_filled` guard.

- [ ] **Step 3: Implement** — `process()` rework per the interface (D8/accumulation read the trace surface; the river mask uses `filled ≥ water_level`; the depth formula as specified; `river_threshold` static restored; return dict extended). Generator: pass `filled` (computed via `TerrainHydrologyScript.fill(eroded, res)` between erosion and hydrology), store the four fields. `_rebuild_ribbons` and the walker are UNTOUCHED in this task (they keep working on eroded heights until Task 3).

- [ ] **Step 4: Run to verify it passes** — `validate_terrain.gd` → PASS; full suite (`validate_fill`, `validate_world_shape`, `validate_water`, `validate_textures`, `validate_rivers`) green; both scene loads clean (`--quit-after 3` project; `flight_sim.tscn --quit-after 5`).

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/hydrology.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): hydrology on the filled grid — honest standing water (filling Task 2)"`

---

### Task 3: Tracer resurrection + ribbon rewiring + walker retirement

**Files:**
- Modify: `godot/scripts/terrain/river_ribbons.gd` (add `trace_rivers`, `width_for`; rewire `build_ribbon_mesh`; DELETE `generate_rivers`, `width_at`, `DEF_SOURCE_COUNT`, `DEF_SOURCE_SPACING`, `DEF_MAX_LENGTH`, `DEF_MEANDER_AMP`, `DEF_TURN_COST`)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_rebuild_ribbons` rewired; `RIVER_SOURCE_HEIGHT_FRAC` retired)
- Test: `godot/tests/validate_rivers.gd` (REWRITE: tracer invariants + mesh tests on the new signature; the walker/cone-synthetic sections go)

**Interfaces:**
- Consumes: Task 2's stored grids (`_pipeline_filled`, `_pipeline_outlet`, `_pipeline_accum`, `_ribbon_threshold`).
- Produces (Task 4 tunes against these):
  - `RiverRibbons.trace_rivers(filled: PackedFloat32Array, water_level: float, outlet: PackedInt32Array, accum: PackedFloat64Array, threshold: float, is_blocked: Callable) -> Array` — Array of `PackedInt32Array` reaches (cell chains), ordered by head-cell index, NO length filtering. River cell ⇔ `filled[i] >= water_level and accum[i] > threshold and not is_blocked.call(i)`; head ⇔ river cell with zero river inflow (inflow precompute); follow `outlet`; claim-on-first-touch (stop without appending at a claimed cell); a reach ends at border / sink / non-river outlet (standing water, dry land, or a blocked ring cell) / max chain. Deterministic; O(n).
  - `RiverRibbons.width_for(accum: float, threshold: float) -> float` — `clampf(MIN_WIDTH + 1.6 * log(accum / threshold), MIN_WIDTH, MAX_WIDTH)` (the original log curve; river cells have `accum > threshold` by construction).
  - `build_ribbon_mesh(paths: Array, filled: PackedFloat32Array, accum: PackedFloat64Array, threshold: float, res: int, world_size: float) -> ArrayMesh` — same merged-surface structure as today; changes: `y = filled[cell] + LIFT` per endpoint; `width = width_for(accum[cell], threshold)` per endpoint; skips paths < `MIN_REACH`; UVs unchanged (u = arc length, v = signed metres across).
  - Generator `_rebuild_ribbons()` builds via exactly:
    ```gdscript
    var reaches := RiverRibbonsScript.trace_rivers(_pipeline_filled, water_level, _pipeline_outlet, _pipeline_accum, _ribbon_threshold, Callable(self, "_cell_blocked"))
    _river_paths = reaches
    var rib_mesh := RiverRibbonsScript.build_ribbon_mesh(reaches, _pipeline_filled, _pipeline_accum, _ribbon_threshold, pipeline_grid_res, world_size)
    ```
  - `RIVER_SOURCE_HEIGHT_FRAC` deleted; `cell_center`, `MIN_REACH`, `LIFT`, `MIN_WIDTH`, `MAX_WIDTH` kept.

**Execution addendum (Rulings #3/#4 — scope grew to `hydrology.gd`, ledgered):**
the traced reaches exposed two routing-surface defects the walker-era design
never faced. (1) The Task-1 jitter + ancestral-channel surface trapped trunk
rivers at filled pond floors (census: 79/173 river cells died at outlet −1
there). (2) Equal-level routing is unsound: the D8 index tie-break can point
to a higher index and flat plateaus can 2-cycle, so single-pass accumulation
undercounts no matter the sort direction. Fix: `trace_surface` rewritten as a
strict total order in float64 — non-flooded `heights − LEVEL_SPLIT +
INDEX_TIE·(i/n)`; flooded `filled + SPILL_RAMP·dist + LEVEL_SPLIT +
INDEX_TIE·(i/n)` (dist = BFS distance-to-spill within the flooded component);
`eps_jitter`/`HEIGHT_WEIGHT`/`EPS` retired; accumulation sort simplifies to
pure descending route; rivers descent invariant restated strict. Measured
longest real reach **49 cells** (probe ≥ 15 pinned from this measurement,
ledgered); fill_ms 991.

- [ ] **Step 1: Rewrite the failing test** — `validate_rivers.gd`:
  - Guard: `has_method("trace_rivers")` false → `_fail`; also assert the walker is GONE: `has_method("generate_rivers")` must be FALSE after implementation (pre-implementation this assertion fails — that's the retirement pin; sequence it after the trace_rivers guard so RED is clean).
  - *Synthetic valley (tracer invariants on a hand-designed grid — exact grid is a builder call; it must have a dendritic shape with ≥1 confluence):* every non-blocked river cell claimed EXACTLY once; strict descent on `trace_surface(filled)` along every reach; valid terminations (border / `filled < water_level` outlet / non-river outlet / claimed-by-another-reach / blocked); ≥ 1 reach of length ≥ 4; determinism (two runs identical).
  - *Real world:* reaches ≥ 1; the same invariants on the generator's grids (ring callable as `is_blocked`); **≥ 1 reach terminates at standing water or the border** (rivers reach the ocean/lakes — the point of the plan); **longest reach ≥ 15 cells (~2.3 km)** — threshold pinned from the measured default at implementation, ledgered; determinism.
  - *`width_for` contract:* `width_for(threshold, threshold + ε)` ≈ MIN_WIDTH; monotone in accum; bounded [MIN_WIDTH, MAX_WIDTH]; literal spot check `width_for(2.718281828 * threshold, threshold)` ≈ MIN_WIDTH + 1.6.
  - *Mesh (new signature):* real-world paths → arrays consistent (`verts % 4 == 0`, `idx == verts/4*6`), y == `filled[cell] + LIFT` at endpoints (recompute a few quads by hand from the grids), u increases per quad, ring box `|x| < 1793 ∧ |z| < 593` empty, MIN_REACH filter (the 12-verts literal carries over), determinism, time canary < 5000 ms (print ms).

- [ ] **Step 2: Run to verify it fails** — → clean `_fail` at the `trace_rivers` guard (file exists but lacks the method — `has_method` sees statics).

- [ ] **Step 3: Implement** — tracer + `width_for` + builder rewiring per the interface; delete the retired walker/knobs; rewire `_rebuild_ribbons`; delete `RIVER_SOURCE_HEIGHT_FRAC`. Update `river_ribbons.gd`'s header docstring (synthetic-walker history → traced-reach present).

- [ ] **Step 4: Run to verify it passes** — `validate_rivers.gd` → PASS; full suite (all six) green; both scene loads clean.

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/river_ribbons.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_rivers.gd` ; `git commit -m "feat(terrain): traced river reaches on the filled grid — synthetic walker retires (filling Task 3)"`

---

### Task 4: Visual checkpoint + I2 tuning + knob persistence

**Files:**
- Modify (only if tuning says so): `godot/scripts/terrain/hydrology.gd` (`river_threshold` fraction), `godot/scripts/terrain/river_ribbons.gd` (width curve / LIFT / MIN_REACH)
- Modify: `godot/scripts/flight_sim.gd` (`_TerrainSettingKeys` += the 11 world-shape knobs — stash-safe file; `main_menu.gd` NEVER)
- Test: no new tests for the persistence keys (existing settings machinery; verified at the checkpoint).

**Interfaces:**
- Consumes: Tasks 1–3 (continent rivers render in preview + flight).
- Produces: tuned defaults + ledger records of every iteration; persisted shape knobs.

- [ ] **Step 1: Full suite green** — all six validate scripts (terrain twice).

- [ ] **Step 2: Persistence** — add the 11 shape knobs (`ocean_offset`, `continents_scale`, `deep_ocean_threshold`, `deep_ocean_depth`, `islands_enabled`, `islands_scale`, `islands_multiplier`, `islands_offset`, `range_scale`, `range_boost`, `coastal_easing`) to `_TerrainSettingKeys` in `flight_sim.gd`; suite green after.

- [ ] **Step 3: Visual checkpoint (user)** — `godot --path godot` → Terrain tab + Generate & launch. Check: **rivers now run across the continent to the ocean/lakes** (the point); river network reads as dendritic (trunks + tributaries), wider downstream; ribbons ride basins at fill level without floating artifacts; ranges re-smoke (RANGE_SHARP — user hasn't re-checked since the sharpening); islands/deep oceans/coasts still read (world-shape checkpoint carry-over); no ribbon on the apron; no stall; console clean. User reports; iterate.

- [ ] **Step 4: Tuning iterations (as the user's report requires)** — I2 river density: `river_threshold` fraction (default 0.0009; more rivers → lower, fewer → higher — measured against the filled grid's real accumulation now); width curve constants; `LIFT`; `MIN_REACH`. Every iteration recorded in the ledger (value → what it looked like).

- [ ] **Step 5: Commit** — `git add` the tuned files + `flight_sim.gd`; `git commit -m "feat(terrain): filling-plan tuning + shape-knob persistence (filling Task 4)"`.

---

## Done when

- All six validate scripts pass headless (terrain seeded/deterministic, run twice); both scene loads clean.
- The terrain surface is bit-identical to the eroded grid (passthrough probe + surviving terrain probes); the world looks UNCHANGED except the rivers.
- Rivers: ≥1 reach terminates at ocean/lake per world; longest-reach + coverage/descent/ring invariants pinned; the walker and its knobs are gone.
- The user smoke-test confirms continent-scale dendritic rivers, no apron violations, no artifacts, no stalls; I2 density tuned with iterations recorded; shape knobs persist across relaunches.
- Water is honest for Plan 5: filled basins report standing water; `is_water`/`water_depth` cover river crossings.

## Notes for Plan 5 (water crash + carving)

- `water_depth` now includes basin standing water (`max(filled, wl) − heights`): a crash check on `is_water`/`water_depth` covers ocean + lakes + basin crossings + rivers with no new queries.
- `_pipeline_filled − _pipeline_heights` is the bed-depth candidate: carving ("encode beds below `water_level`") can incise along `_river_paths` using the fill level as the bed surface.
- `_river_paths` (traced reaches) are the carving input; ring damming is inherited (no path cell inside the ring).
- Known visual/data gap (from the Plan-3 review, still open): ribbons are ~14 m wide while `is_water` covers whole basins — Plan 5 should widen rendering over deep fills or accept the mismatch explicitly.

## Left to the builder

- The exact synthetic valley grid for the tracer invariants (must be dendritic with ≥1 confluence); the measured thresholds for the basin-wetness and longest-reach probes (pin from measurement, ledger).
- Heap constant-factor choices inside `fill` (rise-push discipline is specified; micro-optimisations are not).
- Width-curve constants beyond the starting points; I2 tuning values.
- Task decomposition adjustments if a step proves too large mid-flight (ledger any ruling).

## Close-out (final review, 2026-12-21)

Verdict: **Ready to merge — Yes** (independent reviewer: zero Critical, zero
Important, 7 Minor ledgered-deferred, 9 declined-to-judge ruled). The full
ruling ledger (Rulings #1–#5 with the census evidence that forced each, all
canary measurements, close-out Minor rulings) lived in the local SDD workspace
and is closed with it; the durable rulings are the design-doc addenda and the
Task-3 execution addendum above. Two findings outlive this plan:

1. **Do not "simplify" the route tie-normalisation** (`hydrology.gd`
   `INDEX_TIE * i/n`): at res=1024 the uniqueness margin over the float64 ULP
   is ~1.05× (tie spacing 9.54e-13 vs ULP 9.09e-13) — provably sufficient,
   but a float64 tie would revive the 2-cycle/undercount bug class Ruling #4
   eliminated. If res=1024 ever ships, bump `INDEX_TIE` to 1e-5 first.
2. **Plan-5 revisit bundle**: meander amplitude vs res-1024 ring margin
   (amp is res-independent; cell shrinks 157→39 m), the ribbon-width (≤14 m)
   vs basin-wide `is_water` gap, and carving reuse of the meander function —
   one visual pass should settle all three together.

I2 baseline (default seed, threshold 0.0009): 1188 river cells (1.8% of the
256² grid), 103 reaches (longest 49 cells ≈ 7.7 km, median 8), ~186 km of
channel, 78/103 reaches terminating at ocean/lake/border. Healthy — no tuning
applied; `river_threshold` fraction, meander constants, and the width curve
remain the one-line tuning knobs.