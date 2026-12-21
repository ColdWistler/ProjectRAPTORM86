# Tectonic-Style World Shape Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the world's shaping layer as a Tectonic-style multilayer stack — continentalness-gated landmasses, ocean islands, deep oceans between continents, and massive ridged mountain ranges on the continents — so the world stops being a cone-dotted archipelago and becomes continent-scale terrain (and the enabling layer for continent-scale rivers).

**Architecture:** A new pure/static `world_shape.gd` composes the height from four pre-evaluated noise layer values (detail, continentalness, islands, ranges) plus a knobs Dictionary — `terrain_generator.gd` owns the seeded noise instances and knob exports, and `sample_height_raw` delegates composition to the module. `shore_t` retires (absorbed by the continentalness gate + `ocean_offset`). Everything underneath (noise engine, erosion, hydrology, ribbons, chunking, apron, physics seam) is untouched.

**Tech Stack:** Godot 4.8, GDScript, runtime noise (no binary assets).

**Spec:** `docs/superpowers/specs/2026-12-21-world-shape-tectonic-design.md` (approved 2026-12-21; user chose Approach C — the full stack). Parent vision: `2026-12-20-terrain-world-0.5.0-design.md` §1. Companion (executes AFTER this plan): `2026-12-21-filling-hydrology-design.md`.

## Global Constraints

- **Offline-only, seed-deterministic, MIT-clean.** Noise instances seeded from `noise_seed` + fixed offsets; same seed ⇒ identical world, every run.
- **"Clean pixelated," not PS1.** No render changes in this plan — shaping only; terrain/runway readability preserved.
- **Don't regress the reviewed machinery.** `validate_terrain.gd` (seeded), `validate_water.gd`, `validate_textures.gd`, `validate_rivers.gd` stay green; erosion/hydrology/ribbons/generator architecture/apron invariants/physics seam untouched. Where a surviving Plan-1 probe legitimately fails because the world SHAPE changed (not a regression), rule in the ledger and restate the probe — never delete it silently.
- **Boundary invariant.** World edges still fall away into surrounding ocean (edge falloff preserved as the last composition step).
- **Apron invariants.** `apron_elevation ≥ water_level + 1` clamp and the flat+dry apron are unchanged; the origin airfield adapts to whatever landmass the stack places there.
- **Performance.** Two-to-three extra low-octave noise evaluations per height sample (pipeline cells + chunk vertices): new layers stay 1–2 octaves (continentalness 2, islands 3, ranges 4 with ridge); the generator caches the knobs Dictionary (no per-call allocation); a chunk-ring build-time canary gates the plan.
- **Knob semantics mirror Tectonic's public vocabulary** (study-level reference; no code porting): lower `continents_scale`/`islands_scale`/`range_scale` = LARGER features (their "lower values = larger continents/islands/thicker ranges"); `ocean_offset` > 0 = more land.
- **Headless verification pattern.** SceneTree test scripts, feature-presence guards (`get(...) == null → _fail`), preload consts for new `class_name`s, no `:=` on dynamic/generic values, no `PackedBoolArray`, no `RNG.shuffle`, tolerant normal compares, `load()`-null guards; after any `.godot` deletion run the editor import pass before a game launch.

## Review Focus

Failure modes the spec implies that headless tests can't fully catch — each pinned to a task test and/or the Task 4 checkpoint:

1. **The world becomes un-flyable/unreadable** (spec failure condition: an unreadable world is a regression) → surviving apron/runway/height-range probes (Task 2) + Task 4 checkpoint.
2. **Scatter instead of continents** (tuning drifts back to archipelago) → continent-coherence probe (Task 2: largest land component ≥ threshold AND ≥ 50% of land cells) + Task 4 checkpoint.
3. **Ocean/land ratio drift** → land-fraction band probe (Task 2/3) + `ocean_offset` knob + Task 4 checkpoint.
4. **Chunk streaming stalls** (extra per-vertex noise cost) → ring-build time canary (Task 2) + Task 4 perf note.
5. **Determinism breaks** (instance seeding drift) → existing seed-determinism probes + regenerate check (Tasks 2–3).

---

### Task 1: Pure composition module

**Files:**
- Create: `godot/scripts/terrain/world_shape.gd`
- Test: `godot/tests/validate_world_shape.gd` (new)

**Interfaces:**
- Consumes: nothing earlier (first task).
- Produces (Task 2 relies on these exact names):
  - `WorldShape.compose_raw(x: float, z: float, ctx: Dictionary, detail_h: float, cont_h: float, island_h: float, range_h: float) -> float` — the full composition. `detail_h`/`cont_h`/`island_h`/`range_h` are PRE-EVALUATED layer noise values at (x, z) (FBM outputs ~[0,1]; the generator evaluates them). `ctx` keys (all floats unless noted): `world_size`, `water_level`, `height_multiplier`, `seafloor_depth`, `deep_ocean_depth`, `deep_ocean_threshold` (0.20), `ocean_offset` (-0.10), `coastal_easing` (0.25), `range_boost` (250.0), `islands_enabled` (bool), `islands_offset` (0.55), `islands_multiplier` (1.0), `height_exponent` (1.25). Missing keys use these defaults. **Reachability rationale (do not "fix" these back):** FBM layer values live in [0,1]; with `ocean_offset = -0.10` (more ocean), land ≈ `cont_h > 0.6` (~35–45% of the grid) and the fully-deep band (`cont ≤ 0.5 − threshold − DEEP_BLEND` = 0.1) is reachable at `deep_ocean_threshold = 0.20`. Positive offsets would starve the deep-ocean probe and over-flood land.
  - `WorldShape.smoothstep(a: float, b: float, x: float) -> float` — Hermite blend; works with `a > b` (reversed).
  - Module constants: `EDGE_BAND_FRAC := 0.08`, `DEEP_BLEND := 0.2`, `RANGE_CONT_FRAC := 0.5`, `ISLAND_BLEND := 0.25`, `ISLAND_HEIGHT_FRAC := 0.4`.

- [ ] **Step 1: Write the failing test** — `validate_world_shape.gd` (`extends SceneTree`, `_init → _run.call_deferred`, `_fail`/`_pass`; guard: `load("res://scripts/terrain/world_shape.gd")` null → `_fail`). Unit-test the composition with SYNTHETIC ctx + synthetic layer values (x=0, z=0 — away from the edge falloff unless testing it):
  - Deep ocean: `cont_h = -0.5` (a synthetic value below the FBM's [0,1] range — reaches the fully-deep end of the blend), `deep_ocean_depth = 400`, `seafloor_depth = 200`, `islands_enabled = false` → h ≈ `water_level − 400` (tolerance 1 m).
  - Ordinary ocean: `cont_h = 0.45` → h between `water_level − 201` and `water_level` (shelf edge; not deep).
  - Land: `cont_h = 0.9`, `detail_h = 0.5`, `height_exponent = 1.0`, `range_boost = 0`, `range_h = 0` → h ≈ `water_level + 0.5 · height_multiplier` (tolerance 1 m).
  - Range boost: same, `range_boost = 250`, `range_h = 1.0`, `cont_h = 1.0` → h ≥ land case + 200 (ranges add on continent interiors).
  - Coastal blend: `cont_h = 0.5`, `coastal_easing = 0.25` → h strictly between the ocean and land values.
  - Island: ocean ctx (`cont_h = 0.3`), `islands_enabled = true`, `island_h = 0.9`, `islands_offset = 0.55`, `islands_multiplier = 1.0`, `detail_h = 0.6` → h > ocean floor + 20 (raised toward `water_level + ISLAND_HEIGHT_FRAC · height_multiplier · detail`).
  - Islands disabled: same ctx, `islands_enabled = false` → h ≈ ocean value.
  - Edge falloff: `x = world_size · 0.5` → h ≈ `water_level − seafloor_depth` (boundary invariant).
  - `smoothstep`: (0,1,0)=0, (0,1,1)=1, (0,1,0.5)=0.5, reversed (1,0,0.5)=0.5.

- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_world_shape.gd` → clean `_fail` at the load guard (file absent). Not a hang.

- [ ] **Step 3: Implement `world_shape.gd`** — `class_name WorldShape extends RefCounted`, pure/static. Composition algorithm (defaults above; blend constants in the module):
  ```gdscript
  var edge := clampf((world_size * 0.5 - maxf(absf(x), absf(z))) / (world_size * EDGE_BAND_FRAC), 0.0, 1.0)
  var cont := cont_h + ocean_offset
  var shelf := smoothstep(0.5 - coastal_easing, 0.5 + coastal_easing, cont)
  var deep := smoothstep(0.5 - deep_ocean_threshold + DEEP_BLEND, 0.5 - deep_ocean_threshold - DEEP_BLEND, cont)
  var ocean_h := water_level - lerpf(seafloor_depth, deep_ocean_depth, deep)
  var t := clampf(pow(detail_h, height_exponent), 0.0, 1.0)
  var land_h := water_level + height_multiplier * t
  land_h += range_boost * range_h * clampf((cont - 0.5) / RANGE_CONT_FRAC, 0.0, 1.0)
  var h := lerpf(ocean_h, land_h, shelf)
  if islands_enabled and shelf < 1.0:
      var isl := smoothstep(islands_offset, islands_offset + ISLAND_BLEND, island_h * islands_multiplier) * (1.0 - shelf) * (1.0 - deep)
      var isl_top := water_level + height_multiplier * ISLAND_HEIGHT_FRAC * t
      h = lerpf(h, maxf(h, isl_top), isl)
  h = lerpf(water_level - seafloor_depth, h, edge)
  return h
  ```
  `smoothstep(a, b, x)`: `var u := clampf((x - a) / (b - a), 0.0, 1.0); return u * u * (3.0 - 2.0 * u)` (handles `a > b`). No node/render coupling.

- [ ] **Step 4: Run to verify it passes** — `validate_world_shape.gd` → PASS.

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/world_shape.gd godot/tests/validate_world_shape.gd` ; `git commit -m "feat(terrain): pure world-shape composition module (world-shape Task 1)"`

---

### Task 2: Generator integration + knob retirement

**Files:**
- Modify: `godot/scripts/terrain/terrain_generator.gd` (exports; `_recreate_noise`; `sample_height_raw`; new shape-noise instances + cached ctx)
- Test: `godot/tests/validate_terrain.gd` (extend: new-shape probes + canary; surviving probes must stay green)

**Interfaces:**
- Consumes: Task 1's `WorldShape.compose_raw(x, z, ctx, detail_h, cont_h, island_h, range_h)` + `WorldShapeScript` preload pattern.
- Produces: generator exports `ocean_offset`, `continents_scale`, `deep_ocean_threshold`, `deep_ocean_depth`, `islands_enabled`, `islands_scale`, `islands_multiplier`, `islands_offset`, `range_scale`, `range_boost`, `coastal_easing` (defaults per Task 1; `deep_ocean_depth := 400.0`, `range_boost := 250.0`, `ocean_offset := -0.10`, `coastal_easing := 0.25`, `deep_ocean_threshold := 0.20`, `islands_offset := 0.55`, `islands_multiplier := 1.0`, scales `1.0`, `islands_enabled := true`); fields `_cont_noise`, `_island_noise`, `_range_noise` (NoiseScript instances, seeds `noise_seed + 101/202/303`; continentalness: 2 octaves, scale `world_size * 0.75 / continents_scale`, no ridge/warp; islands: 3 octaves, scale `2000.0 / islands_scale`; ranges: 4 octaves, scale `6000.0 / range_scale`, `ridge_weight = 1.0`); cached `_shape_ctx` Dictionary (rebuilt on knob change / `_recreate_noise`); `shore_t` REMOVED (see Step 3's reference rule). Noise-scale-affecting setters (`continents_scale`, `islands_scale`, `range_scale`) call `_recreate_noise()` + `_schedule_rebuild()`; other knobs only `_schedule_rebuild()`.

- [ ] **Step 0 (recon, no code):** `grep -rn "shore_t" godot/` — record every reference. Rule: if a reference lives in `main_menu.gd` (the user's stash is pending), do NOT edit that file — keep the `shore_t` export as a documented deprecated no-op (setter warns once, composition ignores it) and ledger the ruling; finish removal when the stash pops. References elsewhere (tests/settings keys) are cleaned in this task.

- [ ] **Step 1: Write the failing test** — extend `validate_terrain.gd` (after the ribbon probe): guard `gen.get("_cont_noise") == null → _fail("shape-noise instances missing (Task 2)")`. Then:
  - *Deep ocean exists:* ≥ 64 pipeline cells with `h ≤ water_level − deep_ocean_depth + 1.0` (fails pre-integration: the old uniform seafloor bottoms at −200).
  - *Continent coherence:* 8-connected components of `h ≥ water_level` on the pipeline grid (BFS, the diag_look pattern): the largest component ≥ 2000 cells AND ≥ 50% of all land cells (fails pre-integration: the archipelago's largest fragment is far smaller).
  - *Canary:* time the existing chunk-ring drain loop; print `RING_MS=`; fail if ≥ 5000 ms.
  - All surviving probes (edge seafloor, apron flat+dry, height range, water presence, ridge/warp, erosion slope reduction, hydrology consistency, I1/I3/C1, sync-path, ribbons, determinism) must stay green — if one legitimately fails due to the shape change, ledger a ruling and restate it.

- [ ] **Step 2: Run to verify it fails** — → FAIL at the `_cont_noise` guard (clean `_fail`, not a hang).

- [ ] **Step 3: Implement** — add the exports/fields/instances per the Interfaces block; extend `_recreate_noise()` to build all four instances (offsets +101/+202/+303); rebuild `_shape_ctx` there; delegate `sample_height_raw` to `WorldShape.compose_raw` (null-instance guard returns `water_level − seafloor_depth`, preserving the old fallback); remove the `shore_t` remap branch per Step 0's rule; wire the new knob setters.

- [ ] **Step 4: Run to verify it passes** — `validate_terrain.gd` → PASS; full suite (`validate_world_shape`, `validate_water`, `validate_textures`, `validate_rivers`) green; headless loads clean: `godot --headless --path godot --quit-after 3` AND `godot --headless --path godot res://scenes/flight_sim.tscn --quit-after 5` (zero errors).

- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/terrain_generator.gd godot/tests/validate_terrain.gd` ; `git commit -m "feat(terrain): Tectonic-style shape stack wired into the generator (world-shape Task 2)"`

---

### Task 3: World-invariant probes + starting values

**Files:**
- Modify: `godot/tests/validate_terrain.gd` (add probes)
- Modify (only if a probe forces it): `godot/scripts/terrain/terrain_generator.gd` (starting constant values)

**Interfaces:**
- Consumes: Tasks 1–2 (the new world exists).
- Produces: the pinned world contract — land band, ranges, islands, deep-ocean presence — that Task 4 tunes against and future plans inherit.

- [ ] **Step 1: Write the probes** — extend `validate_terrain.gd`:
  - *Land fraction:* cells with `h ≥ water_level` ∈ [20%, 65%] of the grid.
  - *Ranges:* max `h ≥ water_level + 0.5 · height_multiplier` (peaks reach the upper half — the ranges layer, not detail noise alone).
  - *Islands:* ≥ 2 land components of 2–800 cells NOT connected to the largest component (interior-ocean islands; the old archipelago also has these — the probe pins they SURVIVE the new stack, and Task 4's eyes judge whether they read as Tectonic-style islands).
  - *Deep ocean:* ≥ 2% of ocean cells are deep (`h ≤ water_level − deep_ocean_depth + 1`).
  - *Determinism:* two fresh generators, same seed → identical `sample_height` at 128 fixed points (the existing gen2 pattern extended to the new layers).
- [ ] **Step 2: Run; tune starting values until green** — probes red on the Task-2 defaults are EXPECTED (they pin the behavioral target): adjust the named starting constants (`ocean_offset`, `range_boost`, island knobs, scales) until every probe passes; record each adjustment in the ledger (`value: old → new, probe`). Never weaken a probe threshold to pass — adjust the world.
- [ ] **Step 3: Full suite green** — all five validate scripts; terrain suite run twice (determinism).
- [ ] **Step 4: Commit** — `git add godot/tests/validate_terrain.gd godot/scripts/terrain/terrain_generator.gd` ; `git commit -m "test(terrain): pin the Tectonic-style world contract + tuned starting values (world-shape Task 3)"`

---

### Task 4: Visual checkpoint + shape tuning

**Files:**
- Modify (only if tuning says so): `godot/scripts/terrain/terrain_generator.gd` (knob defaults)
- Test: none new — the suite stays the gate; the user's eyes are the checkpoint.

**Interfaces:**
- Consumes: Tasks 1–3 (the new world renders in preview + flight).
- Produces: tuned defaults + ledger records of every iteration (value changed → what it looked like).

- [ ] **Step 1: Full suite green** — all five validate scripts (terrain twice).

- [ ] **Step 2: Visual checkpoint (user)** — `godot --path godot` → Terrain tab + Generate & launch. Check against the behavioral target: continent-like landmasses (not scattered cones); islands in the oceans between; deeper oceans between continents; massive ridged mountain ranges ON continents; coastal shelves read naturally; the origin airfield still dry and reachable; rivers/ribbons still behave (they'll be short until the filling plan — expected); no streaming stall; console clean. User reports; iterate.

- [ ] **Step 3: Tuning iterations (as the user's report requires)** — knobs: land/ocean ratio (`ocean_offset`), continent size/count (`continents_scale`), range massifs (`range_boost`, `range_scale`), island character (`islands_enabled/scale/multiplier/offset`), ocean depths (`seafloor_depth`, `deep_ocean_depth`, `deep_ocean_threshold`), coast width (`coastal_easing`). Every iteration recorded in the ledger.

- [ ] **Step 4: Commit** — any tuning changes; `git commit -m "feat(terrain): tune world-shape knobs against the rendered look (world-shape Task 4)"` (skip if none).

---

## Done when

- All five validate scripts pass headless (terrain seeded/deterministic, run twice); project + flight_sim scene loads clean.
- The world shows: coherent continents, interior islands, deep oceans, ridged ranges on continents — user-confirmed at the Task 4 checkpoint with tuning iterations recorded.
- Surviving Plan-1 probes green (or ledgered restatements); `shore_t` retired (or ledgered deferred-if-stash-blocked); erosion/hydrology/ribbons/apron/physics seam untouched.
- The filling-hydrology plan (design already written) is unblocked to execute against this world.

## Left to the builder

- Exact blend constants inside `world_shape.gd` beyond the defaults given (DEEP_BLEND, ISLAND_BLEND, the range continentality ramp) — named constants, tunable.
- Noise instance octave/persistence/warp details beyond the stated starting points.
- Probe threshold tightening after Task 3's measured defaults (bands may widen/narrow once, ledgered).
- Task decomposition adjustments if a step proves too large mid-flight (ledger any ruling).