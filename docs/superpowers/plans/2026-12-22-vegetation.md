# Biome-driven vegetation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native/inline — the established method under the user's standing "continue without approval" directive) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Forests that read as forests — biome-driven, seed-deterministic, instanced vegetation (conifer / broadleaf / shrub / rock) scattered per chunk by altitude + moisture + slope, with hard exclusions, visual-only, retro low-poly.

**Architecture:** A pure `vegetation.gd` biome classifier (height + moisture + slope → variant or −1) feeds a generator `vegetation_fn(wx, wz)`; each `TerrainChunk.build()` scatters a seeded jittered grid over its footprint, calls `vegetation_fn` per candidate, and instances the survivors into one `MultiMeshInstance3D` per mesh variant (the smoke MultiMesh pattern), culled/rebuilt with the chunk's LOD streaming. Meshes are sculta-authored low-poly `.glb` committed to the repo.

**Tech Stack:** GDScript (Godot 4.8), sculta 0.4.7 (build-time mesh authoring), MultiMeshInstance3D.

**Spec:** `docs/superpowers/specs/2026-12-22-vegetation-design.md`

## Global Constraints

- Offline-only; seed-deterministic (same seed ⇒ bit-identical vegetation — seeded scatter, no global RNG).
- MIT-clean; sculta is a build-time tool only (committed `.glb`; no sculta code linked in).
- Godot 4.8; **no Rust changes** (vegetation is visual-only — no collision).
- `godot/scripts/main_menu.gd` OFF-LIMITS (user-stashed); `flight_sim.gd` stash-safe.
- Bounded cost: placement is per-chunk at build time over a bounded candidate set; instanced via MultiMesh; LOD-scaled density; no per-frame scatter.
- Visual-only: no tree collision in 0.5.0.
- Every task: the six Godot suites + both scene loads stay green; new `validate_vegetation.gd` green.

## Review Focus

The five input classes the spec implies that no single task's happy-path exercises — each pinned to the owning task's test:

1. **Framerate over a forested chunk** — instanced MultiMesh + LOD-scaled density must not cliff the frame rate. → Task 3 build-time canary + Task 4 visual smoke.
2. **Trees near water / steep slopes / snow line** — nothing below `water_level`, on slope > `SLOPE_MAX`, or above `SNOW_LINE`. → Task 2 classify exclusions + Task 3 instance-position probe.
3. **Biome contrast** — a moist temperate chunk must be visibly denser than an arid/alpine one (forests read as forests). → Task 3 density-scaling probe.
4. **Seed determinism** — same seed ⇒ identical transforms/variants. → Task 2 + Task 3 determinism probes.
5. **Chunk LOD streaming** — vegetation culls/rebuilds with the chunk; no leak or pop-in across recenter/LOD switches. → Task 3 `_clear` probe + scene loads.

---

### Task 1: sculta vegetation meshes + build step

**Files:**
- Create: `tools/vegetation/conifer_tall.sculta`, `conifer_short.sculta`, `broadleaf_oak.sculta`, `shrub_bush.sculta`, `rock_boulder.sculta` (variant set — pin count from renders, ledger)
- Create: `scripts/build_vegetation.sh` (sibling of the planned `build_props.sh`)
- Create: `godot/assets/vegetation/*.glb` + `godot/assets/vegetation/*.render.png` (committed)

**Interfaces:**
- Produces (Tasks 3–4 consume these exact paths): the `.glb` mesh files under `godot/assets/vegetation/`, one per variant, Z-up, metre-scale, origin at base (`align_z0`), flat-shaded retro palette via `mat`/vertex colour. Variant→file map is a const in `vegetation.gd` (Task 2).

- [ ] **Step 1: Author the .sculta scripts** — low-poly, watertight, Z-up: conifer = stacked `cone` tiers + `cyl` trunk; broadleaf = `icosphere`/`sphere` canopy + `cyl` trunk; shrub = small `icosphere`; rock = deformed `icosphere`/`box`. `mat` carries the retro palette (evergreen / autumn / dry-grass / stone). `align_z0` so the base sits at y=0.
- [ ] **Step 2: Lint clean** — `sculta lint --strict tools/vegetation/*.sculta` → no errors. Fix until clean.
- [ ] **Step 3: Build + render** — `scripts/build_vegetation.sh` runs `sculta eval --strict --out godot/assets/vegetation/<name>.glb <script>` + `sculta render --out <name>.render.png` per asset. Commit `.glb` + `.render.png`.
- [ ] **Step 4: Verify meshes** — `sculta inspect` each `.glb` (watertight, sane bounds, metre-scale); view the render PNGs (retro-readable, base at origin). Ledger the variant set + any shape tuning.
- [ ] **Step 5: Commit** — `git add tools/vegetation scripts/build_vegetation.sh godot/assets/vegetation` ; `git commit -m "feat(assets): sculta vegetation meshes — conifer/broadleaf/shrub/rock (vegetation Task 1)"`

---

### Task 2: biome classifier module + generator vegetation_fn

**Files:**
- Create: `godot/scripts/terrain/vegetation.gd` (pure static biome logic + constants)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (moisture noise instance, `vegetation_fn`, `vegetation_enabled`/`vegetation_density` exports, mesh-variant load)
- Modify: `godot/scripts/flight_sim.gd` (`_TerrainSettingKeys` += the two vegetation knobs)
- Test: `godot/tests/validate_vegetation.gd` (NEW — classify rules, exclusions, determinism, density)

**Interfaces:**
- Consumes: Task 1's `.glb` paths; `TerrainNoise` (a second low-frequency instance for moisture); `TerrainGenerator.sample_height` + a slope signal.
- Produces (Tasks 3–4 rely on these exact names):
  - `TerrainVegetation.VARIANT_{CONIFER,BROADLEAF,SHRUB,ROCK}` int consts + `MESH_PATHS: Dictionary` (variant → `res://assets/vegetation/<name>.glb`).
  - `TerrainVegetation.SNOW_LINE`, `SLOPE_MAX`, `COLD_LINE` float consts (tuning knobs — pin from measurement, ledger).
  - `TerrainVegetation.classify(height: float, moisture: float, slope: float, density: float) -> int` — returns a variant index or `-1` (no vegetation). Exclusions first (`height < water_level`, `slope > SLOPE_MAX`, `height > SNOW_LINE` → −1), then biome by altitude+moisture, then deterministic density thinning. Pure/static, no RNG (a deterministic hash of the inputs gates density).
  - `TerrainGenerator.vegetation_fn(wx: float, wz: float) -> int` — samples height + moisture noise + slope, calls `classify` with `vegetation_density`; `-1` when `vegetation_enabled` is false.
  - `@export var vegetation_enabled := true`, `@export_range(0.0, 3.0, 0.05) var vegetation_density := 1.0`.

- [ ] **Step 1: Write the failing test** — `validate_vegetation.gd`: build a generator, assert (a) `classify` returns −1 below water_level / above SNOW_LINE / on slope > SLOPE_MAX; (b) a cold-high-moist cell → CONIFER, a temperate-lowland-moist cell → BROADLEAF, an arid cell → SHRUB/ROCK or −1; (c) `classify` is deterministic (same inputs → same output) and density-monotone (higher density → ≥ vegetation, never less); (d) `vegetation_fn` returns −1 when `vegetation_enabled=false`, and is deterministic for a fixed seed. RED at the `has_method("classify")` guard (runtime `load()` + dynamic dispatch — the filling-plan pattern).
- [ ] **Step 2: Run to verify it fails** — `godot --headless --path godot --script res://tests/validate_vegetation.gd` → FAIL at the classify guard (not a parse error).
- [ ] **Step 3: Implement** — `vegetation.gd` (consts + `classify` pure/static); generator: a moisture `TerrainNoise` (low freq, seeded from `noise_seed`), `vegetation_fn` (height + moisture + slope → `classify`), the two exports, mesh-path load for Task 3. `flight_sim.gd`: add the two keys to `_TerrainSettingKeys`.
- [ ] **Step 4: Run to verify it passes** — `validate_vegetation.gd` → PASS; six-suite gate + both scene loads green. Ledger the pinned thresholds (SNOW_LINE, SLOPE_MAX, COLD_LINE, density curve).
- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/vegetation.gd godot/scripts/terrain/terrain_generator.gd godot/scripts/flight_sim.gd godot/tests/validate_vegetation.gd godot/tests/validate_vegetation.gd.uid` ; `git commit -m "feat(terrain): biome classifier + generator vegetation_fn (vegetation Task 2)"`

---

### Task 3: chunk scatter + MultiMesh instancing

**Files:**
- Modify: `godot/scripts/terrain/terrain_chunk.gd` (vegetation layer in `build()` + `_clear()`)
- Modify: `godot/scripts/terrain/terrain_generator.gd` (`_spawn_chunk` supplies `vegetation_fn`, density, mesh variants, seed)
- Test: `godot/tests/validate_vegetation.gd` (scatter determinism, instance-position exclusions, density contrast, `_clear` cleanup, build canary)

**Interfaces:**
- Consumes: `TerrainGenerator.vegetation_fn` (Task 2); `TerrainVegetation.MESH_PATHS` (Task 2); the chunk's `world_cell`/`chunk_size`/`lod`.
- Produces: `TerrainChunk.vegetation_fn: Callable`, `vegetation_density: float`, `vegetation_meshes: Array` (loaded per variant), `vegetation_seed: int` fields; per-variant `MultiMeshInstance3D` children named `Veg_<variant>`; `_veg_nodes: Array` for `_clear`.

- [ ] **Step 1: Write the failing test** — extend `validate_vegetation.gd`: build a generator, spawn a chunk over a known biome, assert (a) instance count > 0 in a moist temperate chunk and ~0 below water / on a steep cell (instance positions respect exclusions); (b) determinism — two builds of the same chunk → identical MultiMesh transforms; (c) density contrast — a high-`vegetation_density` chunk has ≥ instances than a low one; (d) `_clear()` frees all `Veg_*` nodes; (e) build-time canary < budget ms per chunk (print). RED at the `vegetation_fn` field guard.
- [ ] **Step 2: Run to verify it fails** — `validate_vegetation.gd` → FAIL at the new guard.
- [ ] **Step 3: Implement** — `TerrainChunk.build()` gains a vegetation layer: a seeded jittered grid over `world_cell..+chunk_size` (RNG from `vegetation_seed` + cell — `RandomNumberGenerator`, seeded, no global RNG; LOD-scaled candidate count), each candidate → `vegetation_fn.call(wx, wz)`; survivors grouped per variant → one `MultiMeshInstance3D` per variant (`TRANSFORM_3D`, `custom_aabb` = chunk bounds, transform = position + yaw + uniform-scale jitter, `material_override` = the shared retro material). `_clear()` frees the `Veg_*` nodes. `_spawn_chunk` supplies the fields + loads the variant meshes once (generator-cached).
- [ ] **Step 4: Run to verify it passes** — `validate_vegetation.gd` → PASS; six-suite gate + both scene loads green, zero errors. Ledger the measured per-chunk build cost + candidate count.
- [ ] **Step 5: Commit** — `git add godot/scripts/terrain/terrain_chunk.gd godot/scripts/terrain/terrain_generator.gd godot/tests/validate_vegetation.gd` ; `git commit -m "feat(terrain): per-chunk vegetation scatter + MultiMesh instancing (vegetation Task 3)"`

---

### Task 4: visual checkpoint + tuning

**Files:** none new (tuning only, if the user's report requires) — `vegetation.gd` thresholds, scatter density, mesh variants.

- [ ] **Step 1: Full suite green** — six validate scripts + both scene loads.
- [ ] **Step 2: Visual checkpoint (user)** — `godot --path godot` → fly over forested terrain. Check: forests read as forests (dense temperate moisture, sparse alpine/arid); nothing on water / steep slopes / snow; no framerate cliff; no floating/popping across chunk recenter; console clean. User reports; iterate thresholds/density (every iteration ledgered: value → what it looked like).
- [ ] **Step 3: Commit tuning** — `git add` the tuned files ; `git commit -m "feat(terrain): vegetation density/threshold tuning (vegetation Task 4)"` (only if tuning applied).

---

## Done when

- Vegetation is biome-driven (conifer/broadleaf/shrub/rock by altitude+moisture+slope), seed-deterministic, instanced per chunk via MultiMesh, LOD-culled, feature-flagged (`vegetation_enabled`) + tunable (`vegetation_density`), persisted via `_TerrainSettingKeys`.
- Hard exclusions hold: nothing below `water_level`, on slope > `SLOPE_MAX`, or above `SNOW_LINE`.
- Meshes: sculta lint-clean, committed `.glb` + render PNGs, MIT-clean boundary.
- No Rust changes; `main_menu.gd` untouched; six suites + `validate_vegetation` + both scene loads green.
- The user's visual smoke confirms forests read as forests with no framerate cliff.

## Notes for the next plans (§5/§6 props+collision, §7 airport mission)

- Vegetation is visual-only — §6 prop collision may add tree collision later (the per-variant MultiMesh + manifest machinery would extend, but 0.5.0 defers it).
- The sculta build-step pattern (`build_vegetation.sh`) is the template for §5's `build_props.sh` (buildings/airport) — same lint/eval/render/commit discipline.
- `vegetation.gd`'s moisture noise + biome classifier are reusable if §7 needs terrain-aware mission placement.