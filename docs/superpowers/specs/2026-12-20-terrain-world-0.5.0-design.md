# v0.5.0 — Realistic Terrain & Interactive World

**Date:** 2026-12-20
**Status:** Approved (user approved 2026-12-20; builder check complete)
**Target:** `v0.5.0` — realistic offline terrain, a collidable world (buildings, airports, vegetation), physical water, and airport missions
**Branch:** `feat/v0.5.0-terrain-world`

## Goal

Make the flight sim world **realistic, interactive, and fully offline**: replace the flat, color-banded terrain with eroded, river-carved land under a coherent **retro pixelated** art direction; add **proper, physical water bodies** (ocean, lakes, rivers) that are a real hazard; populate a **finite, bounded world** with **biome-driven vegetation** and **sculta-generated buildings/airports** the aircraft can **collide with**; and add an **airport approach/landing mission** that reuses the existing mission contract. Everything generated from a seed, nothing touching the network at runtime.

## Scope

**In:**
- **Finite bounded world** (~32–48 km square, seeded, origin-centered) with realistic procedural generation: ridged/domain-warped noise, global erosion, river carving.
- **Proper hydrology:** ocean at sea level, depression-filled lakes, river water surfaces — and **water is physical (crash on contact)**.
- Retro **pixelated** texture pipeline (low-res nearest-filtered splat atlas) for terrain + water; replaces the vertex-color bands.
- Biome-driven **vegetation** (trees/shrubs/rocks) via MultiMesh, visual-only.
- **Buildings + airports** as a sculta-authored `.glb` kit, deterministically placed.
- **Prop + water collision** in Rust (new `FlightSimNode` obstacle API + hitbox/integrator wiring).
- **Airport mission scenario** reusing the 35-channel `mission.v1` contract (no channel/version bump), in a **separate opt-in eval suite**, with heuristic baseline + telemetry.
- Terrain-tab UI controls for the new knobs (erosion, rivers, water level, vegetation density, prop placement, world size).

**Out:**
- RL *perception* of terrain/props/airports in observations (0.6.0 — contract version bump + retraining).
- Real-world DEM / heightmap import (later release).
- Any runtime network/API dependency.
- Third-party terrain addons (Terrain3D, etc.).
- Retro-styling the existing procedural aircraft.
- Prop collision inside the RL mission env (placement keeps buildings clear of approach corridors; landing is on the flat apron).
- Crash-and-respawn / damage-model semantics (0.5.0 collision is soft-impulse with the ground clamp as net).

## Non-goals / anti-goals

- **Not** a PS1 aesthetic horror show: no affine texture warping, vertex jitter, or dithered fog (user chose "clean pixelated"). Runways and landing cues must stay readable.
- **Not** a physics rewrite: the 6-DOF core, RK4 step, and atmosphere stay as-is. Terrain/props/water extend, not replace, the integrator.
- **Not** a contract break: trained checkpoints and the 35-channel mission layout keep working; the published exam baseline and BC dataset are untouched.
- **Not** infinite: the world is bounded this release. Infinite streaming is dropped in favor of coherent global hydrology.
- **Failure condition:** if the retro look makes the sim un-flyable (can't read terrain/runway), or if prop/water collision destabilizes the integrator, the release is a regression — not a success.

## Constraints

- **Offline-only.** Terrain, props, vegetation, and water are generated/bundled in-repo. No runtime web calls, no tile servers, no live data.
- **License-clean.** sculta is GPL-3.0; this workspace is MIT. sculta is used **only** as an external build-time tool (`.sculta` scripts → `.glb` + collision manifests committed to the repo). No sculta code is linked into any crate.
- **Seed-deterministic.** Same seed + params ⇒ same world height grid (RL/eval reproducibility on the visual sim depends on this; see §7 for the headless mission-env caveat).
- **Performance.** Vegetation/props are instanced + distance-culled; terrain keeps the existing LOD streaming and per-frame build budgets (`_drain_pending` vert budget, `_update_physics_grid` 2048 cells/frame).
- **Engine.** Godot **4.8** is the local binary (README badge says 4.7); `build_gdext.sh` builds the GDExtension against whatever Godot is local via the `api-custom` feature, so the version label is cosmetic. Update the README badge to match.

## Approaches considered (and picks)

| Area | Options | Pick & why |
|------|---------|-----------|
| **World extent** | (A) Finite bounded world · (B) Infinite streaming | **(A).** Proper ocean/rivers/lakes need a bounded domain; the effective play area is already ~12 km (mission range 5 km, view ±6 km), so a ~40 km world comfortably contains it. (B) makes world-edge ocean impossible and hydrology patch-local. |
| **Terrain generation** | (A) Upgrade existing chunked Godot generator · (B) Third-party addon · (C) Move generation into Rust | **(A).** Keeps the LOD streamer, physics-grid bridge, and "Godot visuals / Rust physics." (B) fights the bridge; (C) only pays off for 0.6.0 RL-perception. |
| **Water behavior** | (A) Physical hazard (crash on contact) · (B) Decorative only | **(A).** "Proper water bodies" need teeth; landing on invisible seafloor under a pretty ocean reads as broken. (B) deferred. |
| **Texture art direction** | (A) Clean pixelated splat atlas · (B) Full PS1 | **(A).** Retro vibe with readable runways; lower shader risk. |
| **Prop assets** | (A) sculta build-time kit · (B) Hand-authored Blender · (C) Downloaded packs | **(A).** Offline, parametric, style-coherent, MIT-clean. |
| **Airport mission** | (A) Reuse 35-ch `mission.v1`, add phases, separate eval suite · (B) New channels / contract bump · (C) Fold into `default_scenarios()` | **(A).** Honors "observation contract unchanged"; separate suite protects the published exam baseline + BC data. (B) is the 0.6.0 path; (C) re-cuts baselines. |
| **Prop/water collision** | (A) Rust primitives via new FlightSimNode API · (B) Godot collision bodies | **(A).** The plane is Rust-driven — Godot colliders never touch it. |

## Design

### 1. Realistic terrain generation (finite world)

Single source of truth stays `godot/scripts/terrain/`. The physics bridge is **unchanged in shape** — Rust keeps consuming whatever `sample_height()` returns.

- **Bounded domain:** a **finite world** of configurable `world_size` (default ~40 km, square, origin-centered, seeded). The origin apron/airport sits at world center (NED 0,0 = mission home gate). Chunks still stream for LOD **within the world bound**; outside the bound the height function returns seafloor/ocean (no terrain chunks). Edge behavior: **terrain falls away into surrounding ocean; the water plane extends to the horizon — no hard wall, no invisible crash boundary.**
- **Noise upgrade** (`noise.gd`): replace plain FBM Perlin with **domain-warped ridged multifractal** noise for real mountain ranges, plateaus, and valleys. Keep existing `seed/scale/octaves/persistence/lacunarity`; add `ridge_weight`, `warp_scale`, `warp_strength`.
- **Global erosion:** because the domain is bounded, erosion runs as a **seeded thermal + hydraulic pass over a coarse global grid** (threaded, deterministic, computed once per seed and cached), sampled by chunks. Thermal smooths over-steepened slopes; hydraulic/flow-accumulation carves drainage valleys. Exact algorithm is a **builder call** (constraint: deterministic, bounded cost, output feeds `sample_height()`).
- **Height mapping** changes so basins/coastlines fall **below the water table** (today's `[0,1]·multiplier` never goes negative — that's why there are no real depressions).
- The runway-apron flattening (`_flatten_amount`, `runway_zone`) is **preserved and generalized** to multiple flat sites (§5).
- **Physics grid:** with a finite world, the Rust grid can either (a) keep the existing moving local grid (still valid — it samples the bounded world function), or (b) push a whole-world grid once and retire recentering. Props are pushed **once** (finite set, no streaming window). Builder picks; note a 40 km world at 48 m spacing is ~700k cells, so consider coarser spacing or faster fill if (b).

### 2. Hydrology — proper, physical water bodies

- **Water level** (`water_level`, default at/near the 0 datum): a scalar in the height model.
- **Ocean/sea:** water where terrain height < `water_level`, connected to the world edge; a large water plane at `water_level` extending to the horizon.
- **Inland lakes:** **depression-filling flood** (e.g. Planchon–Darboux priority-flood on the coarse global grid) so water pools in basins below `water_level`. Deterministic from seed.
- **Rivers:** water surfaces (ribbons/decals) along the carved flow-accumulation paths, running downhill toward lakes/ocean.
- **Water is physical — crash on contact (ditching).** Ocean, lake, or river contact ends the flight. Representation: water contact is derived from the height grid + `water_level` (aircraft AGL ≤ 0 over a region where `terrain.height(pos) < water_level` ⇒ water contact ⇒ crash), so **ocean/lake/river extents must be representable in the height grid or a water mask** (builder call: river/lake beds encoded below `water_level` in the grid is simplest). This extends the §6 collision path.
- **Water shader:** pixelated to match §3 — low-res nearest-filtered surface, simple animated normals/waves, shoreline foam where water meets land. Slots into `godot/shaders/` alongside `cartoon_sky.gdshader`.

### 3. Retro pixelated textures & shader

- **Low-res texture atlas** (grass / rock / sand / snow / dirt / water tiles), `Nearest` (point) filtering, no mip blur, so up close you see chunky pixels. Clean, not affine-warped.
- **Terrain material:** replace `vertex_color_use_as_albedo` with a **splat shader** blending atlas tiles by **slope, altitude, and moisture** (moisture = low-freq noise channel). Steep → rock, high → snow, low/wet → grass, shoreline → sand.
- **Mesh plumbing required:** `mesh_generator.gd` emits positions/normals/colors only — **no UVs**. Add per-vertex **splat weights** (custom attribute or packed UV) computed at build time, **or** world-space triplanar sampling in the shader. Builder picks; triplanar avoids mesh surgery but costs more samples.
- `sample_colour()` (vertex bands) is superseded by the splat shader; keep as a preview-viewport fallback if cheaper.

### 4. Vegetation

- **Biome-driven placement, not random scatter:** conifers at altitude/cold, broadleaf in temperate lowlands, clustering by the moisture channel; **nothing on steep slopes, above the snow line, or below `water_level`.** Forests read as forests.
- **Meshes:** sculta-generated low-poly tree/shrub/rock variants (§5), imported as `.glb`.
- **Instancing:** `MultiMeshInstance3D` per chunk (the project already uses MultiMesh for smoke), distance-culled; density scales with biome rules.
- **Visual-only in 0.5.0** — no collision on trees. Adding it later is cheap; now it would tank framerate for little gain.

### 5. Buildings & airports (sculta build-time pipeline)

- **Authoring:** `.sculta` scripts under `tools/props/`:
  - `buildings.sculta` — house, warehouse, tower, silo variants (parametric).
  - `airport.sculta` — runway strip, taxiway, hangar, control tower, terminal, approach lights, windsock.
  - `vegetation.sculta` — conifer/broadleaf/shrub/rock variants.
- **Build step:** `scripts/build_props.sh` runs `sculta eval --strict --out godot/assets/props/<name>.glb <script>` per asset and emits a **collision manifest** (`<name>.collide.json`: box/cylinder primitives in asset-local space). Both `.glb` and manifests are **committed**; the sim never calls sculta at runtime.
- **Placement:** a new `WorldProps` script (sibling of `TerrainGenerator`, instantiated in `flight_sim.gd` `_setup_procedural_terrain()`):
  - **Airports** on **flattened sites** — generalize `_flatten_amount` to N airport sites; the origin apron remains the primary/home airfield.
  - **Buildings** clustered by density + biome, kept **clear of runways and mission zones**.
  - Seeded RNG ⇒ deterministic from terrain seed + a prop seed.
- **Collision source of truth:** each placed prop's primitives (from its manifest) are transformed to world space and pushed to Rust (§6). Per-type primitive table is the fallback if manifests prove fiddly (builder call; manifests recommended).

### 6. Prop & water collision (Rust)

The aircraft is Rust-driven, so collision lives in `flight_core`, not Godot bodies.

- **New primitives** (`flight_core/src/hitbox.rs` or a new `props.rs`): `PropBox { centre_ned, half_extents, yaw }`, `PropCylinder { centre_ned, radius, height }`.
- **New check:** `check_prop_contacts(state, panels, &props) -> Vec<Contact>` — reuse the existing per-panel `Contact` shape; swap the terrain-height test for a point-in-primitive test with the primitive's normal.
- **Water contact:** §2's water hazard is checked in the same pass (aircraft below `water_level` over water ⇒ contact ⇒ crash). Ocean/lake/river extents come from the height grid / water mask.
- **Wake `resolve_contacts`:** it exists but is dead and its moment arm is hardcoded zero. Implement the moment using `contact.position_ned` vs CG, and wire it into `integrator::step`. **Outcome semantics: soft impulse resolution with the post-step ground clamp as the net — no crash-and-respawn or damage model in 0.5.0** (a building/water strike produces a contact/impulse and terminates via the existing `MissionTermination::GroundImpact`-style path or a new water-impact termination; the exact mapping is a builder call).
- **Thread props through the step:** `integrator::step` and `simulator::step_6dof` gain a `props: &[PropPrimitive]` (or a `GroundModel { terrain, props }` bundle). Signature change ripples through `flight_gd` + `flight_core/src/env/`; keep terrain-only callers working via a default/empty slice.
- **New FlightSimNode API** (`flight_gd/src/sim.rs`): FFI-friendly `#[func]`s — `clear_obstacles()`, `add_obstacle_box(...)`, `add_obstacle_cylinder(...)`. `flight_sim.gd` pushes placed-prop primitives here on spawn/regenerate (once — finite world).
- **Feature-flag** the whole path (`prop_collision_enabled`) so it can be disabled if it destabilizes the integrator.

### 7. Airport mission scenario

Reuses `flight_core/src/mission.rs` machinery; **no observation-contract change**.

- **Contract preserved:** the 16 mission features (`MISSION_FEATURE_NAMES`, `mission.rs:104`) are geometric (pickup/home distance/bearing/alt-error, phase, speed margin, dwell, offsets, bearing/climb rate, speed-target error). An approach-to-runway maps onto the **same channels**. **No `MISSION_FEATURE_DIM`/`MISSION_OBS_DIM` bump, no contract version bump, no checkpoint invalidation.** Landing-specific shaping (dedicated glide-slope/alignment channels) is deferred to 0.6.0.
- **New phases:** add `MissionPhase::{Approach, Landing}` (skyhook keeps `Outbound→Capture→Return`; `Capture`'s cable-tension logic is untouched). Airport scenario: `Outbound → Approach → Landing → Done`. The `phase` channel (index 24) carries scenario-scoped indices; the **skyhook encoding (0/1/2) is unchanged**, so existing scenarios/checkpoints behave identically. Phase-index encoding for the new phases is a builder call.
- **Zone/geometry:** targets the **origin apron** (home gate is already NED (0,0)); pickup-zone machinery reused with a runway-aligned gate. Touchdown = AGL ≤ threshold + low vertical speed + within the runway footprint; then dwell ⇒ complete.
- **Heuristic baseline:** teach `HeuristicPolicy::act` (`rl_agent/src/policy.rs`, phase match ~383) an approach/landing branch (align to runway bearing, glide-slope descent, flare). Eval-only, like the skyhook heuristic.
- **Separate opt-in eval suite (decision):** airport scenarios live in a new `airport_scenarios()` + a CLI flag (e.g. `--mission-suite airport`), **not** in `default_scenarios()`. This keeps the published 30-scenario exam baseline and the `imitate.rs` BC dataset untouched (existing `eval.rs` test asserting exactly 30 spread scenarios stays green). `run_eval_suite`'s hardcoded capture/success semantics (`phase == Return|Done`, `CapturedAndReturned`) get a scenario-aware path for the airport suite.
- **Headless mission-env terrain (decision, follows from finite world):** the mission env is headless Rust with no runtime path to a Godot-generated grid. So the airport scenario uses a **committed, precomputed coarse grid for the origin region** (a build-time export, like the prop manifests) — i.e. the airport mission trains/evals on a **fixed, seed-independent terrain**, giving a consistent training environment. **Consequence (confirmed reading): nothing in 0.5.0's RL path samples the player's generated world; the seed-determinism constraint applies to the visual sim only.** If the committed-grid export proves heavier than expected, the flat fallback (airport scenario on flat terrain, terrain-faithful approach lives only in the visual sim) is the documented escape hatch — but the finite world makes the committed grid the natural choice.

### 8. Settings & UI (Terrain tab)

Follow the existing transport: new keys → `TERRAIN_SETTING_KEYS` + `TERRAIN_DEFAULTS` + `_sanitize_terrain_setting` clamps (`main_menu.gd:103/120/1778`) → mirrored in `flight_sim.gd` `_TerrainSettingKeys` (`:40`) → survives the scene change via root metadata `raptor_terrain_settings`.

- **New knobs:** world size, erosion strength, river density, water level, vegetation density, prop/building density, airport-site count.
- **UI:** append to existing cards or add `_make_settings_card()` blocks (`:1607`); add to `PREVIEW_GEN_KEYS` (`:145`) only if the live turntable preview should reflect them.
- **Matching `@export` setters** in `terrain_generator.gd` (`_schedule_rebuild()` / a new prop/vegetation/world-bounds rebuild path).

### 9. Physics bridge (unchanged seam)

`TerrainGenerator._update_physics_grid` → `flight_sim.gd._push_physics_terrain` → `FlightSimNode.configure_terrain` → `Terrain::from_grid` → `integrator::step` (ground clamp + ground effect + orographic wind). **This seam is not modified** — only the height values it carries change (§1–2), plus the new prop/water primitives ride alongside (§6). The finite world may let the grid cover the whole domain once (§1), but the moving-local-grid path still works.

## Suggested build order

1. Finite-world terrain generation + hydrology (§1–2) — the foundation everything samples.
2. Pixelated terrain + water shader (§3).
3. Vegetation (§4) — needs the biome/moisture channels from §1.
4. sculta prop kit + build step (§5) — can start in parallel (asset authoring).
5. Prop + water collision Rust path (§6) — feature-flagged, tested with one box building first.
6. Airport mission scenario + separate eval suite (§7) — needs the origin airport from §5 and the committed origin grid.
7. Settings/UI (§8) — last, once knobs are stable.

## Verification

- `cargo test -p flight_core` (terrain, hitbox/prop/water collision, mission phases) — existing 164 tests stay green; add prop-collision, water-contact, and airport-phase tests.
- `cargo test -p rl_agent` (mission env, heuristic airport branch, airport suite) — existing tests green (incl. the 30-scenario exam assertion); airport suite runs via its own flag.
- `cargo test -p flight_gd` (new obstacle API).
- `cargo fmt --check` + `cargo clippy --workspace -- -D warnings`.
- Godot headless: extend `validate_terrain.gd` (finite world bounds, lakes/rivers present, water level respected, edge falls to ocean); new `validate_props.gd` (props placed, collision primitives pushed); `validate_mission.gd` (airport scenario phases + heuristic completes).
- Seed determinism: same seed ⇒ identical world height grid (hash-compare across runs) on the visual sim.
- Manual smoke: fly to the airport, land on the runway; crash into a building (soft impulse resolves, no integrator blowup); **ditch into the ocean (crash, as intended)**; retro textures readable at low and high altitude.
- sculta assets: `sculta lint` clean on every `.sculta` script; `.glb` + manifests committed.

## Risks & mitigations

- **Prop/water collision destabilizes the integrator** (waking `resolve_contacts` + moment arm): feature-flag it; land it behind a single box building with tests before the full kit; keep the post-step ground clamp as the safety net.
- **Committed origin grid for the mission env** is heavier than expected: escape hatch is the flat-terrain airport scenario for 0.5.0 (logic-only), terrain-faithful approach deferred to the visual sim.
- **Whole-world physics grid size/fill time** (if option (b) in §1): use coarser spacing or faster fill; the moving-local-grid path is the low-risk default.
- **Erosion/river cost** stalls chunk streaming: precompute on the coarse global grid once per seed (cached, threaded), keep within existing per-frame budgets; measure against the `_drain_pending` budget.
- **No-UV mesh change** ripples through `mesh_generator.gd` + preview: prefer triplanar shader sampling to avoid mesh surgery if splat weights prove messy.
- **Water-crash representation** (rivers/lakes not in the height grid): encode river/lake beds below `water_level` in the grid so a single height-grid check covers ocean + lakes + rivers.
- **sculta GPL contamination:** enforce the tool boundary in the build script (no `use`/link; only committed `.glb`/JSON outputs); note the license boundary in `README`.
- **Retro look hurts readability:** keep runways/landing cues high-contrast; validate at altitude and low pass.

## Decisions locked (from brainstorm + builder check)

- **Finite bounded world** (~32–48 km, seeded, origin-centered; edges fall into surrounding ocean; no hard wall).
- **Water is physical** — crash on contact (ditching), not decorative.
- Offline-only, no runtime API/network dependency.
- Terrain stays Godot-side generated; Rust consumes the grid (Rust-side generation deferred to 0.6.0).
- sculta is a build-time asset tool only (MIT-clean boundary).
- Clean pixelated textures (no PS1 affine/jitter/dither); aircraft textures unchanged.
- Vegetation is visual-only (no collision) in 0.5.0.
- Airport mission reuses the 35-channel contract (no bump, no checkpoint invalidation).
- **Airport scenarios live in a separate opt-in eval suite**, not `default_scenarios()` (protects exam baseline + BC data).
- **Headless mission env uses a committed origin-region grid** (fixed terrain for consistent training); seed-determinism applies to the visual sim only.
- Collision + mission depth (not full RL perception); collision outcome is soft-impulse with ground clamp as net (no crash-and-respawn/damage model).

## Left to the builder

- Exact erosion + depression-fill + river-ribbon algorithms (constrained: deterministic, bounded cost, river/lake beds encoded below `water_level`).
- Physics-grid strategy for the finite world: moving-local (default) vs. whole-world-once.
- Splat implementation: per-vertex weights vs. world-space triplanar.
- Water body representation (decals vs. merged mesh vs. per-chunk tiles) and the water-crash check's exact source (height grid vs. water mask).
- Prop collision manifests vs. per-type primitive table; the precise contact→termination mapping for building/water strikes.
- Whether the committed origin grid or the flat fallback is used for the airport scenario (spike the committed-grid export first; flat is the escape hatch).
- Prop-kit contents (which buildings/airports/vegetation variants, counts, density tuning); runway-layout constants (define once in `flight_core`, mirror in Godot); phase-index encoding for Approach/Landing.