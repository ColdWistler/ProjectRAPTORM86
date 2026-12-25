# Physical water (crash on contact) + river-bed carving — Design

**Date:** 2026-12-21
**Status:** Approved without review pause (user directive 2026-12-21: "continue
without approval now for everything" — the brainstorming gate is lifted by
opt-out; every how-decision below is the builder's call, stated explicitly)
**Branch:** `feat/v0.5.0-terrain-world`
**Series:** "Plan 5" — the deferred water-crash + carving plan handed off by
the filling-hydrology plan (its "Notes for Plan 5" + close-out revisit bundle).

## Intent and why

The filling-hydrology plan made the water **data** honest: `water_depth` now
covers ocean, inland seas, filled basins, and rivers (the river override keeps
mountain channels wet above sea level), and `is_water`/`water_depth` are
apron-aware. Two things are still missing for v0.5.0:

1. **Water has no teeth.** The spec (§2, locked decision): "Water is physical
   — crash on contact (ditching), not decorative. Landing on invisible seafloor
   under a pretty ocean reads as broken." Today the aircraft can fly across the
   ocean and skim river ribbons with nothing happening.
2. **Rivers are ribbons on slopes, not rivers in valleys.** The traced reaches
   render as strips riding the fill level; on hillsides the ribbon sits 0.3 m
   above unincised ground. "River-bed carving" was deferred from the filling
   plan: incise real channels along the traced paths so the water reads as
   water *in* the land.

## Goals

- **Water crash in Rust** (the aircraft is Rust-driven; Godot bodies never
  touch it): ocean, lake, basin, or river contact ends the flight via a new
  `MissionTermination::WaterImpact`.
- **River-bed carving**: the terrain is incised along the traced river reaches
  so the rendered ribbons sit inside shallow channels with banks.
- **Deterministic, bounded, offline**: same seed ⇒ same world, channels, and
  water mask; no new dependencies; pipeline costs stay within the existing
  canaries.
- **Contract-safe**: the 35-channel observation layout, checkpoints, and exam
  baselines are untouched (`MissionTermination` is not an observation channel;
  a serde `snake_case` variant addition is backward-compatible).

## Non-goals / anti-goals

- **No crash-and-respawn or damage model** (0.5.0 collision is soft-impulse
  with the ground clamp as net — spec Out).
- **No visible lakes above `water_level`.** The filling plan's invisible
  plumbing stands: above-sea-level basins hold no *rendered* lake. (Consequence
  accepted below: water is *physical* there even though it is not rendered.)
- **No shoreline foam / water shader changes** (deferred; design non-goal of
  the parent spec).
- **No prop collision** (next plan in the build order; the water path here is
  deliberately independent of the prop-primitive machinery).
- **No RL perception of water** (0.6.0).
- **Do not re-smoke the approved world shape**: carving is surgical (along the
  traced paths only); terrain far from rivers must stay bit-identical.

## Constraints

- Offline-only; seed-deterministic; MIT-clean; Godot 4.8; Rust workspace
  (`flight_core` / `flight_gd` / `rl_agent`) builds green (`cargo test`,
  `clippy -D warnings`).
- `godot/scripts/main_menu.gd` is user-stashed and off-limits; `flight_sim.gd`
  is stash-safe.
- Bounded cost: the water-grid push rides the existing moving-local physics
  grid (same cadence, same spacing); carving is O(river cells × profile).
- Causeway damming is inherited: no channel (or ribbon) inside the apron ring.

## What exists today (recon)

- `TerrainGenerator.water_depth(x, z)` — bilinear sample of `_pipeline_water`
  (UNCLENCHED, clamped after sampling), apron-aware (apron stays dry; the
  causeway dams rivers). `is_water` = depth > 0. Covers ocean + lakes + basins
  + rivers. **This is the water mask — no new queries needed.**
- Physics bridge: `generator._update_physics_grid` → `flight_sim.
  _push_physics_terrain` → `FlightSimNode.configure_terrain(north0, east0,
  spacing, nx, nz, heights)` → Rust `Terrain::from_grid`. **Heights only.**
- `MissionTermination { None, GroundImpact, OutOfBounds, Timeout,
  CapturedAndReturned }` (serde `snake_case`); GroundImpact fires on
  `inner_terminated || altitude <= ground_altitude`.
- Erosion already runs a *weak* hydraulic pass (`hydraulic_rate 0.1`, 2 iters)
  — present but not carving visible river valleys.
- Traced reaches (`_river_paths`) + ribbons riding `filled + LIFT`; the
  close-out revisit bundle (meander-vs-ring margin, ribbon-vs-basin width)
  lands here.

## Approaches considered

### Water-crash representation

| Option | Trade-off | |
|--------|-----------|--|
| (A) Height-grid only — encode river/lake beds below `water_level` | Fails for above-sea-level rivers (bed at 300 m is not "< water_level"); would need a separate mask anyway | ✗ |
| (B) **Push the `water_depth` grid to Rust alongside the terrain grid** | Reuses the honest, apron-aware, river-inclusive mask as-is; one parallel array on the existing grid cadence; crash surface = `terrain_height + depth` | **✓ pick** |
| (C) Per-water-body primitives (ocean plane + lake polygons + river splines) | New geometry export, new FFI, drifts from the grid; overkill | ✗ |

**Pick: (B).** The water grid is already the single source of truth for "is
this water, and how deep"; Rust needs exactly that.

### River-bed carving

| Option | Trade-off | |
|--------|-----------|--|
| (A) Strengthen the hydraulic erosion pass | Changes the *entire* terrain — re-smokes the user-approved world shape; global incision look; retunes everything downstream | ✗ |
| (B) **Post-pipeline incision along the traced reaches** (one pass: erode → fill → hydrology → trace → carve → recompute water grid) | Surgical (only cells near traced paths change); ribbons stay put (they ride `filled`, which carving does not touch); water grid recomputed by a standalone pass (no D8 re-run, routes stay as traced) | **✓ pick** |
| (C) Two-pass (carve → re-fill → re-hydrology → re-trace) | Physically self-consistent (rivers deepen their own valleys) but ~2× pipeline cost (fill ~1 s) and routes can shift after carving | ✗ |

**Pick: (B).** Surgical, cheap, deterministic, and the traced paths are the
carving input by construction. The two-pass self-consistency is not worth 2×
cost for a visual refinement.

## The how-decisions (builder's calls, stated)

1. **Crash surface** = `terrain_height + water_depth` at the aircraft's NED
   position, sampled from the pushed grids. Over ocean = `water_level`; over a
   filled basin = the spill level; over a river = bed + override depth.
   Contact fires when `depth > 0 && altitude <= surface`.
2. **Accepted thin mismatch on slopes**: the river crash surface sits
   ~0.3–2 m above the visible ribbon (the override depth exceeds the ribbon's
   0.3 m LIFT). Read it as "thin water + spray zone"; not worth a second grid.
3. **Invisible-lake acceptance**: water is physical wherever `water_depth > 0`,
   including above-sea-level basins with no rendered lake. The spec's "water is
   physical" + the Task-2 handoff ("crash check on is_water/water_depth covers
   ocean + lakes + basin crossings + rivers") mandate it. The render gap stays
   (invisible plumbing); this doc records the acceptance explicitly.
4. **Carving profile**: per river cell, bed = `water_surface − CHANNEL_DEPTH`
   (`filled[cell] − CHANNEL_DEPTH`, CHANNEL_DEPTH ≈ 2.5 m), blended back to the
   original terrain with a smooth (cosine) falloff over CHANNEL_WIDTH ≈ 2 cells
   laterally; `min()`-combined so carving never raises ground. Ring cells are
   skipped (damming inherited) and the profile tapers near the ring edge so no
   canal forms against the causeway. Deterministic index math; no RNG.
5. **Water grid recomputed after carving** by a standalone depth pass (extract
   the depth formula from `process()` into a reusable static — same semantics,
   no D8/outlet/accum re-run; routes stay as traced).
6. **New FFI**: `configure_water(north0, east0, spacing, nx, nz, depths)` +
   `set_water_enabled(enabled)` on `FlightSimNode` (parallel to
   `configure_terrain`); `water_collision_enabled` export in `flight_sim.gd`
   (default true) — feature-flagged per the spec so it can be disabled if it
  destabilizes the integrator.
7. **`MissionTermination::WaterImpact`** — new serde variant; the compiler
   finds every exhaustive match to update. It is not an observation channel;
   contract unchanged. Mapping: water contact terminates the mission the same
   way GroundImpact does (no respawn/damage).
   **Staging (builder call, recorded):** the *termination signal* needs the
   water grid inside the mission layer, which today samples no terrain at all
   (GroundImpact uses a fixed `config.ground_altitude`). The mission env gets
   real terrain/water with the §7 airport-mission work (committed origin grid).
   So this plan delivers the **physical hazard** — the integrator treats the
   water surface as a hard floor (the aircraft can no longer sink below it over
   water: the spec's "invisible seafloor" fix) — and the `WaterImpact`
   *termination* rides with §7, where the mission plumbing lands anyway. The
   `WaterImpact` variant itself is added in §7 too — adding an unused enum
   variant now would ripple through every exhaustive `MissionTermination`
   match with no detection to consume it, so §7 lands variant + detection
   together (review Important #3 correction).
8. **Water model placement**: Rust holds a `WaterBody` (depth grid + geometry)
   beside `Terrain` in the simulator; the contact check runs in the step where
   the ground clamp lives; the mission maps contact → `WaterImpact`. (Exact
   wiring is a builder detail; the seam is "water lives with terrain".)
9. **Revisit bundle absorbed**: the close-out items land here — the carve
   taper near the ring is where the res-1024 meander/ring margin is re-checked,
   and the ribbon-vs-basin width mismatch is recorded as accepted (below).

## Left to the builder

- Exact channel constants (CHANNEL_DEPTH, CHANNEL_WIDTH, taper shape) — pin
  from measurement, ledger.
- FFI shape details (extend `configure_terrain` vs. separate call) and the
  moving-local grid's water-array alignment (cell-for-cell with heights).
- Mission/simulator wiring for the contact check + the WaterImpact mapping.
- Test thresholds (carve-depth probes, determinism hashes, mission ditching
  scenario) and canary budgets for the added passes.

## Verification

- `cargo test -p flight_core` (water contact, surface derivation,
  WaterImpact termination), `-p flight_gd` (new FFI), `-p rl_agent` green
  (30-scenario exam assertion untouched).
- `cargo fmt --check` + `cargo clippy --workspace -- -D warnings`.
- Godot headless: six existing suites stay green + new probes (water grid
  pushed apron-dry; carving along reaches; terrain bit-identical away from
  rivers; determinism).
- Manual smoke (user): ditch into the ocean ⇒ crash; fly a river valley ⇒
  ribbon sits in a channel; console clean.