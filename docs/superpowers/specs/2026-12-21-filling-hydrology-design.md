# Filling Hydrology — Long Rivers (v0.5.0 follow-up to Plan 3)

**Status:** awaiting approval · **Decided:** 2026-12-21 conversation · **Parent spec:** `2026-12-20-terrain-world-0.5.0-design.md` §2 · **Predecessor:** `2026-12-20-river-ribbons-design.md` (synthetic brooks; its "Notes for the filling-hydrology follow-up" section carries the measurements this plan acts on)

## Intent & why

Every river path in the current world dies in an inland sink: measured, 48/48
paths ended at sinks (zero reached shore/border), median escape climb 17.46 m —
sink-breach continuation was ruled out (it would need visibly uphill ribbons).
The user's appearance bar: rivers must read as **flowing streams**, visibly
connected to lakes/ocean — not "elongated pond-like blobs". Depression filling
(the spec's §2 Planchon–Darboux item, skipped by Plan 1) is the structural fix:
fill basins to their spill level, and drainage can run through to the ocean.

## Decisions (user, 2026-12-21)

1. **Invisible plumbing.** Filling exists to make rivers flow. Basins above
   `water_level` do NOT become visible lakes; the global water plane and the
   existing 11 below-sea-level lakes stay as they are. Ribbons ride the fill
   level where they cross depressions (reads as river-lake segments connecting
   streams).
2. **Approach A — true drainage network.** D8 flow + accumulation computed on
   the FILLED surface; trunk streams emerge where land genuinely drains,
   tributaries merge, width follows accumulation. This is the spec's letter
   ("water surfaces along the carved flow-accumulation paths"). The synthetic
   meander-walker (Plan 3's workaround for sink-capped terrain) is RETIRED.
   Rejected: B (walker-on-filled — wiggly lines, no merging/widths), C (hybrid —
   complexity without a win).
3. (Carried) Mountains cone-shaped = observation only; foam/ocean tuning stay
   deferred; water crash + bed carving stay Plan 5.

## Goals

- A Planchon–Darboux priority-flood fill on the coarse global grid (256²),
  seeded/deterministic, bounded cost inside the debounced pipeline.
- Hydrology (D8 + accumulation + water grid) computed on the filled surface.
- River reaches traced from the filled-grid flow network (head cells,
  claim-on-first-touch), rendered as the existing merged strip-mesh with
  accumulation-driven widths — long rivers reaching ocean/lakes.
- **Scale (amended 2026-12-21): world-shape layer commissioned.** The user
  commissioned Tectonic-style landmasses (continent-scale) as a preceding
  effort — its own design doc + plan, executing FIRST so this plan's tuning
  targets the final scale. With continent-scale drainage areas, the target
  here becomes continent-scale dendritic rivers (10–40 km) running to the
  ocean. The fallback within the old archipelago shape (island-scale systems,
  ~1–5 km) is superseded.
- Ribbons ride the fill level over depressions (single rule: y = filled + LIFT).
- Honest water data for Plan 5: standing-water depth on filled cells is
  represented (filled − ground), so `is_water`/`water_depth` cover river
  crossings.
- `river_threshold` (I2) returns as the density lever; synthetic knobs retire.

## Non-goals

- Visible lakes above `water_level` (invisible plumbing).
- River-bed carving/incision into the height field (Plan 5).
- Shoreline foam, ocean/world-shape tuning, water crash (Plan 5 / deferred).
- Splat/water shader changes; Rust changes; new binary assets.

## Constraints

Carried from Plan 3 (Global Constraints): offline-only, seed-deterministic,
MIT-clean, clean-pixelated retro look, no Plan 1/2/3 regressions (all four
validate scripts stay green; height/water semantics change ONLY as this design
states), bounded cost (fill is one pass over river cells' grid inside the
debounced pipeline; a perf canary gates it), causeway damming respected (the
apron-ring blocker applies to traced reaches exactly as it does to synthetic
paths), headless verification pattern (SceneTree test scripts, feature guards,
preload-consts, the Godot gotchas bullet).

## Approaches

**A. Fill + D8 drainage network (chosen).** Pipeline: erosion → **fill** →
hydrology-on-filled → trace reaches → existing mesh builder (width source
swapped to accumulation). See Decisions.

**B. Synthetic walker on the filled surface (rejected).** Minimal diff, but
paths stay seeded meander-walks: no merging, no accumulation widths, still
"wiggly lines" — fails the appearance bar.

**C. Hybrid trunks + local streams (rejected).** Two systems, two tuning
surfaces, merge artifacts; complexity without a win.

## References & prior art (recon 2026-12-21, user-suggested)

Studied as concept references only — **no code from any source** (licenses:
Streams Reflowing = ARR, Tellus = LGPL-3.0, Tectonic = MIT; nothing copied,
linked, or ported; the MIT-clean constraint is untouched).

- **Streams Reflowing** (Modrinth, ARR): validates Approach A — its quality
  presets tune "how faithfully streams trace the terrain's natural waterflows
  and how far watersheds extend," and rivers drain directionally to oceans
  when connected (what PD-filling gives us structurally). Future pointers
  recorded, not in this plan: bank rings scaling with stream size (retro
  bank bands via the splat shader), whitewater/foam at drops/bends/
  confluences (the deferred foam plan), dryness-scaled lake levels (a future
  visible-lakes option). Its first-load perf honesty validates our canary.
- **Tectonic** (GitHub/Modrinth, MIT): continent-scale landmass shaping and
  ridge-based mountain ranges — the named reference technique for the
  deferred world-shape work (continent rivers; sharper non-cone mountains).
  Underground rivers/lava tunnels: not applicable (no cave system in scope).
- **Tellus** (GitHub, LGPL-3.0): Earth-scale terrain from downloaded real
  geographic data, internet required — architecturally opposite to our
  offline seeded world. Nothing borrowed for hydrology; climate-driven biome
  placement is a pointer for the future vegetation plan only.

## Decided parts of the how (builder calls, vetoable)

- **Fill = full Planchon–Darboux priority flood** (AMENDED during Task-1
  execution — ledgered ruling: "seed ALL cells and finalize on first pop"
  leaves pits unfilled, since a pit floor is the heap minimum and finalizes
  before any rim can raise it). Corrected formulation — minimax/bottleneck
  Dijkstra: seed only the DRAIN SET (border cells ∪ cells below
  `water_level`) at their own heights; everything else starts at +INF; pop
  the minimum `(level, cell)` (ties by cell index), finalize `filled = level`;
  propagate to unfinalized 8-neighbours with
  `cand = max(max(level, water_level), heights[nb])` — drains propagate at
  the water surface, so inland lakes stay honest (floors keep `filled =
  heights`, `water_depth = wl − h`); push only when `cand < dist[nb]`.
  Binary heap over parallel packed arrays, O(n log n). Output
  `filled[i] ≥ heights[i]`; non-depressions pass through unchanged
  (invisible plumbing). Signature: `fill(heights, water_level, res)`.
- **ε-perturbed filled surface for routing (AMENDED during Task-1 execution —
  ledgered ruling).** Filled basins are flat plateaus at spill level; plain
  steepest descent stalls on them. The original pure-jitter design
  (`filled + ε·jitter(i)`) was found flawed before implementation: on a k-cell
  plateau each interior cell is a spurious trace local min with probability
  ~2⁻⁸ (all 8 neighbour jitters higher) — a 400-cell basin floor sprouts ~1–2
  phantom sinks and trunk rivers die mid-basin. Amended routing surface:
  `trace[i] = filled[i] + HEIGHT_WEIGHT·heights[i] + EPS·eps_jitter(i)` with
  EPS = 1e-3 m and HEIGHT_WEIGHT = 1e-4, jitter from a deterministic index
  hash. On plateaus (Δfilled = 0) the ancestral-height term orders routing
  along the original eroded channels — ancestral valleys run through basins to
  their spill, so rivers cross them; jitter breaks exact-height ties; on real
  slopes Δfilled ≫ both terms, so terrain routing is unchanged. Acyclicity is
  untouched (following strict descent in any field cannot cycle). Remaining
  local minima are ancestral pond floors (original depressions): sparse, and
  standing water (`filled > heights`) — valid lake terminations per the spec's
  "toward lakes/ocean". Valid steps keep the water floor:
  `trace[n] < trace[cur] and trace[n] >= water_level` (termination = shore /
  border / ancestral pond / blocked-apron).
- **Routing surface v3 — SUPERSEDED during Task-3 execution (Rulings #3/#4,
  ledgered).** The jitter + ancestral-channel surface trapped trunk rivers at
  filled pond floors (census: 79 of 173 river cells died at outlet −1 on
  `filled > heights` cells — the HEIGHT_WEIGHT term made pond floors the
  lowest trace point, inverting relief so flow converged and stalled). And
  equal-level routing is unsound in general: the D8 index tie-break can point
  to a higher index, and flat plateaus can 2-cycle — no accumulation sort
  direction fixes a cyclic graph. Final surface: a **strict total order** in
  float64 — non-flooded: `heights − LEVEL_SPLIT + INDEX_TIE·(i/n)`; flooded
  (filled > heights): `filled + SPILL_RAMP·dist + LEVEL_SPLIT + INDEX_TIE·(i/n)`
  with `dist` = BFS distance within the flooded component to its spill cell
  (lowest-rim non-flooded neighbour, index tie-break). SPILL_RAMP = 0.01
  m/cell lets trunk rivers cross basins toward their spill; LEVEL_SPLIT keeps
  dist-0 floor cells strictly above their rim at the spill (else a
  lowest-tie dist-0 cell becomes a phantom route sink); INDEX_TIE = 1e-6
  normalized by n (spread ≤ 1e-6 at every res 64..1024 — orders of magnitude
  below SPILL_RAMP/LEVEL_SPLIT). Unique values ⇒ every outlet edge strictly
  descends ⇒ acyclic + exact single-pass accumulation. Measured: longest real
  reach 7 → 49 cells. `eps_jitter`/`HEIGHT_WEIGHT`/`EPS` retired.
- **Hydrology runs on the trace surface**: D8 outlets + accumulation on
  `trace_surface`; river cells = `filled[i] >= water_level and
  accumulation[i] > river_threshold(i2)`; the river depth formula is unchanged
  (0.6 + min(accum/threshold, 8)·0.25).
- **Water grid on filled cells**: standing depth = `filled[i] − heights[i]`
  where positive (basin crossings are genuinely wet — honest for Plan 5's
  crash check); ocean/lake cells keep `water_level − heights` (UNCLENCHED, as
  today). **Consequence (ledgered at plan time):** the I1-style "phantom
  water" probe contract must be restated — depth is bounded by the FILL level,
  not by `water_level − height`; the probe's allowance becomes
  `max(0, filled − height) + 3` and still catches clamp-order regressions.
- **Tracer resurrection**: the pre-pivot design (head = river cell with zero
  river inflow; claim-on-first-touch descent; exact-coverage/descent/
  termination invariants; determinism) returns, operating on the filled-grid
  network. `MIN_REACH` speckle filtering stays in the mesh builder.
- **Ribbon rendering**: y = `filled[i] + LIFT` (uniform rule — equals the old
  `heights + LIFT` on unfilled cells); width = `width_for(accumulation,
  threshold)` (the original log curve, MIN/MAX_WIDTH kept); mesh builder
  keeps its structure (merged surface, arc-length UVs, ring exclusion via the
  production `_cell_blocked` blocker and the parity-pin test pattern from the
  Plan-3 review).
- **Retirement table**: `generate_rivers` walker, `width_at(progress)`,
  `DEF_SOURCE_COUNT/SOURCE_SPACING/MEANDER_AMP/TURN_COST`, `RIVER_SOURCE_HEIGHT_FRAC`
  all go; `MAX_LENGTH` goes (descent terminates naturally); `cell_center`,
  `build_ribbon_mesh` (width source swapped), `MIN_REACH`, `LIFT`,
  `MIN_WIDTH`, `MAX_WIDTH` stay. `river_threshold` returns to hydrology as the
  I2 density knob. The cone-synthetic test sections are replaced by fill +
  trace tests; the real-world property sections (descent/ring/termination/
  determinism/parity-pin) carry over.
- **Perf**: fill + hydrology + trace must stay inside the debounced rebuild
  budget; the plan carries a measured canary (target: fill < 500 ms at 256²;
  if GDScript heap costs blow it, the fallback is coarser seeding or a sweep
  fill — decided at implementation, ledgered).

## Left to the plan (builder)

- Heap/array layout for the PD flood; ε source (RNG vs index hash) and exact ε.
- Probe restatement specifics + new fill-invariant tests (filled ≥ heights;
  no interior sinks on the trace surface; determinism; perf canary).
- Tuning: `river_threshold` (I2 iterations against the user's smoke-tests),
  width-curve constants, MIN_REACH.
- Commit/task decomposition.

## Notes for Plan 5 (water crash + carving)

- The water grid becomes fill-honest: basin crossings report standing depth
  (`filled − heights`), so a crash check on `is_water`/`water_depth` covers
  rivers AND basin crossings without new geometry queries.
- Traced reaches (cell chains) are the natural input for bed carving
  ("encode beds below water_level") — same relationship `_river_paths` had.
- Known visual/data gap to close or accept there: ribbons are ~14 m wide while
  `is_water` covers the whole filled basin — Plan 5 should either widen
  rendering over deep fills or accept the mismatch explicitly.

## World-shape tuning carry-forward notes (from the world-shape final review, 2026-12-21)

The filling plan's tuning session inherits these (distilled from the world-shape
ledger before that workspace was deleted):

- **Range strength couples to `ocean_offset`**: the continentality ramp
  `(cont − 0.5)/0.5` caps at ~0.80 at defaults, so `range_boost` never reaches full
  strength; raising the land ratio also strengthens ranges (by design — Tectonic
  ranges require continentality). Don't treat them as independent levers.
- **Continent count**: the delivered world is ONE dominant continent (94% of land)
  plus an island fringe; the design target said "2–4 continents". `continents_scale`
  is the lever if count matters; the probes are count-neutral by design.
- **World-size extremes**: at the export max (120 km) the continentalness features
  (~90 km) degenerate toward one blob — tune at the default 40 km world.
- **Knob persistence**: the 11 shape knobs are not in `flight_sim.gd`'s
  `_TerrainSettingKeys` (tuning doesn't survive relaunch) — add them during this
  plan's visual-checkpoint work. `flight_sim.gd` is stash-safe; `main_menu.gd` is
  NOT (the user's stash is pending — never edit it).
- **Ranges re-smoke**: the user asked for sharper ranges (`RANGE_SHARP = 2.0`,
  committed) but has not re-checked them in-game; this plan's visual checkpoint
  should re-smoke ranges and rivers together.
- **River state at handoff**: the synthetic walker yields 73/80 kept paths, median
  ~5 cells (~800 m), longest 16 — sink-capped, as measured; this plan retires the
  walker (retirement table above).