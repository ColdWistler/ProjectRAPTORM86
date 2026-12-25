# River Ribbons — v0.5.0 Plan 3 (short design)

**Status:** awaiting approval · **Decided:** 2026-12-20 conversation · **Parent spec:** `2026-12-20-terrain-world-0.5.0-design.md` (§2 Hydrology)

## Intent & why

Rivers exist in the v0.5.0 world as data only: the hydrology grid marks river cells
(above `water_level`, high flow accumulation, 0.6–2.6 m deep), but nothing renders
them — mountain rivers are invisible from the air, and the spec's "water is physical"
hazard cannot see them. Plan 3 makes rivers visible: water-surface ribbons along the
same flow-accumulation paths the water grid already computes, deterministic from
seed, in the retro pixelated look.

**User scope decision (2026-12-20): rivers only, for now.** Shoreline foam and
world-shape/ocean tuning (I4 `shore_t`, ocean fraction) are explicitly out of this
plan — deferred ("for now") to return after rivers are on screen and tuned against.

**Amendment (2026-12-20, user decision): synthetic rivers.** Measurement against
the default world falsified the trace-the-D8-grid premise: max above-water flow
accumulation is 12 cells (longest chain ~300 m), and a `shore_t` sweep to 74% land
still caps chains at ~900 m — the smooth, fragmented archipelago terrain cannot
concentrate flow into trunk streams at any threshold. The user chose **synthetic
rivers**: seeded procedural descent paths from highland sources to ocean/lakes with
meander — deterministic, always downhill, visible in the approved world. This
honors the spec's intent ("water surfaces running downhill toward lakes/ocean") and
amends its letter ("along the carved flow-accumulation paths"). Unchanged: merged
static strip-mesh representation, generator ownership (preview == flight), causeway
damming, and all deferrals. River density is now tuned through source knobs
(count / height threshold / spacing / meander), not `river_threshold` — the I2
item is subsumed.

## Goals

- Render river water surfaces along the D8 flow-accumulation paths, headwaters down
  to lake/ocean/bound, deterministic from seed.
- Ribbon width varies with flow accumulation (thin headwaters → wider downstream),
  reading from the air as valley guides.
- Subtle flow scroll consistent with the ocean/lake water shader's retro pixel look.
- Tune river density (I2: `river_threshold`) against the rendered result.
- Respect causeway damming: no ribbon over the apron ring's lifted dry ground
  (Plan 2 review constraint).

## Non-goals / deferred

- Shoreline foam (ocean/lakes) — deferred by user decision.
- World-shape tuning (`shore_t` I4, ocean fraction) — deferred by user decision.
- Water collision/crash (Plan 5) — ribbons are visual-only; but path tracing is
  designed so Plan 5 can carve river beds along the same paths (spec risk note:
  "encode river/lake beds below `water_level` in the grid").
- River-bed carving into the height field — Plan 5 (hydrology passes heights
  through unchanged today).
- Underwater views, aircraft ripples/wake — out of scope.

## Constraints

- Offline-only, seed-deterministic, MIT-clean.
- Clean pixelated retro look; no PS1 artifacts; terrain/runway readability unchanged.
- No Plan 1/2 regressions: `validate_terrain.gd` (seeded), `validate_water.gd`,
  `validate_textures.gd` stay green; height/water data semantics unchanged
  (ribbons are a render layer above them, like Plan 2's splat).
- Bounded cost: ribbon building is one pass over river cells inside the existing
  debounced pipeline budget (spec risk: river cost must not stall chunk streaming).

## Approaches

**A. Merged static strip mesh (chosen).** Generate river paths synthetically (per
the amendment above: seeded descent paths from highland sources with meander,
stopping at ocean/lake/border/sink/apron ring). Emit quads slightly above the
terrain surface (`heights` + `LIFT`), width growing downstream (f(progress)). Merge
all rivers into one static `RiverRibbons` MeshInstance owned by TerrainGenerator (like
`WaterSurface`), rebuilt with the pipeline. One draw call, trivial triangle count,
no chunk-seam issues.

**B. Per-chunk river tiles (rejected).** Rivers cross chunk seams; clipping paths to
chunk bounds plus per-LOD-tier handling multiplies complexity for zero visual gain
at river scale.

**C. Shader-painted rivers / decals (rejected).** Spec §2 requires water *surfaces*
along flow paths; flat paint on terrain reads as a map marking — no scroll, no depth
interaction, against the "physical water" direction.

## Decided parts of the how

- Rivers only; foam and ocean tuning out "for now" (user, 2026-12-20).
- Representation A, merged static mesh (builder call — spec §"Left to the builder"
  leaves decals-vs-mesh open; B/C rejected above).
- Ribbon surface follows the terrain (per-segment height + lift), not a flat plane —
  retro rivers hug valley floors; flat horizontal reaches would float above
  headwater terrain.
- Width range, lift epsilon, scroll speed: builder/tuning calls against smoke-tests.

## Left to the plan (builder)

- Plumbing: `hydrology.process` returns the outlet + accumulation grids (the
  generator currently keeps only heights + water_depth).
- Path-tracing details: head-cell selection, index tie-breaks, minimum reach length
  (avoid speckle).
- Width curve f(accumulation), lift, scroll parameters — tuned in smoke-tests.
- Ribbon shader: extend `water_pixel.gdshader` with a flow-along variant or a small
  sibling shader.
- Tests (new `validate_rivers.gd` or extend `validate_terrain.gd`): paths descend,
  terminate at standing water/border/apron, apron ring respected, determinism,
  river count > 0 in the default world.
- I2 tuning procedure: which `river_threshold` values to try and what each looked
  like (recorded in the ledger for the user's smoke-tests).

## Notes for the filling-hydrology follow-up (post-Plan-3 review, 2026-12-21)

Plan 3 shipped the synthetic brooks (accepted state). The commissioned
filling-hydrology follow-up (spec §2 Planchon–Darboux) should carry these
measured facts forward:

- **The terrain caps stream length via sinks**: with the original 48 sources, ALL
  paths ended at inland sinks (zero reached shore/border); escape climb at path
  ends: min 0.14 / median 17.46 / max 69.75 m; only 8/48 escapable at ≤4 m,
  13/48 at ≤8 m → sink-breach continuation is ruled OUT (the median would need a
  visibly uphill ribbon). Depression filling is the structural fix: fill sinks
  to spill level → paths run through → long rivers to the ocean.
- **Knob table (default world)**: meander_amp 2.0→0.5, turn_cost 1.0→3.0,
  source frac 0.30→0.40 leave the longest path at 7 cells — meander knobs are
  inert for length. source_count 48→80: 80/80 kept, 220 segments vs 133 —
  count is the density lever (applied: `DEF_SOURCE_COUNT = 80`).
- **Appearance bar (user, verbatim)**: current ribbons read as "elongated
  pond-like blobs". The filling plan's goal: rivers read as FLOWING STREAMS
  (width/length ratio, flow cues, visible connection into lakes/ocean).
- **World lakes**: 11 inland lakes, largest 3.2/1.4/1.1 km². Filling adds
  above-water-level basins as connected lakes — expect the lake picture to grow;
  the user's "large lakes" observation was partly this.
- **Inputs ready**: `_river_paths` (cell-index chains) stored on the generator;
  `is_water`/`water_depth` semantics unchanged (rivers visual-only until Plan 5).
- **Test pattern to keep**: the Plan-3 review caught a real-world ring test with
  a transposed grid axis (vacuous exclusion, production blocker untested). The
  fixed pattern — independent ground-truth predicate + full-grid parity pin on
  the production blocker + generation THROUGH the production blocker — is what
  the filling plan's tests should reuse.