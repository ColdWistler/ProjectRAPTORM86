# Tectonic-Style World Shape — v0.5.0 (design)

**Status:** awaiting approval · **Decided:** 2026-12-21 conversation · **Parent spec:** `2026-12-20-terrain-world-0.5.0-design.md` §1 · **Companion:** `2026-12-21-filling-hydrology-design.md` (executes AFTER this one)

## Intent & why

The current world is an archipelago: 64.6% ocean, fragmented landmasses (max above-water drainage ≈ 1.9 km of flowpath), smooth dome "cone" mountains. The user commissioned **Tectonic-style landmasses** — and chose the **full Tectonic-style multilayer stack** (Approach C over mask-only A / domain-warp B), explicitly superseding the earlier "mountains = observation only" stance. This shape is also the enabling layer for the commissioned filling hydrology: river length scales with landmass size (continent-scale drainage areas → 10–40 km rivers).

## Decisions (user, 2026-12-21)

1. **Full Tectonic-style stack (C)** — continentalness + islands + deep oceans + massive mountain ranges. Ranges included by explicit choice.
2. **Tectonic is the behavioral authority** (public material: Modrinth feature list + Config wiki knob vocabulary). Study-level reference only — no code porting (Java/Minecraft; their MIT license permits study, our borrowing stays at concept level).
3. The companion **filling-hydrology plan executes after this one**, tuning against the final world (one tuning pass, not two).

## Behavioral target (Tectonic's published features, mapped to our 40 km world)

- Continent-like landmasses, thousands-to-tens-of-thousands of blocks wide → **2–4 major continents (~10–25 km each)**; starting land fraction ~35–45% (a knob, tuned at the smoke-test).
- **Islands up to ~1 km across** in the oceans between continents.
- **Deeper oceans** between continents than ordinary ocean.
- **Massive mountain ranges** on the continents (ridged, not conical — the "cone-shaped mountains" observation is answered by the ranges layer), reaching toward the `height_multiplier` ceiling.
- **Origin airfield adapts**: the apron invariant keeps it dry; the causeway-over-water identity retires (likely a continental-shelf or river-valley site).

## The layer stack (mapped onto our pipeline)

Composition replaces the `shore_t` remap as the land/ocean authority inside `sample_height_raw`:

1. **Continentalness** — new signed low-frequency noise (1–2 octaves, period ≈ world scale, seeded from `noise_seed`). `land_t = cont + ocean_offset`; land where `land_t > 0`; **deep ocean** where `land_t < -deep_threshold`; ordinary ocean between.
2. **Islands** — a separate mid-frequency noise active only in ocean regions (`land_t ≤ 0`); above an island threshold it raises small landmasses (≤ ~1 km scale). Knobs mirror Tectonic's three: enabled / scale / multiplier / offset.
3. **Ranges** — ridged noise (reuse the existing `_noise` ridge channel or a sibling instance — builder call), massif modulated by continentality (`land_t` strength): ranges form ON continents; "thicker ranges" at lower `range_scale` (Tectonic's Erosion-Scale analogue).
4. **Elevation composition** — land: the existing detail-noise remap rescaled inside the land band + range boost; ocean: seafloor at `ocean_depth` or `deep_ocean_depth` by region; **coastal-shelf easing** near `land_t ≈ 0`; the existing world-edge falloff into surrounding ocean is preserved (the boundary invariant).
5. **Vertical scale** — the existing `height_multiplier` remains the above-sea-level stretch knob (Tectonic's "Vertical Scale").

`shore_t` retires (absorbed by the continentalness threshold + `ocean_offset`).

## What does NOT change

The `noise.gd` FBM engine (reused via instances), `erosion.gd` (runs on composed heights — unchanged), `hydrology.gd`, river ribbons, the generator architecture (chunking, apron, physics seam, water queries), the apron invariants, seed determinism, and the headless test patterns. The reviewed Plan-1 machinery sits underneath; only the shaping composition is rebuilt.

## Knobs (initial values are builder calls; all named exports, smoke-test tunable)

`ocean_offset` · `continents_scale` · `deep_ocean_threshold` · `deep_ocean_depth` · `ocean_depth` · `islands_enabled` · `islands_scale` · `islands_multiplier` · `islands_offset` · `range_scale` · `range_boost` · `coastal_easing`. (`height_multiplier` exists.)

## Performance

Two-to-three extra low-octave noise evaluations per height sample (pipeline cells + chunk vertices). Keep the new layers at 1–2 octaves; the plan carries a chunk-build cost canary against the streaming budget (spec risk: "erosion/river cost stalls chunk streaming").

## Test strategy

**Surviving Plan-1 probes** (invariant-based; must pass under the new shape): world-edge seafloor, apron flat + dry, height range (min < 0 < max), water presence, the NoiseScript-direct ridge/warp probes, seed determinism. **New probes:** continent coherence (largest land component ≥ a threshold — connected-component BFS on the pipeline grid), land fraction within a band, deep ocean presence, range presence (max height ≥ threshold), island presence (interior ocean components ≤ island size). Aesthetics = visual checkpoint + tuning procedure with ledgered iterations (the Plan-3 Task-4 pattern).

## Non-goals

Biomes/climate/temperature-vegetation noise (a future plan — Tectonic's Biome knobs recorded as reference there), caves/underground rivers/lava tunnels (no cave system in scope), biome-tied features (plateaus/jungle pillars/dunes/canyons — no biomes yet), shoreline foam, water collision (Plan 5), bed carving (Plan 5), filling hydrology (companion design, its own plan).

## References

- **Tectonic** (MIT — behavioral + knob-vocabulary reference; its Config wiki's Continents/Islands/Oceans/Erosion-Scale/Ridge-Scale vocabulary maps onto our knobs; no code porting).
- **Streams Reflowing** (ARR — watershed-tracing validation; see the filling design's prior-art section).
- **Tellus** (LGPL — not applicable here; its climate-driven biome placement is a pointer for the future vegetation plan).

## Notes for the filling-hydrology plan

Executes after this plan; its PD-fill / ε-routing / tracer / ribbons are terrain-agnostic and sit on the composed heights. Its I2 density + visual tuning targets this world's final landmass scale — continent-scale rivers (10–40 km) are the goal.

## Left to the plan (builder)

- Exact composition formulas and blend widths (shelf easing, range modulation curve).
- Noise-instance seeding scheme; range layer reuse-vs-sibling.
- Canary values; probe thresholds; task decomposition.