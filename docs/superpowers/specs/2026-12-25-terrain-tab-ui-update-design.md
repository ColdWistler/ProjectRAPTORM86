# Terrain Tab UI Update (v0.5.0 §8) — Short Design

## Goal
Expose missing v0.5.0 world controls in the Godot Terrain tab and persist/apply them to the preview and flight world.

## Approved approach (user: option 2 + a)
- Add UI + settings plumbing (`main_menu.gd` `TERRAIN_SETTING_KEYS/DEFAULTS/_sanitize_terrain_setting`, preview apply) and `flight_sim.gd` mirrored keys for real v0.5 knobs.
- Add real controls for: world size, water level, vegetation density/enabled, prop/building density, erosion strength, river density, airport-site count.
- Airport-site count >1: **visual-only extra airstrip marker clusters** placed deterministically on flat dry land; **origin remains the only real/flattened airport** (no generator flattening, no mission/runway logic changes).
- Do not expose hidden world-shape sliders in this pass.

## Scope / files
- `godot/scripts/main_menu.gd`: new settings keys/defaults/sanitize, UI controls/cards, preview apply keys.
- `godot/scripts/flight_sim.gd`: mirror/pass new keys; stop hardcoding prop density/count.
- `godot/scripts/terrain/terrain_generator.gd`: exports for `erosion_strength`, `river_density`; apply in pipeline/hydrology.
- `godot/scripts/terrain/erosion.gd`: accept strength scaling (`0` = no erosion; default preserves current behavior).
- `godot/scripts/terrain/hydrology.gd`: density-scaled river threshold (`0` = effectively no rivers).
- `godot/scripts/terrain/world_props.gd`: `airport_site_count` + deterministic extra visual sites.

## Implementation notes
- Ranges/defaults (persisted in `raptor_terrain_settings`):
  `world_size` 16–64 km (40000 m), `water_level` -50–4 m (0 m; capped below
  `apron_elevation` = 5 m so the origin airfield never drowns),
  `erosion_strength` 0–2 (1), `river_density` 0–3 (1),
  `vegetation_enabled` true, `vegetation_density` 0–3 (1),
  `prop_density` 0–3 (1), `airport_site_count` 1–4 (1).
- `erosion_strength = 0` skips erosion; `1` preserves the previous output; `>1`
  scales thermal/hydraulic rates (≤1.5×) and iterations.
- `river_threshold(n, density) = max(n*0.0009, 4.0) / density`, `INF` at 0:
  `1` preserves the previous threshold; `>1` lowers it (denser rivers).
- `prop_density` is applied once in `WorldProps._place_buildings()` to
  `building_count` (base 18); `flight_sim.gd` passes the raw density value.
- Extra airport sites are seeded-deterministic (`seed ^ 0xA1B207`), placed on
  dry gentle ground clear of the origin apron, and reuse the origin's prop
  assets. All defaults reproduce the previous world bit-for-bit.
- Headless validation: `godot --headless --path godot --script
  res://tests/validate_terrain_tab_knobs.gd`.
- Live preview: renders the **entire finite world** as a single 129×129 coarse
  mesh from the same global pipeline/colour/splat-material functions as the
  flight world (`TerrainGenerator.overview_mode` disables near-origin chunk
  streaming), framed by a top-down orthographic camera sized to `world_size`,
  with the shared water plane at `water_level`. This replaces the earlier
  7×7 chunk ring + tilted perspective camera, which only showed ~2.8 km of
  chunk geometry over a 120 km water plane (leaving most of the frame as water
  and blank background).

## Non-goals
- No §8 main-menu refactor beyond Terrain tab.
- No mission/contract/Rust changes.
- No real multi-airport flattening/runway semantics.
