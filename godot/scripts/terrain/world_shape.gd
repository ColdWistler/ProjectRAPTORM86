class_name WorldShape
extends RefCounted
## Tectonic-style world-shape composition (design 2026-12-21, user decision C).
## Pure/static math over PRE-EVALUATED layer noise values — no node/render
## coupling, no noise instances here (the generator owns those). The composition:
##   continentalness gate (coastal-shelf blend) + depth-graded ocean +
##   detail-noise land + continent-modulated range boost + ocean-only islands +
##   the preserved world-edge falloff. `shore_t` is retired (absorbed by the
##   gate + ocean_offset). Determinism: a pure function of its inputs.
##
## Layer values are FBM outputs ~[0,1]; `cont_h` may be synthetic-out-of-range
## in unit tests. Knobs (ctx) carry the Tectonic-vocabulary semantics: lower
## scale knobs = larger features (generator-side), ocean_offset > 0 = more land.

## World-edge falloff band as a fraction of world_size (boundary invariant:
## edges fall away into surrounding ocean — preserved from Plan 1).
const EDGE_BAND_FRAC := 0.08
## Blend widths, in continentalness units.
const DEEP_BLEND := 0.2
const ISLAND_BLEND := 0.25
## Ranges reach full strength RANGE_CONT_FRAC above the sea-level gate.
const RANGE_CONT_FRAC := 0.5
## Range sharpening (world-shape Task 4 tuning): the ridged range value is
## raised to this power before boosting, concentrating the boost on true
## crests — well-defined chains with clear country between, instead of broad
## soft massifs. 1.0 = linear (soft); higher = sharper crests.
const RANGE_SHARP := 2.0
## Island summits reach ISLAND_HEIGHT_FRAC of height_multiplier at detail 1.
const ISLAND_HEIGHT_FRAC := 0.4

## Hermite blend; works reversed (a > b).
static func smoothstep(a: float, b: float, x: float) -> float:
	var u := clampf((x - a) / (b - a), 0.0, 1.0)
	return u * u * (3.0 - 2.0 * u)

## Compose the raw terrain height at (x, z) from the four pre-evaluated layer
## values. ctx keys + defaults per the design's reachability rationale (do not
## "fix" ocean_offset/deep_ocean_threshold back to positive/deep values: with
## FBM layers in [0,1], the fully-deep band must stay reachable).
static func compose_raw(x: float, z: float, ctx: Dictionary, detail_h: float, cont_h: float, island_h: float, range_h: float) -> float:
	var world_size: float = ctx.get("world_size", 40000.0)
	var water_level: float = ctx.get("water_level", 0.0)
	var height_multiplier: float = ctx.get("height_multiplier", 700.0)
	var seafloor_depth: float = ctx.get("seafloor_depth", 200.0)
	var deep_ocean_depth: float = ctx.get("deep_ocean_depth", 400.0)
	var deep_ocean_threshold: float = ctx.get("deep_ocean_threshold", 0.20)
	var ocean_offset: float = ctx.get("ocean_offset", -0.10)
	var coastal_easing: float = ctx.get("coastal_easing", 0.25)
	var range_boost: float = ctx.get("range_boost", 250.0)
	var islands_enabled: bool = ctx.get("islands_enabled", false)
	var islands_offset: float = ctx.get("islands_offset", 0.55)
	var islands_multiplier: float = ctx.get("islands_multiplier", 1.0)
	var height_exponent: float = ctx.get("height_exponent", 1.25)

	var edge := clampf((world_size * 0.5 - maxf(absf(x), absf(z))) / (world_size * EDGE_BAND_FRAC), 0.0, 1.0)
	var cont := cont_h + ocean_offset
	var shelf := smoothstep(0.5 - coastal_easing, 0.5 + coastal_easing, cont)
	var deep := smoothstep(0.5 - deep_ocean_threshold + DEEP_BLEND, 0.5 - deep_ocean_threshold - DEEP_BLEND, cont)
	var ocean_h := water_level - lerpf(seafloor_depth, deep_ocean_depth, deep)
	# Clamp the detail input BEFORE pow: a negative noise undershoot would make
	# pow(negative, fractional) NaN and poison the whole composition.
	var t := clampf(pow(clampf(detail_h, 0.0, 1.0), maxf(height_exponent, 0.0)), 0.0, 1.0)
	var land_h := water_level + height_multiplier * t
	land_h += range_boost * pow(clampf(range_h, 0.0, 1.0), RANGE_SHARP) * clampf((cont - 0.5) / RANGE_CONT_FRAC, 0.0, 1.0)
	var h := lerpf(ocean_h, land_h, shelf)
	if islands_enabled and shelf < 1.0:
		var isl := smoothstep(islands_offset, islands_offset + ISLAND_BLEND, island_h * islands_multiplier) * (1.0 - shelf) * (1.0 - deep)
		var isl_top := water_level + height_multiplier * ISLAND_HEIGHT_FRAC * t
		h = lerpf(h, maxf(h, isl_top), isl)
	h = lerpf(water_level - seafloor_depth, h, edge)
	return h