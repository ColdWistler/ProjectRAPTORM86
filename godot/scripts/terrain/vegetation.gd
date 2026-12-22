class_name TerrainVegetation
extends RefCounted
## Pure biome classifier for §4 vegetation placement.
##
## Deterministic, no RNG: given (height, moisture, slope, water_level, density)
## it returns a variant index or -1 (no vegetation). The generator owns the
## moisture noise and the per-chunk scatter; this module owns the rules.
##
## Biome bands (altitude relative to water_level, moisture in [0,1]):
##   - below water / on steep slope / above SNOW_LINE -> none
##   - high (>= COLD_LINE) and not too dry -> CONIFER (sparser near snow line)
##   - temperate moist lowland -> BROADLEAF
##   - temperate dry / transitional -> SHRUB (or sparse ROCK)
##   - alpine-barren edge / very dry -> ROCK or sparse

const VARIANT_CONIFER := 0
const VARIANT_BROADLEAF := 1
const VARIANT_SHRUB := 2
const VARIANT_ROCK := 3

const VARIANT_NAMES := ["conifer", "broadleaf", "shrub", "rock"]

# Mesh paths (Task 1 assets). Generator picks a concrete mesh per variant.
const MESH_PATHS := {
	VARIANT_CONIFER: [
		"res://assets/vegetation/conifer_tall.glb",
		"res://assets/vegetation/conifer_short.glb",
	],
	VARIANT_BROADLEAF: [
		"res://assets/vegetation/broadleaf_oak.glb",
	],
	VARIANT_SHRUB: [
		"res://assets/vegetation/shrub_bush.glb",
	],
	VARIANT_ROCK: [
		"res://assets/vegetation/rock_boulder.glb",
	],
}

# Tuning knobs (metres / unitless). Pinned by measurement; ledgered in Task 2.
const SNOW_LINE := 520.0
const SLOPE_MAX := 0.85
const COLD_LINE := 260.0
# Shore/beach band above water_level: no trees/shrubs here (sand/rocky shore).
const BEACH_BAND := 8.0
const BEACH_SLOPE_MAX := 0.18
# Density gate: a deterministic hash of the sample decides whether a candidate
# survives, scaled by density and biome suitability. BASE_KEEP is the keep
# probability at density==1.0 for a "full" biome.
const BASE_KEEP := 0.82


static func classify(height: float, moisture: float, slope: float, water_level: float, density: float) -> int:
	# Hard exclusions.
	if height < water_level:
		return -1
	# Beach/shore: keep the near-waterline band clear of trees (sand/rock shore).
	# A narrow, fairly flat band above water reads as beach; steeper shores may
	# still carry rock (handled below) but not forest.
	var shore_alt := height - water_level
	if shore_alt < BEACH_BAND and slope < BEACH_SLOPE_MAX:
		return -1
	if height > SNOW_LINE:
		return -1
	if slope > SLOPE_MAX:
		return -1
	if density <= 0.0:
		return -1

	var variant := _biome_variant(height, moisture, slope, water_level)
	if variant < 0:
		return -1

	var suitability := _suitability(variant, height, moisture, slope, water_level)
	if suitability <= 0.0:
		return -1

	# Deterministic density gate: hash the continuous inputs to a [0,1) value so
	# the same (height,moisture,slope,density) => same decision (no RNG).
	var keep_prob: float = clampf(BASE_KEEP * density * suitability, 0.0, 1.0)
	var h := _hash01(height, moisture, slope, density)
	if h <= keep_prob:
		return variant
	return -1


static func _biome_variant(height: float, moisture: float, slope: float, water_level: float) -> int:
	var alt := height - water_level
	# Rocky/scree bias on steeper ground (but still below SLOPE_MAX).
	if slope > 0.55:
		# steep high -> rock, steep mid with some moisture -> shrub
		if alt > (COLD_LINE - water_level) * 0.6:
			return VARIANT_ROCK
		return VARIANT_SHRUB if moisture > 0.25 else VARIANT_ROCK

	# Cold / high altitude band.
	if height >= COLD_LINE:
		if moisture < 0.15:
			return VARIANT_ROCK
		return VARIANT_CONIFER

	# Temperate lowland.
	# Beach-adjacent but slightly steeper than the flat beach band: prefer rock/scrub, no forest.
	if alt < BEACH_BAND * 2.5:
		return VARIANT_ROCK if slope > 0.08 else -1
	if moisture >= 0.45:
		return VARIANT_BROADLEAF
	if moisture >= 0.22:
		return VARIANT_SHRUB
	# very dry lowland: sparse rock/shrub
	return VARIANT_ROCK if slope > 0.25 else VARIANT_SHRUB


static func _suitability(variant: int, height: float, moisture: float, slope: float, water_level: float) -> float:
	# 0..1 suitability multiplier (feeds density). Makes forests read as forests
	# (moist temperate dense) and alpine/arid sparse.
	var alt := height - water_level
	match variant:
		VARIANT_CONIFER:
			var m: float = clampf((moisture - 0.15) / 0.5, 0.25, 1.0)
			# fade near snow line
			var snow_fade: float = clampf((SNOW_LINE - height) / 120.0, 0.15, 1.0)
			return m * snow_fade
		VARIANT_BROADLEAF:
			# Moist temperate lowlands become "forests" (dense); drier fringes thin out.
			var m: float = clampf((moisture - 0.30) / 0.45, 0.25, 1.0)
			# prefer low/mid altitude
			var low: float = clampf(1.0 - maxf(alt - 60.0, 0.0) / 260.0, 0.3, 1.0)
			return clampf(m * low * 1.15, 0.2, 1.0)
		VARIANT_SHRUB:
			return clampf(0.30 + moisture * 0.35, 0.2, 0.65)
		VARIANT_ROCK:
			return 0.25
	return 0.0


static func _hash01(height: float, moisture: float, slope: float, density: float) -> float:
	# Deterministic float hash in [0,1). Quantise inputs so tiny float jitter
	# doesn't flip the gate; values are stable for identical inputs.
	var qh := int(floor(height * 10.0))
	var qm := int(floor(moisture * 10000.0))
	var qs := int(floor(slope * 10000.0))
	var qd := int(floor(density * 1000.0))
	var n: int = qh * 73856093 ^ qm * 19349663 ^ qs * 83492791 ^ qd * 2654435761
	# mix (avalanching) then map to [0,1)
	n = int((n ^ (n >> 16)) * 0x45d9f3b) & 0x7fffffff
	return float(n % 10000) / 10000.0


static func mesh_path_for_variant(variant: int, pick: int = 0) -> String:
	if not MESH_PATHS.has(variant):
		return ""
	var arr: Array = MESH_PATHS[variant]
	if arr.is_empty():
		return ""
	return str(arr[pick % arr.size()])
