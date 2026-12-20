class_name TerrainHydrology
extends RefCounted
## Seeded hydrology over a coarse row-major height grid (index = iz*res + ix;
## ix = x/north column, iz = z/east row — the terrain physics-grid convention).
##
## Computes D8 flow directions and flow accumulation, then a standing-water
## depth grid: ocean/lakes where the eroded ground sits below `water_level`,
## and rivers along high-accumulation flow paths (a river carries a thin water
## surface that may sit above sea level in mountains, so rivers are encoded in
## the water grid rather than derived from height alone).
##
## Deterministic and bounded-work (one pass for directions, one sort + one pass
## for accumulation); no global RNG. River-bed height *carving* is intentionally
## deferred — the water grid carries the rivers, and channel incision into the
## height field is a visual refinement (see the plan ledger).

## Process an eroded `res x res` grid. Returns
## `{ "heights": PackedFloat32Array, "water_depth": PackedFloat32Array }` where
## `heights` is passed through unchanged (carving deferred) and `water_depth[i]
## >= 0` is the standing-water depth at cell `i` (0 on dry land).
static func process(
	heights: PackedFloat32Array,
	res: int,
	_spacing: float,
	water_level: float,
	_rng: RandomNumberGenerator,
) -> Dictionary:
	var n := heights.size()
	var accumulation := PackedFloat64Array()
	accumulation.resize(n)
	var outlet := PackedInt32Array()
	outlet.resize(n)
	# 1. Flow direction (D8 steepest descent). Border cells drain off-world.
	for iz in res:
		for ix in res:
			outlet[iz * res + ix] = _steepest_descent(heights, res, ix, iz)
	# 2. Flow accumulation: route every cell's flow to its outlet, processing
	#    highest cell first so upstream cells have contributed by the time a
	#    cell is itself routed. Equal heights break by index => deterministic.
	var order := []  # generic Array: supports sort_custom (PackedInt32Array does not)
	order.resize(n)
	for i in n:
		order[i] = i
	order.sort_custom(func(a: int, b: int) -> bool:
		if heights[a] == heights[b]:
			return a < b
		return heights[a] > heights[b])
	for i in n:
		accumulation[i] = 1.0
	for k in n:
		var c: int = order[k]
		var o: int = outlet[c]
		if o >= 0:
			accumulation[o] += accumulation[c]
	# 3. Water depth. Ocean/lake depth is stored UNCLENCHED (water_level - height,
	#    negative on dry land) so terrain_generator clamps only AFTER bilinear
	#    sampling — that keeps shoreline interpolation surface-consistent and
	#    eliminates "phantom water" over dry land (the clamped-grid artifact).
	#    Rivers are high-accumulation channels and carry a thin positive depth even
	#    above sea level. River density depends on the world's water balance;
	#    absolute tuning is a visual concern deferred to Plan 2.
	var water_depth := PackedFloat32Array()
	water_depth.resize(n)
	var river_threshold := maxf(float(n) * 0.0009, 4.0)
	for i in n:
		var h: float = heights[i]
		var d := water_level - h
		if h >= water_level and accumulation[i] > river_threshold:
			d = 0.6 + minf(accumulation[i] / river_threshold, 8.0) * 0.25
		water_depth[i] = d
	return {"heights": heights, "water_depth": water_depth}

## Index of the steepest-descent D8 neighbour, or -1 for a sink (local minimum,
## or a border cell where water leaves the world). Sinks pool into lakes/ocean.
static func _steepest_descent(heights: PackedFloat32Array, res: int, ix: int, iz: int) -> int:
	if ix == 0 or iz == 0 or ix == res - 1 or iz == res - 1:
		return -1
	var c := iz * res + ix
	var hc: float = heights[c]
	var best := -1
	var best_h := hc
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			if dx == 0 and dz == 0:
				continue
			var nc := (iz + dz) * res + (ix + dx)
			var nh: float = heights[nc]
			if nh < best_h:
				best_h = nh
				best = nc
	return best