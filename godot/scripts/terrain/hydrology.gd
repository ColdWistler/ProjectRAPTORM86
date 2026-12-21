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

# --------------------------------------------------------------------------
# Depression filling + trace surface (filling-hydrology plan, Task 1)
# --------------------------------------------------------------------------

## Jitter amplitude (metres) for the trace surface's tie-break term.
const EPS := 0.001
## Ancestral-channel weight (ledgered ruling): on filled plateaus (Δfilled = 0)
## this orders routing along the original eroded channels; real slope
## differences dominate it by orders of magnitude, so terrain routing is
## unchanged off-plateau.
const HEIGHT_WEIGHT := 0.0001

## Deterministic index hash in [-0.5, 0.5) — tie-break jitter.
## (GDScript ints are 64-bit; the Knuth multiplier stays in range.)
static func eps_jitter(i: int) -> float:
	return float((i * 2654435761) % 1000) / 1000.0 - 0.5

## Routing surface for D8/accumulation: filled + ancestral-channel term +
## tie-break jitter. Pure jitter would sprout ~2^-8 phantom sinks per plateau
## cell (all 8 neighbour jitters higher); the HEIGHT_WEIGHT·heights term
## routes plateau crossings along ancestral channels instead. Strict-descent
## following in any field is acyclic.
static func trace_surface(filled: PackedFloat32Array, heights: PackedFloat32Array) -> PackedFloat32Array:
	var trace := PackedFloat32Array()
	trace.resize(filled.size())
	for i in filled.size():
		trace[i] = filled[i] + HEIGHT_WEIGHT * heights[i] + EPS * eps_jitter(i)
	return trace

## Planchon–Darboux-style priority flood as a minimax (bottleneck) Dijkstra —
## ledgered ruling: seeding ALL cells and finalizing on first pop leaves pits
## unfilled (a pit floor is the heap minimum; it finalizes before any rim can
## raise it). Drain set = border cells ∪ cells below water_level, seeded at
## their own heights; everything else starts at +INF. Pop min (level, cell),
## finalize filled = level; propagate to unfinalized 8-neighbours with
## cand = max(max(level, water_level), heights[nb]) — drains propagate AT the
## water surface, so inland lakes stay honest (floors keep filled = heights,
## water_depth = wl − h). Push only when cand < dist[nb]. filled[i] ≥
## heights[i]; depressions fill to the lowest spill; non-depressions pass
## through unchanged (invisible plumbing). Deterministic: (level, cell)
## tie-break; binary heap over parallel packed arrays.
static func fill(heights: PackedFloat32Array, water_level: float, res: int) -> PackedFloat32Array:
	var n := heights.size()
	var filled := PackedFloat32Array()
	filled.resize(n)
	var dist := PackedFloat64Array()
	dist.resize(n)
	for i in n:
		dist[i] = INF
	var fin := PackedInt32Array()
	fin.resize(n)
	var hlvl := PackedFloat64Array()
	var hcell := PackedInt32Array()
	# Seed the drain set at their own heights.
	for i in n:
		var ix := int(i % res)
		var iz := int(i / float(res))
		var is_border := ix == 0 or iz == 0 or ix == res - 1 or iz == res - 1
		if is_border or heights[i] < water_level:
			dist[i] = heights[i]
			_hpush(hlvl, hcell, float(heights[i]), i)
	while not hlvl.is_empty():
		var lvl: float = hlvl[0]
		var c: int = hcell[0]
		if fin[c] == 1:
			_hpop(hlvl, hcell)
			continue
		fin[c] = 1
		filled[c] = lvl
		var prop := maxf(lvl, water_level) # drains propagate at the water surface
		var cix := int(c % res)
		var ciz := int(c / float(res))
		for dz in range(-1, 2):
			for dx in range(-1, 2):
				if dx == 0 and dz == 0:
					continue
				var nx := cix + dx
				var nz := ciz + dz
				if nx < 0 or nz < 0 or nx >= res or nz >= res:
					continue
				var nb := nz * res + nx
				if fin[nb] == 1:
					continue
				var cand := maxf(prop, float(heights[nb]))
				if cand < dist[nb]:
					dist[nb] = cand
					_hpush(hlvl, hcell, cand, nb)
	# Defensive: every cell is 8-connected to the border, so nothing should
	# remain unfinalized; any straggler keeps its own height.
	for i in n:
		if fin[i] == 0:
			filled[i] = heights[i]
	return filled

static func _hless(hlvl: PackedFloat64Array, hcell: PackedInt32Array, a: int, b: int) -> bool:
	if hlvl[a] != hlvl[b]:
		return hlvl[a] < hlvl[b]
	return hcell[a] < hcell[b]

static func _hswap(hlvl: PackedFloat64Array, hcell: PackedInt32Array, a: int, b: int) -> void:
	var tl: float = hlvl[a]
	hlvl[a] = hlvl[b]
	hlvl[b] = tl
	var tc: int = hcell[a]
	hcell[a] = hcell[b]
	hcell[b] = tc

static func _hpush(hlvl: PackedFloat64Array, hcell: PackedInt32Array, level: float, cell: int) -> void:
	hlvl.append(level)
	hcell.append(cell)
	var i := hlvl.size() - 1
	while i > 0:
		var parent := (i - 1) >> 1
		if _hless(hlvl, hcell, i, parent):
			_hswap(hlvl, hcell, i, parent)
			i = parent
		else:
			break

static func _hpop(hlvl: PackedFloat64Array, hcell: PackedInt32Array) -> void:
	var last := hlvl.size() - 1
	hlvl[0] = hlvl[last]
	hcell[0] = hcell[last]
	hlvl.remove_at(last)
	hcell.remove_at(last)
	var size := hlvl.size()
	var i := 0
	while true:
		var l := 2 * i + 1
		var r := l + 1
		var smallest := i
		if l < size and _hless(hlvl, hcell, l, smallest):
			smallest = l
		if r < size and _hless(hlvl, hcell, r, smallest):
			smallest = r
		if smallest == i:
			break
		_hswap(hlvl, hcell, i, smallest)
		i = smallest