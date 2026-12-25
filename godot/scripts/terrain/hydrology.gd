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

## Process an eroded `res x res` grid against its depression-filled counterpart
## (filling-hydrology plan). Returns `{ "heights", "water_depth", "outlet",
## "accumulation", "river_threshold" }`:
## - `heights` passes through UNCHANGED (the terrain surface stays the eroded
##   grid — filling is invisible plumbing).
## - D8 flow + accumulation run on `trace_surface(filled, heights)`
##   (spill-ramp routing crosses filled basins; strict total order — see
##   Rulings #3/#4 on that function).
## - River cell ⇔ `filled[i] >= water_level and accumulation[i] > river_threshold(n)`.
## - `water_depth[i]` (UNCLENCHED — the generator clamps after bilinear
##   sampling): filled basins store standing water `filled − heights` (honest
##   for Plan 5's water crash); everything else stores `water_level − heights`
##   (the Plan-1 convention: negative on dry land, so shoreline bilinear
##   mixing goes negative and clamps to a sharp edge). The river override
##   keeps thin above-sea-level channels positive.
static func process(
	heights: PackedFloat32Array,
	filled: PackedFloat32Array,
	res: int,
	_spacing: float,
	water_level: float,
	_rng: RandomNumberGenerator,
	river_density: float = 1.0,
) -> Dictionary:
	var n := heights.size()
	var trace := trace_surface(filled, heights, res)
	var accumulation := PackedFloat64Array()
	accumulation.resize(n)
	var outlet := PackedInt32Array()
	outlet.resize(n)
	# 1. Flow direction (D8 steepest descent on the trace surface). Border cells
	#    drain off-world.
	for iz in res:
		for ix in res:
			outlet[iz * res + ix] = _steepest_descent(trace, res, ix, iz)
	# 2. Flow accumulation: route every cell's flow to its outlet, processing
	#    highest cell first so upstream cells have contributed by the time a
	#    cell is itself routed. The Ruling-#4 routing surface is a strict total
	#    order (unique float64 values), so descending-route order is a valid
	#    topological order: every outlet edge strictly descends, the graph is
	#    acyclic, and single-pass accumulation is exact.
	var order := []  # generic Array: supports sort_custom (PackedInt32Array does not)
	order.resize(n)
	for i in n:
		order[i] = i
	order.sort_custom(func(a: int, b: int) -> bool:
		return trace[a] > trace[b])
	for i in n:
		accumulation[i] = 1.0
	for k in n:
		var c: int = order[k]
		var o: int = outlet[c]
		if o >= 0:
			accumulation[o] += accumulation[c]
	# 3. Water depth: standing water from the fill level, river override for
	#    high-accumulation channels above sea level. DRY LAND ABOVE THE WATER
	#    TABLE KEEPS THE NEGATIVE PROXY (water_level - height) — the Plan-1
	#    convention that makes bilinear mixing across a shoreline go negative
	#    so the generator's clamp-after-sampling yields sharp edges. Filled
	#    basins (filled > heights) store honest standing water (fill - height).
	var river_thr := river_threshold(n, river_density)
	var water_depth := water_depth_grid(filled, heights, accumulation, river_thr, water_level)
	return {
		"heights": heights,
		"water_depth": water_depth,
		"outlet": outlet,
		"accumulation": accumulation,
		"river_threshold": river_thr,
	}

## Flow-accumulation cutoff for river cells — single source; the river-
## density tuning knob (filling plan Task 4 / Terrain tab).
## density 1.0 = default; >1 = denser (lower threshold); 0 = effectively none.
static func river_threshold(n: int, density: float = 1.0) -> float:
	var d := maxf(density, 0.0)
	if d <= 0.0:
		return INF
	return maxf(float(n) * 0.0009, 4.0) / d

# --------------------------------------------------------------------------
# Standing water + river-bed carving (physical-water plan, Task 1)
# --------------------------------------------------------------------------

## Standing-water depth grid — EXTRACTED verbatim from process() so the
## post-carve recompute and process() share one formula. `filled[i] - heights[i]`
## where flooded (honest standing water for Plan 5's crash check); else
## `water_level - heights[i]` (the Plan-1 negative dry proxy that keeps
## shoreline bilinear mixing clamping sharp). The river override keeps thin
## above-sea-level channels positive.
static func water_depth_grid(filled: PackedFloat32Array, heights: PackedFloat32Array, accumulation: PackedFloat64Array, threshold: float, water_level: float) -> PackedFloat32Array:
	var n := heights.size()
	var out := PackedFloat32Array()
	out.resize(n)
	for i in n:
		var d := filled[i] - heights[i] if filled[i] > heights[i] else water_level - heights[i]
		if filled[i] >= water_level and accumulation[i] > threshold:
			d = maxf(d, 0.6 + minf(accumulation[i] / threshold, 8.0) * 0.25)
		out[i] = d
	return out

## River-bed carving (physical-water Task 1): incise a shallow channel along
## each traced reach so the rendered ribbon (which rides `filled`) sits in a
## real valley instead of a strip on a slope. Per reach cell `c`: bed =
## `filled[c] - CHANNEL_DEPTH`; over the (2·CHANNEL_WIDTH_CELLS+1)² box, at
## Euclidean cell distance `dist` the weight `w = 0.5·(1+cos(PI·dist/
## (CHANNEL_WIDTH_CELLS+1)))` (1.0 at the centre, 0.5 at the orthogonal edge),
## `target = lerp(original, bed, w)`, and `out[cell] = min(out[cell], target)`
## accumulating over ALL reaches (deepest cut wins; the min never RAISES ground
## — a basin whose bed sits above the terrain is left at or below its original
## height). Cells with `is_blocked(cell)` (the apron ring) are skipped — the
## causeway dams the river. Returns NEW heights (input unchanged); deterministic
## index math, no RNG.
const CHANNEL_DEPTH := 3.0
const CHANNEL_WIDTH_CELLS := 1
static func carve_channels(heights: PackedFloat32Array, filled: PackedFloat32Array, reaches: Array, res: int, is_blocked: Callable) -> PackedFloat32Array:
	var out := heights.duplicate()
	var w := CHANNEL_WIDTH_CELLS
	for r in reaches:
		var reach: PackedInt32Array = r
		for c in reach:
			var cix := int(c % res)
			var ciz := int(c / float(res))
			var bed := filled[c] - CHANNEL_DEPTH
			for dz in range(-w, w + 1):
				for dx in range(-w, w + 1):
					var nx := cix + dx
					var nz := ciz + dz
					if nx < 0 or nz < 0 or nx >= res or nz >= res:
						continue
					var cell := nz * res + nx
					if is_blocked.call(cell):
						continue
					var dist := sqrt(float(dx * dx + dz * dz))
					if dist > float(w) + 0.5:
						continue
					var fall := 0.5 * (1.0 + cos(PI * dist / float(w + 1)))
					var target := lerpf(float(heights[cell]), bed, fall)
					out[cell] = minf(out[cell], target)
	return out

## Index of the steepest-descent D8 neighbour, or -1 for a sink (local minimum,
## or a border cell where water leaves the world). Sinks pool into lakes/ocean.
static func _steepest_descent(route: PackedFloat64Array, res: int, ix: int, iz: int) -> int:
	if ix == 0 or iz == 0 or ix == res - 1 or iz == res - 1:
		return -1
	var c := iz * res + ix
	var hc: float = route[c]
	var best := -1
	var best_h := hc
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			if dx == 0 and dz == 0:
				continue
			var nc := (iz + dz) * res + (ix + dx)
			var nh: float = route[nc]
			# Strict descent wins; the Ruling-#4 total order makes exact ties
			# unreachable, so the index tie-break is defence-in-depth only
			# (it would keep outlets deterministic if a tie ever reappeared).
			if nh < best_h or (nh == best_h and (best < 0 or nc < best)):
				best_h = nh
				best = nc
	return best

# --------------------------------------------------------------------------
# Depression filling + trace surface (filling-hydrology plan, Task 1)
# --------------------------------------------------------------------------

## Routing-surface constants (Ruling #4 — float64 route, strict total order):
## - SPILL_RAMP: metres per cell of distance-to-spill — the gradient that lets
##   rivers cross filled basins toward their spill points (Ruling #3).
## - LEVEL_SPLIT: separation between the flooded (+) and non-flooded (−)
##   surfaces at equal physical level, so a basin floor's dist-0 cell always
##   descends to its rim (the exit) instead of tying with it.
## - INDEX_TIE: per-cell term making every route value unique — a strict total
##   order means no D8 ties, no cycles, and single-pass accumulation is exact
##   (equal-route ties broke monotonicity no matter the sort direction).
const SPILL_RAMP := 0.01
const LEVEL_SPLIT := 0.001
const INDEX_TIE := 0.000001

## Routing surface for D8/accumulation — Ruling #4 (a strict TOTAL ORDER):
## route values are float64 and unique per cell, so every outlet edge strictly
## descends: the outlet graph is acyclic and single-pass accumulation is exact
## (equal-route ties broke monotonicity no matter the sort direction — a tie
## edge can point to either index direction, and flat plateaus can 2-cycle).
## - Non-flooded cells: route = heights − LEVEL_SPLIT + INDEX_TIE·(i/n).
## - Flooded cells (filled > heights — basin floors filled to spill level):
##   route = filled + SPILL_RAMP·dist + LEVEL_SPLIT + INDEX_TIE·(i/n), dist =
##   8-neighbour BFS distance within the flooded component to its SPILL cell
##   (the lowest-rim non-flooded neighbour; ties by cell index). Every
##   basin-floor cell descends toward the spill, so trunk rivers cross basins
##   instead of dying at ancestral ponds (Ruling #3's census: 79 of 173 river
##   cells died at outlet −1 on pond floors). The LEVEL_SPLIT keeps a
##   dist-0 floor cell strictly ABOVE its rim at the spill level, so the
##   basin always drains over the rim instead of tying with it; the INDEX_TIE
##   spread (≤ INDEX_TIE, normalized by n) stays orders of magnitude below
##   SPILL_RAMP and LEVEL_SPLIT at every supported res (64..1024).
## Deterministic: components/BFS scan in index order; spill ties by cell index.
static func trace_surface(filled: PackedFloat32Array, heights: PackedFloat32Array, res: int) -> PackedFloat64Array:
	var n := heights.size()
	var route := PackedFloat64Array()
	route.resize(n)
	var tie_scale := INDEX_TIE / float(n)
	for i in n:
		route[i] = float(heights[i]) - LEVEL_SPLIT + tie_scale * float(i)
	var flooded := PackedInt32Array()
	flooded.resize(n)
	var seen := PackedInt32Array()
	seen.resize(n)
	var queue := []
	for i in n:
		if filled[i] <= heights[i] + 1e-6 or seen[i] == 1:
			continue
		# --- Label the flooded component (set is order-independent). ---
		queue.clear()
		queue.append(i)
		seen[i] = 1
		var cells := []
		var head := 0
		while head < queue.size():
			var c: int = queue[head]
			head += 1
			flooded[c] = 1
			cells.append(c)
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
					if filled[nb] > heights[nb] + 1e-6 and seen[nb] == 0:
						seen[nb] = 1
						queue.append(nb)
		# --- Spill: the lowest-rim non-flooded neighbour (ties by cell index). ---
		var spill := -1
		var spill_filled := INF
		for c in cells:
			var cix2 := int(c % res)
			var ciz2 := int(c / float(res))
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					if dx == 0 and dz == 0:
						continue
					var nx2 := cix2 + dx
					var nz2 := ciz2 + dz
					if nx2 < 0 or nz2 < 0 or nx2 >= res or nz2 >= res:
						continue
					var nb2 := nz2 * res + nx2
					if filled[nb2] > heights[nb2] + 1e-6:
						continue # interior flooded cell
					if filled[nb2] < spill_filled or (filled[nb2] == spill_filled and (spill < 0 or nb2 < spill)):
						spill_filled = filled[nb2]
						spill = nb2
		# --- BFS distance from the spill cell within the component (FIFO via
		# a head index — Array.pop_front would be O(n) per pop). ---
		var dist := {}
		queue.clear()
		head = 0
		for c in cells:
			var cix3 := int(c % res)
			var ciz3 := int(c / float(res))
			var adjacent := false
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					if dx == 0 and dz == 0:
						continue
					var nx3 := cix3 + dx
					var nz3 := ciz3 + dz
					if nx3 < 0 or nz3 < 0 or nx3 >= res or nz3 >= res:
						continue
					if nz3 * res + nx3 == spill:
						adjacent = true
						break
				if adjacent:
					break
			if adjacent and not dist.has(c):
				dist[c] = 0
				queue.append(c)
		while head < queue.size():
			var c: int = queue[head]
			head += 1
			var d: int = dist[c]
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
					if flooded[nb] == 1 and not dist.has(nb):
						dist[nb] = d + 1
						queue.append(nb)
		# --- Apply the ramp (unreached cell — should not happen: the component
		# is connected and the spill touches it — falls back to dist 0). ---
		for c in cells:
			route[c] = float(filled[c]) + SPILL_RAMP * float(dist.get(c, 0)) + LEVEL_SPLIT + tie_scale * float(c)
	return route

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