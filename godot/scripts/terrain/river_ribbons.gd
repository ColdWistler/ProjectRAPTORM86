class_name RiverRibbons
extends RefCounted
## River ribbon geometry for the retro world (filling-hydrology plan).
## Pure/static: traces river REACHES from the filled-grid D8 network and
## builds the merged strip mesh. Deterministic: same inputs => same outputs.
##
## History: Plan 3 shipped a synthetic meander walker — the archipelago
## terrain couldn't concentrate flow, so real drainage was untraceable. The
## filling plan retired it: Planchon-Darboux fill + the ancestral-channel
## trace surface make genuine drainage networks traceable. Rivers now follow
## the D8 outlets from head cells (river cells with zero river inflow),
## claim-on-first-touch. Causeway damming: `is_blocked` excludes apron-ring
## cells from the river mask; reaches end at the ring.

## Shortest renderable reach in cells (speckle filter — applied by the mesh
## builder, NOT by the tracer: the coverage invariant requires every reach to
## be returned; filtering here would orphan dropped chains' cells).
const MIN_REACH := 3
## Metres the ribbon surface sits above the terrain (z-fighting margin).
const LIFT := 0.3
## Ribbon width bounds in metres (width_for tuning knobs).
const MIN_WIDTH := 2.0
const MAX_WIDTH := 14.0

## Trace all river reaches. Returns an Array of PackedInt32Array (cell-index
## chains), ordered by head-cell index. No length filtering.
## River cell ⇔ filled[i] >= water_level and accum[i] > threshold and
## not is_blocked.call(i). Head ⇔ river cell with zero river inflow. Follow
## `outlet` downhill; claim-on-first-touch (stop without appending at an
## already-claimed cell => confluences end at the confluence). A reach ends
## at: border / trace-local-min (ancestral pond) / non-river outlet
## (standing water, dry land, or a blocked ring cell). Deterministic, O(n)
## (strict descent ⇒ no cycles; every river cell lies downstream of some
## head ⇒ exact coverage).
static func trace_rivers(filled: PackedFloat32Array, water_level: float, outlet: PackedInt32Array, accum: PackedFloat64Array, threshold: float, is_blocked: Callable) -> Array:
	var n := filled.size()
	var river := []  # generic Array (Godot 4 has no PackedBoolArray)
	river.resize(n)
	for i in n:
		river[i] = filled[i] >= water_level and accum[i] > threshold and not is_blocked.call(i)
	# Inflow counts: how many river cells flow into each cell. Heads have
	# zero. (A reach can only ever step onto a river cell via its outlet, so
	# a head — no river inflow — is unreachable from any other trace.)
	var inflow := PackedInt32Array()
	inflow.resize(n)
	for i in n:
		if river[i]:
			var o := outlet[i]
			if o >= 0 and river[o]:
				inflow[o] += 1
	# Trace from every head in index order; claim-on-first-touch.
	var claimed := []
	claimed.resize(n)
	var reaches := []  # generic Array: elements are PackedInt32Array chains
	for i in n:
		if not river[i] or inflow[i] > 0:
			continue
		var reach := PackedInt32Array()
		var c := i
		while c >= 0 and river[c] and not claimed[c]:
			claimed[c] = true
			reach.append(c)
			c = outlet[c]
		reaches.append(reach)
	return reaches

## Ribbon width (metres) for a cell's flow accumulation — log-scaled so
## headwater brooks and downstream trunks both read. River cells have
## `accum > threshold` by construction (log argument > 1 => width >= MIN_WIDTH).
static func width_for(accum: float, threshold: float) -> float:
	return clampf(MIN_WIDTH + 1.6 * log(accum / threshold), MIN_WIDTH, MAX_WIDTH)

## Grid cell (ix, iz) -> world XZ centre. Single source for the grid->world
## mapping (matches TerrainGenerator._build_pipeline / _sample_grid).
static func cell_center(ix: int, iz: int, res: int, world_size: float) -> Vector2:
	return Vector2(
		(float(ix) / float(res - 1) - 0.5) * world_size,
		(float(iz) / float(res - 1) - 0.5) * world_size)

## Build the merged ribbon strip mesh. One PRIMITIVE_TRIANGLES surface, quads
## in reach order; skips reaches shorter than MIN_REACH (speckle filtering —
## trace_rivers returns all reaches). Per segment: a quad from one cell centre
## to the next, edges offset ±width/2 along the XZ perpendicular,
## y = filled[cell] + LIFT per endpoint (the ribbon rides the water surface
## across filled basins), width = width_for(accum[cell], threshold) per
## endpoint. UVs: u = cumulative arc length (metres) along the reach,
## v = signed metres across (-w/2 .. +w/2). Deterministic: identical inputs
## give byte-identical arrays.
static func build_ribbon_mesh(paths: Array, filled: PackedFloat32Array, accum: PackedFloat64Array, threshold: float, res: int, world_size: float) -> ArrayMesh:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idxs := PackedInt32Array()
	var up := Vector3.UP
	for p in paths:
		var path: PackedInt32Array = p
		var path_len := path.size()
		if path_len < MIN_REACH:
			continue # speckle
		var arc := 0.0
		for i in range(path_len - 1):
			var c0: Vector2 = cell_center(int(path[i] % res), int(path[i] / float(res)), res, world_size)
			var c1: Vector2 = cell_center(int(path[i + 1] % res), int(path[i + 1] / float(res)), res, world_size)
			var dir := c1 - c0
			var seg_len := dir.length()
			if seg_len <= 0.0:
				continue # degenerate segment (distinct cells => unreachable)
			dir /= seg_len
			var perp := Vector2(-dir.y, dir.x)
			var w0 := width_for(accum[path[i]], threshold)
			var w1 := width_for(accum[path[i + 1]], threshold)
			var y0: float = filled[path[i]] + LIFT
			var y1: float = filled[path[i + 1]] + LIFT
			var base := verts.size()
			# Winding: CCW seen from +Y for the [near-, near+, far+, far-] layout.
			verts.append(Vector3(c0.x - perp.x * w0 * 0.5, y0, c0.y - perp.y * w0 * 0.5))
			verts.append(Vector3(c0.x + perp.x * w0 * 0.5, y0, c0.y + perp.y * w0 * 0.5))
			verts.append(Vector3(c1.x + perp.x * w1 * 0.5, y1, c1.y + perp.y * w1 * 0.5))
			verts.append(Vector3(c1.x - perp.x * w1 * 0.5, y1, c1.y - perp.y * w1 * 0.5))
			norms.append(up)
			norms.append(up)
			norms.append(up)
			norms.append(up)
			uvs.append(Vector2(arc, -w0 * 0.5))
			uvs.append(Vector2(arc, w0 * 0.5))
			uvs.append(Vector2(arc + seg_len, w1 * 0.5))
			uvs.append(Vector2(arc + seg_len, -w1 * 0.5))
			idxs.append(base)
			idxs.append(base + 1)
			idxs.append(base + 2)
			idxs.append(base)
			idxs.append(base + 2)
			idxs.append(base + 3)
			arc += seg_len
	var mesh := ArrayMesh.new()
	if not verts.is_empty():
		# add_surface_from_arrays takes an Array indexed by Mesh.ARRAY_* (not a Dictionary).
		var arrays: Array = []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = verts
		arrays[Mesh.ARRAY_NORMAL] = norms
		arrays[Mesh.ARRAY_TEX_UV] = uvs
		arrays[Mesh.ARRAY_INDEX] = idxs
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh