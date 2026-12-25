class_name RiverRibbons
extends RefCounted
## River ribbon geometry for the retro world (filling-hydrology plan).
## Pure/static: traces river REACHES from the filled-grid D8 network and
## builds the merged strip mesh. Deterministic: same inputs => same outputs.
##
## History: Plan 3 shipped a synthetic meander walker — the archipelago
## terrain couldn't concentrate flow, so real drainage was untraceable. The
## filling plan retired it: Planchon-Darboux fill + spill-ramp routing make
## genuine drainage networks traceable. Rivers now follow the D8 outlets from
## head cells (river cells with zero river inflow), claim-on-first-touch.
## Causeway damming: `is_blocked` excludes apron-ring cells from the river
## mask; reaches end at the ring.
##
## The raw cell chains read as straight strips (D8 grid staircase + the
## spill-ramp's straight basin chords; Task-4 visual ruling #5), so the mesh
## builder smooths them (Chaikin corner-cutting) and adds a deterministic
## meander before striping. The CELL CHAINS are never modified — they stay
## the Plan-5 carving contract.

## Shortest renderable reach in cells (speckle filter — applied by the mesh
## builder, NOT by the tracer: the coverage invariant requires every reach to
## be returned; filtering here would orphan dropped chains' cells).
const MIN_REACH := 3
## Metres the ribbon surface sits above the terrain (z-fighting margin).
const LIFT := 0.2
## Ribbon width bounds in metres (width_for tuning knobs).
const MIN_WIDTH := 2.0
const MAX_WIDTH := 14.0
## Meander + smoothing constants (Task-4 visual ruling #5). The mesh builder
## Chaikin-smooths each chain (kills the D8 grid staircase) then displaces
## points laterally by a tapered multi-sine (natural sinuosity). Amplitude
## scales with local width (brooks and trunks both wiggle); the ends taper to
## zero so head cells and ring-adjacent termini stay pinned to the chain.
const SMOOTH_PASSES := 2
## Sinuosity wavelength in metres (~3.8 grid cells at the default 256/40 km).
const MEANDER_WAVELEN := 600.0
## Amplitude = MEANDER_AMP_FRAC × local width, clamped to [MIN, MAX] metres.
## Kept modest so meandered XZ stays near the carved channel (Y is pinned to
## channel water level; too-wide meander would hover over banks).
const MEANDER_AMP_FRAC := 0.8
const MEANDER_AMP_MIN := 3.0
const MEANDER_AMP_MAX := 16.0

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

## Bilinear sample of a height grid at world XZ (clamped to the grid).
## The meander may wander off the cell chain, so ribbon vertices re-sample
## their own position instead of riding the chain's interpolated level.
static func _surface_y(heights: PackedFloat32Array, water_depth: PackedFloat32Array, x: float, z: float, res: int, world_size: float) -> float:
	# Sit on the water in the carved channel: bed + a shallow water thickness.
	# Using the full basin fill depth would float ribbons at the fill surface
	# (can hover above uncarved ground off the meander = "river in the sky").
	# Clamping to a shallow stream thickness keeps ribbons inside channels.
	var h := sample_filled(heights, x, z, res, world_size)
	var wd := maxf(0.0, sample_filled(water_depth, x, z, res, world_size))
	var stream := minf(wd, 0.6)
	return h + stream + LIFT


static func _safe_river_y(heights: PackedFloat32Array, water_depth: PackedFloat32Array, cx: float, cz: float, x: float, z: float, res: int, world_size: float) -> float:
	# Y follows the local water surface but is clamped against the centreline
	# channel level so meandered edges never climb dry banks/ridges ("sky river"),
	# and never float more than the local shallow stream thickness above bed.
	var center_y := _surface_y(heights, water_depth, cx, cz, res, world_size)
	var local_bed := sample_filled(heights, x, z, res, world_size)
	var local_wd := maxf(0.0, sample_filled(water_depth, x, z, res, world_size))
	var local_y := local_bed + minf(local_wd, 0.6) + LIFT
	# Don't rise above centreline channel water, and don't float above local bed.
	var y := minf(local_y, center_y)
	y = minf(y, local_bed + 0.8)
	y = maxf(y, local_bed + LIFT - 0.05)
	return y


static func sample_filled(filled: PackedFloat32Array, x: float, z: float, res: int, world_size: float) -> float:
	var gx := clampf((x / world_size + 0.5) * float(res - 1), 0.0, float(res - 1))
	var gz := clampf((z / world_size + 0.5) * float(res - 1), 0.0, float(res - 1))
	var ix := int(floor(gx))
	var iz := int(floor(gz))
	var fx := gx - float(ix)
	var fz := gz - float(iz)
	if ix >= res - 1:
		ix = res - 2
		fx = 1.0
	if iz >= res - 1:
		iz = res - 2
		fz = 1.0
	var h00: float = filled[iz * res + ix]
	var h10: float = filled[iz * res + ix + 1]
	var h01: float = filled[(iz + 1) * res + ix]
	var h11: float = filled[(iz + 1) * res + ix + 1]
	return lerpf(lerpf(h00, h10, fx), lerpf(h01, h11, fx), fz)

## Chaikin corner-cutting on an open polyline, endpoints preserved (2 points
## per segment). Points carry their width in .z (x/z are world coordinates);
## n points -> 2n.
static func _chaikin(pts: Array) -> Array:
	var out := []
	out.append(pts[0])
	for i in range(pts.size() - 1):
		var a: Vector3 = pts[i]
		var b: Vector3 = pts[i + 1]
		out.append(a.lerp(b, 0.25))
		out.append(a.lerp(b, 0.75))
	out.append(pts[pts.size() - 1])
	return out

## Deterministic meander: lateral multi-sine offset along the polyline's
## arc length, tapered by sin(pi * s/L) so both ends stay pinned. The phase
## decorrelates per reach (golden angle on the reach index — no RNG); the
## second, shorter sine at 30% amplitude breaks the pure-sine metronome look.
static func _meander(pts: Array, reach_index: int) -> Array:
	var m := pts.size()
	if m < 3:
		return pts # nothing to wiggle (unreachable: MIN_REACH => >= 9 points)
	var arc := PackedFloat64Array()
	arc.resize(m)
	for i in range(1, m):
		var p0: Vector3 = pts[i]
		var p1: Vector3 = pts[i - 1]
		arc[i] = arc[i - 1] + Vector2(p0.x, p0.y).distance_to(Vector2(p1.x, p1.y))
	var total := arc[m - 1]
	if total <= 0.0:
		return pts
	var phase0 := float(reach_index) * 2.399963 # golden angle: decorrelated reaches
	var out := []
	for i in m:
		var p: Vector3 = pts[i]
		# Tangent: central difference, one-sided at the ends.
		var a: Vector3
		var b: Vector3
		if i == 0:
			a = p
			b = pts[1]
		elif i == m - 1:
			a = pts[m - 2]
			b = p
		else:
			a = pts[i - 1]
			b = pts[i + 1]
		var t := Vector2(b.x - a.x, b.y - a.y)
		var tl := t.length()
		if tl <= 0.0:
			out.append(p)
			continue
		t /= tl
		var nrm := Vector2(-t.y, t.x)
		var s := arc[i]
		var env := sin(PI * s / total)
		var amp := clampf(MEANDER_AMP_FRAC * p.z, MEANDER_AMP_MIN, MEANDER_AMP_MAX)
		var off := env * amp * (0.7 * sin(TAU * s / MEANDER_WAVELEN + phase0)
			+ 0.3 * sin(TAU * s / (0.41 * MEANDER_WAVELEN) + 3.1 * phase0))
		out.append(Vector3(p.x + nrm.x * off, p.y + nrm.y * off, p.z))
	return out

## Build the merged ribbon strip mesh. One PRIMITIVE_TRIANGLES surface, quads
## in reach order; skips reaches shorter than MIN_REACH (speckle filtering —
## trace_rivers returns all reaches). Per reach: cell centres -> Chaikin
## smoothing (x2, kills the D8 grid staircase) -> deterministic meander ->
## quads along the smoothed polyline, edges offset ±width/2 along the local
## perpendicular. y = carved_terrain(vertex XZ) + max(0, water_depth(vertex XZ))
## + LIFT per vertex so the ribbon sits on the actual water surface (in the
## carved valley), not on the fill level (which can float above un-carved
## depressions => "river in the sky"). width carried per vertex (log-scaled
## accumulation, lerped through smoothing). UVs:
## u = cumulative arc length (metres) along the meandered path,
## v = signed metres across (-w/2 .. +w/2). Deterministic: identical inputs
## give byte-identical arrays.
static func build_ribbon_mesh(paths: Array, heights: PackedFloat32Array, water_depth: PackedFloat32Array, accum: PackedFloat64Array, threshold: float, res: int, world_size: float) -> ArrayMesh:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idxs := PackedInt32Array()
	var up := Vector3.UP
	for ri in paths.size():
		var path: PackedInt32Array = paths[ri]
		var n := path.size()
		if n < MIN_REACH:
			continue # speckle
		# 1. Cell chain -> world polyline; points are Vector3(world_x, world_z, width).
		var pts: Array = []
		for c in path:
			var cc: Vector2 = cell_center(int(c % res), int(c / float(res)), res, world_size)
			pts.append(Vector3(cc.x, cc.y, width_for(accum[c], threshold)))
		# 2. Chaikin smoothing + 3. deterministic meander.
		for _pass in SMOOTH_PASSES:
			pts = _chaikin(pts)
		var smooth_pts: Array = pts.duplicate()
		pts = _meander(pts, ri)
		# 4. Strip the smoothed, meandered polyline.
		var m := pts.size()
		var arc := 0.0
		for i in range(m - 1):
			var p0: Vector3 = pts[i]
			var p1: Vector3 = pts[i + 1]
			# Centerline reference (un-meandered, smoothed) for Y: keeps the ribbon
			# pinned to the carved channel water level even when XZ meanders toward
			# banks (sampling Y at meandered XZ can climb onto dry terrain = "sky river").
			var r0: Vector3 = smooth_pts[i]
			var r1: Vector3 = smooth_pts[i + 1]
			var c0 := Vector2(p0.x, p0.y)
			var c1 := Vector2(p1.x, p1.y)
			var dir := c1 - c0
			var seg_len := dir.length()
			if seg_len <= 0.0:
				continue # degenerate segment (unreachable: distinct cells, sub-cell meander)
			dir /= seg_len
			var perp := Vector2(-dir.y, dir.x)
			var w0 := p0.z
			var w1 := p1.z
			# XZ meanders for sinuosity; Y is clamped to the local water surface so
			# a ribbon never floats above dry banks ("sky river") nor climbs ridges.
			var vn := Vector2(c0.x - perp.x * w0 * 0.5, c0.y - perp.y * w0 * 0.5)
			var vp := Vector2(c0.x + perp.x * w0 * 0.5, c0.y + perp.y * w0 * 0.5)
			var fq := Vector2(c1.x + perp.x * w1 * 0.5, c1.y + perp.y * w1 * 0.5)
			var ft := Vector2(c1.x - perp.x * w1 * 0.5, c1.y - perp.y * w1 * 0.5)
			var y_vn := _safe_river_y(heights, water_depth, r0.x, r0.y, vn.x, vn.y, res, world_size)
			var y_vp := _safe_river_y(heights, water_depth, r0.x, r0.y, vp.x, vp.y, res, world_size)
			var y_fq := _safe_river_y(heights, water_depth, r1.x, r1.y, fq.x, fq.y, res, world_size)
			var y_ft := _safe_river_y(heights, water_depth, r1.x, r1.y, ft.x, ft.y, res, world_size)
			var base := verts.size()
			verts.append(Vector3(vn.x, y_vn, vn.y))
			verts.append(Vector3(vp.x, y_vp, vp.y))
			verts.append(Vector3(fq.x, y_fq, fq.y))
			verts.append(Vector3(ft.x, y_ft, ft.y))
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