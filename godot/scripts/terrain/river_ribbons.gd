class_name RiverRibbons
extends RefCounted
## Synthetic river paths for the retro world (Plan 3). Pure and static:
## generates deterministic seeded descent paths from highland sources to
## ocean/lake; Task 2 adds the merged strip-mesh builder.
##
## Why synthetic (design-doc Amendment, 2026-12-20): the default world's
## archipelago drainage cannot concentrate flow — max above-water accumulation
## is ~12 cells, so tracing the D8 grid yields no river-like chains at any
## threshold. Instead: pick highland sources, walk strictly downhill with a
## seeded meander, and stop at shore/border/sink/blocked cell. Every path is
## a chain of cell indices; paths never ascend and never enter water, so they
## read as rivers from the air.
##
## Determinism: one RandomNumberGenerator seeded `seed_value`, consumed in a
## fixed order (shuffle -> per-source walks -> per-step candidate scoring).

## Shortest renderable path in cells (speckle filter — applied by the mesh
## builder, NOT by the generator: tests assert on raw generated paths).
const MIN_REACH := 3
## Metres the ribbon surface sits above the terrain (z-fighting margin).
const LIFT := 0.3
## Ribbon width bounds in metres (width_at tuning knobs).
const MIN_WIDTH := 2.0
const MAX_WIDTH := 14.0
## Generator defaults (params dict overrides — Task 4 tuning knobs).
## source_count 80: measured on the default world — 80/80 paths kept (>= MIN_REACH),
## 220 ribbon segments vs 133 at 48. Length is sink-capped (median escape climb
## ~17 m), so count is the density lever, not meander/turn/frac.
const DEF_SOURCE_COUNT := 80
const DEF_SOURCE_SPACING := 8
const DEF_MAX_LENGTH := 64
const DEF_MEANDER_AMP := 2.0
const DEF_TURN_COST := 1.0

## Generate synthetic river paths. Returns an Array of PackedInt32Array
## (cell-index chains, source -> mouth), ordered by source accept order.
## No length filtering. `is_blocked: Callable(cell: int) -> bool` excludes
## cells (the apron ring). `h_min`: only cells at or above this height seed
## rivers. params keys: source_count, source_spacing, max_length, meander_amp,
## turn_cost (defaults: DEF_* constants).
static func generate_rivers(heights: PackedFloat32Array, water_level: float, res: int, seed_value: int, h_min: float, is_blocked: Callable, params: Dictionary = {}) -> Array:
	var source_count: int = params.get("source_count", DEF_SOURCE_COUNT)
	var source_spacing: int = params.get("source_spacing", DEF_SOURCE_SPACING)
	var max_length: int = params.get("max_length", DEF_MAX_LENGTH)
	var meander_amp: float = params.get("meander_amp", DEF_MEANDER_AMP)
	var turn_cost: float = params.get("turn_cost", DEF_TURN_COST)
	var n := heights.size()
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_value

	# --- Source selection: candidates above h_min, seeded shuffle, greedy
	# acceptance with Chebyshev spacing (deterministic; index-order fallback
	# is broken by the shuffle). ---
	var candidates := []  # generic Array
	for i in n:
		if heights[i] >= h_min and not is_blocked.call(i):
			candidates.append(i)
	# Seeded Fisher-Yates (Godot 4's RandomNumberGenerator has no shuffle, and
	# Array.shuffle() is unseeded => nondeterministic).
	for i in range(candidates.size() - 1, 0, -1):
		var j := rng.randi_range(0, i)
		var tmp = candidates[i]
		candidates[i] = candidates[j]
		candidates[j] = tmp
	var sources := []
	for c in candidates:
		if sources.size() >= source_count:
			break
		var cix := int(c % res)
		var ciz := int(c / float(res))
		var accepted := true
		for s in sources:
			if maxi(absi(cix - int(s / res)), absi(ciz - int(s / float(res)))) < source_spacing:
				accepted = false
				break
		if accepted:
			sources.append(c)

	# --- Walks: strictly downhill with seeded meander + heading persistence. ---
	var paths := []  # Array of PackedInt32Array
	for src in sources:
		var path := PackedInt32Array()
		path.append(src)
		var cur = src # untyped: `src` is a generic-Array element (Variant)
		var heading := Vector2.ZERO
		while path.size() < max_length:
			var cix := int(cur % res)
			var ciz := int(cur / float(res))
			var best := -1
			var best_score := INF
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					if dx == 0 and dz == 0:
						continue
					var nx := cix + dx
					var nz := ciz + dz
					if nx < 0 or nz < 0 or nx >= res or nz >= res:
						continue
					var nb := nz * res + nx
					if is_blocked.call(nb):
						continue
					var hn: float = heights[nb]
					if hn >= heights[cur] or hn < water_level:
						continue # never ascend, never enter water
					var dir := Vector2(dx, dz)
					var score := hn + rng.randf() * meander_amp
					if heading != Vector2.ZERO:
						score += turn_cost * heading.angle_to(dir)
					if score < best_score:
						best_score = score
						best = nb
			if best < 0:
				break # shore / sink / border / blocked
			path.append(best)
			heading = Vector2(float(best % res - cix), float(int(best / float(res)) - ciz))
			cur = best
		paths.append(path)
	return paths

## Ribbon width (metres) at path progress t (0 = source, 1 = mouth), clamped.
static func width_at(t: float) -> float:
	return lerpf(MIN_WIDTH, MAX_WIDTH, clampf(t, 0.0, 1.0))

## Grid cell (ix, iz) -> world XZ centre. Single source for the grid->world
## mapping (matches TerrainGenerator._build_pipeline / _sample_grid).
static func cell_center(ix: int, iz: int, res: int, world_size: float) -> Vector2:
	return Vector2(
		(float(ix) / float(res - 1) - 0.5) * world_size,
		(float(iz) / float(res - 1) - 0.5) * world_size)

## Build the merged ribbon strip mesh (Plan 3 Task 2). One
## PRIMITIVE_TRIANGLES surface, quads in path order; paths shorter than
## MIN_REACH are skipped (speckle filtering — generate_rivers returns all
## paths). Per segment: a quad from one cell centre to the next, edges offset
## ±width/2 along the XZ perpendicular, y = heights[cell] + LIFT per endpoint,
## width = width_at(progress). UVs: u = cumulative arc length (metres) along
## the path, v = 0/1 across. Deterministic: identical inputs give
## byte-identical arrays.
static func build_ribbon_mesh(paths: Array, heights: PackedFloat32Array, res: int, world_size: float) -> ArrayMesh:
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
			var w0 := width_at(float(i) / float(path_len - 1))
			var w1 := width_at(float(i + 1) / float(path_len - 1))
			var y0: float = heights[path[i]] + LIFT
			var y1: float = heights[path[i + 1]] + LIFT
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
			# v = signed metres across (-w/2 .. +w/2, per-endpoint width) so the
			# shader's pixel_world_size quantisation makes real cross-band pixels
			# (v in 0..1 would quantise to a constant — ledger ruling).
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