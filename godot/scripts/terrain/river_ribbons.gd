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
const DEF_SOURCE_COUNT := 48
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