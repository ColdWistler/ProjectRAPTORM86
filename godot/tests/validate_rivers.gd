extends SceneTree
## Headless validation for the synthetic river generator (Plan 3 Task 1).
##
## Two sections: a synthetic cone grid (hand-checkable descent) and the real
## default world through the generator's pipeline. Property-based invariants
## derived from the generator's contract — not from its own output:
##   - paths strictly descend and never enter water
##   - paths never touch blocked cells (the apron ring) or leave the world
##   - termination validity (border / shore / sink / blocked / max_length)
##   - determinism: same seed => identical paths; different seed => different
##   - width_at is monotone, bounded, and clamped

const TerrainGeneratorScript := preload("res://scripts/terrain/terrain_generator.gd")
const RIBBONS_PATH := "res://scripts/terrain/river_ribbons.gd"
const DEF_MAX_LENGTH := 64

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Clean-red guard: river_ribbons.gd must exist before we touch its API.
	# Runtime load() — a top-level preload of a missing file would break this
	# script's own load.
	var ribbons_script = load(RIBBONS_PATH)
	if ribbons_script == null:
		_fail("river_ribbons.gd not implemented (load returned null)")
		return

	# --- Section 1: synthetic cone ------------------------------------------
	# Chebyshev cone peaking at (8,8): strictly descending outward, no sinks,
	# no water (water_level far below). h_min 300 => sources within d <= 4.
	var res := 16
	var heights := PackedFloat32Array()
	heights.resize(res * res)
	for iz in res:
		for ix in res:
			heights[ix + iz * res] = 400.0 - 25.0 * maxi(absi(ix - 8), absi(iz - 8))
	var water_level := -1000.0
	var h_min := 300.0
	var params := {"source_count": 8, "source_spacing": 4}
	var no_block := func(_cell: int) -> bool:
		return false

	var paths: Array = ribbons_script.generate_rivers(heights, water_level, res, 1, h_min, no_block, params)
	if paths.is_empty():
		_fail("synthetic cone produced no paths")
		return
	if not _check_descent(paths, heights, water_level, "cone"):
		return
	# Unblocked cone: every path runs to the world border (no sinks exist).
	for p in paths:
		var path: PackedInt32Array = p
		var last: int = path[path.size() - 1]
		var ix := int(last % res)
		var iz := int(last / float(res))
		if ix != 0 and iz != 0 and ix != res - 1 and iz != res - 1:
			_fail("cone path ended off-border at cell %d (step %d)" % [last, path.size()])
			return
	# Blocked ring (Chebyshev distance == 6): no path may touch it.
	var ring_block := func(cell: int) -> bool:
		var cix := int(cell % res)
		var ciz := int(cell / float(res))
		return maxi(absi(cix - 8), absi(ciz - 8)) == 6
	var blocked_paths: Array = ribbons_script.generate_rivers(heights, water_level, res, 1, h_min, ring_block, params)
	if blocked_paths.is_empty():
		_fail("blocked-ring cone produced no paths")
		return
	if not _check_descent(blocked_paths, heights, water_level, "cone-blocked"):
		return
	for p in blocked_paths:
		var path: PackedInt32Array = p
		for c in path:
			if ring_block.call(c):
				_fail("path touches the blocked ring at cell %d" % c)
				return
		if not _path_terminates_validly(path, heights, water_level, res, ring_block, DEF_MAX_LENGTH):
			_fail("blocked-ring path ended invalidly at cell %d" % path[path.size() - 1])
			return

	# --- Section 2: width_at contract ----------------------------------------
	var w0: float = ribbons_script.width_at(0.0)
	var w1: float = ribbons_script.width_at(1.0)
	var wmid: float = ribbons_script.width_at(0.5)
	if w0 >= wmid or wmid >= w1 or w0 < 1.0 or w1 > 20.0:
		_fail("width_at not monotone/bounded (0=%f mid=%f 1=%f)" % [w0, wmid, w1])
		return
	if ribbons_script.width_at(-1.0) != w0 or ribbons_script.width_at(2.0) != w1:
		_fail("width_at does not clamp out-of-range t")
		return

	# --- Section 3: determinism (cone) ---------------------------------------
	var again: Array = ribbons_script.generate_rivers(heights, water_level, res, 1, h_min, no_block, params)
	if again != paths:
		_fail("generator is not deterministic for the same seed")
		return
	var other_seed: Array = ribbons_script.generate_rivers(heights, water_level, res, 2, h_min, no_block, params)
	if other_seed == paths:
		_fail("different seeds produced identical paths (seed not wired?)")
		return

	# --- Section 4: the real default world -----------------------------------
	var gen = TerrainGeneratorScript.new()
	root.add_child(gen)
	gen._ready()
	gen._build_pipeline()
	if gen.get("_pipeline_heights") == null:
		_fail("generator pipeline heights missing")
		return
	var gh: PackedFloat32Array = gen._pipeline_heights
	var gwl: float = gen.water_level
	var gres: int = gen.pipeline_grid_res
	var gws: float = gen.world_size
	var gh_min: float = gwl + 0.30 * gen.height_multiplier
	var ring_real := func(cell: int) -> bool:
		var cix := int(cell / gres)
		var ciz := int(cell / float(gres))
		var xz: Vector2 = ribbons_script.cell_center(cix, ciz, gres, gws)
		return gen._flatten_amount(xz.x, xz.y) > 0.0
	var real_paths: Array = ribbons_script.generate_rivers(gh, gwl, gres, gen.noise_seed, gh_min, ring_real)
	if real_paths.is_empty():
		_fail("real world produced no river paths")
		return
	if not _check_descent(real_paths, gh, gwl, "real"):
		return
	var longest := 0
	for p in real_paths:
		var path: PackedInt32Array = p
		longest = maxi(longest, path.size())
		for c in path:
			if ring_real.call(c):
				_fail("real path touches the apron ring at cell %d" % c)
				return
		if not _path_terminates_validly(path, gh, gwl, gres, ring_real, DEF_MAX_LENGTH):
			_fail("real path ended invalidly at cell %d" % path[path.size() - 1])
			return
	var real_again: Array = ribbons_script.generate_rivers(gh, gwl, gres, gen.noise_seed, gh_min, ring_real)
	if real_again != real_paths:
		_fail("real-world generation is not deterministic for the same seed")
		return
	print("REAL ok: paths=", real_paths.size(), " longest=", longest, " h_min=", gh_min)
	print("CONE ok: paths=", paths.size(), " blocked-ring paths=", blocked_paths.size())

	_pass()

## Strict descent + never-in-water + valid start, for every path.
func _check_descent(paths: Array, heights: PackedFloat32Array, water_level: float, label: String) -> bool:
	for pi in paths.size():
		var path: PackedInt32Array = paths[pi]
		if path.is_empty():
			_fail("%s: empty path %d" % [label, pi])
			return false
		if heights[path[0]] < water_level:
			_fail("%s: path %d starts underwater" % [label, pi])
			return false
		for k in range(1, path.size()):
			if heights[path[k]] >= heights[path[k - 1]]:
				_fail("%s: path %d ascends or stalls at step %d" % [label, pi, k])
				return false
			if heights[path[k]] < water_level:
				_fail("%s: path %d enters water at step %d" % [label, pi, k])
				return false
	return true

## A path ends validly at: max_length, the world border, or a cell with no
## valid next step (shore: all lower neighbours underwater; sink: none lower;
## blocked: all lower neighbours excluded).
func _path_terminates_validly(path: PackedInt32Array, heights: PackedFloat32Array, water_level: float, res: int, is_blocked: Callable, max_length: int) -> bool:
	if path.size() >= max_length:
		return true
	var last: int = path[path.size() - 1]
	var ix := int(last % res)
	var iz := int(last / float(res))
	if ix == 0 or iz == 0 or ix == res - 1 or iz == res - 1:
		return true
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			if dx == 0 and dz == 0:
				continue
			var nx := ix + dx
			var nz := iz + dz
			if nx < 0 or nz < 0 or nx >= res or nz >= res:
				continue
			var n := nz * res + nx
			if is_blocked.call(n):
				continue
			if heights[n] < heights[last] and heights[n] >= water_level:
				return false # a valid step existed — the path ended early
	return true

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("river validation PASSED")
	quit(0)