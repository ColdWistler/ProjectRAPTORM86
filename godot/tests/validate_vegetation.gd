extends SceneTree
## Validates biome-driven vegetation (v0.5.0 §4): classify rules, exclusions,
## density, determinism, per-chunk scatter/instancing, and culling/cleanup.
##
## Headless-safe: no rendering required (MultiMesh node counts + transforms).
## Exits 0 on pass, 1 on any failure.

const GenScript := preload("res://scripts/terrain/terrain_generator.gd")
const VEG_PATH := "res://scripts/terrain/vegetation.gd"

var _failures: int = 0
var VegScript = null


func _check(cond: bool, msg: String) -> void:
	if cond:
		print("  [PASS] %s" % msg)
	else:
		print("  [FAIL] %s" % msg)
		_failures += 1


func _initialize() -> void:
	call_deferred("_run")


func _run() -> void:
	print("=== validate_vegetation ===")

	if not ResourceLoader.exists(VEG_PATH):
		_check(false, "TerrainVegetation script exists at %s" % VEG_PATH)
		_summary(); return
	VegScript = load(VEG_PATH)

	# --- Task 2: classify rules / exclusions / determinism / density / generator fn ---
	print("-- biome classify --")
	_check(VegScript.has_method("classify"), "TerrainVegetation.classify exists")
	if not VegScript.has_method("classify"):
		_summary(); return

	var wl := 26.0
	# Exclusions: below water, above snow line, too steep.
	_check(int(VegScript.call("classify", wl - 1.0, 0.8, 0.1, wl, 1.0)) == -1,
		"below water_level => no vegetation")
	_check(int(VegScript.call("classify", VegScript.SNOW_LINE + 10.0, 0.8, 0.1, wl, 1.0)) == -1,
		"above SNOW_LINE => no vegetation")
	_check(int(VegScript.call("classify", 200.0, 0.8, float(VegScript.SLOPE_MAX) + 0.5, wl, 1.0)) == -1,
		"steep slope => no vegetation")

	# Biome mapping (mid density, well inside bands).
	var cold_conifer: int = int(VegScript.call("classify", float(VegScript.COLD_LINE) + 80.0, 0.6, 0.1, wl, 1.0))
	_check(cold_conifer == int(VegScript.VARIANT_CONIFER),
		"cold/high moist => CONIFER (got %d)" % cold_conifer)
	# (80,0.6,0.02) is a deterministic-pass cell for BROADLEAF at density=1.0.
	var temperate: int = int(VegScript.call("classify", 80.0, 0.6, 0.02, wl, 1.0))
	_check(temperate == int(VegScript.VARIANT_BROADLEAF),
		"temperate lowland moist => BROADLEAF (got %d)" % temperate)
	var arid: int = int(VegScript.call("classify", 120.0, 0.1, 0.05, wl, 1.0))
	_check(arid == int(VegScript.VARIANT_SHRUB) or arid == int(VegScript.VARIANT_ROCK) or arid == -1,
		"arid lowland => SHRUB/ROCK/sparse (got %d)" % arid)

	# Determinism.
	var a: int = int(VegScript.call("classify", 180.0, 0.6, 0.1, wl, 1.0))
	var b: int = int(VegScript.call("classify", 180.0, 0.6, 0.1, wl, 1.0))
	_check(a == b, "classify is deterministic (same inputs -> same result)")

	# Density monotone: higher density never yields LESS vegetation over a sample.
	var sparse := _count_veg(180.0, 0.6, 0.1, wl, 0.1)
	var dense := _count_veg(180.0, 0.6, 0.1, wl, 2.0)
	_check(dense >= sparse,
		"density monotone: dense(%d) >= sparse(%d)" % [dense, sparse])

	# Generator integration.
	print("-- generator vegetation_fn --")
	var gen = GenScript.new()
	gen.noise_seed = 1337
	gen.chunk_size = 256.0
	gen.resolution = 33
	gen.vegetation_enabled = true
	gen.vegetation_density = 1.0
	root.add_child(gen)
	# Force pipeline build so sample_height/vegetation_fn have data.
	gen._build_pipeline()
	await process_frame

	_check(gen.has_method("vegetation_fn"), "TerrainGenerator.vegetation_fn exists")
	if gen.has_method("vegetation_fn"):
		var v1: int = int(gen.call("vegetation_fn", 200.0, -150.0))
		var v2: int = int(gen.call("vegetation_fn", 200.0, -150.0))
		_check(v1 == v2, "vegetation_fn deterministic for fixed seed/pos")
		gen.vegetation_enabled = false
		var v_off: int = int(gen.call("vegetation_fn", 200.0, -150.0))
		_check(v_off == -1, "vegetation_enabled=false => vegetation_fn returns -1")
		gen.vegetation_enabled = true

	# --- Task 3: per-chunk scatter / MultiMesh / exclusions / determinism / cleanup ---
	print("-- chunk scatter & MultiMesh --")
	_check(_chunk_has_veg_fields(), "TerrainChunk exposes vegetation fields")
	if _chunk_has_veg_fields():
		var best_cell := _find_vegetated_cell(gen)
		var moist_count := _count_chunk_at(gen, best_cell, 1.0)
		var sparse_count := _count_chunk_at(gen, best_cell, 0.15)
		_check(moist_count > 0, "vegetated chunk has instances (%d)" % moist_count)
		_check(moist_count >= sparse_count,
			"density scales: full(%d) >= sparse(%d)" % [moist_count, sparse_count])

		# Biome contrast (Review Focus #3): find a denser and a sparser real chunk
		# by scanning candidate world cells (deterministic; uses real moisture/biome).
		var best_n := -1
		var worst_n := 999999
		for cell_x in [-2, -1, 0, 1, 2, 4]:
			for cell_y in [-2, -1, 0, 1, 2, 4]:
				var n := _count_chunk_at(gen, Vector2(cell_x * 256.0, cell_y * 256.0), 1.0)
				if n > best_n:
					best_n = n
				if n < worst_n:
					worst_n = n
		_check(best_n > worst_n,
			"biome contrast across chunks: densest(%d) > sparsest(%d)" % [best_n, worst_n])

		# Exclusions on placed instances: none below water / above snow / on steep slope.
		var violations := _exclusion_violations(gen)
		_check(violations == 0, "no placed instance violates water/snow/slope exclusions (%d bad)" % violations)

		# Determinism: same chunk rebuilt -> identical transforms.
		var det_ok := _determinism_ok(gen)
		_check(det_ok, "same chunk rebuilt => identical MultiMesh transforms")

		# Cleanup: _clear frees Veg_* nodes.
		var cleared := _clear_frees_veg(gen)
		_check(cleared, "_clear() frees Veg_* nodes")

		# Build-time canary.
		var t0 := Time.get_ticks_msec()
		var _c := _count_real_chunk(gen, 1.0)
		var dt := Time.get_ticks_msec() - t0
		print("  [INFO] veg scatter+build canary: %d ms (one chunk)" % dt)
		_check(dt < 2000, "veg build canary < 2000 ms (%d ms)" % dt)

	gen.queue_free()
	await process_frame
	_summary()


func _count_veg(height: float, moisture: float, slope: float, wl: float, density: float) -> int:
	# Probe a grid of "cells" by jittering moisture slightly to exercise the
	# density gate deterministically (classify is pure).
	var n := 0
	for i in range(64):
		var m: float = clampf(moisture + float(i) * 0.0001, 0.0, 1.0)
		if int(VegScript.call("classify", height, m, slope, wl, density)) != -1:
			n += 1
	return n


func _chunk_has_veg_fields() -> bool:
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var c = ChunkScript.new()
	var ok: bool = ("vegetation_fn" in c) and ("vegetation_seed" in c)
	c.free()
	return ok


func _count_chunk_at(gen, world_cell: Vector2, density: float) -> int:
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var chunk = ChunkScript.new()
	chunk.chunk_size = 256.0
	chunk.resolution = 33
	chunk.lod = 0
	chunk.collision_enabled = false
	chunk.world_cell = world_cell
	chunk.sample_fn = Callable(gen, "sample_height")
	chunk.colour_fn = Callable(gen, "sample_colour")
	chunk.vegetation_seed = 1337
	chunk.vegetation_density = density
	var prev: float = float(gen.vegetation_density)
	gen.vegetation_density = density
	chunk.vegetation_fn = Callable(gen, "vegetation_fn")
	if "vegetation_meshes" in chunk:
		chunk.vegetation_meshes = gen.call("get_vegetation_meshes")
	root.add_child(chunk)
	chunk.build()
	var n := _count_multimesh_instances(chunk)
	chunk._clear()
	chunk.free()
	gen.vegetation_density = prev
	return n


func _find_vegetated_cell(gen) -> Vector2:
	var best_cell := Vector2(2.0 * 256.0, 2.0 * 256.0)
	var best := -1
	for cx in [2, 4, -2, -4, 6, -6, 1, -1, 0, 8, -8]:
		for cy in [2, 4, -2, -4, 6, -6, 1, -1, 0, 8, -8]:
			var cand := Vector2(cx * 256.0, cy * 256.0)
			var n := _count_chunk_at(gen, cand, 1.0)
			if n > best:
				best = n
				best_cell = cand
			if best > 40:
				return best_cell
	return best_cell


func _count_real_chunk(gen, density: float) -> int:
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var chunk = ChunkScript.new()
	chunk.chunk_size = 256.0
	chunk.resolution = 33
	chunk.lod = 0
	chunk.collision_enabled = false
	chunk.world_cell = Vector2.ZERO
	chunk.sample_fn = Callable(gen, "sample_height")
	chunk.colour_fn = Callable(gen, "sample_colour")
	chunk.vegetation_seed = 1337
	chunk.vegetation_density = density
	# Wrap vegetation_fn to apply density through the generator's classify path:
	# call generator.vegetation_fn is density-aware (reads vegetation_density),
	# so temporarily set it.
	var prev: float = float(gen.vegetation_density)
	gen.vegetation_density = density
	chunk.vegetation_fn = Callable(gen, "vegetation_fn")
	if "vegetation_meshes" in chunk:
		chunk.vegetation_meshes = gen.call("get_vegetation_meshes")
	root.add_child(chunk)
	chunk.build()
	var n := _count_multimesh_instances(chunk)
	chunk._clear()
	chunk.free()
	gen.vegetation_density = prev
	return n


func _count_multimesh_instances(node: Node) -> int:
	var total := 0
	for child in node.get_children():
		if child is MultiMeshInstance3D and str(child.name).begins_with("Veg_"):
			var mm: MultiMesh = child.multimesh
			if mm != null:
				total += mm.instance_count
	return total


func _exclusion_violations(gen) -> int:
	# Scan a built chunk's Veg_* instance transforms against the rules.
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var chunk = ChunkScript.new()
	chunk.chunk_size = 256.0
	chunk.resolution = 33
	chunk.lod = 0
	chunk.collision_enabled = false
	chunk.world_cell = Vector2.ZERO
	chunk.sample_fn = Callable(gen, "sample_height")
	chunk.colour_fn = Callable(gen, "sample_colour")
	chunk.vegetation_seed = 1337
	chunk.vegetation_density = 1.0
	chunk.vegetation_fn = Callable(gen, "vegetation_fn")
	if "vegetation_meshes" in chunk:
		chunk.vegetation_meshes = gen.call("get_vegetation_meshes")
	root.add_child(chunk)
	chunk.build()
	var bad := 0
	for child in chunk.get_children():
		if child is MultiMeshInstance3D and str(child.name).begins_with("Veg_"):
			var mm: MultiMesh = child.multimesh
			if mm == null:
				continue
			for i in range(mm.instance_count):
				var t: Transform3D = mm.get_instance_transform(i)
				var wx: float = chunk.global_position.x + t.origin.x
				var wz: float = chunk.global_position.z + t.origin.z
				var h: float = gen.sample_height(wx, wz)
				var wl: float = float(gen.water_level)
				var step := 4.0
				var dx: float = gen.sample_height(wx + step, wz) - gen.sample_height(wx - step, wz)
				var dz: float = gen.sample_height(wx, wz + step) - gen.sample_height(wx, wz - step)
				var slope: float = sqrt(dx * dx + dz * dz) / (2.0 * step)
				if h < wl or h > float(VegScript.SNOW_LINE) or slope > float(VegScript.SLOPE_MAX):
					bad += 1
	chunk._clear()
	chunk.free()
	return bad


func _determinism_ok(gen) -> bool:
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var t1 := _snapshot_transforms(_build_chunk(ChunkScript, gen))
	var t2 := _snapshot_transforms(_build_chunk(ChunkScript, gen))
	if t1.size() != t2.size():
		return false
	for k in t1.keys():
		if not t2.has(k):
			return false
		if t1[k] != t2[k]:
			return false
	return true


func _build_chunk(ChunkScript, gen):
	# Pick a cell that actually yields vegetation (origin may be apron/beach).
	var cell := Vector2.ZERO
	var best := -1
	for cx in [2, 4, -2, -4, 6, -6, 1, -1, 0]:
		for cy in [2, 4, -2, -4, 6, -6, 1, -1, 0]:
			var cand := Vector2(cx * 256.0, cy * 256.0)
			var n := _count_chunk_at(gen, cand, 1.0)
			if n > best:
				best = n
				cell = cand
			if best > 20:
				break
		if best > 20:
			break
	var chunk = ChunkScript.new()
	chunk.chunk_size = 256.0
	chunk.resolution = 33
	chunk.lod = 0
	chunk.collision_enabled = false
	chunk.world_cell = cell
	chunk.sample_fn = Callable(gen, "sample_height")
	chunk.colour_fn = Callable(gen, "sample_colour")
	chunk.vegetation_seed = 4242
	chunk.vegetation_density = 1.0
	chunk.vegetation_fn = Callable(gen, "vegetation_fn")
	if "vegetation_meshes" in chunk:
		chunk.vegetation_meshes = gen.call("get_vegetation_meshes")
	root.add_child(chunk)
	chunk.build()
	return chunk


func _snapshot_transforms(chunk) -> Dictionary:
	var out := {}
	for child in chunk.get_children():
		if child is MultiMeshInstance3D and str(child.name).begins_with("Veg_"):
			var mm: MultiMesh = child.multimesh
			var arr := []
			if mm != null:
				for i in range(mm.instance_count):
					arr.append(mm.get_instance_transform(i))
			out[str(child.name)] = arr
	chunk._clear()
	chunk.free()
	return out


func _clear_frees_veg(gen) -> bool:
	var ChunkScript := load("res://scripts/terrain/terrain_chunk.gd")
	var chunk = _build_chunk(ChunkScript, gen)
	var before := 0
	for child in chunk.get_children():
		if child is MultiMeshInstance3D and str(child.name).begins_with("Veg_"):
			before += 1
	chunk._clear()
	var after := 0
	for child in chunk.get_children():
		if child is MultiMeshInstance3D and str(child.name).begins_with("Veg_") and not child.is_queued_for_deletion():
			after += 1
	chunk.free()
	return before > 0 and after == 0


func _summary() -> void:
	if _failures == 0:
		print("validate_vegetation: PASS")
		quit(0)
	else:
		print("validate_vegetation: FAIL (%d failures)" % _failures)
		quit(1)
