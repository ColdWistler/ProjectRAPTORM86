extends SceneTree
## Headless validation for the water surface (Plan 2 Task 3). Kept separate from
## validate_terrain.gd (which covers the TerrainGenerator) — the water surface is
## an independent node. Visual correctness (water reads as water, no z-fighting)
## is the user smoke-test; this checks structure: node exists, sits at
## water_level, has a mesh with the water shader assigned.

const WATER_PATH := "res://scripts/terrain/water_surface.gd"
const TerrainGeneratorScript := preload("res://scripts/terrain/terrain_generator.gd")

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Clean-red guard: fail fast if the water surface isn't implemented yet.
	var water_script = load(WATER_PATH)
	if water_script == null:
		_fail("water_surface.gd not implemented (load returned null)")
		return
	var water = water_script.new()
	root.add_child(water)
	water.set_water_params(40000.0, 3.0)
	# Sits at the water level.
	if not is_equal_approx(water.position.y, 3.0):
		_fail("water surface not at water_level (y=%f)" % water.position.y)
		return
	# Has a mesh instance with a mesh + the water shader assigned.
	var mesh: MeshInstance3D = water.get_node_or_null("WaterMesh")
	if mesh == null or mesh.mesh == null:
		_fail("water mesh missing")
		return
	var mat := mesh.material_override as ShaderMaterial
	if mat == null or mat.shader == null:
		_fail("water shader not assigned to the water mesh")
		return
	# Spans the world (~3x world_size). PlaneMesh size is world_size*3 per side.
	var pm := mesh.mesh as PlaneMesh
	if pm == null or pm.size.x < 40000.0 * 3.0 - 1.0:
		_fail("water plane does not span the world")
		return
	water.free()

	# --- Physics water-grid push (physical-water Task 3) ---
	# The generator's moving-local physics grid must carry water depths alongside
	# heights — apron-dry, water-body-wet, deterministic — so the Rust integrator
	# can floor the aircraft on the water surface (the "invisible seafloor" fix).
	var gen = TerrainGeneratorScript.new()
	root.add_child(gen)
	gen._ready()
	gen._build_pipeline()
	if gen.get("_grid_water") == null:
		_fail("_grid_water not implemented (physical-water Task 3)")
		return
	gen.physics_grid_enabled = true
	var tgt := Node3D.new()
	root.add_child(tgt)
	gen.target = tgt # at the origin → the moving-local grid centres on the apron
	var cap := {}
	gen.physics_grid_callback = func(n0: float, e0: float, sp: float, nx: int, nz: int, _h: PackedFloat64Array, depths: PackedFloat64Array) -> void:
		cap["north0"] = n0
		cap["east0"] = e0
		cap["spacing"] = sp
		cap["nx"] = nx
		cap["depths"] = depths
		cap["done"] = true
	# Push until the moving-local grid delivers (budgeted 2048 cells/call).
	for _k in 80:
		gen._update_physics_grid()
		if cap.get("done", false):
			break
	if not cap.get("done", false):
		_fail("physics grid never delivered")
		return
	var depths: PackedFloat64Array = cap["depths"]
	var n0: float = cap["north0"]
	var e0: float = cap["east0"]
	var sp: float = cap["spacing"]
	var nx: int = cap["nx"]
	# (a) Alignment: one depth per height cell.
	if depths.size() != gen._grid_heights.size():
		_fail("depth count %d != height count %d" % [depths.size(), gen._grid_heights.size()])
		return
	# (b) Fill correctness: the pushed grid is a pure water_depth(x, z) copy
	# (pins the coordinate/order alignment). The apron CENTRE (origin) is the dry
	# pin — the causeway dams the river there. Apron EDGES over deep water
	# legitimately stay wet (the lift is partial), so "every apron cell dry"
	# would be wrong; the centre is the invariant.
	for i in range(0, depths.size(), 41):
		var wx := n0 + (i % nx) * sp
		var wz := e0 + int(i / nx) * sp
		var expect := gen.water_depth(wx, wz)
		if not is_equal_approx(depths[i], expect):
			_fail("pushed depth %f != water_depth %f at cell %d" % [depths[i], expect, i])
			return
	if gen.water_depth(0.0, 0.0) != 0.0:
		_fail("apron centre not dry: water_depth(0,0)=%f" % gen.water_depth(0.0, 0.0))
		return
	# (c) River + above-sea-level basin are wet in water_depth (the source the
	# grid samples) — the invisible-lake acceptance.
	var gres: int = gen.pipeline_grid_res
	var gws: float = gen.world_size
	var river_wet := false
	for r in gen._river_paths:
		var reach: PackedInt32Array = r
		if reach.is_empty():
			continue
		var rc: int = reach[reach.size() / 2]
		var rw := (float(int(rc % gres)) / float(gres - 1) - 0.5) * gws
		var rz := (float(int(rc / float(gres))) / float(gres - 1) - 0.5) * gws
		if gen.water_depth(rw, rz) > 0.0:
			river_wet = true
			break
	if not river_wet:
		_fail("no river cell is wet in water_depth")
		return
	var filled: PackedFloat32Array = gen._pipeline_filled
	var eroded: PackedFloat32Array = gen._pipeline_eroded
	var wl: float = gen.water_level
	var basin_wet := false
	for i in filled.size():
		if filled[i] >= wl and filled[i] > eroded[i] + 0.5:
			var bx := (float(int(i % gres)) / float(gres - 1) - 0.5) * gws
			var bz := (float(int(i / float(gres))) / float(gres - 1) - 0.5) * gws
			if gen.water_depth(bx, bz) > 0.0:
				basin_wet = true
				break
	if not basin_wet:
		_fail("no above-sea-level basin is wet (invisible-lake acceptance broken?)")
		return
	# (d) Determinism: a second push of the same grid is bit-identical.
	var first_depths := depths.duplicate()
	gen._grid_fill = -1
	gen._grid_has_center = false
	cap["done"] = false
	for _k in 80:
		gen._update_physics_grid()
		if cap.get("done", false):
			break
	if cap["depths"] != first_depths:
		_fail("second push is not bit-identical (non-deterministic)")
		return
	print("WATER-PUSH ok: cells=%d apron-centre-dry river+basin-wet deterministic" % depths.size())
	_pass()

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("water validation PASSED")
	quit(0)
