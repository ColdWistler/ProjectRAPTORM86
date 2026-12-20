extends SceneTree
## Headless validation for the water surface (Plan 2 Task 3). Kept separate from
## validate_terrain.gd (which covers the TerrainGenerator) — the water surface is
## an independent node. Visual correctness (water reads as water, no z-fighting)
## is the user smoke-test; this checks structure: node exists, sits at
## water_level, has a mesh with the water shader assigned.

const WATER_PATH := "res://scripts/terrain/water_surface.gd"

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
	_pass()

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("water validation PASSED")
	quit(0)
