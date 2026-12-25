class_name WaterSurface
extends Node3D
## A large horizontal water plane at `water_level` with the pixelated water
## shader (Plan 2 Task 3). Ocean/lakes show where terrain is below water_level;
## land above water_level occludes the plane via depth test. Sized ~3x
## world_size so water reaches past the world edge toward the horizon.
##
## Uses a PlaneMesh (horizontal, +Y). The water shader derives its own UVs from
## world position, so mesh UVs are irrelevant. Foam / river ribbons are Plan 3.
##
## Ownership: TerrainGenerator spawns and syncs this node (see _ensure_water /
## _sync_water), so the Terrain-tab preview and the flight world get identical
## water through one code path. Nobody else instantiates it directly.

@export var world_size := 40000.0
@export var water_level := 0.0

const SHADER_PATH := "res://shaders/water_pixel.gdshader"

var _mesh: MeshInstance3D = null

func _ready() -> void:
	_build()

## Set the world extent + water level, then rebuild. TerrainGenerator calls
## this (via _sync_water) whenever world_size/water_level change, so the water
## always matches the generated world.
func set_water_params(p_world_size: float, p_water_level: float) -> void:
	world_size = p_world_size
	water_level = p_water_level
	_build()

func _build() -> void:
	if _mesh == null:
		_mesh = MeshInstance3D.new()
		_mesh.name = "WaterMesh"
		add_child(_mesh)
	var plane := PlaneMesh.new()
	plane.size = Vector2(world_size * 3.0, world_size * 3.0)
	_mesh.mesh = plane
	position = Vector3(0.0, water_level, 0.0)
	var mat := ShaderMaterial.new()
	var shader: Shader = load(SHADER_PATH)
	if shader != null:
		mat.shader = shader
	else:
		# Loud, not silent: a broken water shader should be visible in the
		# console (the terrain splat material has an explicit fallback; water
		# keeps the unshaded surface so the waterline is still diagnosable).
		push_warning("WaterSurface: water shader failed to load at %s — rendering unshaded" % SHADER_PATH)
	_mesh.material_override = mat