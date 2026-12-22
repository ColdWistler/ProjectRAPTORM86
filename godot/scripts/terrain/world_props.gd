class_name WorldProps
extends Node3D
## Deterministic prop placement for the finite world (v0.5.0 §5).
## Places the origin airport (runway markers + hangar + tower + windsock) and a
## handful of buildings on gentle, dry land. Visual-only in this step; collision
## primitives are emitted via the manifest sidecars for the §6 Rust path.
##
## Props are placed once per seed/config and never streamed. Fully offline and
## seed-deterministic (no global RNG; hash/seeded RNG only).

const VegScript := preload("res://scripts/terrain/vegetation.gd")

## World/terrain config (mirrors TerrainGenerator).
var world_size := 40000.0
var water_level := 0.0
var seed := 1337
var building_count := 18
var prop_density := 1.0
## Callables into TerrainGenerator (set by flight_sim).
var sample_height_fn: Callable
var is_land_fn: Callable

## Placed prop records: {name, path, position(Vector3), yaw(float), manifest(Dictionary)}
var placed: Array = []
var _nodes: Array[Node3D] = []


func clear_props() -> void:
	for n in _nodes:
		if is_instance_valid(n):
			n.queue_free()
	_nodes.clear()
	placed.clear()


func rebuild() -> void:
	clear_props()
	if not sample_height_fn.is_valid():
		return
	_place_airport_origin()
	_place_buildings()


func _place_airport_origin() -> void:
	# Origin airport sits on the already-flattened apron (runway_zone in
	# TerrainGenerator). Place assets around the runway centreline (z axis).
	var cy := _ground_y(0.0, 0.0)
	# Runway threshold markers along the centreline (visual; runway is the flat apron).
	for i in range(-4, 5):
		_spawn_prop("airport_runway_marker", "res://assets/props/airport_runway_marker.glb",
			Vector3(0.0, cy, float(i) * 120.0), 0.0)
	# Hangar/tower/windsock off to the side, clear of the runway centre.
	_spawn_prop("airport_hangar", "res://assets/props/airport_hangar.glb",
		Vector3(90.0, _ground_y(90.0, -120.0), -120.0), 0.0)
	_spawn_prop("airport_tower", "res://assets/props/airport_tower.glb",
		Vector3(-80.0, _ground_y(-80.0, -200.0), -200.0), 0.0)
	_spawn_prop("windsock", "res://assets/props/windsock.glb",
		Vector3(60.0, _ground_y(60.0, 40.0), 40.0), 0.0)


func _place_buildings() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = int(seed) ^ 0xB01D
	var target := int(round(float(building_count) * clampf(prop_density, 0.0, 3.0)))
	var tries := 0
	var placed_n := 0
	var kinds := [
		["building_house", "res://assets/props/building_house.glb"],
		["building_warehouse", "res://assets/props/building_warehouse.glb"],
	]
	# Keep clear of the origin runway/apron and world edge.
	var runway_half := Vector2(900.0, 320.0) # clear zone (bigger than visual markers)
	var limit := world_size * 0.5 - 800.0
	while placed_n < target and tries < target * 40:
		tries += 1
		var x := rng.randf_range(-limit, limit)
		var z := rng.randf_range(-limit, limit)
		# Clear of runway/apron.
		if absf(x) < runway_half.x and absf(z) < runway_half.y:
			continue
		if not _is_buildable(x, z):
			continue
		var kind = kinds[rng.randi() % kinds.size()]
		var yaw := rng.randf() * TAU
		_spawn_prop(kind[0], kind[1], Vector3(x, _ground_y(x, z), z), yaw)
		placed_n += 1


func _is_buildable(x: float, z: float) -> bool:
	# On land, above water, not steep, not submerged.
	if is_land_fn.is_valid() and not bool(is_land_fn.call(x, z)):
		return false
	var y := float(sample_height_fn.call(x, z))
	if y <= water_level + 2.0:
		return false
	# Gentle slope check (sample 4-neighbour).
	var step := 6.0
	var dx := absf(float(sample_height_fn.call(x + step, z)) - float(sample_height_fn.call(x - step, z)))
	var dz := absf(float(sample_height_fn.call(x, z + step)) - float(sample_height_fn.call(x, z - step)))
	var slope := (dx + dz) / (4.0 * step)
	return slope < 0.18


func _ground_y(x: float, z: float) -> float:
	return float(sample_height_fn.call(x, z))


func _spawn_prop(name: String, path: String, pos: Vector3, yaw: float) -> void:
	if not ResourceLoader.exists(path):
		return
	var scene := load(path)
	if scene == null or not (scene is PackedScene):
		return
	var inst: Node3D = (scene as PackedScene).instantiate()
	inst.name = "%s_%d" % [name, _nodes.size()]
	inst.position = pos
	inst.rotation = Vector3(0.0, yaw, 0.0)
	add_child(inst)
	_nodes.append(inst)
	placed.append({
		"name": name,
		"path": path,
		"position": pos,
		"yaw": yaw,
		"manifest": _load_manifest(path),
	})


func _load_manifest(glb_path: String) -> Dictionary:
	var mpath := glb_path.replace(".glb", ".collide.json")
	# manifests live alongside glbs in assets/props (res://). At runtime we can
	# read via FileAccess when exported, but in editor/headless res:// paths work.
	var fpath := mpath
	if not FileAccess.file_exists(fpath):
		return {}
	var f := FileAccess.open(fpath, FileAccess.READ)
	if f == null:
		return {}
	var txt := f.get_as_text()
	f.close()
	var parsed = JSON.parse_string(txt)
	if typeof(parsed) == TYPE_DICTIONARY:
		return parsed
	return {}


func get_placed() -> Array:
	return placed
