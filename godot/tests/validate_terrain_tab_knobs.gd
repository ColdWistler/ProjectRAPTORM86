extends SceneTree
## Validates the §8 Terrain tab knobs end-to-end in GDScript (headless).
## Covers: erosion_strength (0 = no erosion, 1 = default, 2 = stronger),
## river_density (0 = no rivers, >1 = denser), water_level/world_size plumbing,
## prop_density and airport_site_count (visual-only extra sites, deterministic).

const GenScript := preload("res://scripts/terrain/terrain_generator.gd")
const HydroScript := preload("res://scripts/terrain/hydrology.gd")
const PropsScript := preload("res://scripts/terrain/world_props.gd")

var _failures: int = 0

func _initialize():
	call_deferred("_run")

func _run():
	_test_erosion_strength()
	_test_river_density_and_water_level()
	_test_prop_density_and_airport_sites()
	await _test_main_menu_terrain_settings()
	if _failures == 0:
		print("validate_terrain_tab_knobs: PASS")
	else:
		print("validate_terrain_tab_knobs: FAIL (%d failures)" % _failures)
	quit(_failures)

func _check(cond: bool, msg: String) -> void:
	if cond:
		print("  [PASS] %s" % msg)
	else:
		print("  [FAIL] %s" % msg)
		_failures += 1

func _make_gen(strength: float, rivers: float, water: float = 0.0, size: float = 40000.0):
	var gen = GenScript.new()
	gen.noise_seed = 1337
	gen.pipeline_grid_res = 64
	gen.chunk_size = 256.0
	gen.resolution = 17
	gen.view_chunks = 1
	gen.world_size = size
	gen.water_level = water
	gen.erosion_strength = strength
	gen.river_density = rivers
	root.add_child(gen)
	gen._build_pipeline()
	return gen

func _sum_abs_diff(a: PackedFloat32Array, b: PackedFloat32Array) -> float:
	if a.size() != b.size():
		return INF
	var total := 0.0
	for i in a.size():
		total += absf(a[i] - b[i])
	return total

func _count_river_cells(gen) -> int:
	var res := int(gen.pipeline_grid_res)
	var heights: PackedFloat32Array = gen._pipeline_eroded
	var water: PackedFloat32Array = gen._pipeline_water
	var n := 0
	for i in heights.size():
		# River cells carry thin water on dry ground above the water table.
		if heights[i] >= gen.water_level and water[i] > 0.0001:
			n += 1
	return n

func _test_erosion_strength() -> void:
	print("[test] erosion strength")
	var none = _make_gen(0.0, 1.0)
	var base = _make_gen(1.0, 1.0)
	var strong = _make_gen(2.0, 1.0)
	_check(_sum_abs_diff(none._pipeline_eroded, none._pipeline_base) < 0.0001,
		"strength 0 leaves the height grid uneroded")
	var d1 := _sum_abs_diff(base._pipeline_eroded, base._pipeline_base)
	_check(d1 > 1.0, "strength 1 erodes the grid (diff=%.1f)" % d1)
	var d2 := _sum_abs_diff(strong._pipeline_eroded, strong._pipeline_base)
	_check(d2 > d1, "strength 2 erodes more than 1 (%.1f > %.1f)" % [d2, d1])
	none.queue_free()
	base.queue_free()
	strong.queue_free()

func _test_river_density_and_water_level() -> void:
	print("[test] river density + water level")
	var empty = _make_gen(1.0, 0.0)
	var base = _make_gen(1.0, 1.0)
	var dense = _make_gen(1.0, 2.0)
	_check(is_inf(float(empty._ribbon_threshold)), "density 0 disables rivers")
	var r1 := _count_river_cells(base)
	var r2 := _count_river_cells(dense)
	_check(r1 > 0 and r2 > r1, "density 2 has more river cells than 1 (%d > %d)" % [r2, r1])
	_check(float(dense._ribbon_threshold) < float(base._ribbon_threshold),
		"density 2 lowers the accumulation threshold")
	# Same eroded grid, higher water level => more standing water.
	var rng := RandomNumberGenerator.new()
	rng.seed = 1337
	var res := int(base.pipeline_grid_res)
	var spacing := float(base.world_size) / float(res - 1)
	var hydro_lo := HydroScript.process(base._pipeline_eroded, base._pipeline_filled, res, spacing, -20.0, rng, 1.0)
	var hydro_hi := HydroScript.process(base._pipeline_eroded, base._pipeline_filled, res, spacing, 20.0, rng, 1.0)
	var wet := func(depth: PackedFloat32Array) -> int:
		var n := 0
		for v in depth:
			if v > 0.0001:
				n += 1
		return n
	_check(int(wet.call(hydro_hi["water_depth"])) > int(wet.call(hydro_lo["water_depth"])),
		"higher water level wets more cells")
	empty.queue_free()
	base.queue_free()
	dense.queue_free()

func _test_prop_density_and_airport_sites() -> void:
	print("[test] prop density + airport site count")
	var gen = _make_gen(1.0, 1.0)
	await process_frame

	var props = PropsScript.new()
	props.world_size = float(gen.world_size)
	props.water_level = float(gen.water_level)
	props.seed = int(gen.noise_seed)
	props.building_count = 18
	props.prop_density = 0.0
	props.airport_site_count = 1
	props.sample_height_fn = Callable(gen, "sample_height")
	props.is_land_fn = Callable(gen, "is_land")
	root.add_child(props)
	props.rebuild()
	var zero := 0
	for p in props.get_placed():
		if str(p["name"]).begins_with("building_"):
			zero += 1
	_check(zero == 0, "prop density 0 places no buildings")
	props.prop_density = 2.0
	props.rebuild()
	var double := 0
	for p in props.get_placed():
		if str(p["name"]).begins_with("building_"):
			double += 1
	_check(double > zero and double >= 30, "prop density 2 scales building count (%d)" % double)

	props.prop_density = 1.0
	props.airport_site_count = 3
	props.rebuild()
	var sites := {}
	for p in props.get_placed():
		var name := str(p["name"])
		sites[name] = int(sites.get(name, 0)) + 1
	_check(int(sites.get("airport_runway_marker", 0)) == 27,
		"3 airport sites place 3 marker clusters (%d)" % int(sites.get("airport_runway_marker", 0)))
	_check(int(sites.get("airport_hangar", 0)) == 3 and int(sites.get("airport_tower", 0)) == 3,
		"3 airport sites place 3 hangars + 3 towers")
	var first := props.get_placed().duplicate()
	props.rebuild()
	var same := first.size() == props.get_placed().size()
	for i in range(first.size()):
		if same and (first[i]["name"] != props.get_placed()[i]["name"]
			or (first[i]["position"] as Vector3).distance_to(props.get_placed()[i]["position"] as Vector3) > 0.001):
			same = false
	_check(same, "extra airport sites are deterministic")
	props.queue_free()
	gen.queue_free()

func _test_main_menu_terrain_settings() -> void:
	print("[test] main menu Terrain tab settings")
	var scene := load("res://scenes/main_menu.tscn")
	var menu = scene.instantiate()
	root.add_child(menu)
	await process_frame
	var settings: Dictionary = menu._terrain_settings
	var expected := {
		"world_size": 40000.0,
		"water_level": 0.0,
		"erosion_strength": 1.0,
		"river_density": 1.0,
		"vegetation_enabled": true,
		"vegetation_density": 1.0,
		"prop_density": 1.0,
		"airport_site_count": 1,
	}
	var ok := true
	for key in expected:
		if not settings.has(key) or settings[key] != expected[key]:
			ok = false
	_check(ok, "new §8 knob defaults present in main_menu")
	_check(float(menu._sanitize_terrain_setting("world_size", 999999.0)) <= 64000.0,
		"world_size sanitized to 16-64 km")
	_check(float(menu._sanitize_terrain_setting("water_level", 50.0)) <= 4.0,
		"water_level clamped below apron elevation")
	_check(int(menu._sanitize_terrain_setting("airport_site_count", 99)) == 4,
		"airport_site_count sanitized to 1-4")
	_check(menu._terrain_preview_gen != null and menu._terrain_preview_gen.erosion_strength == 1.0,
		"live preview generator wired with new knobs")
	menu._switch_page("Terrain")
	await process_frame
	var cam: Camera3D = menu._terrain_viewport_cam
	var overview = menu.get("_terrain_preview_overview")
	_check(overview != null and overview.mesh != null, "full-world overview mesh exists")
	if overview != null and overview.mesh != null:
		var aabb: AABB = overview.mesh.get_aabb()
		var world_size: float = float(menu._terrain_settings["world_size"])
		_check(aabb.size.x >= world_size * 0.99 and aabb.size.z >= world_size * 0.99,
			"overview covers full world (%.0f x %.0f m)" % [aabb.size.x, aabb.size.z])
	_check(cam.projection == Camera3D.PROJECTION_ORTHOGONAL
		and cam.size >= float(menu._terrain_settings["world_size"])
		and -cam.global_transform.basis.z.y < -0.95,
		"top-down orthographic camera frames the whole landmass")
	# Changing world size must resize both the overview mesh and the camera.
	menu._set_terrain_setting("world_size", 16000.0)
	menu._terrain_preview_gen._build_pipeline()
	menu._refresh_terrain_preview_overview()
	var aabb2: AABB = menu._terrain_preview_overview.mesh.get_aabb()
	_check(aabb2.size.x >= 15800.0 and cam.size >= 16000.0,
		"overview + camera follow world_size (%.0f m, cam %.0f)" % [aabb2.size.x, cam.size])
	menu.queue_free()
