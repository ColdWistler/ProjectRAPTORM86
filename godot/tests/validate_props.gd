extends SceneTree
## Validates §5 world-prop placement (headless, no Rust/physics).
## Covers: props placed (airport + buildings), deterministic for a seed,
## buildings stay on dry/gentle land and clear of the origin runway, and every
## placed prop has a collision manifest with a box primitive.
const GenScript := preload("res://scripts/terrain/terrain_generator.gd")
const PropsScript := preload("res://scripts/terrain/world_props.gd")

var _failures: int = 0

func _initialize():
	call_deferred("_run")

func _run():
	_test_airport_and_buildings_present()
	_test_deterministic()
	_test_buildings_on_dry_gentle_land_and_clear_of_runway()
	_test_manifests_present()
	if _failures == 0:
		print("validate_props: PASS")
	else:
		print("validate_props: FAIL (%d failures)" % _failures)
	quit(_failures)

func _check(cond: bool, msg: String) -> void:
	if cond:
		print("  [PASS] %s" % msg)
	else:
		print("  [FAIL] %s" % msg)
		_failures += 1

func _make_gen():
	var gen = GenScript.new()
	gen.noise_seed = 1337
	gen.chunk_size = 256.0
	gen.resolution = 17
	gen.view_chunks = 1
	root.add_child(gen)
	gen._build_pipeline()
	return gen

func _place(gen) -> Array:
	var props = PropsScript.new()
	props.world_size = float(gen.world_size)
	props.water_level = float(gen.water_level)
	props.seed = int(gen.noise_seed)
	props.building_count = 18
	props.prop_density = 1.0
	props.sample_height_fn = Callable(gen, "sample_height")
	props.is_land_fn = Callable(gen, "is_land")
	root.add_child(props)
	props.rebuild()
	var arr: Array = []
	for p in props.get_placed():
		arr.append(p)
	# clean up nodes but keep records
	props.queue_free()
	return arr

func _test_airport_and_buildings_present() -> void:
	print("[test] airport + buildings present")
	var gen = _make_gen()
	await process_frame
	var placed := _place(gen)
	var names := {}
	for p in placed:
		names[p["name"]] = int(names.get(p["name"], 0)) + 1
	_check(int(names.get("airport_runway_marker", 0)) >= 5, "runway markers placed (%d)" % int(names.get("airport_runway_marker", 0)))
	_check(int(names.get("airport_hangar", 0)) == 1, "hangar placed")
	_check(int(names.get("airport_tower", 0)) == 1, "control tower placed")
	_check(int(names.get("building_house", 0)) + int(names.get("building_warehouse", 0)) > 0,
		"buildings placed (%d)" % (int(names.get("building_house", 0)) + int(names.get("building_warehouse", 0))))
	gen.queue_free()

func _test_deterministic() -> void:
	print("[test] deterministic placement")
	var gen = _make_gen()
	await process_frame
	var a := _place(gen)
	var b := _place(gen)
	_check(a.size() == b.size() and a.size() > 0, "same count (%d/%d)" % [a.size(), b.size()])
	var same := true
	for i in range(min(a.size(), b.size())):
		var pa: Dictionary = a[i]
		var pb: Dictionary = b[i]
		var d: Vector3 = (pa["position"] as Vector3) - (pb["position"] as Vector3)
		if pa["name"] != pb["name"] or d.length() > 0.001 or absf(float(pa["yaw"]) - float(pb["yaw"])) > 0.001:
			same = false
			break
	_check(same, "positions/names/yaw identical for same seed")
	gen.queue_free()

func _test_buildings_on_dry_gentle_land_and_clear_of_runway() -> void:
	print("[test] buildings on dry gentle land, clear of runway")
	var gen = _make_gen()
	await process_frame
	var placed := _place(gen)
	var ok_land := true
	var ok_clear := true
	var bcount := 0
	for p in placed:
		var name := str(p["name"])
		if not name.begins_with("building_"):
			continue
		bcount += 1
		var pos: Vector3 = p["position"]
		var y := float(gen.sample_height(pos.x, pos.z))
		if y <= float(gen.water_level) + 1.5:
			ok_land = false
		var step := 6.0
		var dx := absf(float(gen.sample_height(pos.x + step, pos.z)) - float(gen.sample_height(pos.x - step, pos.z)))
		var dz := absf(float(gen.sample_height(pos.x, pos.z + step)) - float(gen.sample_height(pos.x, pos.z - step)))
		var slope := (dx + dz) / (4.0 * step)
		if slope >= 0.25:
			ok_land = false
		if absf(pos.x) < 900.0 and absf(pos.z) < 320.0:
			ok_clear = false
	_check(bcount > 0, "found buildings (%d)" % bcount)
	_check(ok_land, "all buildings on dry, gentle land")
	_check(ok_clear, "all buildings clear of origin runway")
	gen.queue_free()

func _test_manifests_present() -> void:
	print("[test] collision manifests present")
	var gen = _make_gen()
	await process_frame
	var placed := _place(gen)
	var ok := placed.size() > 0
	for p in placed:
		var m = p.get("manifest", {})
		if typeof(m) != TYPE_DICTIONARY or not (m as Dictionary).has("primitives"):
			ok = false
			break
		var prims = (m as Dictionary)["primitives"]
		if typeof(prims) != TYPE_ARRAY or (prims as Array).is_empty():
			ok = false
			break
		var p0 = (prims as Array)[0]
		if typeof(p0) != TYPE_DICTIONARY or str((p0 as Dictionary).get("type","")) != "box":
			ok = false
			break
	_check(ok, "every placed prop has a box collision manifest")
	gen.queue_free()
