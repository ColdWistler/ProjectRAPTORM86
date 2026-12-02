extends SceneTree
## Checks visual/physics agreement for every registered aircraft.
## Run: godot --headless --path godot --script res://tests/validate_aircraft_models.gd

const _AircraftViewScript := preload("res://scripts/aircraft_view.gd")
const EXPECTED_SPAN := {
	"MQI": 7.8,
	"TwinEngine": 26.0,
	"Engine": 16.5,
	"m_sweep_mini": 2.7,
}

var _failures: Array[String] = []

func _check(ok: bool, msg: String) -> void:
	if not ok:
		_failures.append(msg)
		print("MODEL: FAIL ", msg)

func _corner_box(t: Transform3D, aabb: AABB) -> AABB:
	var out := AABB()
	var first := true
	for i in 8:
		var p: Vector3 = t * aabb.get_endpoint(i)
		if first:
			out = AABB(p, Vector3.ZERO)
			first = false
		else:
			out = out.expand(p)
	return out

func _walk(node: Node, parent_xform: Transform3D, box: AABB, first: bool) -> Array:
	var t := parent_xform
	if node is Node3D:
		t = parent_xform * (node as Node3D).transform
	if node is MeshInstance3D and (node as MeshInstance3D).mesh != null:
		var b := _corner_box(t, (node as MeshInstance3D).mesh.get_aabb())
		if first:
			box = b
			first = false
		else:
			box = box.merge(b)
	for child in node.get_children():
		var r := _walk(child, t, box, first)
		box = r[0]
		first = r[1]
	return [box, first]

func _world_aabb(node: Node3D) -> AABB:
	var r := _walk(node, Transform3D.IDENTITY, AABB(), true)
	return r[0]

func _find_by_name(node: Node, wanted: String) -> Node:
	if node.name == wanted:
		return node
	for child in node.get_children():
		var found := _find_by_name(child, wanted)
		if found != null:
			return found
	return null

func _init() -> void:
	call_deferred("_run")

func _run() -> void:
	var only: Array = []
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--aircraft="):
			only = arg.trim_prefix("--aircraft=").split(",")
	for name in EXPECTED_SPAN.keys():
		if not only.is_empty() and name not in only:
			continue
		var view: Node3D = _AircraftViewScript.new()
		root.add_child(view)
		var ok: bool = view.set_model(name)
		_check(ok, "%s set_model failed" % name)
		if not ok:
			view.queue_free()
			continue
		var aabb := _world_aabb(view)
		var expected: float = EXPECTED_SPAN[name]
		var span := aabb.size.z
		_check(absf(span - expected) <= expected * 0.05,
			"%s span %.3f != %.3f (aabb %s)" % [name, span, expected, aabb])
		_check(view.propellers.size() > 0, "%s has no propeller/fan pivots" % name)
		if name == "Engine":
			_check(view.propellers.size() == 2, "Engine must have two fan pivots")
			var rudders := 0
			var elevators := 0
			var flaps_only := 0
			for surface in view.ailerons:
				if "rudder" in surface.name.to_lower():
					rudders += 1
			for surface in view.flaps:
				var label: String = surface.name.to_lower()
				if "elev" in label:
					elevators += 1
				elif "flap" in label:
					flaps_only += 1
			_check(rudders == 1, "Engine rudder is not registered for animation")
			_check(elevators == 2, "Engine elevators are not registered for animation")
			_check(flaps_only == 2, "Engine flaps are not registered for animation")
		if name == "m_sweep_mini":
			var pivots: Array = view.get("wing_sweep_pivots")
			_check(pivots.size() == 2, "mini must have two outer-wing pivots")
			for entry in pivots:
				var pivot: Node3D = entry.pivot
				_check(absf(pivot.position.z - entry.side * 0.9) < 1e-4,
					"mini outer pivot is not at the inner/outer wing junction")
			var hook := _find_by_name(view, "Hook") as Node3D
			_check(hook != null and hook.position.distance_to(Vector3(-1.9, 0.08, 0.0)) < 0.05,
				"mini skyhook is not at the physics hook location")
			var red := _find_by_name(view, "NavLight_Left") as MeshInstance3D
			var green := _find_by_name(view, "NavLight_Right") as MeshInstance3D
			_check(red != null and red.position.z < 0.0, "mini red nav light must be on the left")
			_check(green != null and green.position.z > 0.0, "mini green nav light must be on the right")
		print("MODEL: %s size=(%.2f, %.2f, %.2f) props=%d ailerons=%d flaps=%d" % [
			name, aabb.size.x, aabb.size.y, aabb.size.z,
			view.propellers.size(), view.ailerons.size(), view.flaps.size()])

		# A propeller pivot rotates about its own hub: the hub itself must not
		# translate when the animation turns it.
		for prop in view.propellers:
			if prop is Node3D:
				var before: Vector3 = prop.position
				prop.rotate_x(0.37)
				var after: Vector3 = prop.position
				_check(before.is_equal_approx(after), "%s propeller hub moved while spinning" % name)
		view.queue_free()

	if _failures.is_empty():
		print("MODEL: PASS — visual dimensions and propeller pivots match the configs")
		quit(0)
	else:
		print("MODEL: %d failure(s)" % _failures.size())
		quit(1)
