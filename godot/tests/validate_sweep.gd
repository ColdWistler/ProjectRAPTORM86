extends SceneTree
## Verifies the m_sweep_mini outer-wing pivots and the visual sweep convention.
## Run: godot --headless --path godot --script res://tests/validate_sweep.gd

const SWEEP_RAD := 24.0 * PI / 180.0
const OUTER_PIVOT_Z := 0.9
const OUTER_SPAN := 0.45

func _fail(msg: String) -> void:
	push_error("SWEEP: " + msg)
	quit(1)

func _init() -> void:
	var factory = load("res://scripts/m_sweep_factory.gd")
	var holder := Node3D.new()
	root.add_child(holder)
	var parts: Dictionary = factory.build(holder)
	var pivots: Array = parts.get("wing_sweep_pivots", [])
	if pivots.size() != 2:
		_fail("expected two outer-wing pivots, got %d" % pivots.size())
		return

	for entry in pivots:
		var pivot: Node3D = entry.get("pivot")
		var side: int = int(entry.get("side", 0))
		if pivot == null or (side != -1 and side != 1):
			_fail("pivot entry must contain a Node3D and side=-1/+1")
			return
		if absf(pivot.position.z - side * OUTER_PIVOT_Z) > 1e-4:
			_fail("pivot z %.4f != %.4f" % [pivot.position.z, side * OUTER_PIVOT_Z])
			return
		var mesh_count := 0
		for child in pivot.get_children():
			if child is MeshInstance3D:
				mesh_count += 1
		if mesh_count == 0:
			_fail("outer pivot has no wing mesh")
			return

		# Sweeping either wing must move its tip aft (-X), never forward.
		var tip_local := Vector3(0.0, 0.0, side * OUTER_SPAN)
		var before: Vector3 = pivot.transform * tip_local
		pivot.rotation.y = -side * SWEEP_RAD
		var after: Vector3 = pivot.transform * tip_local
		if after.x >= before.x - 0.01:
			_fail("sweep did not move the outer tip aft: %s -> %s" % [before, after])
			return
		pivot.rotation.y = 0.0
		print("SWEEP: side=%d tip %s -> %s" % [side, before, after])

	holder.queue_free()
	print("SWEEP: PASS — outer wings sweep aft about root pivots")
	quit(0)
