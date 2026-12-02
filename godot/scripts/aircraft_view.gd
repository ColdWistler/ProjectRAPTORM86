extends Node3D

## Loads a `.glb` aircraft under this node, aligned nose-forward along +X,
## up +Y and right +Z, scaled to a usable size. Each aircraft can carry a
## per-model alignment (rotation + scale) so the arbitrary Sketchfab axis
## conventions are corrected in one place. Swap models at runtime with
## `set_model(name)` (e.g. `"MQI"` or `"TwinEngine"`).

const MODEL_PATH := "res://assets/aircraft/"
const _EngineFactoryScript := preload("res://scripts/engine_factory.gd")
const _MSweepFactoryScript := preload("res://scripts/m_sweep_factory.gd")

## Per-aircraft visual alignment. `rotation_deg` is applied to the model to
## bring its nose onto +X; `scale` normalizes its size to the physics scale.
## These are best-guess from the raw model extents and may need tuning — tweak
## here rather than in code. An entry with `"procedural": true` is built from
## primitives by `EngineFactory` instead of a `.glb`.
const ALIGN := {
	"MQI": {
		"scene": "MQI.glb",
		"rotation_deg": Vector3(0, 90, 0),
		"scale": Vector3(0.575, 0.575, 0.575),
		"propeller_assemblies": [
			{"hub": "PROPELLER_001", "nodes": ["PROPELLER_001"]},
		],
		"ailerons": ["AILERON"],
		"flaps": [],
	},
	"TwinEngine": {
		"scene": "TwinEngine.glb",
		"rotation_deg": Vector3(0, 0, 0),
		"scale": Vector3(1.97, 1.97, 1.97),
		"propeller_assemblies": [
			{"hub": "Cylinder_002", "nodes": ["Cylinder_002", "Cone_001", "Cube_014"]},
			{"hub": "Cylinder", "nodes": ["Cylinder", "Cone", "Cube_009"]},
		],
		"ailerons": [],
		"flaps": [],
	},
	"Engine": {
		"procedural": true,
	},
	"m_sweep_mini": {
		"procedural": true,
	},
}

var _current_name := ""
var _instance: Node3D = null
var _align_root: Node3D = null
var _procedural := false
var propellers: Array = []
var ailerons: Array = []
var flaps: Array = []
var wing_sweep_pivots: Array = []

func _ready() -> void:
	pass

## Depth-first search for geometry (MeshInstance3D) nodes whose name matches a
## substring pattern (case-insensitive). Only leaf mesh nodes are returned so we
## animate the actual geometry rather than rotating a parent transform that
## already contains the child (which would double-rotate it).
func _find_nodes(root: Node, patterns: Array) -> Array:
	var out: Array = []
	if root == null:
		return out
	for child in root.get_children():
		if child is MeshInstance3D:
			var lower := child.name.to_lower()
			for p in patterns:
				if p.to_lower() in lower:
					out.append(child)
					break
		out.append_array(_find_nodes(child, patterns))
	return out

## Depth-first search for Node3D assemblies by exact Godot node name. GLB mesh
## leaves are often all named `defaultMaterial`, so propeller groups must be
## addressed by their parent assembly names instead of substring-matching leaves.
func _find_named_nodes(root: Node, names: Array) -> Array:
	var out: Array = []
	if root == null:
		return out
	for child in root.get_children():
		if child is Node3D and child.name in names:
			out.append(child)
		out.append_array(_find_named_nodes(child, names))
	return out

## World-space centre of the first mesh under `node`. The propeller mesh origin
## is not necessarily its hub, so rotate about the geometry centre instead.
func _mesh_center_global(node: Node) -> Vector3:
	if node is MeshInstance3D and (node as MeshInstance3D).mesh != null:
		var mi := node as MeshInstance3D
		return mi.global_transform * mi.mesh.get_aabb().get_center()
	for child in node.get_children():
		var center := _mesh_center_global(child)
		if not center.is_zero_approx():
			return center
	return Vector3.ZERO

## Create a propeller pivot at `hub_global`, preserving every assembly node's
## world transform. Spinning the returned pivot rotates the whole propeller
## around its hub rather than orbiting a mesh around an arbitrary import origin.
func _make_propeller_pivot(root: Node3D, assembly: Array, hub_global: Vector3) -> Node3D:
	if assembly.is_empty():
		return null
	var pivot := Node3D.new()
	pivot.name = "PropellerPivot"
	root.add_child(pivot)
	pivot.transform = Transform3D(Basis.IDENTITY, root.to_local(hub_global))
	for node in assembly:
		if node is Node3D and node != pivot:
			node.reparent(pivot, true)
	return pivot

## Replace the currently displayed aircraft with `name`'s model. Returns `false`
## if the model could not be loaded.
func set_model(name: String) -> bool:
	if not ALIGN.has(name):
		push_error("AircraftView: unknown aircraft '%s'" % name)
		return false
	var align: Dictionary = ALIGN[name]

	# Already showing this model.
	if _current_name == name and (_instance != null or _procedural):
		return true

	# Clear the previous aircraft (GLB instance or procedural build).
	if _align_root == null:
		_align_root = Node3D.new()
		add_child(_align_root)
	else:
		for child in _align_root.get_children():
			_align_root.remove_child(child)
			child.queue_free()
	_instance = null
	_procedural = false

	if align.has("procedural") and align["procedural"]:
		return _build_procedural(name)

	var scene_path := MODEL_PATH + str(align["scene"])
	if not ResourceLoader.exists(scene_path):
		push_error("AircraftView: missing model '%s' (expected at '%s')" % [align["scene"], scene_path])
		return false

	var packed: PackedScene = load(scene_path)
	_instance = packed.instantiate()
	if _instance == null:
		push_error("AircraftView: failed to instantiate '%s'" % scene_path)
		return false

	_instance.rotation_degrees = align["rotation_deg"]
	_instance.scale = align["scale"]
	_align_root.add_child(_instance)

	_current_name = name

	# Re-discover the animated sub-parts (propellers / ailerons / flaps).
	propellers = []
	if align.has("propeller_assemblies"):
		for spec in align["propeller_assemblies"]:
			var assembly := _find_named_nodes(_instance, spec["nodes"])
			var hubs := _find_named_nodes(_instance, [spec["hub"]])
			if assembly.is_empty() or hubs.is_empty():
				push_warning("AircraftView: propeller assembly not found for '%s'" % name)
				continue
			var pivot := _make_propeller_pivot(_instance, assembly, _mesh_center_global(hubs[0]))
			if pivot != null:
				propellers.append(pivot)
	else:
		propellers = _find_nodes(_instance, align.get("propellers") if align.has("propellers") else [])
	ailerons = _find_nodes(_instance, align.get("ailerons") if align.has("ailerons") else [])
	flaps = _find_nodes(_instance, align.get("flaps") if align.has("flaps") else [])
	# Clear wing sweep pivots for non-procedural models
	wing_sweep_pivots = []
	return true

## Build the ENGINE MODE jet from primitives under the alignment root and wire
## up its animated control surfaces. Returns `true` on success.
func _build_procedural(name: String) -> bool:
	var parts: Dictionary = {}
	if name == "m_sweep_mini":
		parts = _MSweepFactoryScript.build(_align_root)
	else:
		parts = _EngineFactoryScript.build(_align_root)
	propellers = parts.get("propellers") if parts.has("propellers") else []
	ailerons = parts.get("ailerons") if parts.has("ailerons") else []
	flaps = parts.get("flaps") if parts.has("flaps") else []
	# Store wing sweep pivots for variable-sweep aircraft (m_sweep_mini)
	wing_sweep_pivots = parts.get("wing_sweep_pivots") if parts.has("wing_sweep_pivots") else []
	_instance = null
	_procedural = true
	_current_name = name
	return true

func current_name() -> String:
	return _current_name

## Load an arbitrary `.glb`/`.gltf`/`.obj` scene (path = `res://...` or an
## absolute `/path`) under this node, wrapped in an import root so the caller
## can bake a pose. Clears any current model. Used by the wind tunnel's model
## importer. Returns `false` if the scene could not be loaded.
func show_imported(path: String) -> bool:
	var resolved := path
	if path.begins_with("res://") == false and path.begins_with("/") == false:
		resolved = "res://" + path
	if not ResourceLoader.exists(resolved):
		push_error("AircraftView: cannot import '%s' (missing scene)" % resolved)
		return false
	var packed: PackedScene = load(resolved)
	if packed == null:
		push_error("AircraftView: failed to load scene '%s'" % resolved)
		return false

	if _align_root == null:
		_align_root = Node3D.new()
		add_child(_align_root)
	# Clear any previous model (built-in or imported).
	for child in _align_root.get_children():
		_align_root.remove_child(child)
		child.queue_free()

	_instance = packed.instantiate() as Node3D
	if _instance == null:
		push_error("AircraftView: scene '%s' has no root Node3D" % resolved)
		return false
	_instance.name = "Imported"
	_align_root.add_child(_instance)
	_current_name = ""
	_procedural = false
	propellers = []
	ailerons = []
	flaps = []
	wing_sweep_pivots = []
	return true
