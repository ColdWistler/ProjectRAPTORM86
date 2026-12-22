class_name TerrainChunk
extends Node3D

const MeshScript := preload("res://scripts/terrain/mesh_generator.gd")
## One square patch of procedural terrain: a height-field `ArrayMesh` plus a
## matching concave collision body. Identical to `TerrainGenerator` rendering
## one cell of Sebastian Lague's chunked landmass system (E07/E08), except the
## heights come from sampling a global function at exact world coordinates, so
## shared edges always line up with the neighbouring chunks.

## World-space (x, z) of this chunk's top-left corner (m).
var world_cell := Vector2.ZERO

var chunk_size := 500.0
var resolution := 33
var lod := 0
var collision_enabled := true
var material: Material = null

## Return the surface altitude (m) at world (x, z). Supplied by the generator.
var sample_fn: Callable
## Return the vertex colour for world (x, z). Supplied by the generator.
var colour_fn: Callable

## §4 vegetation (visual-only): biome variant at world (x,z) or -1.
var vegetation_fn: Callable
## Per-variant mesh arrays: {variant_int: Array[Mesh]}.
var vegetation_meshes: Dictionary = {}
var vegetation_density := 1.0
var vegetation_seed := 0

var mesh_instance: MeshInstance3D = null
var collision_body: StaticBody3D = null
var heights := PackedFloat32Array()
var _veg_nodes: Array = []

func build() -> void:
	_clear()
	if sample_fn.is_null() or not sample_fn.is_valid():
		return
	if colour_fn.is_null() or not colour_fn.is_valid():
		return
	if material == null:
		var fallback := StandardMaterial3D.new()
		fallback.vertex_color_use_as_albedo = true
		fallback.roughness = 1.0
		material = fallback
	var spacing := chunk_size / float(resolution - 1)
	var step_len := 1 if lod <= 0 else 1 << mini(lod, 5)
	# Sample only the LOD-decimated grid (fast streaming: far chunks need
	# ~6x6 samples, not 33x33). LOD seams between neighbours are hidden by
	# the vertical skirt MeshScript.build_mesh appends around the border.
	var side := (resolution - 1) / step_len + 1
	var count := side * side
	var positions := PackedVector3Array()
	var colors := PackedColorArray()
	positions.resize(count)
	colors.resize(count)
	heights.resize(count)
	for iz in side:
		for ix in side:
			var wx := world_cell.x + ix * step_len * spacing
			var wz := world_cell.y + iz * step_len * spacing
			var y: float = sample_fn.call(wx, wz)
			positions[iz * side + ix] = Vector3(ix * step_len * spacing, y, iz * step_len * spacing)
			colors[iz * side + ix] = colour_fn.call(wx, wz)
			heights[iz * side + ix] = y

	mesh_instance = MeshInstance3D.new()
	mesh_instance.name = "Mesh"
	mesh_instance.material_override = material
	mesh_instance.mesh = MeshScript.build_mesh(positions, colors, side, 0, step_len * spacing)
	add_child(mesh_instance)

	if collision_enabled:
		var soup := MeshScript.triangle_soup(positions, side, 0)
		if not soup.is_empty():
			collision_body = StaticBody3D.new()
			collision_body.name = "Collision"
			var shape := ConcavePolygonShape3D.new()
			shape.data = soup
			var col := CollisionShape3D.new()
			col.shape = shape
			collision_body.add_child(col)
			add_child(collision_body)

	_build_vegetation()

## Drop the built nodes so `build()` can run again (LOD switch / regenerate).
func _clear() -> void:
	for n in _veg_nodes:
		if n != null and is_instance_valid(n):
			n.queue_free()
	_veg_nodes.clear()
	if mesh_instance != null:
		mesh_instance.queue_free()
		mesh_instance = null
	if collision_body != null:
		collision_body.queue_free()
		collision_body = null
	heights = PackedFloat32Array()


func _build_vegetation() -> void:
	if vegetation_fn.is_null() or not vegetation_fn.is_valid():
		return
	if vegetation_meshes.is_empty():
		return
	# LOD-scaled density: only near/mid chunks carry vegetation (visual-only;
	# far LOD2+ chunks are distance-culled by skipping scatter entirely so the
	# chunk-streaming canary stays within budget). LOD0 = full, LOD1 = sparse.
	var lod_factor := 1.0
	if lod == 1:
		lod_factor = 0.22
	elif lod >= 2:
		lod_factor = 0.0
	if lod_factor <= 0.0:
		return
	# Candidate spacing (metres) in the jittered grid. Denser = smaller spacing.
	# Smaller spacing => forests read as forests (biome suitability still gates).
	# Keep candidate count bounded (streaming canary); density comes from BASE_KEEP.
	var base_spacing := 11.5
	var spacing: float = maxf(5.5, base_spacing / maxf(sqrt(maxf(vegetation_density, 0.01) * lod_factor), 0.25))
	var rng := RandomNumberGenerator.new()
	var seed_n: int = int(vegetation_seed) ^ (int(world_cell.x) * 73856093) ^ (int(world_cell.y) * 19349663) ^ (int(lod) * 83492791)
	rng.seed = seed_n
	# Collect transforms per variant.
	var per: Dictionary = {} # variant -> Array[Transform3D]
	var x := 0.0
	while x < chunk_size:
		var z := 0.0
		while z < chunk_size:
			var jx: float = (rng.randf() - 0.5) * spacing * 0.9
			var jz: float = (rng.randf() - 0.5) * spacing * 0.9
			var lx: float = clampf(x + jx, 0.0, chunk_size)
			var lz: float = clampf(z + jz, 0.0, chunk_size)
			var wx: float = world_cell.x + lx
			var wz: float = world_cell.y + lz
			var variant: int = int(vegetation_fn.call(wx, wz))
			if variant >= 0 and vegetation_meshes.has(variant):
				var y: float = float(sample_fn.call(wx, wz))
				var yaw: float = rng.randf() * TAU
				var sc: float = lerpf(0.75, 1.3, rng.randf())
				var basis := Basis(Vector3.UP, yaw).scaled(Vector3(sc, sc, sc))
				var t := Transform3D(basis, Vector3(lx, y, lz))
				if not per.has(variant):
					per[variant] = []
				(per[variant] as Array).append(t)
			z += spacing
		x += spacing

	for variant in per.keys():
		var transforms: Array = per[variant]
		if transforms.is_empty():
			continue
		var meshes: Array = vegetation_meshes[variant]
		if meshes.is_empty():
			continue
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.instance_count = transforms.size()
		# Deterministic mesh pick: first mesh of the variant (variants already
		# encode species; per-variant sub-mesh variety can be added later).
		mm.mesh = meshes[0]
		for i in range(transforms.size()):
			mm.set_instance_transform(i, transforms[i])
		var mi := MultiMeshInstance3D.new()
		mi.name = "Veg_%d" % int(variant)
		mi.multimesh = mm
		# Chunk bounds AABB (generous Y; vegetation is short relative to terrain).
		mi.custom_aabb = AABB(Vector3(0.0, -50.0, 0.0), Vector3(chunk_size, 800.0, chunk_size))
		add_child(mi)
		_veg_nodes.append(mi)