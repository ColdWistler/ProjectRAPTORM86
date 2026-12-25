class_name TerrainGenerator
extends Node3D
## Infinite chunked procedural terrain for the flight sim — the Godot twin of
## Sebastian Lague's `MapGenerator` + `EndlessTerrain` (E04/E08).
##
## A grid of square chunks follows the aircraft. Each chunk samples the same
## global FBM Perlin heightmap at exact world coordinates, colours the vertices
## by height region bands (deep water → shallow water → sand → grass → forest →
## rock → snow) and builds flat-shaded meshes at four LOD tiers by distance.
## The terrain also flattens a runway apron around the world origin, and a
## coarse height grid is pushed to the Rust `FlightSimNode` so collision, ground
## effect and orographic wind all follow the generated mountains.

const NoiseScript := preload("res://scripts/terrain/noise.gd")
const ChunkScript := preload("res://scripts/terrain/terrain_chunk.gd")
const TerrainErosionScript := preload("res://scripts/terrain/erosion.gd")
const TerrainHydrologyScript := preload("res://scripts/terrain/hydrology.gd")
const TerrainTextureAtlasScript := preload("res://scripts/terrain/texture_atlas.gd")
const WaterSurfaceScript := preload("res://scripts/terrain/water_surface.gd")
const RiverRibbonsScript := preload("res://scripts/terrain/river_ribbons.gd")
const VegScript := preload("res://scripts/terrain/vegetation.gd")
const WorldShapeScript := preload("res://scripts/terrain/world_shape.gd")
const SPLAT_SHADER_PATH := "res://shaders/terrain_splat.gdshader"
const RIVER_SHADER_PATH := "res://shaders/river_pixel.gdshader"
## Continentalness distribution matching (world-shape Task 2): a 2-octave FBM
## concentrates around 0.5 (measured [0.30, 0.72] on the default world) — far
## too narrow to drive the [0,1] gate. Expand around the midpoint so the
## shelf/deep bands and the land fraction land in their design ranges.
const CONT_GAIN := 2.5

# ---- Vegetation (v0.5.0 §4, visual-only) -----------------------------
## Biome-driven scatter: conifer/broadleaf/shrub/rock MultiMeshes per chunk.
@export var vegetation_enabled := true:
	set(v):
		vegetation_enabled = v
		if is_node_ready():
			_refresh_chunks()
@export_range(0.0, 3.0, 0.05) var vegetation_density := 1.0:
	set(v):
		vegetation_density = maxf(v, 0.0)
		if is_node_ready():
			_refresh_chunks()

# ---- World size -------------------------------------------------------
@export_range(100.0, 2000.0, 10.0) var chunk_size := 500.0:
	set(v):
		chunk_size = maxf(v, 50.0)
		_schedule_rebuild()
@export_range(4, 64, 1) var resolution := 33:
	set(v):
		resolution = clampi(v, 4, 64)
		_schedule_rebuild()
## Full-world overview mode (Terrain-tab preview): build only the debounced
## global pipeline grid and water plane; skip near-origin chunk streaming.
@export var overview_mode := false
@export_range(2, 16, 1) var view_chunks := 12:
	set(v):
		view_chunks = clampi(v, 2, 16)
		_schedule_rebuild()
@export var lod_rings := [2, 4, 7]:
	set(v):
		lod_rings = v
		_schedule_rebuild()

# ---- Height mapping ---------------------------------------------------
@export_range(50.0, 3000.0, 10.0) var height_multiplier := 700.0:
	set(v):
		height_multiplier = maxf(v, 1.0)
		_schedule_rebuild()
@export_range(0.0, 2.0, 0.05) var height_exponent := 1.25:
	set(v):
		height_exponent = maxf(v, 0.1)
		_schedule_rebuild()

# ---- Finite world & water table ---------------------------------------
## Side length (m) of the square, origin-centred world. Beyond ±world_size/2 the
## ground is seafloor, so the world is bounded and ringed by ocean.
@export_range(8000.0, 120000.0, 1000.0) var world_size := 40000.0:
	set(v):
		world_size = maxf(v, 8000.0)
		# The continentalness layer's scale is world-relative — rebuild the
		# shape noise instances (which also schedules the grid rebuild).
		_recreate_noise()
## Dry elevation (m) the runway/airport apron flattens toward — kept above
## water_level so the airfield never spawns underwater.
@export var apron_elevation := 5.0:
	set(v):
		# Invariant: the apron stays above the water table (airfield never drowns).
		apron_elevation = maxf(v, water_level + 1.0)
		_schedule_rebuild()
## Water-surface elevation (m above datum). Terrain below this is submerged.
## Clamped below apron_elevation so the airfield can never drown.
@export var water_level := 0.0:
	set(v):
		# Invariant: water stays below the apron (airfield never drowns).
		water_level = minf(v, apron_elevation - 1.0)
		_schedule_rebuild()
## Seafloor depth (m) below water_level at the world edge and in deep basins.
@export_range(0.0, 1000.0, 10.0) var seafloor_depth := 200.0:
	set(v):
		seafloor_depth = maxf(v, 0.0)
		_schedule_rebuild()

# ---- Erosion & rivers (Terrain tab / §8) -------------------------------
## 0 disables erosion, 1 = default, >1 stronger (scales rates/iterations).
@export_range(0.0, 2.0, 0.05) var erosion_strength := 1.0:
	set(v):
		erosion_strength = clampf(v, 0.0, 3.0)
		_schedule_rebuild()
## 0 disables rivers, 1 = default, >1 denser (lower accumulation threshold).
@export_range(0.0, 3.0, 0.05) var river_density := 1.0:
	set(v):
		river_density = maxf(v, 0.0)
		_schedule_rebuild()
# ---- World shape: Tectonic-style stack (design 2026-12-21) --------------
## Continentalness gate: shifts the land/ocean threshold (higher = more land;
## Tectonic "Ocean Offset" semantics — lower = more ocean).
@export var ocean_offset := -0.10:
	set(v):
		ocean_offset = v
		_schedule_rebuild()
## Lower = larger continents and oceans between them (Tectonic "Continents
## Scale" semantics).
@export_range(0.1, 4.0, 0.05) var continents_scale := 1.0:
	set(v):
		continents_scale = maxf(v, 0.05)
		_recreate_noise()
## Coastal-shelf blend width in continentalness units.
@export_range(0.05, 1.0, 0.01) var coastal_easing := 0.25:
	set(v):
		coastal_easing = clampf(v, 0.01, 2.0)
		_schedule_rebuild()
## Deep-ocean band: past this continentalness (beyond the shelf blend), the
## seafloor grades from seafloor_depth toward deep_ocean_depth.
@export_range(0.05, 0.45, 0.01) var deep_ocean_threshold := 0.20:
	set(v):
		deep_ocean_threshold = clampf(v, 0.01, 0.6)
		_schedule_rebuild()
@export_range(0.0, 1000.0, 10.0) var deep_ocean_depth := 400.0:
	set(v):
		deep_ocean_depth = maxf(v, 0.0)
		_schedule_rebuild()
## Island layer (ocean regions only). Lower scale = larger islands (Tectonic
## "Islands" semantics); multiplier/offset shift their frequency.
@export var islands_enabled := true:
	set(v):
		islands_enabled = v
		_schedule_rebuild()
@export_range(0.1, 4.0, 0.05) var islands_scale := 1.0:
	set(v):
		islands_scale = maxf(v, 0.05)
		_recreate_noise()
@export_range(0.0, 3.0, 0.05) var islands_multiplier := 1.0:
	set(v):
		islands_multiplier = clampf(v, 0.0, 5.0)
		_schedule_rebuild()
@export_range(0.0, 1.0, 0.01) var islands_offset := 0.55:
	set(v):
		islands_offset = clampf(v, -1.0, 2.0)
		_schedule_rebuild()
## Mountain ranges: ridged noise modulated by continentality. Lower scale =
## thicker ranges (Tectonic "Erosion Scale" semantics); boost = metres added
## at full continentality.
@export_range(0.1, 4.0, 0.05) var range_scale := 1.0:
	set(v):
		range_scale = maxf(v, 0.05)
		_recreate_noise()
@export_range(0.0, 1000.0, 10.0) var range_boost := 250.0:
	set(v):
		range_boost = maxf(v, 0.0)
		_schedule_rebuild()
## Resolution of the coarse global grid the erosion/hydrology pipeline runs on.
## Built once per seed/param change and cached; sample_height bilinearly samples
## it. Lower = faster builds and coarser terrain (fine detail is a later pass).
@export_range(64, 1024, 64) var pipeline_grid_res := 256:
	set(v):
		pipeline_grid_res = clampi(v, 64, 1024)
		_schedule_rebuild()

@export var regions: Array = []:
	set(v):
		regions = v if not v.is_empty() else _default_regions()
		_schedule_rebuild()

# ---- Noise ------------------------------------------------------------
@export_range(0, 100000, 1) var noise_seed := 1337:
	set(v):
		noise_seed = v
		_recreate_noise()
		# NOTE: no eager _build_pipeline() here. The menu re-sets preview keys on
		# every slider tick, so an eager build froze the Terrain tab (~554 ms/tick).
		# Rebuilds are debounced into _process instead (see _pipeline_idle).
@export_range(10.0, 3000.0, 5.0) var noise_scale := 900.0:
	set(v):
		noise_scale = maxf(v, 10.0)
		_recreate_noise()
@export_range(1, 8, 1) var octaves := 5:
	set(v):
		octaves = maxi(v, 1)
		_recreate_noise()
@export_range(0.0, 1.0, 0.05) var persistence := 0.4:
	set(v):
		persistence = v
		_recreate_noise()
@export_range(1.0, 4.0, 0.1) var lacunarity := 2.0:
	set(v):
		lacunarity = maxf(v, 1.0)
		_recreate_noise()
@export var noise_offset := Vector2.ZERO:
	set(v):
		noise_offset = v
		if _noise != null:
			_noise.offset = v
		_schedule_rebuild()
## 0 = smooth FBM hills; 1 = ridged-multifractal mountain ranges.
@export_range(0.0, 1.0, 0.05) var ridge_weight := 0.0:
	set(v):
		ridge_weight = clampf(v, 0.0, 1.0)
		_recreate_noise()
## Spatial scale (m) of the low-frequency domain-warp field.
@export_range(10.0, 3000.0, 5.0) var warp_scale := 900.0:
	set(v):
		warp_scale = maxf(v, 10.0)
		_recreate_noise()
## 0 = no domain warp; 1 = full-strength coordinate warp.
@export_range(0.0, 1.0, 0.05) var warp_strength := 0.0:
	set(v):
		warp_strength = clampf(v, 0.0, 1.0)
		_recreate_noise()

# ---- Airfield apron (keeps the spawn/runway area flat) ----------------
@export var runway_zone := Vector2(1800.0, 600.0):
	set(v):
		runway_zone = v
		_schedule_rebuild()
@export_range(50.0, 2000.0, 10.0) var flatten_fade := 350.0:
	set(v):
		flatten_fade = maxf(v, 10.0)
		_schedule_rebuild()

# ---- Collision / physics bridge ---------------------------------------
@export var collision_enabled := true
@export var physics_grid_enabled := true:
	set(v):
		physics_grid_enabled = v
		if not v:
			_grid_fill = -1
@export_range(512.0, 16384.0, 64.0) var physics_half_extent := 6144.0
@export_range(16.0, 256.0, 8.0) var physics_spacing := 48.0

## `Callable` expecting `(north0, east0, spacing, nx, nz, heights)` — wired to
## `FlightSimNode.configure_terrain` by the flight sim.
var physics_grid_callback: Callable

var target: Node3D = null

var _noise = null
var _moisture_noise = null
## Tectonic-style shape layers (world-shape plan): continentalness, islands,
## ranges — seeded from noise_seed + fixed offsets; built in _recreate_noise.
var _cont_noise = null
var _island_noise = null
var _range_noise = null
## Cached knobs Dictionary for WorldShape.compose_raw (rebuilt at pipeline
## build and noise recreation; layer values ride as arguments, not ctx).
var _shape_ctx := {}
var _material: Material = null
var _vegetation_meshes: Dictionary = {}
var _chunks := {}
var _queued := {}
var _pending: Array = []
var _rebuild_pending := false
var _grid_center := Vector2.ZERO
var _grid_has_center := false
var _grid_n := 0
var _grid_fill := -1
var _grid_heights := PackedFloat64Array()
## Parallel water-depth grid (physical-water Task 3), filled cell-for-cell with
## water_depth() beside _grid_heights and pushed to Rust through the same
## callback — apron-dry, river/basin-wet, so the integrator can floor the
## aircraft on the water surface.
var _grid_water := PackedFloat64Array()

# Erosion/hydrology pipeline: a coarse global grid (noise -> erosion -> water),
# built once per seed/param change and cached. `sample_height` bilinearly
# samples `_pipeline_heights`; `_pipeline_dirty` batches rebuilds into _process
# so a burst of setting changes rebuilds once, not per setter.
var _pipeline_base := PackedFloat32Array()
var _pipeline_heights := PackedFloat32Array()
## Pre-carve eroded grid — the pipeline base hydrology routes on and carving
## refines (physical-water Task 1). `_pipeline_heights` starts as this grid and
## is then carved in-place by _rebuild_ribbons; the D8 outlets/accumulation and
## the routing-surface invariants stay tied to THIS grid (the surface the tracer
## actually used), while rendering + physics sample the carved `_pipeline_heights`.
var _pipeline_eroded := PackedFloat32Array()
var _pipeline_water := PackedFloat32Array()
## Filling-hydrology grids (Task 2): the filled surface (drain-set-seeded
## priority flood), the D8 outlets + accumulation on the trace surface, and
## the river threshold — consumed by the ribbon tracer (Task 3); the water
## grid's fill-honest semantics flow through _pipeline_water.
var _pipeline_filled := PackedFloat32Array()
var _pipeline_outlet := PackedInt32Array()
var _pipeline_accum := PackedFloat64Array()
var _ribbon_threshold := 0.0
var _pipeline_built := false
var _pipeline_dirty := true
var _pipeline_build_count := 0
var _pipeline_idle := 0.0
## Debounce window (s): the pipeline only rebuilds after param changes have
## stopped for this long, so an interactive slider drag doesn't rebuild every frame.
const PIPELINE_DEBOUNCE := 0.2

# ---- Water surface (Plan 2 Task 3) ------------------------------------
## The generator OWNS the basic water plane (ocean/lakes) so the Terrain-tab
## preview and the flight world get identical water by construction — one code
## path, no parallel wiring in main_menu/flight_sim. River ribbons + foam are
## Plan 3; water collision is a later milestone.
var _water = null
## Last (world_size, water_level) the water plane was synced to.
var _water_sync := Vector2(-1.0, -1.0)

# ---- River ribbons (Plan 3) --------------------------------------------
## Generator-owned merged strip-mesh (preview == flight by construction, same
## pattern as the water plane). _river_paths holds the generated cell-index
## chains — the Plan 5 input (bed carving + water crash consume these).
var _river_paths: Array = []
var _ribbons: MeshInstance3D = null

func _ready() -> void:
	if _material == null:
		_material = _make_splat_material()
	if regions.is_empty():
		regions = _default_regions()
	if _noise == null:
		_recreate_noise()
	_ensure_water()

## Build the terrain splat ShaderMaterial (Plan 2): the pixel-tile atlas bound
## as nearest-filtered samplers. Falls back to the legacy vertex-colour material
## if the shader can't load, so terrain is never invisible.
func _make_splat_material() -> Material:
	var shader: Shader = load(SPLAT_SHADER_PATH)
	if shader == null:
		var fallback := StandardMaterial3D.new()
		fallback.vertex_color_use_as_albedo = true
		fallback.roughness = 1.0
		return fallback
	var mat := ShaderMaterial.new()
	mat.shader = shader
	# The atlas is intentionally pinned to the startup seed: its per-tile jitter
	# is not world-dependent, so regenerating terrain keeps a stable look.
	# Rebind here only if the atlas ever becomes world-keyed.
	var atlas: Dictionary = TerrainTextureAtlasScript.make_atlas(noise_seed)
	for key: String in ["grass", "rock", "sand", "snow", "dirt", "seabed"]:
		mat.set_shader_parameter("tex_" + key, atlas[key])
	mat.set_shader_parameter("water_level", water_level)
	return mat

func _process(_delta: float) -> void:
	if Engine.is_editor_hint():
		return
	if not is_inside_tree():
		return
	if target == null:
		return
	if _pipeline_dirty:
		_pipeline_idle += _delta
		if _pipeline_idle >= PIPELINE_DEBOUNCE:
			_build_pipeline()
	if overview_mode:
		_sync_water()
		return
	if _rebuild_pending:
		_rebuild_pending = false
		_rebuild_all()
	_update_world()
	_drain_pending()
	_update_physics_grid()

## Point the terrain world at an object (the aircraft) to follow.
func set_target_node(n: Node3D) -> void:
	target = n
	_grid_has_center = false

## Forget everything and rebuild from the current noise/height settings.
func regenerate(new_seed: int = -1) -> void:
	if new_seed >= 0:
		noise_seed = new_seed
	else:
		noise_seed += 1
	_rebuild_all()

func chunk_count() -> int:
	return _chunks.size()

func pending_count() -> int:
	return _pending.size()

# ----------------------------------------------------------------------- #
#  Sampling (single source of truth shared by chunks and the physics grid) #
# ----------------------------------------------------------------------- #

## Surface altitude (m) above the reference datum at world (x, z). The runway
## apron flattens toward `apron_elevation` (dry, above water_level).
func sample_height(x: float, z: float) -> float:
	var y := _sample_pipeline(x, z)
	var flat := _flatten_amount(x, z)
	return lerpf(y, apron_elevation, flat)

## Altitude before the runway apron is carved out — composed by WorldShape
## (Tectonic-style stack: continentalness gate, depth-graded ocean, detail
## land, continent-modulated ranges, ocean-only islands). The finite-world
## boundary invariant lives in the composition: beyond the bound the edge
## falloff returns seafloor, so the sea still connects smoothly to the edge.
func sample_height_raw(x: float, z: float) -> float:
	if _noise == null or _cont_noise == null or _island_noise == null or _range_noise == null:
		return water_level - seafloor_depth
	if _shape_ctx.is_empty():
		_update_shape_ctx()
	return WorldShapeScript.compose_raw(x, z, _shape_ctx,
			_noise.get_height(x, z), _cont_gain(_cont_noise.get_height(x, z)),
			_island_noise.get_height(x, z), _range_noise.get_height(x, z))

## Distribution matching for the continentalness layer (see CONT_GAIN): the
## composition's gate/bands assume ~[0,1]-spanning values; the raw 2-octave
## FBM does not provide them.
func _cont_gain(raw: float) -> float:
	return clampf(0.5 + (raw - 0.5) * CONT_GAIN, 0.0, 1.0)

## True when there is standing water (ocean, lake, or river) at (x, z).
func is_water(x: float, z: float) -> bool:
	return water_depth(x, z) > 0.0

func is_land(x: float, z: float) -> bool:
	# Land = inside the finite world and above the water table.
	var half := world_size * 0.5
	if absf(x) > half or absf(z) > half:
		return false
	return sample_height(x, z) >= water_level


## §4 vegetation: biome variant at world (x,z), or -1 for none.
## Uses the eroded/carved height, a low-frequency moisture noise, and slope.
func vegetation_fn(x: float, z: float) -> int:
	if not vegetation_enabled:
		return -1
	var h := sample_height(x, z)
	var wl := water_level
	var moist := sample_moisture(x, z)
	var slope := sample_slope(x, z)
	return VegScript.classify(h, moist, slope, wl, vegetation_density)


func sample_moisture(x: float, z: float) -> float:
	if _moisture_noise == null:
		return 0.5
	return clampf(_moisture_noise.get_height(x, z), 0.0, 1.0)


func sample_slope(x: float, z: float) -> float:
	var step := 4.0
	var dx := sample_height(x + step, z) - sample_height(x - step, z)
	var dz := sample_height(x, z + step) - sample_height(x, z - step)
	return sqrt(dx * dx + dz * dz) / (2.0 * step)


func get_vegetation_meshes() -> Dictionary:
	# Lazy-load the per-variant mesh arrays (Array[Mesh]). Cached.
	if not _vegetation_meshes.is_empty():
		return _vegetation_meshes
	for variant in VegScript.MESH_PATHS.keys():
		var arr: Array = []
		var paths: Array = VegScript.MESH_PATHS[variant]
		for path in paths:
			if ResourceLoader.exists(str(path)):
				var scene := load(str(path))
				var mesh := _mesh_from_scene(scene)
				if mesh != null:
					arr.append(mesh)
		if not arr.is_empty():
			_vegetation_meshes[int(variant)] = arr
	# Procedural billboard/grass meshes (no external assets).
	_vegetation_meshes[100] = [_make_grass_mesh()]
	_vegetation_meshes[101] = [_make_far_tree_mesh()]
	return _vegetation_meshes


func _mesh_from_scene(scene) -> Mesh:
	if scene == null:
		return null
	# GLB imports as PackedScene.
	if scene is PackedScene:
		var inst := (scene as PackedScene).instantiate()
		var found := _find_mesh(inst)
		inst.free()
		return found
	if scene is Mesh:
		return scene
	return null


func _find_mesh(node: Node) -> Mesh:
	if node is MeshInstance3D and (node as MeshInstance3D).mesh != null:
		return (node as MeshInstance3D).mesh
	for child in node.get_children():
		var m := _find_mesh(child)
		if m != null:
			return m
	return null


func _make_grass_mesh() -> ArrayMesh:
	# Two crossed quads (tuft) — cheap undergrowth for near chunks.
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.28, 0.42, 0.18)
	mat.roughness = 1.0
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	st.set_material(mat)
	var w := 0.35
	var h := 0.55
	# quad 1 (X axis)
	_add_billboard_quad(st, Vector3(-w, 0.0, 0.0), Vector3(w, 0.0, 0.0), Vector3(w, h, 0.0), Vector3(-w, h, 0.0))
	# quad 2 (Z axis)
	_add_billboard_quad(st, Vector3(0.0, 0.0, -w), Vector3(0.0, 0.0, w), Vector3(0.0, h, w), Vector3(0.0, h, -w))
	st.generate_normals()
	return st.commit()


func _make_far_tree_mesh() -> ArrayMesh:
	# Crossed "cardboard" tree billboard: reads as a dense forest mass from far LODs.
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.18, 0.33, 0.16)
	mat.roughness = 1.0
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	st.set_material(mat)
	var trunk_w := 0.25
	var trunk_h := 1.6
	var crown_w := 1.8
	var crown_h := 5.5
	for ang in [0.0, PI * 0.5]:
		var dir := Vector3(cos(ang), 0.0, sin(ang))
		var d := dir * trunk_w
		var c := dir * crown_w
		# trunk (darker via vertex color tint approximation using second quad lower)
		_add_billboard_quad(st, -d, d, d + Vector3.UP * trunk_h, -d + Vector3.UP * trunk_h)
		# crown
		_add_billboard_quad(st, -c + Vector3.UP * (trunk_h * 0.7), c + Vector3.UP * (trunk_h * 0.7), c + Vector3.UP * crown_h, -c + Vector3.UP * crown_h)
	st.generate_normals()
	return st.commit()


func _add_billboard_quad(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> void:
	# two-sided (double-sided via disabled cull) quad a-b-c-d
	st.add_vertex(a)
	st.add_vertex(b)
	st.add_vertex(c)
	st.add_vertex(a)
	st.add_vertex(c)
	st.add_vertex(d)

## Standing-water depth (m) at (x, z); 0 on dry land. Samples the hydrology
## grid (so mountain rivers read as water even above sea level) and keeps the
## runway apron dry.
func water_depth(x: float, z: float) -> float:
	if not _pipeline_built:
		_build_pipeline()
	var raw := 0.0
	if _pipeline_water.size() == pipeline_grid_res * pipeline_grid_res:
		# The water grid stores UNCLENCHED depth (water_level - height, negative on
		# dry land); clamp AFTER bilinear sampling so shorelines stay surface-consistent.
		raw = maxf(0.0, _sample_grid(_pipeline_water, x, z))
	else:
		raw = maxf(0.0, water_level - sample_height_raw(x, z))
	var flat := _flatten_amount(x, z)
	if flat <= 0.0:
		return raw
	# Apron zone: the apron LIFTS the ground toward apron_elevation, so deriving
	# depth from the pre-apron grid (scaled by 1-flat) disagreed with the lifted
	# surface by up to flat*apron_elevation — water "deeper than its ground".
	# Match the rendered surface instead: depth = how far the lifted ground sits
	# below water_level, capped by the grid depth so dry cells can't gain water.
	# Rivers are pre-apron grid data; where the apron lifts ground above the
	# water table the ground wins (the causeway dams them) — the apron stays dry.
	var lifted := sample_height(x, z)
	return maxf(0.0, minf(raw, water_level - lifted))

## Build (or rebuild) the coarse global pipeline grid: sample the shore-remapped
## noise at grid centres (the pre-erosion `_pipeline_base`), then run seeded
## thermal + hydraulic erosion into `_pipeline_heights`. Cached; rebuilt only
## when `_pipeline_dirty` (batched into _process) or eagerly on a seed change.
func _build_pipeline() -> void:
	if _noise == null:
		return  # nothing to sample yet; _ready/_recreate_noise will follow
	_update_shape_ctx()  # knobs current for this grid build (composition reads them)
	var res := pipeline_grid_res
	var spacing := world_size / float(res - 1)
	_pipeline_base.resize(res * res)
	for iz in res:
		var z := (float(iz) / float(res - 1) - 0.5) * world_size
		var row := iz * res
		for ix in res:
			var x := (float(ix) / float(res - 1) - 0.5) * world_size
			_pipeline_base[row + ix] = sample_height_raw(x, z)
	var rng := RandomNumberGenerator.new()
	rng.seed = noise_seed
	var params := {
		"talus": spacing * 0.5,
		"thermal_rate": 0.3,
		"thermal_iters": 3,
		"hydraulic_rate": 0.1,
		"hydraulic_iters": 2,
		"strength": erosion_strength,
	}
	var eroded := TerrainErosionScript.erode(_pipeline_base, res, spacing, params, rng)
	var filled := TerrainHydrologyScript.fill(eroded, water_level, res)
	var hydro := TerrainHydrologyScript.process(eroded, filled, res, spacing, water_level, rng, river_density)
	_pipeline_heights = hydro["heights"]
	_pipeline_eroded = eroded # pre-carve base; _rebuild_ribbons carves _pipeline_heights away from it
	_pipeline_water = hydro["water_depth"]
	_pipeline_filled = filled
	_pipeline_outlet = hydro["outlet"]
	_pipeline_accum = hydro["accumulation"]
	_ribbon_threshold = hydro["river_threshold"]
	_pipeline_built = true
	_pipeline_dirty = false
	_pipeline_idle = 0.0
	_pipeline_build_count += 1
	_rebuild_ribbons()

## Bilinear sample of the eroded pipeline grid at world (x, z). Builds the grid
## on first use so callers never see an empty pipeline; falls back to the raw
## noise height if the grid size doesn't match the current resolution.
func _sample_pipeline(x: float, z: float) -> float:
	if not _pipeline_built:
		_build_pipeline()
	if _pipeline_heights.size() != pipeline_grid_res * pipeline_grid_res:
		return sample_height_raw(x, z)
	return _sample_grid(_pipeline_heights, x, z)

## Bilinear sample of a res×res pipeline grid at world (x, z), clamped to the
## world bound. Shared by the height and water samplers.
func _sample_grid(grid: PackedFloat32Array, x: float, z: float) -> float:
	var res := pipeline_grid_res
	var half := world_size * 0.5
	var spacing := world_size / float(res - 1)
	var fx := (x + half) / spacing
	var fz := (z + half) / spacing
	var ix := clampi(int(floorf(fx)), 0, res - 1)
	var iz := clampi(int(floorf(fz)), 0, res - 1)
	var ix1 := mini(ix + 1, res - 1)
	var iz1 := mini(iz + 1, res - 1)
	var tx := clampf(fx - float(ix), 0.0, 1.0)
	var tz := clampf(fz - float(iz), 0.0, 1.0)
	var h00: float = grid[iz * res + ix]
	var h10: float = grid[iz * res + ix1]
	var h01: float = grid[iz1 * res + ix]
	var h11: float = grid[iz1 * res + ix1]
	var top := lerpf(h00, h10, tx)
	var bot := lerpf(h01, h11, tx)
	return lerpf(top, bot, tz)

## Height-region colour for a world position (matches E04's `colourMap`).
func sample_colour(x: float, z: float) -> Color:
	if _noise == null:
		return Color.WHITE
	var t: float = _noise.get_height(x, z)
	for region: Dictionary in regions:
		if t <= float(region.height):
			return region.colour
	if not regions.is_empty():
		return regions[-1].colour
	return Color.WHITE

## 0 outside the apron, 1 fully inside — used to blend heights to flat ground.
func _flatten_amount(x: float, z: float) -> float:
	var fx := clampf((runway_zone.x - absf(x)) / flatten_fade, 0.0, 1.0)
	var fz := clampf((runway_zone.y - absf(z)) / flatten_fade, 0.0, 1.0)
	return minf(fx, fz)

func _default_regions() -> Array:
	return [
		{"height": 0.40, "colour": Color(0.09, 0.35, 0.52)},
		{"height": 0.45, "colour": Color(0.20, 0.55, 0.70)},
		{"height": 0.51, "colour": Color(0.79, 0.71, 0.44)},
		{"height": 0.58, "colour": Color(0.26, 0.55, 0.24)},
		{"height": 0.72, "colour": Color(0.18, 0.38, 0.18)},
		{"height": 0.86, "colour": Color(0.46, 0.43, 0.39)},
		{"height": 1.00, "colour": Color(0.94, 0.94, 0.95)},
	]

# ----------------------------------------------------------------------- #
#  Chunk management                                                       #
# ----------------------------------------------------------------------- #

func _recreate_noise() -> void:
	_noise = NoiseScript.new(noise_seed, noise_scale, octaves, persistence, lacunarity)
	_noise.offset = noise_offset
	_noise.ridge_weight = ridge_weight
	_noise.warp_scale = warp_scale
	_noise.warp_strength = warp_strength
	# Tectonic-style shape layers (world-shape plan): fixed seed offsets keep
	# the layers independent but deterministic. Continentalness is smooth (2
	# octaves, no ridge/warp); islands are mid-frequency; ranges are heavily
	# ridged. Scale knobs divide the feature size (lower knob = larger
	# features, Tectonic semantics).
	_cont_noise = NoiseScript.new(noise_seed + 101, world_size * 0.75 / maxf(continents_scale, 0.05), 2, 0.5, 2.0)
	_island_noise = NoiseScript.new(noise_seed + 202, 2000.0 / maxf(islands_scale, 0.05), 3, 0.5, 2.0)
	_range_noise = NoiseScript.new(noise_seed + 303, 6000.0 / maxf(range_scale, 0.05), 4, 0.5, 2.0)
	_range_noise.ridge_weight = 1.0
	_update_shape_ctx()
	# Moisture: a second low-frequency noise channel (deterministic from seed),
	# used by vegetation biome classification.
	_moisture_noise = NoiseScript.new(noise_seed + 9173, maxf(noise_scale * 2.2, 400.0), 2, 0.55, 2.0)
	_moisture_noise.offset = noise_offset + Vector2(7000.0, -3000.0)
	_moisture_noise.warp_scale = 0.0
	_moisture_noise.ridge_weight = 0.0
	_schedule_rebuild()

## Rebuild the cached WorldShape knobs Dictionary. Called at pipeline build
## and noise recreation, so every composition sees current knobs; layer
## noise values ride compose_raw's arguments, not the ctx.
func _update_shape_ctx() -> void:
	_shape_ctx = {
		"world_size": world_size,
		"water_level": water_level,
		"height_multiplier": height_multiplier,
		"seafloor_depth": seafloor_depth,
		"height_exponent": height_exponent,
		"deep_ocean_depth": deep_ocean_depth,
		"deep_ocean_threshold": deep_ocean_threshold,
		"ocean_offset": ocean_offset,
		"coastal_easing": coastal_easing,
		"range_boost": range_boost,
		"islands_enabled": islands_enabled,
		"islands_offset": islands_offset,
		"islands_multiplier": islands_multiplier,
	}

func _schedule_rebuild() -> void:
	_rebuild_pending = true
	_pipeline_dirty = true
	_pipeline_idle = 0.0

func _refresh_chunks() -> void:
	_rebuild_all()

func _rebuild_all() -> void:
	for key: String in _chunks:
		var c = _chunks[key]
		if is_instance_valid(c):
			c.queue_free()
	_chunks.clear()
	_queued.clear()
	_pending.clear()
	_grid_fill = -1
	_grid_has_center = false
	_sync_water()

## Spawn the water plane once (called from _ready) and keep it matched to the
## current world_size/water_level.
func _ensure_water() -> void:
	if _water != null and is_instance_valid(_water):
		return
	_water = WaterSurfaceScript.new()
	_water.name = "WaterSurface"
	add_child(_water)
	_sync_water()

## Re-sync the water plane only when its params actually changed (cheap guard:
## this runs on every world rebuild, not every frame).
func _sync_water() -> void:
	if _water == null or not is_instance_valid(_water):
		return
	if is_equal_approx(_water_sync.x, world_size) and is_equal_approx(_water_sync.y, water_level):
		return
	_water_sync = Vector2(world_size, water_level)
	_water.set_water_params(world_size, water_level)
	# Keep the splat shader's seabed/sand boundary on the same water level:
	# _make_splat_material binds water_level once at build time, so a runtime
	# change must re-bind here or the terrain's water bands desync from the
	# rendered water plane.
	if _material is ShaderMaterial:
		_material.set_shader_parameter("water_level", water_level)

## Apron-ring blocker for river generation: cells whose ground the apron lifts
## (flatten > 0) are dammed — no river crosses the causeway (Plan 2 ruling).
func _cell_blocked(cell: int) -> bool:
	var res := pipeline_grid_res
	var xz := RiverRibbonsScript.cell_center(int(cell % res), int(cell / res), res, world_size)
	return _flatten_amount(xz.x, xz.y) > 0.0

## Rebuild the river ribbons (filling plan Task 3): trace the reaches from the
## filled-grid D8 network and build the merged strip mesh, swap them into the
## generator-owned RiverRibbons node. Called at the end of every pipeline build
## (debounced like everything else). Ribbons are generator-owned so the Terrain
## preview and the flight world get identical rivers by construction. After
## tracing it carves the river bed along the reaches and recomputes the water
## grid from the carved heights (physical-water Task 1); _river_paths (the
## cell-index chains) is the Plan 5 crash input.
func _rebuild_ribbons() -> void:
	if _pipeline_heights.size() != pipeline_grid_res * pipeline_grid_res:
		return # grid not ready (same fallback pattern as water_depth)
	var reaches := RiverRibbonsScript.trace_rivers(_pipeline_filled, water_level, _pipeline_outlet, _pipeline_accum, _ribbon_threshold, Callable(self, "_cell_blocked"))
	_river_paths = reaches
	# Carve the river bed along the traced reaches, then recompute the water grid
	# from the carved heights (physical-water Task 1). The ribbon mesh still rides
	# `filled` (carving does not touch it) — the ribbons now sit IN the channels.
	_pipeline_heights = TerrainHydrologyScript.carve_channels(_pipeline_heights, _pipeline_filled, reaches, pipeline_grid_res, Callable(self, "_cell_blocked"))
	_pipeline_water = TerrainHydrologyScript.water_depth_grid(_pipeline_filled, _pipeline_heights, _pipeline_accum, _ribbon_threshold, water_level)
	# Ride the actual water surface (carved terrain + water depth) so ribbons
	# sit in their valleys on the water, not at the fill level (which can float
	# above uncarved depressions => "river in the sky").
	var rib_mesh := RiverRibbonsScript.build_ribbon_mesh(reaches, _pipeline_heights, _pipeline_water, _pipeline_accum, _ribbon_threshold, pipeline_grid_res, world_size)
	if _ribbons == null or not is_instance_valid(_ribbons):
		_ribbons = MeshInstance3D.new()
		_ribbons.name = "RiverRibbons"
		add_child(_ribbons)
		var shader: Shader = load(RIVER_SHADER_PATH)
		if shader == null:
			push_warning("TerrainGenerator: river shader failed to load at %s — rivers render unshaded" % RIVER_SHADER_PATH)
		else:
			var mat := ShaderMaterial.new()
			mat.shader = shader
			_ribbons.material_override = mat
	_ribbons.mesh = rib_mesh

func _target_position() -> Vector3:
	if target == null:
		return Vector3.ZERO
	if target.is_inside_tree():
		return target.global_position
	return target.position

func _update_world() -> void:
	if target == null:
		return
	var p := _target_position()
	var tcell := Vector2i(floori(p.x / chunk_size), floori(p.z / chunk_size))
	var desired := {}
	for dz in range(-view_chunks, view_chunks + 1):
		for dx in range(-view_chunks, view_chunks + 1):
			var cell := Vector2i(tcell.x + dx, tcell.y + dz)
			var dist := maxi(absi(dx), absi(dz))
			desired[_key(cell)] = _lod_for(dist)

	for key: String in _chunks.keys():
		if not desired.has(key):
			var c = _chunks[key]
			_chunks.erase(key)
			_queued.erase(key)
			if is_instance_valid(c):
				c.queue_free()

	var rebuilds: Array = []
	for key: String in desired:
		var want_lod: int = desired[key]
		if _chunks.has(key):
			var existing = _chunks[key]
			if existing.lod != want_lod:
				rebuilds.append({"node": existing, "lod": want_lod})
			elif collision_enabled and want_lod <= 1 and not is_instance_valid(existing.collision_body):
				# Near chunk still missing its body (e.g. spawned before
				# collision was toggled on) — rebuild to add it.
				rebuilds.append({"node": existing, "lod": want_lod})
			continue
		if not _queued.has(key):
			_queued[key] = true
			_pending.append({"key": key, "cell": _cell_from_key(key), "lod": want_lod})
	# Throttle synchronous LOD rebuilds: rebuilding is a full resample, so
	# doing the whole ring in one frame stalls streaming (visible as holes).
	# Nearest-first, bounded per frame; the rest follow in later frames.
	if not rebuilds.is_empty():
		var tpos := _target_position()
		rebuilds.sort_custom(func(a: Dictionary, b: Dictionary) -> bool:
			var na: Node3D = a.node
			var nb: Node3D = b.node
			return na.global_position.distance_squared_to(tpos) < nb.global_position.distance_squared_to(tpos))
		var n := mini(rebuilds.size(), 8)
		for i in n:
			var entry: Dictionary = rebuilds[i]
			var node = entry.node
			var lod: int = entry.lod
			node.lod = lod
			node.collision_enabled = collision_enabled and lod <= 1
			node.build()

func _drain_pending() -> void:
	if _pending.is_empty():
		return
	var p := _target_position()
	var tcell := Vector2i(floori(p.x / chunk_size), floori(p.z / chunk_size))
	# Pop the nearest pending cell first so the ground right around the
	# aircraft fills in immediately and far rings stream in behind it.
	# Budget by mesh cost: near LOD-0 chunks are 33×33, far LOD-3 chunks only
	# ~6×6, so far rings stream dozens of chunks per frame while near ones
	# still land smoothly.
	var vert_budget := 15000
	var max_chunks := 240
	var built := 0
	while not _pending.is_empty() and vert_budget > 0 and built < max_chunks:
		var best_i := 0
		var best_d := 0x7FFFFFFF
		for i in _pending.size():
			var c: Vector2i = _pending[i].cell
			var d := maxi(absi(c.x - tcell.x), absi(c.y - tcell.y))
			if d < best_d:
				best_d = d
				best_i = i
			if best_d == 0:
				break
		var task: Dictionary = _pending[best_i]
		_pending.remove_at(best_i)
		var key: String = task.key
		_queued.erase(key)
		var step_len := 1 if int(task.lod) <= 0 else 1 << mini(int(task.lod), 5)
		var side := (resolution - 1) / step_len + 1
		vert_budget -= side * side
		_spawn_chunk(task.cell, int(task.lod))
		built += 1

func _spawn_chunk(cell: Vector2i, lod: int) -> void:
	var key := _key(cell)
	if _chunks.has(key):
		return
	var chunk = ChunkScript.new()
	chunk.name = "Chunk_%d_%d" % [cell.x, cell.y]
	chunk.chunk_size = chunk_size
	chunk.resolution = resolution
	chunk.lod = lod
	chunk.material = _material
	# Only near chunks get concave collision bodies: cooking thousands of
	# far-field shapes stalls the streamer (holes) for geometry the aircraft
	# can never touch. LOD promotion rebuilds the chunk with collision.
	chunk.collision_enabled = collision_enabled and lod <= 1
	chunk.sample_fn = Callable(self, "sample_height")
	chunk.colour_fn = Callable(self, "sample_colour")
	# §4 vegetation (visual-only): biome scatter per chunk.
	chunk.vegetation_fn = Callable(self, "vegetation_fn")
	chunk.vegetation_meshes = get_vegetation_meshes()
	chunk.vegetation_density = vegetation_density
	chunk.vegetation_seed = noise_seed
	chunk.world_cell = Vector2(cell.x * chunk_size, cell.y * chunk_size)
	add_child(chunk)
	chunk.global_position = Vector3(cell.x * chunk_size, 0.0, cell.y * chunk_size)
	chunk.build()
	_chunks[key] = chunk

func _lod_for(dist: int) -> int:
	if lod_rings.is_empty():
		return 0
	var lod := 0
	for ring: int in lod_rings:
		if dist >= int(ring):
			lod += 1
	return clampi(lod, 0, 3)

func _key(cell: Vector2i) -> String:
	return "%d:%d" % [cell.x, cell.y]

func _cell_from_key(key: String) -> Vector2i:
	var parts := key.split(":")
	return Vector2i(int(parts[0]), int(parts[1]))

# ----------------------------------------------------------------------- #
#  Physics bridge — coarse height grid pushed to the Rust FlightSimNode    #
# ----------------------------------------------------------------------- #

func _update_physics_grid() -> void:
	if not physics_grid_enabled:
		return
	if physics_grid_callback.is_null() or not physics_grid_callback.is_valid():
		return
	if target == null:
		return
	var p := _target_position()
	var c := Vector2(p.x, p.z)

	if _grid_fill == -1:
		# Hysteresis: only recenter once the aircraft has left the inner
		# quarter of the grid. The old threshold (2 cells) retriggered
		# almost continuously at flight speeds, spamming configure_terrain.
		var recenter_dist := maxf(physics_spacing * 2.0, physics_half_extent * 0.25)
		if _grid_has_center and c.distance_to(_grid_center) < recenter_dist:
			return
		_grid_has_center = true
		_grid_center = Vector2(
			floorf(c.x / physics_spacing) * physics_spacing,
			floorf(c.y / physics_spacing) * physics_spacing
		)
		_grid_n = int(physics_half_extent * 2.0 / physics_spacing) + 1
		_grid_heights = PackedFloat64Array()
		_grid_heights.resize(_grid_n * _grid_n)
		_grid_water = PackedFloat64Array()
		_grid_water.resize(_grid_n * _grid_n)
		_grid_fill = 0
		return

	var north0 := _grid_center.x - physics_half_extent
	var east0 := _grid_center.y - physics_half_extent
	var budget := 2048
	while _grid_fill < _grid_n * _grid_n and budget > 0:
		var x := _grid_fill % _grid_n
		var z := _grid_fill / _grid_n
		var wx := north0 + x * physics_spacing
		var wz := east0 + z * physics_spacing
		_grid_heights[z * _grid_n + x] = sample_height(wx, wz)
		_grid_water[z * _grid_n + x] = water_depth(wx, wz)
		_grid_fill += 1
		budget -= 1
	if _grid_fill >= _grid_n * _grid_n:
		physics_grid_callback.call(north0, east0, physics_spacing, _grid_n, _grid_n, _grid_heights, _grid_water)
		_grid_fill = -1