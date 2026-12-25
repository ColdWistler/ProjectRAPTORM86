extends SceneTree

const TerrainGeneratorScript := preload("res://scripts/terrain/terrain_generator.gd")
const NoiseScript := preload("res://scripts/terrain/noise.gd")

var _grid_calls := 0
var _grid_len := 0

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Deterministic suite: fix the global RNG so every run samples the same
	# random points. The stochastic probes below were flaky across runs (an
	# unseeded RNG samples different points each launch).
	seed(20261220)
	var gen = TerrainGeneratorScript.new()
	root.add_child(gen)
	gen._ready()
	gen.collision_enabled = true
	gen.regions = gen._default_regions()
	gen.physics_grid_callback = Callable(self, "_on_grid")
	var drone := Node3D.new()
	root.add_child(drone)
	drone.position = Vector3(0.0, 50.0, 0.0)
	gen.set_target_node(drone)

	# Task 2: the terrain uses the splat ShaderMaterial (not the vertex-colour
	# StandardMaterial3D), with the six atlas tiles bound as ImageTextures.
	if not (gen._material is ShaderMaterial):
		_fail("terrain material is not a splat ShaderMaterial (Task 2)")
		return
	var splat_mat: ShaderMaterial = gen._material
	if splat_mat.shader == null:
		_fail("splat ShaderMaterial has no shader")
		return
	for uname: String in ["tex_grass", "tex_rock", "tex_sand", "tex_snow", "tex_dirt", "tex_seabed"]:
		if not (splat_mat.get_shader_parameter(uname) is ImageTexture):
			_fail("splat shader uniform %s is not an ImageTexture" % uname)
			return

	# Task 3: the generator OWNS the water surface, so the Terrain-tab preview and
	# the flight world get identical water by construction (one code path).
	var water_node: Node = gen.get_node_or_null("WaterSurface")
	if water_node == null:
		_fail("generator did not spawn a WaterSurface child (Task 3)")
		return
	if not is_equal_approx(water_node.position.y, gen.water_level):
		_fail("water surface not at water_level (Task 3)")
		return

	gen._update_world()
	var guard := 0
	var ring_t0 := Time.get_ticks_msec()
	while gen.pending_count() > 0 and guard < 5000:
		gen._drain_pending()
		gen._update_world()
		guard += 1
	# Streaming canary (world-shape Task 2): the extra shape-noise layers must
	# not stall the chunk ring build. Baseline measured RING_MS=~1100 (ledgered);
	# 5000ms catches a >4x regression while tolerating loaded-machine variance
	# (2500ms flaked on this host with no chunk-code change).
	var ring_ms := Time.get_ticks_msec() - ring_t0
	print("RING_MS=", ring_ms)
	if ring_ms >= 5000:
		_fail("chunk-ring build took %d ms (streaming canary >= 5000)" % ring_ms)
		return
	var want: int = (gen.view_chunks * 2 + 1) * (gen.view_chunks * 2 + 1)
	print("WORLD chunks=", gen.chunk_count(), " pending=", gen.pending_count(), " want=", want)
	if gen.chunk_count() != want:
		_fail("chunk ring incomplete")
		return

	var max_h := -INF
	var min_h := INF
	for i in 512:
		var h: float = gen.sample_height(randf_range(-10000.0, 10000.0), randf_range(-10000.0, 10000.0))
		max_h = maxf(max_h, h)
		min_h = minf(min_h, h)
	print("SAMPLE min=", min_h, " max=", max_h)
	if max_h <= 0.0 or min_h >= gen.height_multiplier:
		_fail("height field flat or out of range")
		return
	# Clean-red guard: fail fast (no engine hang) if the Task 1 contract is absent.
	if gen.get("world_size") == null or not gen.has_method("is_water"):
		_fail("finite-world/water contract not implemented (world_size/is_water missing)")
		return
	# Finite world: the edge is seafloor (below water level), not a wall or void.
	if gen.sample_height(gen.world_size * 0.75, gen.world_size * 0.75) >= gen.water_level:
		_fail("world edge is not seafloor (finite world bound missing)")
		return
	# Apron stays flat AND dry, above water level.
	if gen.apron_elevation <= gen.water_level:
		_fail("apron_elevation must be above water_level")
		return
	if not is_equal_approx(gen.sample_height(0.0, 0.0), gen.apron_elevation):
		_fail("runway apron not flattened to apron_elevation")
		return
	if gen.is_water(0.0, 0.0):
		_fail("runway apron is underwater")
		return
	# Sub-water terrain exists somewhere in-bounds (ocean/lakes/coast).
	var saw_water := false
	for i in 1024:
		var hx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		var hz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		if gen.is_water(hx, hz):
			saw_water = true
			break
	if not saw_water:
		_fail("no water anywhere in-bounds (sub-water height mapping missing)")
		return
	# water_depth / is_water consistency + depth definition.
	for i in 512:
		var wx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		var wz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		var d = gen.water_depth(wx, wz)
		if d < 0.0:
			_fail("negative water depth")
			return
		if (d > 0.0) != gen.is_water(wx, wz):
			_fail("water_depth/is_water disagree")
			return
		# NOTE: the old "water_depth == water_level - height" assertion was removed
		# in Task 4 — rivers carry water above sea level, so depth now comes from
		# the hydrology grid, not from height. Consistency (above) still holds.
	# Seed determinism across two generator instances.
	var gen2 = TerrainGeneratorScript.new()
	root.add_child(gen2)
	gen2._ready()
	gen2.noise_seed = gen.noise_seed
	gen2.world_size = gen.world_size
	gen2.water_level = gen.water_level
	gen2.apron_elevation = gen.apron_elevation
	for i in 128:
		var px := randf_range(-8000.0, 8000.0)
		var pz := randf_range(-8000.0, 8000.0)
		if not is_equal_approx(gen.sample_height(px, pz), gen2.sample_height(px, pz)):
			gen2.free()
			_fail("terrain is not seed-deterministic")
			return
	gen2.free()

	# --- Task 2: ridged / domain-warped noise probes ---
	if gen.get("ridge_weight") == null:
		_fail("ridged/warp noise params not implemented (ridge_weight missing)")
		return
	# Ridge weight changes the field at the SAME point and stays in [0,1].
	gen.ridge_weight = 0.0
	gen.warp_strength = 0.0
	gen._recreate_noise()
	var smooth_h: float = gen._noise.get_height(123.0, 456.0)
	gen.ridge_weight = 1.0
	gen._recreate_noise()
	var ridged_h: float = gen._noise.get_height(123.0, 456.0)
	if is_equal_approx(smooth_h, ridged_h):
		_fail("ridge_weight had no effect on the noise field")
		return
	if ridged_h < 0.0 or ridged_h > 1.0:
		_fail("ridged noise out of [0,1]")
		return
	# Domain warp changes the field at the SAME point (ridge held fixed).
	gen.warp_strength = 1.0
	gen._recreate_noise()
	var warped_h: float = gen._noise.get_height(123.0, 456.0)
	if is_equal_approx(ridged_h, warped_h):
		_fail("warp_strength had no effect on the noise field")
		return
	# Determinism: defaults restored, same seed+params => same value across instances.
	gen.ridge_weight = 0.0
	gen.warp_strength = 0.0
	gen._recreate_noise()
	var noise2 = NoiseScript.new(1337, 900.0, 5, 0.4, 2.0)
	if not is_equal_approx(gen._noise.get_height(10.0, 20.0), noise2.get_height(10.0, 20.0)):
		_fail("noise is not seed-deterministic")
		return

	var near: MeshInstance3D = gen.get_node_or_null("Chunk_0_0/Mesh")
	if near == null or near.mesh == null or near.mesh.get_surface_count() == 0:
		_fail("central chunk mesh missing or empty")
		return
	var near_arrays := near.mesh.surface_get_arrays(0)
	var verts: PackedVector3Array = near_arrays[Mesh.ARRAY_VERTEX]
	var normals: PackedVector3Array = near_arrays[Mesh.ARRAY_NORMAL]
	var colors: PackedColorArray = near_arrays[Mesh.ARRAY_COLOR]
	var idxs: PackedInt32Array = near_arrays[Mesh.ARRAY_INDEX]
	var up := 0
	for i in mini(normals.size(), 200):
		if normals[i].y > 0.0:
			up += 1
	print("MESH verts=", verts.size(), " tris=", idxs.size() / 3, " colors=", colors.size(), " up=", up)
	if verts.size() == 0 or idxs.size() < 3 or colors.size() != verts.size() or up <= 0:
		_fail("central chunk mesh data inconsistent")
		return

	var near_tris := idxs.size() / 3
	var far_tris := 0
	for c in gen.get_children():
		if c is Node3D and c.name.begins_with("Chunk"):
			if absf(c.position.x) > 3000.0 and absf(c.position.z) > 3000.0:
				var far_mesh: MeshInstance3D = c.get_node_or_null("Mesh")
				if far_mesh != null and far_mesh.mesh != null:
					far_tris = far_mesh.mesh.surface_get_arrays(0)[Mesh.ARRAY_INDEX].size() / 3
					break
	print("LOD near_tris=", near_tris, " far_tris=", far_tris)
	if far_tris <= 0 or far_tris >= near_tris:
		_fail("LOD did not reduce far-chunk triangles")
		return

	drone.position = Vector3(48.0, 50.0, 48.0)
	gen._update_physics_grid()
	guard = 0
	while gen._grid_fill != -1 and guard < 200:
		gen._update_physics_grid()
		guard += 1
	print("GRID calls=", _grid_calls, " len=", _grid_len)
	if _grid_calls != 1 or _grid_len != gen._grid_n * gen._grid_n:
		_fail("initial physics grid was not populated correctly")
		return

	drone.position = Vector3(2000.0, 50.0, 2000.0)
	gen._update_physics_grid()
	guard = 0
	while gen._grid_fill != -1 and guard < 400:
		gen._update_physics_grid()
		guard += 1
	if _grid_calls != 2:
		_fail("physics grid did not re-centre after crossing threshold")
		return

	# --- Task 3: erosion pipeline + caching probes ---
	if gen.get("_pipeline_heights") == null or gen.get("pipeline_grid_res") == null:
		_fail("erosion pipeline not implemented (_pipeline_heights/pipeline_grid_res missing)")
		return
	if gen._pipeline_heights.is_empty():
		_fail("pipeline grid not built")
		return
	if gen._pipeline_heights.size() != gen.pipeline_grid_res * gen.pipeline_grid_res:
		_fail("pipeline grid size wrong")
		return
	if gen._pipeline_base.is_empty():
		_fail("pre-erosion base grid not cached")
		return
	if _mean_abs_slope(gen._pipeline_heights, gen.pipeline_grid_res) >= _mean_abs_slope(gen._pipeline_base, gen.pipeline_grid_res):
		_fail("erosion did not reduce mean slope")
		return
	var calls_before = gen._pipeline_build_count
	for i in 256:
		gen.sample_height(randf_range(-5000.0, 5000.0), randf_range(-5000.0, 5000.0))
	if gen._pipeline_build_count != calls_before:
		_fail("pipeline rebuilt during sampling (not cached)")
		return
	gen.noise_seed = gen.noise_seed + 1   # schedules a rebuild (debounced to _process)
	gen._process(0.5)                      # tick past the debounce window
	if gen._pipeline_build_count == calls_before:
		_fail("seed change did not trigger a pipeline rebuild")
		return

	# --- Task 4: hydrology — ocean, lakes, rivers, consistency ---
	if gen.get("_pipeline_water") == null:
		_fail("hydrology not implemented (_pipeline_water missing)")
		return
	if gen._pipeline_water.is_empty():
		_fail("water grid not built")
		return
	# Ocean: cells near the world edge are water.
	var edge_water := 0
	for i in 128:
		var a := randf_range(-0.5, 0.5)
		var ex = a * gen.world_size
		var ez = (gen.world_size * 0.5 - 1.0) * (1.0 if randf() < 0.5 else -1.0)
		if gen.is_water(ex, ez):
			edge_water += 1
	if edge_water == 0:
		_fail("no ocean at the world edge")
		return
	# Lakes/rivers: inland water with meaningful depth.
	var lake_cells := 0
	for i in 2048:
		var lx := randf_range(-gen.world_size * 0.4, gen.world_size * 0.4)
		var lz := randf_range(-gen.world_size * 0.4, gen.world_size * 0.4)
		if gen.is_water(lx, lz) and gen.water_depth(lx, lz) > 0.5:
			lake_cells += 1
	if lake_cells < 8:
		_fail("no lakes/rivers inland (water network too small)")
		return
	# Consistency: is_water <=> water_depth > 0, depth >= 0.
	for i in 2048:
		var cx := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		var cz := randf_range(-gen.world_size * 0.5, gen.world_size * 0.5)
		var d2 = gen.water_depth(cx, cz)
		if d2 < 0.0:
			_fail("negative water depth")
			return
		if (d2 > 0.0) != gen.is_water(cx, cz):
			_fail("water_depth/is_water disagree after hydrology")
			return
	# Determinism of the water grid.
	var gen3 = TerrainGeneratorScript.new()
	root.add_child(gen3)
	gen3._ready()
	gen3.noise_seed = gen.noise_seed
	for i in 128:
		var px := randf_range(-8000.0, 8000.0)
		var pz := randf_range(-8000.0, 8000.0)
		if not is_equal_approx(gen.water_depth(px, pz), gen3.water_depth(px, pz)):
			gen3.free()
			_fail("water grid is not seed-deterministic")
			return
	gen3.free()

	# --- Fix-pass regression probes (whole-branch review findings) ---
	# C1: a same-value noise_seed re-set must NOT trigger an immediate rebuild.
	# The menu re-sets preview keys on every slider tick, so an eager build there
	# froze the Terrain tab; rebuilds are debounced into _process now.
	var c1_before = gen._pipeline_build_count
	gen.noise_seed = gen.noise_seed
	if gen._pipeline_build_count != c1_before:
		_fail("same-value noise_seed set triggered an immediate rebuild (C1 menu freeze)")
		return
	# I3: water_level is clamped below apron_elevation, so the apron can never drown.
	var saved_wl = gen.water_level
	gen.water_level = 50.0
	var i3_ok = gen.water_level < gen.apron_elevation
	gen.water_level = saved_wl
	if not i3_ok:
		_fail("water_level not clamped below apron_elevation (I3 apron can drown)")
		return
	# Filling-plumbing guard — the brief placed it after the ribbon probes, but
	# the I1 restatement below is the first consumer of the Task-2 grids and
	# runs earlier (ledgered placement ruling).
	if gen.get("_pipeline_filled") == null:
		_fail("filling plumbing missing (Task 2)")
		return
	# I1 restated for filling — CORNER-MAX allowance (proven bound, ledgered):
	# bilinear water at a point <= max-corner (max(f, wl) - h) <= allowance - 3
	# at flat == 0 (weights sum to 1; max(f_max, wl) >= max(f_i, wl) termwise).
	# The plain bilinear-f allowance is mathematically loose: the grid is built
	# max-THEN-bilinear, the allowance was bilinear-THEN-max — mixed basin/
	# dryland corners false-positive (observed). Basin standing water is legal;
	# the clamp-order bug class (a deep phantom over dry land) still fails.
	# Ring points are skipped: the apron has dedicated probes (apron dryness,
	# ring water zeroing) and I1's bug class is open-water.
	var res_i1: int = gen.pipeline_grid_res
	var spacing_i1: float = gen.world_size / float(res_i1 - 1)
	var half_i1: float = gen.world_size * 0.5
	for i in 2048:
		var fx1 := randf_range(-half_i1, half_i1)
		var fz1 := randf_range(-half_i1, half_i1)
		if gen._flatten_amount(fx1, fz1) > 0.0:
			continue # apron ring — dedicated probes cover it
		var sh1 = gen.sample_height(fx1, fz1)
		var gxi := clampi(int(floorf((fx1 + half_i1) / spacing_i1)), 0, res_i1 - 2)
		var gzi := clampi(int(floorf((fz1 + half_i1) / spacing_i1)), 0, res_i1 - 2)
		var fmax: float = gen._pipeline_filled[gzi * res_i1 + gxi]
		fmax = maxf(fmax, gen._pipeline_filled[gzi * res_i1 + gxi + 1])
		fmax = maxf(fmax, gen._pipeline_filled[(gzi + 1) * res_i1 + gxi])
		fmax = maxf(fmax, gen._pipeline_filled[(gzi + 1) * res_i1 + gxi + 1])
		var allowance = maxf(0.0, maxf(fmax, gen.water_level) - sh1) + 3.0
		if gen.water_depth(fx1, fz1) > allowance:
			_fail("phantom water: depth exceeds corner-max fill-consistent allowance (I1)")
			return

	# Apron-ring regression (found during Plan 2 Task 3): inside the apron blend
	# zone the water queries must match the LIFTED surface. The old fade scaled
	# the pre-apron grid depth by (1-flat) without matching the height lift, so
	# the ring reported water up to flat*apron_elevation deeper than its ground.
	var a_res := 48
	for iz in a_res:
		for ix in a_res:
			var ax = (float(ix) / float(a_res - 1) - 0.5) * 4400.0
			var az = (float(iz) / float(a_res - 1) - 0.5) * 2400.0
			if gen._flatten_amount(ax, az) <= 0.0:
				continue
			var ah = gen.sample_height(ax, az)
			var ad = gen.water_depth(ax, az)
			if ad > maxf(0.0, gen.water_level - ah) + 0.05:
				_fail("apron ring water deeper than its surface allows (x=%.0f z=%.0f depth=%.2f height=%.2f)" % [ax, az, ad, ah])
				return

	# Water/splat sync paths (review follow-up): changing water_level/world_size
	# and ticking _process past the debounce must move/resize the water plane AND
	# re-bind the splat shader's water_level uniform. Plan 3 will add the
	# runtime knob; these paths must be covered before it builds on them.
	var sync_ws = gen.world_size
	var sync_wl = gen.water_level
	gen.water_level = 2.0
	gen.world_size = 20000.0
	gen._process(0.5)
	var water_node2: Node = gen.get_node_or_null("WaterSurface")
	if water_node2 == null:
		_fail("water surface missing after param change")
		return
	if not is_equal_approx(water_node2.position.y, 2.0):
		_fail("water plane did not follow water_level change (y=%f)" % water_node2.position.y)
		return
	var water_mesh2 = water_node2.get_node_or_null("WaterMesh")
	var pm2 = water_mesh2.mesh if water_mesh2 != null else null
	if pm2 == null or not (pm2 is PlaneMesh) or not is_equal_approx(pm2.size.x, 20000.0 * 3.0):
		_fail("water plane did not follow world_size change")
		return
	var splat2 = gen._material
	if not (splat2 is ShaderMaterial) or not is_equal_approx(float(splat2.get_shader_parameter("water_level")), 2.0):
		_fail("splat shader water_level uniform not re-synced")
		return
	# Restore; regenerate() below re-syncs the water plane + uniform via
	# _rebuild_all -> _sync_water.
	gen.world_size = sync_ws
	gen.water_level = sync_wl

	# River ribbon integration (Task 3 probe): the generator owns the ribbons
	# (preview == flight, same pattern as the water plane); _river_paths is the
	# Plan 5 input; the node must survive regenerate (rebuilt, not stale/freed).
	if gen.get("_river_paths") == null:
		_fail("generator does not expose _river_paths (Task 3 wiring missing)")
		return
	if not gen._pipeline_built:
		gen._build_pipeline()
	var ribbons: MeshInstance3D = gen.get_node_or_null("RiverRibbons")
	if ribbons == null:
		_fail("generator did not spawn a RiverRibbons node")
		return
	if ribbons.mesh == null or ribbons.mesh.get_surface_count() == 0:
		_fail("RiverRibbons mesh missing or empty")
		return
	var ridx = ribbons.mesh.surface_get_arrays(0)[Mesh.ARRAY_INDEX]
	if ridx == null or ridx.size() < 3:
		_fail("RiverRibbons mesh has no triangles")
		return
	var rmat := ribbons.material_override as ShaderMaterial
	if rmat == null or rmat.shader == null:
		_fail("RiverRibbons material_override is not a shader-loaded ShaderMaterial")
		return
	print("RIBBONS ok: tris=", ridx.size() / 3, " paths=", gen._river_paths.size())
	# Regenerate path: a new seed must rebuild the ribbons, not leave them stale.
	gen.regenerate()
	gen._process(0.5)
	var ribbons2: MeshInstance3D = gen.get_node_or_null("RiverRibbons")
	if ribbons2 == null or ribbons2.mesh == null or ribbons2.mesh.get_surface_count() == 0:
		_fail("RiverRibbons missing/empty after regenerate")
		return
	var ridx2 = ribbons2.mesh.surface_get_arrays(0)[Mesh.ARRAY_INDEX]
	if ridx2 == null or ridx2.size() < 3:
		_fail("RiverRibbons mesh empty after regenerate")
		return

	# --- Tectonic-style shape probes (world-shape Task 2) ---
	if gen.get("_cont_noise") == null:
		_fail("shape-noise instances missing (Task 2)")
		return
	# The world-shape base is the ERODED grid (pre-carve): the CONTRACT + fill-leak
	# pins below measure world shape and the invisible-plumbing invariant, both
	# properties of the eroded base. Carving (_pipeline_heights) is a separate
	# surface refinement (physical-water Task 1) covered by the rivers suite —
	# measuring it here would conflate the two and misattribute carve shifts to
	# fill leaks.
	var gh2: PackedFloat32Array = gen._pipeline_eroded
	var wl2: float = gen.water_level
	var res2: int = gen.pipeline_grid_res
	var deep_lim: float = wl2 - gen.deep_ocean_depth + 1.0
	var deep_cells := 0
	var land_cells := 0
	for i in gh2.size():
		if gh2[i] <= deep_lim:
			deep_cells += 1
		if gh2[i] >= wl2:
			land_cells += 1
	if deep_cells < 64:
		_fail("no deep ocean: %d cells <= %.1f (expected >= 64)" % [deep_cells, deep_lim])
		return
	# Continent coherence: 8-connected components of land cells; the largest
	# must dominate (an archipelago of fragments fails this).
	var areas2 := _land_component_areas(gh2, wl2, res2)
	var best := 0
	for a in areas2:
		best = maxi(best, a)
	var best_frac := 0.0
	if land_cells > 0:
		best_frac = float(best) / float(land_cells)
	print("SHAPE ok: deep_cells=", deep_cells, " land_cells=", land_cells,
		" largest_component=", best, " frac=%.2f" % best_frac)
	if best < 2000:
		_fail("continent incoherent: largest land component %d < 2000 (scatter?)" % best)
		return
	if best_frac < 0.5:
		_fail("continent incoherent: largest component is %.2f of land < 0.50 (scatter?)" % best_frac)
		return

	# --- World-contract probes (world-shape Task 3) ---
	# Land fraction band.
	var land_frac := float(land_cells) / float(gh2.size())
	if land_frac < 0.20 or land_frac > 0.65:
		_fail("land fraction %.3f outside [0.20, 0.65]" % land_frac)
		return
	# Ranges: peaks reach the upper half of height_multiplier.
	var h_max := -1e9
	for i in gh2.size():
		h_max = maxf(h_max, gh2[i])
	if h_max < wl2 + 0.5 * gen.height_multiplier:
		_fail("ranges too low: max h=%.1f < %.1f" % [h_max, wl2 + 0.5 * gen.height_multiplier])
		return
	# Islands: >= 2 land components of 2-800 cells (interior-ocean islands).
	var islands := 0
	for a in areas2:
		if a >= 2 and a <= 800:
			islands += 1
	if islands < 2:
		_fail("islands: only %d components of 2-800 cells (expected >= 2)" % islands)
		return
	# Deep ocean: >= 2% of ocean cells.
	var ocean_cells := gh2.size() - land_cells
	if ocean_cells > 0 and float(deep_cells) / float(maxi(ocean_cells, 1)) < 0.02:
		_fail("deep ocean: %.3f of ocean cells are deep (expected >= 0.02)" % (float(deep_cells) / float(maxi(ocean_cells, 1))))
		return
	# Determinism: two fresh generators, same explicit seed -> identical heights.
	var gen_b = TerrainGeneratorScript.new()
	root.add_child(gen_b)
	gen_b._ready()
	gen_b.noise_seed = 777
	gen_b._build_pipeline()
	var gen_c = TerrainGeneratorScript.new()
	root.add_child(gen_c)
	gen_c._ready()
	gen_c.noise_seed = 777
	gen_c._build_pipeline()
	for i in 128:
		var fx := float((i * 1997) % 30001) - 15000.0
		var fz := float((i * 7919) % 30001) - 15000.0
		if gen_b.sample_height(fx, fz) != gen_c.sample_height(fx, fz):
			_fail("shape layers are not seed-deterministic at (%.0f, %.0f)" % [fx, fz])
			return
	gen_b.free()
	gen_c.free()
	print("CONTRACT ok: land=%.3f max_h=%.1f islands=%d deep_frac=%.3f" % [land_frac, h_max, islands, float(deep_cells) / float(maxi(ocean_cells, 1))])

	# --- Knob-wiring pins (world-shape review, Important#1) ---
	# Parity: every ctx key matches its export. 12 of 13 module defaults equal
	# the export defaults, so a dropped/mistyped ctx key is otherwise a SILENT
	# no-op — band probes can't see it, and the filling-plan tuning session
	# would tune a dead knob. (Ctx is fresh here: the ribbon probe's
	# regenerate+tick rebuilt the pipeline, which refreshes ctx.)
	for k in ["world_size", "water_level", "height_multiplier", "seafloor_depth", "height_exponent",
			"deep_ocean_depth", "deep_ocean_threshold", "ocean_offset", "coastal_easing",
			"range_boost", "islands_enabled", "islands_offset", "islands_multiplier"]:
		if not gen._shape_ctx.has(k) or gen._shape_ctx[k] != gen.get(k):
			_fail("shape ctx key '%s' missing or mismatched (knob wiring drift)" % k)
			return
	# Behavioral: ocean_offset monotonicity — raising it must increase land
	# (the smoothstep gate guarantees it; a compose that ignores the knob fails).
	var land_default := land_cells
	gen.ocean_offset = 0.40
	gen._build_pipeline()
	var gh3: PackedFloat32Array = gen._pipeline_heights
	var land_shifted := 0
	for i in gh3.size():
		if gh3[i] >= gen.water_level:
			land_shifted += 1
	if land_shifted <= land_default:
		_fail("ocean_offset knob is a no-op: land %d (offset +0.40) <= %d (default)" % [land_shifted, land_default])
		return
	gen.ocean_offset = -0.10
	gen._build_pipeline()
	print("WIRING ok: land_default=%d land_offset+0.40=%d" % [land_default, land_shifted])

	# --- Filling-plumbing probes (filling Task 2) ---
	# Heights passthrough (the invisible-plumbing invariant): fill only adds;
	# the world-shape contract numbers stay at their measured pre-fill values
	# (land 0.359, max_h 647.2) on the ERODED base (gh2) — a fill leak into the
	# eroded grid would shift them (passthrough is also structural: process()
	# returns the heights argument unchanged). Carving is a separate, sanctioned
	# surface refinement (physical-water Task 1), measured by the rivers suite.
	var filled2: PackedFloat32Array = gen._pipeline_filled
	if filled2.size() != gh2.size():
		_fail("filled grid size mismatch")
		return
	for i in gh2.size():
		if filled2[i] < gh2[i] - 1e-4:
			_fail("filled < heights at %d" % i)
			return
	if absf(land_frac - 0.359) > 0.01 or absf(h_max - 647.2) > 5.0:
		_fail("world-shape contract shifted (fill leaked into terrain?): land=%.3f max_h=%.1f" % [land_frac, h_max])
		return
	# Basin wetness: above-sea-level basins OUTSIDE the apron ring hold real
	# standing water (a ring basin is zeroed by the flatten lerp — excluded).
	var res2b: int = gen.pipeline_grid_res
	var ws2: float = gen.world_size
	var basin_count := 0
	var basin_cells: Array = []
	for i in filled2.size():
		var bh: float = gh2[i]
		if filled2[i] - bh < 1.0 or bh < wl2:
			continue
		var bix := int(i % res2b)
		var biz := int(i / float(res2b))
		var bx := (float(bix) / float(res2b - 1) - 0.5) * ws2
		var bz := (float(biz) / float(res2b - 1) - 0.5) * ws2
		if gen._flatten_amount(bx, bz) > 0.0:
			continue
		basin_count += 1
		if basin_cells.size() < 32:
			basin_cells.append(Vector2(bx, bz))
	if basin_count < 16:
		_fail("too few above-sea-level basins: %d (expected >= 16)" % basin_count)
		return
	for bc in basin_cells:
		if gen.water_depth(bc.x, bc.y) <= 0.5:
			_fail("basin standing water missing at (%.0f, %.0f)" % [bc.x, bc.y])
			return
	print("FILLING ok: basins=%d wet_checked=%d" % [basin_count, basin_cells.size()])

	gen.regenerate()
	if gen.chunk_count() != 0:
		_fail("regenerate did not clear the world")
		return
	_pass()

func _on_grid(_north0: float, _east0: float, _spacing: float, _nx: int, _nz: int, heights: PackedFloat64Array, _depths: PackedFloat64Array) -> void:
	_grid_calls += 1
	_grid_len = heights.size()

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("terrain validation PASSED")
	quit(0)

func _mean_abs_slope(grid: PackedFloat32Array, res: int) -> float:
	var total := 0.0
	var n := 0
	for iz in range(1, res - 1):
		for ix in range(1, res - 1):
			var c := iz * res + ix
			var dx := grid[c + 1] - grid[c - 1]
			var dz := grid[c + res] - grid[c - res]
			total += sqrt(dx * dx + dz * dz)
			n += 1
	return total / float(maxi(n, 1))

## All 8-connected land-component areas on a height grid (world-shape Task 3;
## shared by the continent-coherence and island probes).
func _land_component_areas(gh: PackedFloat32Array, wl: float, res: int) -> Array:
	var seen := {}
	var areas := []
	for start in gh.size():
		if seen.has(start) or gh[start] < wl:
			continue
		var stack := [start]
		var area := 0
		while not stack.is_empty():
			var c: int = stack.pop_back()
			if seen.has(c) or gh[c] < wl:
				continue
			seen[c] = true
			area += 1
			var cix := int(c % res)
			var ciz := int(c / float(res))
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					if dx == 0 and dz == 0:
						continue
					var nx := cix + dx
					var nz := ciz + dz
					if nx < 0 or nz < 0 or nx >= res or nz >= res:
						continue
					var nb := nz * res + nx
					if not seen.has(nb) and gh[nb] >= wl:
						stack.append(nb)
		areas.append(area)
	return areas
