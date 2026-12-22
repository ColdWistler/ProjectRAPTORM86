extends SceneTree
## Headless validation for traced river reaches + the ribbon mesh (filling
## Task 3). The synthetic walker is retired; rivers trace from the filled-grid
## D8 network. Property-based invariants from the tracer's contract:
##   - every non-blocked river cell claimed EXACTLY once (coverage)
##   - reaches strictly descend on the trace surface
##   - valid terminations (border / standing water / confluence / blocked)
##   - >= 1 reach reaches standing water or the border (the plan's point)
##   - determinism: same grids => identical reaches
##   - width_for contract + retirement pin
##   - mesh: Chaikin x2 structure (16n-16 verts per n-cell reach), every
##     vertex rides bilinear(filled)+LIFT at its own xz, width monotone
##     downstream, meander deviation bounded (Task-4 ruling #5)

const TerrainGeneratorScript := preload("res://scripts/terrain/terrain_generator.gd")
const TerrainHydrologyScript := preload("res://scripts/terrain/hydrology.gd")
const RIBBONS_PATH := "res://scripts/terrain/river_ribbons.gd"

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	var ribbons_script = load(RIBBONS_PATH)
	if ribbons_script == null:
		_fail("river_ribbons.gd failed to load")
		return
	if not ribbons_script.has_method("trace_rivers"):
		_fail("RiverRibbons.trace_rivers not implemented (Task 3)")
		return

	# --- Section 1: synthetic dendritic valley (tracer invariants) ---
	# Funnel: h = 200 - 5*iz + 10*|ix-8| on 16x16 — walls steepest-descent
	# valley-ward, the trunk (ix=8) flows south to the border. Accumulation
	# crosses the threshold (4) forming west/east wall bands + the trunk;
	# heads spawn reaches; the first trunk-claiming reach makes the rest
	# terminate at confluences. Hand-derived: longest reach ~20 cells.
	var res_s := 16
	var heights_s := PackedFloat32Array()
	heights_s.resize(res_s * res_s)
	for iz in res_s:
		for ix in res_s:
			heights_s[ix + iz * res_s] = 200.0 - 5.0 * iz + 10.0 * absf(ix - 8)
	var wl_s := -1000.0
	var rng := RandomNumberGenerator.new()
	rng.seed = 42
	var filled_s = TerrainHydrologyScript.fill(heights_s, wl_s, res_s)
	var hydro_s: Dictionary = TerrainHydrologyScript.process(heights_s, filled_s, res_s, 100.0, wl_s, rng)
	var outlet_s: PackedInt32Array = hydro_s["outlet"]
	var accum_s: PackedFloat64Array = hydro_s["accumulation"]
	var thr_s: float = hydro_s["river_threshold"]
	var no_block := func(_cell: int) -> bool:
		return false
	var reaches_s: Array = ribbons_script.trace_rivers(filled_s, wl_s, outlet_s, accum_s, thr_s, no_block)
	if reaches_s.is_empty():
		_fail("synthetic funnel produced no reaches")
		return
	if not _check_invariants(reaches_s, filled_s, heights_s, outlet_s, accum_s, thr_s, wl_s, no_block, res_s, "synthetic"):
		return
	var confluences := _confluence_count(reaches_s, outlet_s)
	if confluences < 1:
		_fail("synthetic grid has no confluence terminations (dendritic pin)")
		return
	var longest_s := 0
	for r in reaches_s:
		longest_s = maxi(longest_s, r.size())
	if longest_s < 4:
		_fail("synthetic: no reach of length >= 4 (longest=%d)" % longest_s)
		return
	print("SYNTH ok: reaches=", reaches_s.size(), " longest=", longest_s, " confluences=", confluences)

	# --- Section 2: real world ---
	var gen = TerrainGeneratorScript.new()
	root.add_child(gen)
	gen._ready()
	gen._build_pipeline()
	if gen.get("_pipeline_filled") == null:
		_fail("generator grids missing (filling plumbing)")
		return
	var filled = gen._pipeline_filled
	var eroded = gen._pipeline_eroded # pre-carve: the surface the tracer routed on
	var gen_carved = gen._pipeline_heights # post-carve: the rendered/physics surface
	var outlet: PackedInt32Array = gen._pipeline_outlet
	var accum: PackedFloat64Array = gen._pipeline_accum
	var thr: float = gen._ribbon_threshold
	var wl: float = gen.water_level
	var gres: int = gen.pipeline_grid_res
	var gws: float = gen.world_size
	var ring := func(cell: int) -> bool:
		var cix := int(cell % gres)
		var ciz := int(cell / float(gres))
		var xz: Vector2 = ribbons_script.cell_center(cix, ciz, gres, gws)
		return gen._flatten_amount(xz.x, xz.y) > 0.0
	var reaches: Array = ribbons_script.trace_rivers(filled, wl, outlet, accum, thr, ring)
	if reaches.is_empty():
		_fail("real world produced no river reaches")
		return
	if not _check_invariants(reaches, filled, eroded, outlet, accum, thr, wl, ring, gres, "real"):
		return
	# The point of the plan: >= 1 reach terminates at standing water or the
	# border (not on dry land).
	var reached_water := false
	for r in reaches:
		var reach: PackedInt32Array = r
		var o: int = outlet[reach[reach.size() - 1]]
		if o < 0:
			reached_water = true # border / trace-local-min (ancestral pond)
		elif filled[o] < wl or filled[o] > eroded[o]:
			reached_water = true # standing water (ocean/lake/pond)
	if not reached_water:
		_fail("no reach terminates at standing water or the border (rivers die inland?)")
		return
	var longest := 0
	for r in reaches:
		longest = maxi(longest, r.size())
	if longest < 15:
		_fail("longest reach %d cells < 15 (continent-scale rivers?) — tune I2" % longest)
		return
	var reaches2: Array = ribbons_script.trace_rivers(filled, wl, outlet, accum, thr, ring)
	if reaches2 != reaches:
		_fail("tracing is not deterministic")
		return
	print("REAL ok: reaches=", reaches.size(), " longest=", longest, " thr=", thr)

	# --- Section 3: width_for contract ---
	var w0: float = ribbons_script.width_for(thr + 0.001, thr)
	if absf(w0 - 2.0) > 0.01:
		_fail("width_for near threshold: %f expected ~2.0" % w0)
		return
	if ribbons_script.width_for(2.0 * thr, thr) >= ribbons_script.width_for(4.0 * thr, thr):
		_fail("width_for not monotone in accum")
		return
	var we: float = ribbons_script.width_for(2.718281828 * thr, thr)
	if absf(we - 3.6) > 0.01:
		_fail("width_for(e*thr) = %f expected ~3.6" % we)
		return
	for mult in [1.0, 10.0, 100.0, 10000.0, 1000000.0]:
		var w = ribbons_script.width_for(mult * thr, thr) # untyped: dynamic script call
		if w < 2.0 or w > 14.0:
			_fail("width_for out of bounds: %f" % w)
			return

	# --- Section 4: mesh (smoothing + meander contract, Task-4 ruling #5) ---
	if not ribbons_script.has_method("build_ribbon_mesh"):
		_fail("build_ribbon_mesh missing")
		return
	var t0 := Time.get_ticks_msec()
	var water := TerrainHydrologyScript.water_depth_grid(filled, gen_carved, accum, thr, wl)
	var mesh = ribbons_script.build_ribbon_mesh(reaches, gen_carved, water, accum, thr, gres, gws)
	var mesh_ms := Time.get_ticks_msec() - t0
	if mesh == null or mesh.get_surface_count() != 1:
		_fail("build_ribbon_mesh did not return a single-surface mesh")
		return
	var arrays = mesh.surface_get_arrays(0) # untyped: mesh is dynamic
	var verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var uvs: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV]
	var idxs: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	if verts.is_empty() or verts.size() % 4 != 0 or idxs.size() != verts.size() / 4 * 6:
		_fail("mesh arrays inconsistent (verts=%d idx=%d)" % [verts.size(), idxs.size()])
		return
	if uvs.size() != verts.size():
		_fail("UV array missing")
		return
	# Structure: an n-cell reach (n >= MIN_REACH) -> Chaikin x2 (endpoints kept,
	# 2 points per segment: n -> 2n -> 4n points) -> 4n-1 quads -> 16n-4 verts,
	# blocks contiguous in reach order.
	var expect_verts := 0
	for p in reaches:
		var n: int = p.size()
		if n >= 3:
			expect_verts += 16 * n - 4
	if verts.size() != expect_verts:
		_fail("vertex count %d != expected %d (Chaikin x2 structure)" % [verts.size(), expect_verts])
		return
	# Every vertex rides the in-channel water surface at its OWN xz:
	# carved bed + min(water_depth, 1.2) + LIFT. (Not the raw fill level — fill
	# can float above uncarved ridges = "river in the sky".)
	for v in verts:
		var bed := _bilinear_filled(gen_carved, v.x, v.z, gres, gws)
		var wd := maxf(0.0, _bilinear_filled(water, v.x, v.z, gres, gws))
		var want := bed + minf(wd, 1.2) + 0.3
		if absf(v.y - want) > 0.05:
			_fail("ribbon vertex off water surface: %s (y=%.3f want %.3f)" % [str(v), v.y, want])
			return
	# u strictly increases along every quad; |v| bounded by MAX_WIDTH/2.
	for b in verts.size() / 4:
		if uvs[4 * b + 2].x <= uvs[4 * b].x:
			_fail("quad %d: u does not increase along the path" % b)
			return
		for k in 4:
			if absf(uvs[4 * b + k].y) > 7.0 + 1e-4:
				_fail("quad %d: |v| exceeds MAX_WIDTH/2" % b)
				return
	# Width non-decreasing downstream within each reach block (accumulation is
	# monotone along D8 chains; Chaikin lerps preserve it). Each reach block is
	# 4n-1 quads; quad r's 4 verts/UVs sit at vi + 4r .. vi + 4r + 3.
	var vi := 0
	for p in reaches:
		var n: int = p.size()
		if n < 3:
			continue
		var prev_max_w := -1.0
		for r in 4 * n - 1:
			var max_w := 0.0
			for k in 4:
				max_w = maxf(max_w, absf(uvs[vi + 4 * r + k].y))
			if prev_max_w >= 0.0 and max_w < prev_max_w - 1e-4:
				_fail("ribbon narrows downstream at reach ring %d" % r)
				return
			prev_max_w = max_w
		vi += (4 * n - 1) * 4
	# Meander active + bounded on the longest reach: its vertices deviate from
	# the ORIGINAL cell-centre polyline by > 2 m (the wiggle exists — not a
	# no-op) and by <= half a cell + the amplitude cap + 1 m (Chaikin hull +
	# meander). Ends taper to zero, so termini stay pinned to the chain.
	var mesh_longest: PackedInt32Array = PackedInt32Array()
	var mesh_block := 0
	vi = 0
	for p in reaches:
		var n: int = p.size()
		if n >= 3:
			if n > mesh_longest.size():
				mesh_longest = p
				mesh_block = vi
			vi += 16 * n - 4
	var chain: Array = []
	for c in mesh_longest:
		chain.append(ribbons_script.cell_center(int(c % gres), int(c / float(gres)), gres, gws))
	var cell := gws / float(gres - 1)
	var max_dev := 0.0
	for k in 16 * mesh_longest.size() - 4:
		var v: Vector3 = verts[mesh_block + k]
		var pv := Vector2(v.x, v.z)
		var d := INF
		for s in range(chain.size() - 1):
			d = minf(d, _dist_to_segment(pv, chain[s], chain[s + 1]))
		max_dev = maxf(max_dev, d)
	if max_dev <= 2.0 or max_dev > 0.5 * cell + 16.5:
		_fail("longest-reach meander deviation %f m out of (2.0, %.1f]" % [max_dev, 0.5 * cell + 16.5])
		return
	# Ring box (lateral-margin ruling): no vertex inside.
	for v in verts:
		if absf(v.x) < 1793.0 and absf(v.z) < 593.0:
			_fail("ribbon vertex inside the apron ring: %s" % str(v))
			return
	# Determinism: two builds identical.
	var mesh2 = ribbons_script.build_ribbon_mesh(reaches, gen_carved, water, accum, thr, gres, gws)
	var arrays2 = mesh2.surface_get_arrays(0)
	if arrays2[Mesh.ARRAY_VERTEX] != verts or arrays2[Mesh.ARRAY_INDEX] != idxs:
		_fail("mesh build is not deterministic")
		return
	# MIN_REACH filter + structure on a literal: 1- and 2-cell paths produce
	# nothing; the 4-cell path -> Chaikin x2 -> 16 points -> 15 quads -> 60
	# verts, and the flat fill pins every vertex y at 100.0 + LIFT.
	var tiny_filled := PackedFloat32Array()
	tiny_filled.resize(16)
	var tiny_accum := PackedFloat64Array()
	tiny_accum.resize(16)
	for i in 16:
		tiny_filled[i] = 100.0
		tiny_accum[i] = 100.0
	var tiny_paths: Array = [
		PackedInt32Array([0]),
		PackedInt32Array([0, 1]),
		PackedInt32Array([0, 1, 2, 3]),
	]
	var tiny_water := PackedFloat32Array()
	tiny_water.resize(tiny_filled.size())
	var tiny_mesh = ribbons_script.build_ribbon_mesh(tiny_paths, tiny_filled, tiny_water, tiny_accum, 4.0, 4, 1600.0)
	var tiny_verts: PackedVector3Array = tiny_mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	if tiny_verts.size() != 60:
		_fail("MIN_REACH/smoothing structure wrong: verts=%d (expected 60 = 16*4-4)" % tiny_verts.size())
		return
	for v in tiny_verts:
		if absf(v.y - 100.3) > 2e-3:
			_fail("tiny ribbon y wrong: %.3f (want 100.3)" % v.y)
			return
	if mesh_ms >= 5000:
		_fail("trace+mesh took %d ms (canary >= 5000)" % mesh_ms)
		return
	print("MESH ok: verts=", verts.size(), " idx=", idxs.size(), " mesh_ms=", mesh_ms, " meander_dev=", max_dev)

	# --- Section 5: river-bed carving (physical-water Task 1) ---
	# Runtime load + dynamic dispatch: the new statics are not parse-resolvable on
	# the preloaded const until they exist (the filling-plan RED-safe pattern).
	var hydro_script = load("res://scripts/terrain/hydrology.gd")
	if hydro_script == null or not hydro_script.has_method("carve_channels"):
		_fail("TerrainHydrology.carve_channels not implemented (physical-water Task 1)")
		return
	if not hydro_script.has_method("water_depth_grid"):
		_fail("TerrainHydrology.water_depth_grid not implemented (physical-water Task 1)")
		return
	# Synthetic controlled grid (the generator carves in-place, so the test owns the
	# pre-carve heights here — see the ledgered ruling). 8x8, flat height 100, no
	# water table (wl = -1000), accum above threshold everywhere. A 3-cell vertical
	# reach down column ix=4 (cells 20, 28, 36); cell 36 is a basin (filled 105 >
	# heights 100, so its bed 102 is ABOVE the terrain — carving must NOT raise it);
	# cell 29 (ix=5, iz=3) is blocked (ring) and orthogonal-adjacent to reach cell 28.
	var rc := 8
	var s_heights := PackedFloat32Array()
	s_heights.resize(rc * rc)
	var s_filled := PackedFloat32Array()
	s_filled.resize(rc * rc)
	var s_accum := PackedFloat64Array()
	s_accum.resize(rc * rc)
	for i in rc * rc:
		s_heights[i] = 100.0
		s_filled[i] = 100.0
		s_accum[i] = 1000.0
	s_filled[36] = 105.0 # basin at a reach cell: bed 102 > terrain 100
	var s_reaches: Array = [PackedInt32Array([20, 28, 36])]
	var s_thr := 10.0
	var s_wl := -1000.0
	var s_blocked := func(cell: int) -> bool:
		return cell == 29
	var s_carved = hydro_script.carve_channels(s_heights, s_filled, s_reaches, rc, s_blocked)
	# (a) reach-centre cell 28 carved down to filled - CHANNEL_DEPTH = 97.
	if absf(s_carved[28] - 97.0) > 0.5:
		_fail("synthetic: reach bed not carved to ~97: %f" % s_carved[28])
		return
	# (a2) carving NEVER RAISES any cell (min-combine safety). Cell 36 is the trip
	# wire: its own bed (filled 105 - 3 = 102) sits ABOVE its terrain (100), so an
	# assignment/max implementation would raise it; min-combine leaves it at or
	# below 100 (it is actually lowered to ~98.5 by neighbour cell 28's channel).
	for i in rc * rc:
		if s_carved[i] > s_heights[i] + 1e-4:
			_fail("synthetic: carving raised cell %d (%f > %f)" % [i, s_carved[i], s_heights[i]])
			return
	# (b) blocked (ring) cell 29 untouched despite being adjacent to the reach.
	if s_carved[29] != 100.0:
		_fail("synthetic: blocked cell carved (29: %f)" % s_carved[29])
		return
	# (c) a distant corner cell untouched (surgical carving).
	if s_carved[0] != 100.0:
		_fail("synthetic: distant cell carved (0: %f)" % s_carved[0])
		return
	# (d) determinism: two carves bit-identical.
	var s_carved2 = hydro_script.carve_channels(s_heights, s_filled, s_reaches, rc, s_blocked)
	if s_carved2 != s_carved:
		_fail("synthetic: carving is not deterministic")
		return
	# (e) the recomputed water grid keeps the carved reach wet.
	var s_water = hydro_script.water_depth_grid(s_filled, s_carved, s_accum, s_thr, s_wl)
	if s_water[28] <= 0.0 or s_water[36] <= 0.0:
		_fail("synthetic: carved reach cell dry (28=%f 36=%f)" % [s_water[28], s_water[36]])
		return
	# Real world: the generator's wiring actually carved river beds (guards against
	# the carve being dropped from _rebuild_ribbons), carving is deterministic on
	# the real grids, and every river cell stays wet after carve-and-recompute.
	# Input is the ERODED grid (the real carving input — see the ledgered ruling).
	var gen_dropped := 0
	for r in reaches:
		for c in r:
			if gen_carved[c] < eroded[c] - 0.5:
				gen_dropped += 1
	if gen_dropped < 1:
		_fail("generator carved no river bed (wiring dropped?)")
		return
	var rw_carved = hydro_script.carve_channels(eroded, filled, reaches, gres, ring)
	var rw_carved2 = hydro_script.carve_channels(eroded, filled, reaches, gres, ring)
	if rw_carved != rw_carved2:
		_fail("real: carving is not deterministic")
		return
	var rw_water = hydro_script.water_depth_grid(filled, rw_carved, accum, thr, wl)
	var rw_dry := 0
	for r in reaches:
		for c in r:
			if rw_water[c] <= 0.0:
				rw_dry += 1
	if rw_dry > 0:
		_fail("real: post-carve water grid dried %d river cells" % rw_dry)
		return
	print("CARVE ok: synthetic bed=97/never-raised/ring-skip/distant/determinism/wet; real gen_carved=%d dry=%d" % [gen_dropped, rw_dry])

	# --- Section 6: retirement pin (the walker is GONE) ---
	if ribbons_script.has_method("generate_rivers"):
		_fail("synthetic walker generate_rivers still present — retirement pin (Task 3)")
		return
	if ribbons_script.has_method("width_at"):
		_fail("width_at(progress) still present — retirement pin (Task 3)")
		return

	print("RIVERS ok")
	_pass()

## River-cell predicate (mirrors the tracer's mask).
func _is_river(cell: int, filled: PackedFloat32Array, accum: PackedFloat64Array, thr: float, wl: float, is_blocked: Callable) -> bool:
	return filled[cell] >= wl and accum[cell] > thr and not is_blocked.call(cell)

## Shared invariant suite: exact coverage, strict trace-surface descent,
## valid terminations. Returns false (after _fail) on the first violation.
func _check_invariants(reaches: Array, filled: PackedFloat32Array, heights: PackedFloat32Array, outlet: PackedInt32Array, accum: PackedFloat64Array, thr: float, wl: float, is_blocked: Callable, res: int, label: String) -> bool:
	var n := filled.size()
	var river := {}
	for i in n:
		if _is_river(i, filled, accum, thr, wl, is_blocked):
			river[i] = true
	var trace = TerrainHydrologyScript.trace_surface(filled, heights, res)
	# Pass 1: coverage claims + descent.
	var claim_count := {}
	var claim_reach := {}
	for ri in reaches.size():
		var reach: PackedInt32Array = reaches[ri]
		if reach.is_empty():
			_fail("%s: empty reach at %d" % [label, ri])
			return false
		for k in range(1, reach.size()):
			# Strictly descending: Ruling #4's routing surface is a strict total
			# order (unique float64 route values), so every outlet edge descends
			# — no equal-level or ascending steps are possible.
			if trace[reach[k]] >= trace[reach[k - 1]]:
				_fail("%s: reach %d does not descend on the routing surface at step %d" % [label, ri, k])
				return false
		for c in reach:
			if not river.has(c):
				_fail("%s: reach %d claims non-river cell %d" % [label, ri, c])
				return false
			claim_count[c] = claim_count.get(c, 0) + 1
			claim_reach[c] = ri
	# Pass 2: terminations (need the full claim map — confluence ends are valid).
	for ri in reaches.size():
		var reach: PackedInt32Array = reaches[ri]
		var last: int = reach[reach.size() - 1]
		var o: int = outlet[last]
		if o < 0:
			continue # border / trace-local-min (ancestral pond — standing water)
		if is_blocked.call(o):
			continue # causeway damming
		if _is_river(o, filled, accum, thr, wl, is_blocked):
			# River outlet: valid ONLY as a confluence (claimed by another reach).
			if not claim_reach.has(o) or claim_reach[o] == ri:
				_fail("%s: reach %d stops mid-river at unclaimed/own cell %d" % [label, ri, o])
				return false
		else:
			# Non-river outlet: valid only as standing water (ocean/lake/pond).
			if filled[o] >= wl and filled[o] <= heights[o]:
				_fail("%s: reach %d ends on dry land at %d" % [label, ri, o])
				return false
	# Pass 3: exact coverage.
	for c in river:
		if claim_count.get(c, 0) != 1:
			_fail("%s: river cell %d claimed %d times (expected exactly 1)" % [label, c, claim_count.get(c, 0)])
			return false
	if claim_count.size() != river.size():
		_fail("%s: claimed %d cells but %d river cells exist" % [label, claim_count.size(), river.size()])
		return false
	return true

## Reaches whose last cell's outlet is claimed by ANOTHER reach (confluences).
func _confluence_count(reaches: Array, outlet: PackedInt32Array) -> int:
	var claim_reach := {}
	for ri in reaches.size():
		var reach: PackedInt32Array = reaches[ri]
		for c in reach:
			claim_reach[c] = ri
	var count := 0
	for ri in reaches.size():
		var reach: PackedInt32Array = reaches[ri]
		var o: int = outlet[reach[reach.size() - 1]]
		if o >= 0 and claim_reach.has(o) and claim_reach[o] != ri:
			count += 1
	return count

## Independent bilinear sample of the filled grid (test-side re-implementation
## — deliberately NOT the script's helper, so the y-contract check is not
## circular).
func _bilinear_filled(filled: PackedFloat32Array, x: float, z: float, res: int, ws: float) -> float:
	var gx := clampf((x / ws + 0.5) * float(res - 1), 0.0, float(res - 1))
	var gz := clampf((z / ws + 0.5) * float(res - 1), 0.0, float(res - 1))
	var ix := int(floor(gx))
	var iz := int(floor(gz))
	var fx := gx - float(ix)
	var fz := gz - float(iz)
	if ix >= res - 1:
		ix = res - 2
		fx = 1.0
	if iz >= res - 1:
		iz = res - 2
		fz = 1.0
	var h00: float = filled[iz * res + ix]
	var h10: float = filled[iz * res + ix + 1]
	var h01: float = filled[(iz + 1) * res + ix]
	var h11: float = filled[(iz + 1) * res + ix + 1]
	return lerpf(lerpf(h00, h10, fx), lerpf(h01, h11, fx), fz)

## Point-to-segment distance in 2D (meander-deviation bound).
func _dist_to_segment(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab := b - a
	var l2 := ab.length_squared()
	if l2 <= 0.0:
		return p.distance_to(a)
	var t := clampf((p - a).dot(ab) / l2, 0.0, 1.0)
	return p.distance_to(a + ab * t)

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("river validation PASSED")
	quit(0)