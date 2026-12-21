extends SceneTree
## Headless validation for the pure world-shape composition (world-shape Task 1).
##
## compose_raw is pure math over pre-evaluated layer noise values, so these are
## unit tests with SYNTHETIC ctx + layer values: band assertions pin the
## behavioral contract (deep ocean, ordinary ocean, land, range boost, coastal
## blend, islands, edge falloff, defaults, smoothstep, purity) with no
## generator involved.

const WS_PATH := "res://scripts/terrain/world_shape.gd"

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Clean-red guard: the module must exist before we touch its API.
	var ws = load(WS_PATH)
	if ws == null:
		_fail("world_shape.gd not implemented (load returned null)")
		return

	var base := {
		"world_size": 40000.0,
		"water_level": 0.0,
		"height_multiplier": 700.0,
		"seafloor_depth": 200.0,
		"deep_ocean_depth": 400.0,
		"deep_ocean_threshold": 0.20,
		"ocean_offset": -0.10,
		"coastal_easing": 0.25,
		"range_boost": 250.0,
		"islands_enabled": false,
		"islands_offset": 0.55,
		"islands_multiplier": 1.0,
		"height_exponent": 1.25,
	}

	# --- Deep ocean: synthetic cont below the FBM range -> fully deep. ---
	var h_deep: float = ws.compose_raw(0.0, 0.0, base, 0.5, -0.5, 0.0, 0.0)
	if absf(h_deep - (-400.0)) > 1.0:
		_fail("deep ocean: h=%f expected ~-400" % h_deep)
		return

	# --- Ordinary ocean: ocean side, not the abyss. ---
	var h_ocean: float = ws.compose_raw(0.0, 0.0, base, 0.0, 0.45, 0.0, 0.0)
	if h_ocean >= 0.0 or h_ocean <= -399.0:
		_fail("ordinary ocean: h=%f expected in (-399, 0)" % h_ocean)
		return

	# --- Land: shelf fully land-side; h ~= wl + detail^exp * height_multiplier. ---
	var land_ctx := _ctx(base, {"height_exponent": 1.0, "range_boost": 0.0})
	var h_land: float = ws.compose_raw(0.0, 0.0, land_ctx, 0.5, 0.9, 0.0, 0.0)
	if absf(h_land - 350.0) > 1.0:
		_fail("land: h=%f expected ~350" % h_land)
		return

	# --- Range boost: ranges add on continent interiors. ---
	var range_ctx := _ctx(base, {"height_exponent": 1.0})
	var h_range: float = ws.compose_raw(0.0, 0.0, range_ctx, 0.5, 1.0, 0.0, 1.0)
	if h_range < h_land + 200.0:
		_fail("range boost: h=%f expected >= land+200 (%f)" % [h_range, h_land + 200.0])
		return

	# --- Coastal blend: strictly between the ocean and land extremes. ---
	var h_blend: float = ws.compose_raw(0.0, 0.0, land_ctx, 0.5, 0.5, 0.0, 0.0)
	var h_sea_extreme: float = ws.compose_raw(0.0, 0.0, land_ctx, 0.5, -0.5, 0.0, 0.0)
	var h_land_extreme: float = ws.compose_raw(0.0, 0.0, land_ctx, 0.5, 2.0, 0.0, 0.0)
	if h_blend <= h_sea_extreme or h_blend >= h_land_extreme:
		_fail("coastal blend: h=%f not strictly between %f and %f" % [h_blend, h_sea_extreme, h_land_extreme])
		return

	# --- Islands: enabled raises the ocean floor above the disabled case. ---
	var isl_ctx := _ctx(base, {"islands_enabled": true})
	var h_isl: float = ws.compose_raw(0.0, 0.0, isl_ctx, 0.6, 0.3, 0.9, 0.0)
	var h_noisl: float = ws.compose_raw(0.0, 0.0, base, 0.6, 0.3, 0.9, 0.0)
	if h_isl <= h_noisl + 20.0 or h_noisl >= 0.0:
		_fail("islands: with=%f without=%f expected with > without+20 and without < 0" % [h_isl, h_noisl])
		return

	# --- Edge falloff: the boundary invariant (edges fall into surrounding ocean). ---
	var h_edge: float = ws.compose_raw(20000.0, 0.0, base, 0.5, 0.9, 0.9, 1.0)
	if absf(h_edge - (-200.0)) > 1.0:
		_fail("edge falloff: h=%f expected ~-200" % h_edge)
		return

	# --- Defaults: a missing-key ctx behaves like the documented defaults. ---
	var h_min: float = ws.compose_raw(0.0, 0.0, {}, 0.5, -0.5, 0.0, 0.0)
	if absf(h_min - (-400.0)) > 1.0:
		_fail("defaults: h=%f expected ~-400 (missing keys must use defaults)" % h_min)
		return

	# --- smoothstep contract (incl. reversed a > b). ---
	if absf(ws.smoothstep(0.0, 1.0, 0.0)) > 1e-9 \
			or absf(ws.smoothstep(0.0, 1.0, 1.0) - 1.0) > 1e-9 \
			or absf(ws.smoothstep(0.0, 1.0, 0.5) - 0.5) > 1e-9 \
			or absf(ws.smoothstep(1.0, 0.0, 0.5) - 0.5) > 1e-9:
		_fail("smoothstep contract violated")
		return

	# --- Purity: same inputs => identical output (no hidden state). ---
	var h_again: float = ws.compose_raw(0.0, 0.0, isl_ctx, 0.6, 0.3, 0.9, 0.0)
	if h_again != h_isl:
		_fail("compose_raw is not pure (same inputs differ)")
		return

	print("WORLD SHAPE ok: deep=%.1f ocean=%.1f land=%.1f range=%.1f blend=%.1f isl=%.1f/%.1f edge=%.1f" % [h_deep, h_ocean, h_land, h_range, h_blend, h_isl, h_noisl, h_edge])
	_pass()

func _ctx(base: Dictionary, overrides: Dictionary) -> Dictionary:
	var c := base.duplicate()
	for k in overrides:
		c[k] = overrides[k]
	return c

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("world shape validation PASSED")
	quit(0)