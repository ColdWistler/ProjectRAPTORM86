extends SceneTree
## Headless validation for the Planchon-Darboux fill + eps trace surface
## (filling Task 1). Pure grid math: synthetic pits with hand-derived spill
## literals, the amended no-phantom-sink invariant (ancestral-channel term),
## jitter bounds, determinism, and the fill-time canary.
##
## GOTCHA (ledgered): a preload const of hydrology.gd makes the PARSER resolve
## the TerrainHydrology class — calls to not-yet-existing statics are parse
## errors and the test can't load to fail. Runtime load() (Variant dispatch)
## + has_method guards is the RED-safe pattern.

const NoiseScript := preload("res://scripts/terrain/noise.gd")

## EPS is 0.001 per the Task-1 interface (literal here — class-constant access
## on a preload const would parse-error the same way).
const EPS_EXPECTED := 0.001

const HYDROLOGY_PATH := "res://scripts/terrain/hydrology.gd"

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Clean-red guards: the module must load and expose fill.
	var hydro = load(HYDROLOGY_PATH)
	if hydro == null:
		_fail("hydrology.gd failed to load")
		return
	if not hydro.has_method("fill"):
		_fail("TerrainHydrology.fill not implemented (Task 1)")
		return

	# --- Section 1: synthetic pits, hand-derived spill literals ---
	# Variant A: uniform plain at 10.0 with a 2x2 pit at 0.0 (ix,iz in 3..4).
	# Pit spill = lowest rim = 10 -> the pit fills to 10; nothing else is a
	# depression -> filled == heights == 10 everywhere.
	var res8 := 8
	var plain := PackedFloat32Array()
	plain.resize(res8 * res8)
	for iz in res8:
		for ix in res8:
			plain[ix + iz * res8] = 0.0 if (ix >= 3 and ix <= 4 and iz >= 3 and iz <= 4) else 10.0
	# water_level -1000: everything above water -> the drain set is border-only.
	var filled_a = hydro.fill(plain, -1000.0, res8)
	if filled_a.size() != plain.size():
		_fail("fill returned wrong size")
		return
	for i in plain.size():
		if filled_a[i] < plain[i] - 1e-4:
			_fail("pit A: filled[%d]=%f < heights %f" % [i, filled_a[i], plain[i]])
			return
		if absf(filled_a[i] - 10.0) > 1e-3:
			_fail("pit A: filled[%d]=%f expected 10.0" % [i, filled_a[i]])
			return

	# Variant B: asymmetric rims — same pit; ix <= 4 plain at 10.0, ix >= 5
	# highland at 20.0. Spill = min(left rim 10, right rim 20) = 10.
	# Expected filled: 10.0 where ix <= 4 (pit included), 20.0 where ix >= 5.
	var asym := PackedFloat32Array()
	asym.resize(res8 * res8)
	for iz in res8:
		for ix in res8:
			asym[ix + iz * res8] = 0.0 if (ix >= 3 and ix <= 4 and iz >= 3 and iz <= 4) else (10.0 if ix <= 4 else 20.0)
	var filled_b = hydro.fill(asym, -1000.0, res8)
	for iz in res8:
		for ix in res8:
			var i := ix + iz * res8
			var want := 10.0 if ix <= 4 else 20.0
			if absf(filled_b[i] - want) > 1e-3:
				_fail("pit B: filled[%d]=%f expected %f" % [i, filled_b[i], want])
				return

	# --- Section 2: no phantom sinks on the trace surface (amended invariant) ---
	# Seeded NoiseScript landscape, 64x64 mapped to 10..210 m — all above
	# water_level = 0, so the invariant's exits are border / standing-water
	# ancestral ponds. Descent follows the lowest strictly-lower trace
	# neighbour; a local minimum is legal ONLY where filled > heights
	# (an ancestral pond = standing water = a valid lake termination).
	var res64 := 64
	var noise = NoiseScript.new(4242, 900.0, 5, 0.4, 2.0)
	var h64 := PackedFloat32Array()
	h64.resize(res64 * res64)
	for iz in res64:
		for ix in res64:
			var raw: float = noise.get_height(float(ix) * 156.0, float(iz) * 156.0)
			h64[ix + iz * res64] = 10.0 + 200.0 * clampf(raw, 0.0, 1.0)
	var wl := 0.0
	var filled64 = hydro.fill(h64, wl, res64)
	for i in h64.size():
		if filled64[i] < h64[i] - 1e-4:
			_fail("noise grid: filled[%d] < heights" % i)
			return
	var trace64 = hydro.trace_surface(filled64, h64)
	for si in 64:
		var start := (si * 997) % (res64 * res64)
		var c := start
		var ok := false
		for step in range(2 * res64 * res64):
			var cix := int(c % res64)
			var ciz := int(c / float(res64))
			if cix == 0 or ciz == 0 or cix == res64 - 1 or ciz == res64 - 1:
				ok = true # border reached
				break
			if trace64[c] < wl:
				ok = true # water reached
				break
			var best := -1
			var best_t: float = trace64[c]
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					if dx == 0 and dz == 0:
						continue
					var nx := cix + dx
					var nz := ciz + dz
					if nx < 0 or nz < 0 or nx >= res64 or nz >= res64:
						continue
					var nb := nz * res64 + nx
					if trace64[nb] < best_t:
						best_t = trace64[nb]
						best = nb
			if best < 0:
				# Trace local minimum: legal only on standing water (ancestral pond).
				if filled64[c] > h64[c] + 1e-4:
					ok = true
				break
			c = best
		if not ok:
			_fail("phantom sink: sample %d (cell %d) ended at a dry trace local minimum" % [si, start])
			return

	# --- Section 3: jitter bounds + determinism ---
	var zeros := PackedFloat32Array()
	zeros.resize(h64.size())
	var trace_z = hydro.trace_surface(filled64, zeros)
	for i in h64.size():
		if absf(trace_z[i] - filled64[i]) > EPS_EXPECTED / 2.0 + 1e-4:
			_fail("jitter bound violated at %d: diff=%f" % [i, trace_z[i] - filled64[i]])
			return
	var filled64b = hydro.fill(h64, wl, res64)
	for i in h64.size():
		if filled64b[i] != filled64[i]:
			_fail("fill is not deterministic at %d" % i)
			return
	var trace64b = hydro.trace_surface(filled64, h64)
	for i in h64.size():
		if trace64b[i] != trace64[i]:
			_fail("trace_surface is not deterministic at %d" % i)
			return
	var j1: float = hydro.eps_jitter(12345)
	var j2: float = hydro.eps_jitter(12345)
	if j1 != j2 or j1 < -0.5 or j1 >= 0.5:
		_fail("eps_jitter not deterministic/bounded")
		return

	# --- Section 4: perf canary (256x256) ---
	var res256 := 256
	var noise256 = NoiseScript.new(777, 900.0, 5, 0.4, 2.0)
	var h256 := PackedFloat32Array()
	h256.resize(res256 * res256)
	for iz in res256:
		for ix in res256:
			h256[ix + iz * res256] = 10.0 + 700.0 * clampf(noise256.get_height(float(ix) * 156.0, float(iz) * 156.0), 0.0, 1.0)
	var t0 := Time.get_ticks_msec()
	var filled256 = hydro.fill(h256, 0.0, res256)
	var fill_ms := Time.get_ticks_msec() - t0
	print("FILL_MS=", fill_ms, " (target < 500)")
	if fill_ms >= 2500:
		_fail("fill took %d ms (canary >= 2500)" % fill_ms)
		return
	if filled256.size() != h256.size():
		_fail("256-grid fill size wrong")
		return

	print("FILL ok: fill_ms=", fill_ms)
	_pass()

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("fill validation PASSED")
	quit(0)