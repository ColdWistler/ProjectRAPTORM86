class_name TerrainErosion
extends RefCounted
## Seeded thermal + hydraulic erosion over a coarse row-major height grid
## (index = iz*res + ix; ix = x/north column, iz = z/east row — the terrain
## physics-grid convention). Deterministic for a given input + rng seed;
## bounded work (fixed iterations over the grid, no per-frame cost). The
## pipeline uses it to weather raw noise into realistic slopes and drainage
## before hydrology runs.

## Erode an `res x res` grid of heights (metres); returns a new grid.
## `params` (all optional): talus, thermal_rate, thermal_iters,
## hydraulic_rate, hydraulic_iters, strength. `rng` is a seeded
## RandomNumberGenerator — accepted for API parity / future stochastic
## sediment, but the passes below are fully deterministic (no global RNG, no
## rng draws), so the same input always yields the same output.
static func erode(
	heights: PackedFloat32Array,
	res: int,
	_spacing: float,
	params: Dictionary,
	_rng: RandomNumberGenerator,
) -> PackedFloat32Array:
	var strength := clampf(float(params.get("strength", 1.0)), 0.0, 3.0)
	if strength <= 0.0:
		return heights.duplicate()
	var talus := float(params.get("talus", 0.0))
	var thermal_rate := float(params.get("thermal_rate", 0.25)) * clampf(strength, 0.0, 1.5)
	var thermal_iters := maxi(1, int(round(float(params.get("thermal_iters", 3)) * strength)))
	var hydraulic_rate := float(params.get("hydraulic_rate", 0.05)) * clampf(strength, 0.0, 1.5)
	var hydraulic_iters := maxi(1, int(round(float(params.get("hydraulic_iters", 2)) * strength)))
	var h := _thermal(heights, res, talus, thermal_rate, thermal_iters)
	h = _hydraulic(h, res, hydraulic_rate, hydraulic_iters)
	return h

## Thermal (talus) erosion: move material off any interior cell whose drop to a
## 4-neighbour exceeds `talus` (metres per cell step) down to the steepest such
## neighbour, until stable or `iterations` elapse. Mass-conserving.
static func _thermal(
	heights: PackedFloat32Array, res: int, talus: float, rate: float, iterations: int
) -> PackedFloat32Array:
	var h := heights.duplicate()
	if talus <= 0.0:
		talus = 1.0
	for _it in iterations:
		var delta := PackedFloat32Array()
		delta.resize(h.size())
		var moved := false
		# Interior cells only (1..res-2) so all four neighbours are in range.
		for iz in range(1, res - 1):
			var row := iz * res
			for ix in range(1, res - 1):
				var c := row + ix
				var hc := h[c]
				var steepest_dh := 0.0
				var steepest_n := -1
				var dh := hc - h[c - res]
				if dh > talus and dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c - res
				dh = hc - h[c + res]
				if dh > talus and dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c + res
				dh = hc - h[c + 1]
				if dh > talus and dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c + 1
				dh = hc - h[c - 1]
				if dh > talus and dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c - 1
				if steepest_n >= 0:
					var move := (steepest_dh - talus) * rate
					delta[c] -= move
					delta[steepest_n] += move
					moved = true
		if not moved:
			break
		for i in h.size():
			h[i] += delta[i]
	return h

## Simplified hydraulic erosion: transport a fraction of each interior cell's
## steepest descent downhill (water carrying sediment), rounding valleys and
## reducing slopes. Mass-conserving and deterministic.
static func _hydraulic(
	heights: PackedFloat32Array, res: int, rate: float, iterations: int
) -> PackedFloat32Array:
	var h := heights.duplicate()
	for _it in iterations:
		var delta := PackedFloat32Array()
		delta.resize(h.size())
		for iz in range(1, res - 1):
			var row := iz * res
			for ix in range(1, res - 1):
				var c := row + ix
				var hc := h[c]
				var steepest_dh := 0.0
				var steepest_n := -1
				var dh := hc - h[c - res]
				if dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c - res
				dh = hc - h[c + res]
				if dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c + res
				dh = hc - h[c + 1]
				if dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c + 1
				dh = hc - h[c - 1]
				if dh > steepest_dh:
					steepest_dh = dh
					steepest_n = c - 1
				if steepest_n >= 0:
					var move := steepest_dh * rate
					delta[c] -= move
					delta[steepest_n] += move
		for i in h.size():
			h[i] += delta[i]
	return h