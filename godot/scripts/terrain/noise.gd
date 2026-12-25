class_name TerrainNoise
extends RefCounted
## Fractal height noise — an FBM Perlin base blended toward ridged-multifractal
## for mountain ranges, with optional domain warping. A Godot port of the
## `Noise.cs` from Sebastian Lague's *Procedural Landmass Generation* series
## (E03+), extended for v0.5.0 realistic terrain.
##
## `get_height(x, z)` evaluates a normalised `[0, 1]` height at any world
## position — which is what makes chunk edges tile seamlessly (neighbours sample
## the same global noise at identical coordinates). Fully deterministic from
## `seed_value`.

var seed_value := 1337:
	set(v):
		seed_value = v
		_configure()
var scale := 120.0:
	set(v):
		scale = maxf(v, 0.0001)
		_configure()
var octaves := 4:
	set(v):
		octaves = maxi(v, 1)
		_configure()
var persistence := 0.5:
	set(v):
		persistence = v
		_configure()
var lacunarity := 2.0:
	set(v):
		lacunarity = v
		_configure()
var warp_scale := 900.0:
	set(v):
		warp_scale = maxf(v, 0.0001)
		_configure()
var offset := Vector2.ZERO

# v0.5.0: ridged blend + domain warp (both deterministic from seed_value).
## 0 = pure FBM base; 1 = pure ridged-multifractal mountain ranges.
var ridge_weight := 0.0:
	set(v):
		ridge_weight = clampf(v, 0.0, 1.0)
## 0 = no warp; 1 = full-strength coordinate warp.
var warp_strength := 0.0:
	set(v):
		warp_strength = clampf(v, 0.0, 1.0)

var _noise := FastNoiseLite.new()        # base FBM Perlin
var _ridge_noise := FastNoiseLite.new()  # ridged multifractal (same seed/scale)
var _warp_noise := FastNoiseLite.new()   # low-frequency domain-warp vector

func _init(
	p_seed: int = 1337,
	p_scale: float = 120.0,
	p_octaves: int = 4,
	p_persistence: float = 0.5,
	p_lacunarity: float = 2.0,
) -> void:
	_noise.noise_type = FastNoiseLite.TYPE_PERLIN
	_noise.fractal_type = FastNoiseLite.FRACTAL_FBM
	_noise.fractal_weighted_strength = 0.2
	_ridge_noise.noise_type = FastNoiseLite.TYPE_PERLIN
	_ridge_noise.fractal_type = FastNoiseLite.FRACTAL_RIDGED
	_warp_noise.noise_type = FastNoiseLite.TYPE_PERLIN
	seed_value = p_seed
	scale = p_scale
	octaves = p_octaves
	persistence = p_persistence
	lacunarity = p_lacunarity

## Push the current parameters into all three generators (deterministic).
func _configure() -> void:
	_noise.seed = seed_value
	_noise.frequency = 1.0 / scale
	_noise.fractal_octaves = octaves
	_noise.fractal_gain = persistence
	_noise.fractal_lacunarity = lacunarity
	_ridge_noise.seed = seed_value
	_ridge_noise.frequency = 1.0 / scale
	_ridge_noise.fractal_octaves = octaves
	_ridge_noise.fractal_gain = persistence
	_ridge_noise.fractal_lacunarity = lacunarity
	_warp_noise.seed = seed_value
	_warp_noise.frequency = 1.0 / warp_scale

## Normalised height in `[0, 1]` at world (x, z) in metres. With
## `warp_strength > 0` the sample coordinates are domain-warped; with
## `ridge_weight > 0` the FBM base is blended toward ridged-multifractal.
func get_height(x: float, z: float) -> float:
	var sx := x + offset.x
	var sz := z + offset.y
	if warp_strength > 0.0:
		var wx := _warp_noise.get_noise_2d(sx, sz)
		var wz := _warp_noise.get_noise_2d(sx + 314.159, sz + 271.828)
		sx += warp_strength * warp_scale * wx
		sz += warp_strength * warp_scale * wz
	var n: float
	if ridge_weight > 0.0:
		n = lerpf(_noise.get_noise_2d(sx, sz), _ridge_noise.get_noise_2d(sx, sz), ridge_weight)
	else:
		n = _noise.get_noise_2d(sx, sz)
	return (clampf(n, -1.0, 1.0) + 1.0) * 0.5