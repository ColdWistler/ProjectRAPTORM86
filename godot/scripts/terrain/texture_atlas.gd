class_name TerrainTextureAtlas
extends RefCounted
## Procedural low-res pixel textures for the retro splat shader (Plan 2).
## Each tile is a TILE×TILE ImageTexture: a base colour plus deterministic
## per-pixel brightness jitter (seeded RNG), giving a chunky retro feel with no
## binary assets. Fully offline and deterministic from `seed`.
##
## Note: nearest-neighbour sampling (the crisp pixelated look) is a rendering
## concern enforced by Task 2's splat material; this generator owns the pixels.

const TILE := 16

## Retro-muted, distinct, readable base colours per tile.
const PALETTES := {
	"grass": Color(0.36, 0.52, 0.28),
	"rock": Color(0.47, 0.45, 0.43),
	"sand": Color(0.78, 0.71, 0.49),
	"snow": Color(0.90, 0.91, 0.93),
	"dirt": Color(0.45, 0.34, 0.24),
	"seabed": Color(0.23, 0.30, 0.35),
}

## Build the six-tile atlas as ImageTextures, deterministic from `seed`.
static func make_atlas(p_seed: int = 1337) -> Dictionary:
	var atlas := {}
	for tile_name in PALETTES:
		atlas[tile_name] = _make_tile(PALETTES[tile_name], p_seed + _tile_offset(tile_name))
	return atlas

## Stable per-tile salt so one seed yields distinct variation per tile.
static func _tile_offset(tile_name: String) -> int:
	var h := 7
	for i in tile_name.length():
		h = (h * 31 + tile_name.unicode_at(i)) & 0xFFFFF
	return h

static func _make_tile(base: Color, seed: int) -> ImageTexture:
	var img := Image.create(TILE, TILE, false, Image.FORMAT_RGBA8)
	var rng := RandomNumberGenerator.new()
	rng.seed = seed
	for y in TILE:
		for x in TILE:
			var jitter := rng.randf_range(-0.07, 0.07)
			img.set_pixel(x, y, Color(
				clampf(base.r + jitter, 0.0, 1.0),
				clampf(base.g + jitter, 0.0, 1.0),
				clampf(base.b + jitter, 0.0, 1.0),
				1.0))
	return ImageTexture.create_from_image(img)
