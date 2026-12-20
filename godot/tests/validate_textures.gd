extends SceneTree
## Headless validation for the procedural pixel-texture atlas (Plan 2 Task 1).
## Checks: all six tiles exist, are TILE×TILE, non-uniform (pixel variation),
## and deterministic (same seed identical, different seed differs).

const ATLAS_PATH := "res://scripts/terrain/texture_atlas.gd"
const TILES := ["grass", "rock", "sand", "snow", "dirt", "seabed"]

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	# Clean-red guard: fail fast if the atlas isn't implemented yet.
	var atlas_script = load(ATLAS_PATH)
	if atlas_script == null:
		_fail("texture_atlas.gd not implemented (load returned null)")
		return
	var atlas: Dictionary = atlas_script.make_atlas(1337)
	for tile: String in TILES:
		if not atlas.has(tile) or atlas[tile] == null:
			_fail("atlas missing tile: %s" % tile)
			return
		var tex: ImageTexture = atlas[tile]
		var img: Image = tex.get_image()
		if img == null or img.get_width() != 16 or img.get_height() != 16:
			_fail("tile %s is not 16x16" % tile)
			return
		if _is_uniform(img):
			_fail("tile %s is a flat color (needs pixel variation)" % tile)
			return
	# Determinism: same seed -> identical pixels.
	var atlas_again: Dictionary = atlas_script.make_atlas(1337)
	for tile: String in TILES:
		if not _images_equal(atlas[tile].get_image(), atlas_again[tile].get_image()):
			_fail("atlas not deterministic for seed 1337 (%s)" % tile)
			return
	# Different seed -> at least one tile differs.
	var atlas_other: Dictionary = atlas_script.make_atlas(9999)
	var any_diff := false
	for tile: String in TILES:
		if not _images_equal(atlas[tile].get_image(), atlas_other[tile].get_image()):
			any_diff = true
			break
	if not any_diff:
		_fail("atlas does not change with seed")
		return
	_pass()

func _is_uniform(img: Image) -> bool:
	var first: Color = img.get_pixel(0, 0)
	for y in img.get_height():
		for x in img.get_width():
			if img.get_pixel(x, y) != first:
				return false
	return true

func _images_equal(a: Image, b: Image) -> bool:
	if a.get_width() != b.get_width() or a.get_height() != b.get_height():
		return false
	for y in a.get_height():
		for x in a.get_width():
			if a.get_pixel(x, y) != b.get_pixel(x, y):
				return false
	return true

func _fail(message: String) -> void:
	print("FAIL: ", message)
	quit(1)

func _pass() -> void:
	print("texture validation PASSED")
	quit(0)
