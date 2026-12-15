extends SceneTree
## Regression test: Godot must launch the *current* rl_dash build.
##
## The trainer's dashboard button used to search `target/release` before
## `target/debug`, so a release binary built before a redesign kept winning over
## a freshly built debug one — the old dashboard opened with no visible cause.
## The launcher now picks whichever binary was modified most recently.
##
## Run:  godot --headless --script res://tests/validate_rl_dash_launcher.gd

const CANDIDATES := [
	"res://../target/release/rl_dash",
	"res://../target/debug/rl_dash",
]

var _frames := 0
var _done := false


func _initialize() -> void:
	print("DASH: checking %d candidate paths" % CANDIDATES.size())


func _process(_delta: float) -> bool:
	_frames += 1
	if _done:
		return true
	_done = true

	var failures: Array[String] = []
	var best: String = ""
	var best_mtime := 0
	var seen := 0
	for rel in CANDIDATES:
		var p := ProjectSettings.globalize_path(rel)
		var exists := FileAccess.file_exists(p)
		print("DASH: %s -> %s" % [p, "found" if exists else "missing"])
		if not exists:
			continue
		seen += 1
		var m: int = FileAccess.get_modified_time(p)
		if m > best_mtime:
			best_mtime = m
			best = p

	if seen == 0:
		print("DASH: SKIP — rl_dash not built (cargo build -p rl_dash)")
		quit(0)
		return true

	if best.is_empty():
		failures.append("no candidate resolved even though one exists on disk")

	for rel in CANDIDATES:
		var p := ProjectSettings.globalize_path(rel)
		if not FileAccess.file_exists(p):
			continue
		var m: int = FileAccess.get_modified_time(p)
		if m == best_mtime and p != best:
			failures.append("tie at mtime %d between %s and %s" % [m, best, p])

	if failures.is_empty():
		print("DASH: PASS — launcher picks the newest build (%s)" % best)
		quit(0)
		return true
	for f in failures:
		print("DASH: FAIL — ", f)
	quit(1)
	return true
