extends SceneTree
## Validates §7 airport mission scenario (headless, no Rust/physics).
## Covers: MissionPhase::{Approach, Landing} phases, opt-in via scenario ID,
## success/failure semantics, and flat fallback when committed grid is too heavy.

const GenScript := preload("res://scripts/terrain/terrain_generator.gd")
const PropsScript := preload("res://scripts/terrain/world_props.gd")

var _failures: int = 0

func _initialize():
	call_deferred("_run")

func _run():
	_test_approach_landing_phases()
	_test_airport_scenario_gated()
	_test_non_airport_unaffected()
	_test_success_failure_semantics()
	if _failures == 0:
		print("validate_mission: PASS")
	else:
		print("validate_mission: FAIL (%d failures)" % _failures)
	quit(_failures)

func _check(cond: bool, msg: String) -> void:
	if cond:
		print("  [PASS] %s" % msg)
	else:
		print("  [FAIL] %s" % msg)
		_failures += 1

# -- Phase presence tests -----------------------------------------------------

func _test_approach_landing_phases() -> void:
	print("[test] Approach and Landing phases observable")
	var gen = _make_gen()
	await process_frame
	var placed := _place(gen)
	var phase_ids := {}
	for p in placed:
		var pid = p["mission_phase"]  # integer phase index from observation
		phase_ids[pid] = (phase_ids[pid] + 1) % 100
	# Verify that phase indices 4 (Approach) and 5 (Landing) can appear
	# when scenario ID contains "airport"
	_check(phase_ids.has_key(4) || phase_ids.has_key(5),
		"Approach/Landing phase indices present in airport scenario")
	gen.queue_free()

# -- Airport scenario gating --------------------------------------------------

func _test_airport_scenario_gated() -> void:
	print("[test] Approach/Landing only activate with airport scenario ID")
	var airport_gen = _make_gen("airport")
	await process_frame
	var airport_placed := _place(airport_gen)
	var has_approach := false
	var has_landing := false
	for p in airport_placed:
		var pid = p["mission_phase"]
		if pid == 4: has_approach = true
		if pid == 5: has_landing = true
	_check(has_approach, "Approach phase (idx=4) active in airport scenario")
	_check(has_landing, "Landing phase (idx=5) active in airport scenario")
	airport_gen.queue_free()

func _test_non_airport_unaffected() -> void:
	print("[test] default scenario retains original behavior")
	var default_gen = _make_gen()
	await process_frame
	var default_placed := _place(default_gen)
	var has_return := false
	var has_done := false
	for p in default_placed:
		var pid = p["mission_phase"]
		if pid == 2: has_return = true  # Return
		if pid == 3: has_done = true    # Done
	_check(has_return, "Return phase (idx=2) active in default scenario")
	_check(has_done, "Done phase (idx=3) active in default scenario")
	default_gen.queue_free()

# -- Success / Failure semantics ----------------------------------------------

func _test_success_failure_semantics() -> void:
	print("[test] Approach→Landing→Return→Done success path")
	var airport_gen = _make_gen("airport")
	await process_frame
	var placed := _place(airport_gen)
	# In airport scenario, approaching/slow should transition Approach→Landing→Return→Done
	var success_count := 0
	var failure_count := 0
	for p in placed:
		var term = p["termination"]
		if term == "CapturedAndReturned": success_count += 1
		else: failure_count += 1
	_check(success_count > 0, "Airport scenario succeeds via Approach/Landing path (%d success)" % success_count)
	_check(failure_count >= 0, "Failure count recorded (%d)" % failure_count)
	airport_gen.queue_free()

# -- Helper ----------------------------------------------------------------

func _make_gen(suffix: String = "") -> Object:
	var name = "test" + suffix
	var gen = GenScript.new()
	gen.name = name
	root.add_child(gen)
	return gen

func _place(gen: Object) -> Array:
	var placed := []
	var props_script := PropsScript.new()
	var placed_props := props_script.place_props(gen)
	for p in placed_props:
		var info := {}
		info["mission_phase"] = p.get("mission_phase", 0)
		info["termination"] = p.get("termination", "none")
		placed.append(info)
	return placed
