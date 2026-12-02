# Aircraft Design Full Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make all four aircraft physically consistent, visually aligned, and functional (including engine-out and variable sweep), and clean stale model references without deleting any live model.

**Architecture:** Keep the existing Rust 6-DOF core and Godot front-end. Correct data conventions first, then engine/sweep behavior, then per-aircraft TOML values, then GDExtension/GDScript visuals, and finally docs/artifacts. Each task ends with a focused Rust or Godot regression test.

**Tech Stack:** Rust 2021, nalgebra, Godot 4.7 GDScript, godot-rust GDExtension, TOML configs.

**Spec:** `docs/superpowers/specs/2026-12-01-aircraft-design-full-pass.md`

## Global Constraints

- Physics body frame: **nose +X, right +Y, down +Z**. Godot visual frame: **nose +X, up +Y, right +Z**. Convert as `body=(visual.x, visual.z, -visual.y)`.
- Do **not** remove `MQI`, `TwinEngine`, `Engine`, `m_sweep_mini`, `ppo`, `a2c`, `d3qn`, `sac`, or `td3` from live registries.
- `m_sweep_mini` sweep remains 0–24° at 8°/s; sweep control is normalized `[0,1]`.
- `m_sweep_mini` retune targets: `k_drag=0.053`, `thrust_max=90.0`, `power_max=8000.0`, `ixx=3.5`, `iyy=8.0`, `izz=8.0`. (45 N / 2.45 kW was rejected by the mission timeout regression.)
- Preserve existing user changes in the dirty working tree. Do not create commits unless the user explicitly asks for them.
- Every task ends with its focused tests passing; Task 10 runs the full CI-equivalent gate.

## Review Focus

1. **Crosswind sign:** a body-`+Y` wind on the fin must yaw, not pitch. Pinned by Task 1 `crosswind_on_fin_yaws_about_body_z`.
2. **Engine-out side and power:** `split=+1` must kill the left engine without spooling up the right. Pinned by Task 2 `engine_out_keeps_live_engine_at_commanded_throttle`.
3. **Sweep must be inert on fixed-wing configs:** `wing_sweep=1` on MQI/TwinEngine/Engine must produce identical coefficients. Pinned by Task 3 `fixed_wing_configs_ignore_sweep`.
4. **Propeller reparenting must not move geometry:** pivots rotate around hubs while world-space geometry stays put at rest. Pinned by Task 6 `validate_aircraft_models.gd` rest-pose checks.
5. **m_sweep mission flyability:** the retuned mini must still trim at 22 m/s and pass mission/env tests. Pinned by Task 4 and Task 10.

---

### Task 1: Collision-panel body-frame conversion

**Files:**
- Modify: `aircraft.toml`, `MQI.toml`, `TwinEngine.toml`, `Engine.toml`, `m_sweep_mini.toml`
- Test: `flight_core/src/shape.rs` test module

**Interfaces:**
- Consumes: existing `shape::compute_shape_wind(state, panels, wind_earth)`.
- Produces: TOML panel normals in body coordinates; no Rust API change.

- [ ] **Step 1: Write failing frame-convention tests**

Add to `flight_core/src/shape.rs`:

```rust
#[test]
fn aircraft_toml_fin_and_wing_normals_are_body_frame() {
    // load aircraft.toml; fin normal == [0,1,0], wing normal == [0,0,1]
}

#[test]
fn crosswind_on_fin_yaws_about_body_z() {
    // fin: normal [0,1,0], cp [-1.9,0,0], wind [0,5,0]
    // assert moment.z < 0 and moment.y.abs() < 1e-9
}

#[test]
fn vertical_gust_on_wing_produces_vertical_force_and_roll() {
    // wing: normal [0,0,1], cp [0,5,0], wind [0,0,5]
    // assert force.z > 0, moment.x > 0, moment.z.abs() < 1e-9
}
```

- [ ] **Step 2: Run tests to establish the current failure**

Run: `cargo test -p flight_core aircraft_toml_fin_and_wing_normals_are_body_frame crosswind_on_fin_yaws_about_body_z vertical_gust_on_wing_produces_vertical_force_and_roll -- --nocapture`
Expected: the TOML convention test fails before the config edit.

- [ ] **Step 3: Convert all TOML normals and comments**

- Fin normals `[0,0,1]` → `[0,1,0]`.
- Wing-underside normals `[0,-1,0]` → `[0,0,1]`.
- Keep centres of pressure and pivot axes unchanged.
- Fix `aircraft.toml` header to `nose +X, right +Y, down +Z`.
- Apply the same conversion to `m_sweep_mini.toml` fixed and outer-wing panels.

- [ ] **Step 4: Run the focused tests**

Run: `cargo test -p flight_core shape:: -- --nocapture`
Expected: PASS.

---

### Task 2: Real engine-out thrust semantics

**Files:**
- Modify: `flight_core/src/aero.rs:195-253`
- Modify: `TwinEngine.toml:38`, `flight_core/src/config.rs:260-265`
- Test: `flight_core/src/tests.rs`

**Interfaces:**
- Consumes: existing `engine_thrusts(config, throttle, throttle_split, v_tas, density_factor)`.
- Produces: `pub(crate) fn engine_thrusts(...) -> (f64, f64, f64)` with `split=+1` = left out and `split=-1` = right out.

- [ ] **Step 1: Write the failing engine-out test**

Add to `flight_core/src/tests.rs`:

```rust
#[test]
fn engine_out_keeps_live_engine_at_commanded_throttle() {
    let c = twin_default();
    let (l0, r0, _) = crate::aero::engine_thrusts(&c, 0.8, 0.0, 60.0, 1.0);
    let (l1, r1, _) = crate::aero::engine_thrusts(&c, 0.8, 1.0, 60.0, 1.0);
    assert_eq!(l1, 0.0);
    assert!((r1 - r0).abs() < 1e-9);
    assert!(((l1 + r1) - 0.5 * (l0 + r0)).abs() < 1e-9);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p flight_core engine_out_keeps_live_engine_at_commanded_throttle -- --nocapture`
Expected: FAIL because the current right engine is driven above `r0`.

- [ ] **Step 3: Implement asymmetric reduction without live-engine spool-up**

In `engine_thrusts`, replace the two throttle formulas with:

```rust
let (left_thr, right_thr) = if split >= 0.0 {
    (throttle * (1.0 - split), throttle)
} else {
    (throttle, throttle * (1.0 + split))
};
```

Clamp both to `[0,1]`; update the doc comment to say total thrust falls as one engine is reduced. Correct the inverted `TwinEngine.toml` split comment.

- [ ] **Step 4: Run focused and existing twin tests**

Run: `cargo test -p flight_core twin_ engine_out_ -- --nocapture`
Expected: PASS, including existing yaw-direction and Vmc tests.

---

### Task 3: Functional sweep in the Rust physics core

**Files:**
- Modify: `flight_core/src/config.rs`
- Modify: `flight_core/src/aero.rs` (`AeroFlow::from_state`)
- Modify: `flight_core/src/integrator.rs:117-126`
- Modify: `flight_gd/src/tunnel.rs:680-696`
- Test: `flight_core/src/tests.rs`

**Interfaces:**
- Produces:
  - `AircraftConfig::sweep_rad(&self, fraction: f64) -> f64`
  - `AircraftConfig::effective_collision_panels(&self, sweep_rad: f64) -> std::borrow::Cow<'_, [CollisionPanel]>`
  - `AeroFlow::cl_cd(&self) -> (f64, f64)` as `pub(crate)` for tests.
- Consumes: existing `geometry::build_effective_panels` and `ControlInputs.wing_sweep`.

- [ ] **Step 1: Write failing sweep tests**

Add tests:

```rust
#[test]
fn sweep_rad_maps_control_fraction() {
    // m_sweep_mini.toml: sweep_rad(0.0)==0, sweep_rad(1.0)==24deg
}

#[test]
fn fixed_wing_configs_ignore_sweep() {
    // MQI: aero_flow(... wing_sweep 0 vs 1 ...).cl_cd() identical
}

#[test]
fn sweep_changes_mini_lift_and_drag() {
    // m_sweep at fixed alpha/state: CL at 1.0 < CL at 0.0; CD at 1.0 > CD at 0.0
}

#[test]
fn effective_panels_rotate_outer_wing() {
    // outer_wing_l cp differs between sweep 0 and 24deg; fixed panel cp does not
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p flight_core sweep_ effective_panels_ fixed_wing_ -- --nocapture`
Expected: FAIL (missing methods and zero sweep effects).

- [ ] **Step 3: Implement config helpers**

- `sweep_rad`: return 0 for no/enabled=false morphing config; otherwise clamp fraction to `[0,1]` and interpolate min/max degrees to radians.
- `effective_collision_panels`: return `Cow::Borrowed(&self.collision_panels)` for fixed-wing aircraft, otherwise `Cow::Owned(build_effective_panels(morphing, sweep_rad))`.

- [ ] **Step 4: Implement coefficient-level sweep effects**

In `AeroFlow::from_state`:

- `sweep = config.sweep_rad(controls.wing_sweep)`;
- multiply `cla_effective` by `sweep.cos().max(0.5)`;
- add `0.01 * sweep.sin().powi(2)` to the zero-lift drag term;
- add `pub(crate) fn cl_cd(&self) -> (f64, f64) { (self.cl, self.cd) }`.

- [ ] **Step 5: Use effective panels for shape wind**

In `integrator.rs` and `tunnel.rs`, replace direct `config.collision_panels` use with `config.effective_collision_panels(config.sweep_rad(controls.wing_sweep))`.

- [ ] **Step 6: Run focused tests**

Run: `cargo test -p flight_core sweep_ effective_panels_ fixed_wing_ -- --nocapture`
Expected: PASS.

---

### Task 4: Per-aircraft config retune

**Files:**
- Modify: `m_sweep_mini.toml`, `TwinEngine.toml`, `Engine.toml`, `MQI.toml`
- Test: `flight_core/src/tests.rs`

**Interfaces:**
- Consumes: Task 3 sweep helpers and existing `trim_level_flight`.
- Produces: the exact values in Global Constraints and the spec derivative table.

- [ ] **Step 1: Write failing config sanity tests**

```rust
#[test]
fn mini_induced_drag_has_physical_oswald_efficiency() {
    // e = 1/(PI * AR * k_drag); assert 0.5..=1.001 contains e
}

#[test]
fn mini_trims_at_mission_speed_after_retune() {
    // trim_level_flight(&m_sweep_config, 1000.0, 22.0)
    // elevator/throttle finite; throttle in [0,1]
}

#[test]
fn twin_engine_arm_matches_scaled_visual() {
    // assert (config.engine_lateral_arm - 4.8).abs() < 1e-9
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p flight_core mini_ twin_engine_arm_ -- --nocapture`
Expected: FAIL on Oswald efficiency and arm.

- [ ] **Step 3: Apply the TOML retune**

- `m_sweep_mini.toml`: `k_drag=0.053`, `thrust_max=90.0`, `power_max=8000.0`, `ixx=3.5`, `iyy=8.0`, `izz=8.0`, `thrust_arm=0.0`.
- `TwinEngine.toml`: `engine_lateral_arm=4.8` to match the 26 m visual's engine locations; add explicit `cy_beta=-0.35`, `cl_beta=-0.08`, `cn_beta=0.16`, `cn_dr=0.06`, `alpha_stall_pos=15deg`.
- `Engine.toml`: add `cy_beta=-0.32`, `cl_beta=-0.06`, `cn_beta=0.14`, `cn_dr=0.055`, `alpha_stall_pos=18deg`, `thrust_arm=0.55`.
- `MQI.toml`: add `cy_beta=-0.30`, `cl_beta=-0.10`, `cn_beta=0.12`, `cn_dr=0.05`.

- [ ] **Step 4: Run focused tests and mission/env regression**

Run: `cargo test -p flight_core mini_ twin_ -- --nocapture`
Then: `cargo test -p flight_core -p rl_agent --no-fail-fast`
Expected: PASS. If a mission test fails only because of the new thrust/inertia, adjust within the approved bounds and record the final values in the spec.

---

### Task 5: Godot sweep bridge and controls

**Files:**
- Modify: `flight_core/src/simulator.rs:56-82`, `flight_core/examples/wind_probe.rs`
- Modify: `flight_gd/src/sim.rs`, `flight_gd/src/tunnel.rs`
- Modify: `godot/scripts/flight_sim.gd`, `godot/scripts/wind_tunnel.gd`
- Test: `godot/tests/validate_sweep.gd` (create)

**Interfaces:**
- Produces:
  - `Simulator::step_6dof(..., flaps: f64, wing_sweep: f64, wind_earth: Option<&Vector3<f64>>, dt: f64, terrain: Option<&Terrain>)`
  - `FlightSimNode.set_wing_sweep(fraction: f64)` and `WindTunnelNode.set_wing_sweep(fraction: f64)`
  - GDScript `wing_sweep`/`wing_sweep_target` floats in `[0,1]`; `X` toggles the target for `m_sweep_mini`.

- [ ] **Step 1: Write a failing Godot sweep test**

`validate_sweep.gd` builds `MSweepFactory`, asserts two outer pivots at visual `z=±0.9`, applies the documented visual formula `pivot.rotation.y = -side * deg_to_rad(24.0)`, and asserts opposite rotations with non-zero X displacement of the outer-wing tips.

- [ ] **Step 2: Run test to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_sweep.gd`
Expected: FAIL until Task 8 factory pivots exist; keep the test skipped with a clear message until then if necessary.

- [ ] **Step 3: Add the Rust/GDExtension sweep plumbing**

- Add `wing_sweep` to `Simulator::step_6dof` and pass it into `ControlInputs`; update both example call sites.
- Add clamped `wing_sweep` fields and `set_wing_sweep` methods to `FlightSimNode` and `WindTunnelNode`; pass the value through both avionics and manual paths.

- [ ] **Step 4: Add rate-limited GDScript sweep control**

- `X` toggles target 0↔1 only for `m_sweep_mini`.
- Move current sweep toward target at `(8.0 / 24.0) * delta` per second.
- Call the extension setter each physics frame.
- Rotate each pivot with `pivot.rotation.y = -entry.side * current_sweep * deg_to_rad(24.0)`; do not reset rotations to zero.

- [ ] **Step 5: Build and run the sweep test plus headless scenes**

Run: `cargo check -p flight_gd`
Run: `godot --headless --path godot --quit-after 120 res://scenes/flight_sim.tscn`
Run: `godot --headless --path godot --quit-after 120 res://scenes/wind_tunnel.tscn`
Expected: exit 0, no script errors.

---

### Task 6: GLB alignment and propeller pivots

**Files:**
- Modify: `godot/scripts/aircraft_view.gd:18-41,54-139`
- Modify: `godot/scripts/main_menu.gd:63-84`
- Test: `godot/tests/validate_aircraft_models.gd` (create)

**Interfaces:**
- Produces: `_make_propeller_pivot(root: Node3D, assembly: Array, hub_global: Vector3) -> Node3D`; `propellers` contains pivots, not raw mesh leaves.
- TwinEngine assemblies: `["Cylinder_002","Cone_001","Cube_014"]` and `["Cylinder","Cone","Cube_009"]`.

- [ ] **Step 1: Write the failing model-dimension test**

For each aircraft, instantiate `AircraftView`, call `set_model`, compute world AABB, and assert:

- MQI span `7.8 ± 5%`; TwinEngine `26.0 ± 5%`;
- non-empty `propellers` for all four;
- MQI and TwinEngine propeller pivots rotate without changing their rest-pose hub position.

- [ ] **Step 2: Run test to verify it fails**

Run: `godot --headless --path godot --script res://tests/validate_aircraft_models.gd`
Expected: FAIL on spans and TwinEngine propeller count.

- [ ] **Step 3: Update scales and propeller discovery**

- MQI scale `0.575`, TwinEngine scale `1.97`.
- Replace the `Cylinder`/`Cone` substring search with the two explicit assemblies above.
- Add `_make_propeller_pivot`: create a pivot at the hub in root-local space, reparent assembly nodes with `keep_global_transform=true`, and return the pivot.
- For MQI, use the propeller mesh AABB centre as the hub.

- [ ] **Step 4: Update menu alignment**

`MODEL_ALIGN`: MQI `scale=0.575`, `cam_dist=12.0`; TwinEngine `scale=1.97`, `cam_dist=38.0`; mini `cam_dist=8.0`.

- [ ] **Step 5: Run the model test**

Run: `godot --headless --path godot --script res://tests/validate_aircraft_models.gd`
Expected: MQI/TwinEngine assertions PASS; procedural assertions may remain for Tasks 7–8.

---

### Task 7: Engine factory corrections

**Files:**
- Modify: `godot/scripts/engine_factory.gd`
- Test: `godot/tests/validate_aircraft_models.gd`

**Interfaces:**
- Consumes: Task 6 model test and existing `result` dictionary.
- Produces: `ailerons=[rudder,ail_r,ail_l]`, `flaps=[elev_l,elev_r,flap_r,flap_l]`; 16.5 m span / 26 m² visual wing.

- [ ] **Step 1: Extend the failing test**

Assert Engine span `16.5 ± 5%`, two fan pivots, rudder present in `ailerons`, and two elevators plus two flaps in `flaps`.

- [ ] **Step 2: Implement the factory fixes**

- Stop overwriting the rudder/elevator arrays; append all surfaces.
- Rotate fan/stator blades about X.
- Build each wing from a root pivot with half-span 8.25 m and average chord 1.576 m, swept 28°.
- Red nav light on `-Z`, green on `+Z`.
- Keep nacelles at `y=-0.55` to match Task 4 `thrust_arm=0.55`.

- [ ] **Step 3: Run the model test and scene smoke test**

Run: `godot --headless --path godot --script res://tests/validate_aircraft_models.gd`
Run: `godot --headless --path godot --quit-after 120 res://scenes/flight_sim.tscn`
Expected: PASS / exit 0 with no script errors.

---

### Task 8: m_sweep_mini factory corrections

**Files:**
- Modify: `godot/scripts/m_sweep_factory.gd`
- Test: `godot/tests/validate_aircraft_models.gd`, `godot/tests/validate_sweep.gd`

**Interfaces:**
- Produces: fixed inner wings 0→±0.9 m; outer-wing pivots at `z=±0.9` carrying tapered outer panels to ±1.35 m; hook at visual `[-1.9,0.08,0]`; centreline pusher.

- [ ] **Step 1: Extend the failing tests**

Assert mini span `2.7 ± 5%`, outer pivot locations, hook position within 0.05 m of the physics hook converted to visual coordinates, and red-left/green-right nav lights.

- [ ] **Step 2: Implement the factory rebuild**

- Replace `_tapered_wing`'s box-only return with a tapered `ArrayMesh` (root chord 0.48 m, tip chord ~0.42 m).
- Split fixed inner and pivoting outer wings; return outer pivots with `side=-1/+1`.
- Move hook/pylon/strop/horns to the physics hook location.
- Move motor/prop to `y=0` and swap nav-light colours.

- [ ] **Step 3: Run both model and sweep tests**

Run: `godot --headless --path godot --script res://tests/validate_aircraft_models.gd`
Run: `godot --headless --path godot --script res://tests/validate_sweep.gd`
Expected: PASS.

---

### Task 9: UI copy, stale docs, and local artifacts

**Files:**
- Modify: `godot/scripts/main_menu.gd`, `godot/scripts/weather_menu.gd`
- Modify: `rl_agent/src/main.rs` help text
- Modify: `README.md`, `docs/rl_agent_guide.md`, `docs/rl_mission_guide.md`, `docs/MISSION_PPO_HANDOFF.md`
- Modify: `docs/superpowers/specs/2026-11-04-rl-mission-zoo-design.md` (status note only)
- Move to backup outside repo: `checkpoints/expert.json`, `mission.json`, `reward.json`, `policy.bin`, `tgt.bin`

**Interfaces:**
- No API changes. `aircraft.toml` remains the avionics/RL default but is not added as a fifth previewed aircraft.

- [ ] **Step 1: Correct UI copy and menus**

- TwinEngine: factual asymmetric-thrust/engine-out description; remove the unsupported torque-cancellation claim.
- Aircraft page: four selectable aircraft plus the non-previewed `aircraft.toml` default.
- Add AR, wing loading, stall speed, and T/W to the spec display.
- Add `m_sweep_mini` to `weather_menu.gd` if its weather path supports it.
- Update m_sweep thrust/power in `AIRCRAFT` to `90.0`/`8000.0` and `k=0.053`.

- [ ] **Step 2: Correct CLI help and docs**

- `--model`: five algorithms plus eval-only `heuristic`/`hybrid`.
- `--log-std-init`: `-0.2`; mission contract: 35 channels; trainer path: `src/trainer/`.
- Remove PPO-only/future-algorithm wording; correct stale checkpoint examples.
- Add the historical status note to the 2026-11-04 spec.

- [ ] **Step 3: Quarantine stale ignored checkpoint files**

Run:

```bash
mkdir -p /tmp/opencode/raptor-checkpoints-stale-20261201
mv checkpoints/expert.json checkpoints/mission.json checkpoints/reward.json checkpoints/policy.bin checkpoints/tgt.bin /tmp/opencode/raptor-checkpoints-stale-20261201/
```

Do not delete `algo.json`, `net.json`, `net.bin`, `normalizer.json`, or `trainer.json`.

- [ ] **Step 4: Verify no stale user-facing strings remain**

Run: `grep -RniE "32-channel|--model ppo\\|heuristic|Counter-rotating propellers cancel net torque" README.md docs rl_agent/src godot/scripts`
Expected: no live stale claims (historical notes/examples must be explicitly labelled).

---

### Task 10: Full verification gate

**Files:**
- Modify only files required to fix failures discovered here.

**Interfaces:**
- Consumes all previous tasks.

- [ ] **Step 1: Run formatting and clippy**

Run all five commands from spec §8. Expected: exit 0.

- [ ] **Step 2: Run the complete Rust suite**

Run: `cargo test --workspace --no-fail-fast`
Expected: 0 failed; ignored tests remain ignored.

- [ ] **Step 3: Run all Godot validation scripts**

Run each `godot/tests/validate_*.gd` headlessly, including the new model and sweep tests. Expected: exit 0; no `SCRIPT ERROR` or `ERROR` lines.

- [ ] **Step 4: Run the main scene and report evidence**

Run: `godot --headless --path godot --quit-after 240`
Expected: exit 0 with no errors. Summarize changed files, final retuned values, test counts, and the checkpoint backup location.
