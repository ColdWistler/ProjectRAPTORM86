# Aircraft Design Full Pass + Stale Model-Reference Cleanup

**Date:** 2026-12-01
**Status:** Proposed — awaiting approval
**Scope owner:** ProjectRAPTORM86

## 1. Context

The live registries are sound. Every aircraft in `godot/scripts/main_menu.gd`
(`MQI`, `TwinEngine`, `Engine`, `m_sweep_mini`) has a TOML and either a GLB or a
procedural factory. Every RL algorithm in the Godot/Rust registries
(`ppo`, `a2c`, `d3qn`, `sac`, `td3`) has a module and registry arm. No live
"model that does not exist" was found.

The real defects are:

- stale documentation, CLI help, and local checkpoint artifacts;
- physics/visual mismatches in all four aircraft;
- collision panels authored in a different axis convention than the physics;
- engine-out throttle skew that changes the live engine's setting;
- a variable-sweep system that is never driven;
- UI copy that overstates or contradicts the implementation.

Verification before this design: `cargo fmt --all --check`, all CI clippy
commands, `cargo test --workspace`, the headless main scene, and all six Godot
validation scripts pass after fixing the GDScript type-inference error in
`godot/tests/validate_rl_menu_e2e.gd`.

## 2. Goals

1. Make the four aircraft physically consistent and visually legible.
2. Make variable sweep functional in physics and in the 3D views.
3. Correct engine-out thrust semantics.
4. Fix collision-panel frame conventions and their tests.
5. Align visual dimensions, propulsion geometry, control surfaces, and
   lighting with the TOML designs.
6. Remove stale docs/artifacts without deleting any live model or algorithm.
7. Add regression coverage for the corrected behavior.

## 3. Non-goals

- No new aircraft, algorithms, or RL observation/action channels.
- No CFD-grade aero model; sweep effects stay coefficient-level.
- No rewrite of historical specs beyond a status note and stale-path fixes.
- No deletion of `MQI`, `TwinEngine`, `Engine`, `m_sweep_mini`, `ppo`, `a2c`,
  `d3qn`, `sac`, or `td3`.

## 4. Canonical frames

Physics body axes (`flight_core/src/state.rs`): **nose +X, right +Y, down +Z**.

Godot visual axes: **nose +X, up +Y, right +Z**.

Conversion used throughout this design:

```
body_x = visual_x
body_y = visual_z
body_z = -visual_y
```

All TOML panel normals and centres of pressure will be authored in the body
frame, and TOML comments will say so.

## 5. Physics changes

### 5.1 Collision-panel frame conversion

Current configs place spans on `y` (body frame) but author normals as if `+Y`
were up and `+Z` were right. Consequences: a side wind hits the "fin" as a belly
panel, and a vertical gust hits the wing as a side panel.

Changes:

- `aircraft.toml`, `MQI.toml`, `TwinEngine.toml`, `Engine.toml`:
  - fin normal `[0,0,1]` → `[0,1,0]` (side force from crosswind);
  - wing-underside normal `[0,-1,0]` → `[0,0,1]` (force from vertical gust);
  - keep centres of pressure unchanged (they are already in body coordinates);
  - fix the header comment to `nose +X, right +Y, down +Z`.
- `m_sweep_mini.toml`: same normal conversion for `fuselage_mid`, `v_tail`,
  `boom`, `hook_body`, `inner_wing_l/r`, and the outer-wing panels. Pivot
  positions/axes remain `[0,0,1]` body-frame sweep axes.
- `flight_core/src/shape.rs`: keep the raw body-frame dot/cross math; only the
  data convention changes.
- Tests: replace the crosswind test that winds `+Z` and asserts pitch with a
  `+Y` crosswind that asserts yaw; add a `+Z` vertical-gust test that asserts a
  vertical force and roll/pitch moment, not yaw.

### 5.2 Engine-out thrust

Current `engine_thrusts` uses:

```text
left  = throttle * (1 - split)
right = throttle * (1 + split)
```

At `split = 1`, the live engine is driven to `2 * throttle` (clamped), so it
spools up when the other engine fails. Real engine-out leaves the live engine at
its commanded setting and halves total thrust.

Change:

```text
if split >= 0: left = throttle * (1 - split), right = throttle
if split < 0: left = throttle, right = throttle * (1 + split)
```

- `split = ±1` kills one engine and keeps the live engine at the master throttle.
- `split = 0` is unchanged.
- Update the doc comment in `aero.rs` and the inverted `throttle_split` comment
  in `TwinEngine.toml` (`+1 = left out`, `-1 = right out`).
- Tests: assert that at `split = 1` and `throttle = 0.8`, the live engine's thrust
  equals its `split = 0` value, and total thrust is halved relative to
  `split = 0`. Keep the existing yaw-direction and Vmc-scaling tests.

### 5.3 Functional variable sweep

Today `ControlInputs.wing_sweep` exists but every production caller sets it to
0. `build_effective_panels` exists but is unused. Both Godot views force the
visual pivots to zero.

Changes:

- Add `AircraftConfig::sweep_rad(control: f64) -> f64` (or equivalent) that maps
  `wing_sweep ∈ [0,1]` to `[sweep_min_deg, sweep_max_deg]`; disabled morphing
  returns 0.
- In `AeroFlow::from_state` / force-moment evaluation, derive `sweep` from
  `controls.wing_sweep` and apply coefficient-level effects:
  - lift-curve slope multiplied by `cos(sweep)` (bounded away from zero);
  - a small parasite-drag increment proportional to `sin²(sweep)`;
  - no change to pitching-moment derivatives in this pass.
- In the integrator/simulator/tunnel/env call sites, pass the current sweep
  instead of hard-coded `0.0`.
- Use `geometry::build_effective_panels` for shape-wind forces when a
  `morphing_wing` config exists; otherwise use `collision_panels`.
- Expose sweep to Godot:
  - add `set_wing_sweep(f64)` to `FlightSimNode` and `WindTunnelNode`;
  - `flight_sim.gd`/`wind_tunnel.gd` drive it from a new sweep control/auto
    schedule and rotate `wing_sweep_pivots` about body-Y;
  - keep the current 0–24° range and 8°/s rate.
- Tests: sweep changes CL/CD at fixed alpha; effective outer panels rotate;
  visual pivots animate; `m_sweep_mini` can still trim at 22 m/s.

### 5.4 m_sweep_mini energetics and inertia

- `k_drag = 0.039` implies Oswald `e ≈ 1.36` at `AR ≈ 5.98`, which is
  impossible. Set `k_drag = 0.053` (`e ≈ 1.0`), the least aggressive correction.
- Propulsion currently gives `T/W ≈ 1.4` and a propeller corner speed of
  ~161 m/s for an 11 kg electric pusher. Reconcile to `thrust_max = 90 N`,
  `power_max = 8000 W` (corner ~89 m/s, `T/W ≈ 0.83`). The initial 45 N / 2.45 kW
  proposal trimmed correctly but made the heuristic return leg time out in all
  three exam scenarios; 70 N / 5 kW and 80 N / 6.5 kW also timed out, while
  90 N / 8 kW completes scenario 0 within the step budget. This is the smallest
  tested correction that preserves the mission regression.
- Inertias are 2–3× high for an 11 kg, 2.7 m-span airframe. Reduce to:
  `ixx = 3.5`, `iyy = 8.0`, `izz = 8.0` kg·m². The other three aircraft pass the
  same `0.08–0.18 × span` radius-of-gyration sanity check and keep their values.
- Align the pusher thrust line with the visual propeller on the body centreline
  and set `thrust_arm = 0.0` (or document a deliberate offset).
- Tests: trim at 22 m/s, positive climb margin at full power, capture speed
  still reachable. If the mission regression fails, tune within these bounds
  rather than restoring the impossible drag/inertia values.

### 5.5 Per-aircraft lateral derivatives and stall

Add explicit values instead of inheriting the generic defaults:

| Aircraft | `cy_beta` | `cl_beta` | `cn_beta` | `cn_dr` | `alpha_stall_pos` |
|---|---:|---:|---:|---:|---:|
| MQI | -0.30 | -0.10 | 0.12 | 0.050 | 16° (default) |
| TwinEngine | -0.35 | -0.08 | 0.16 | 0.060 | 15° |
| Engine | -0.32 | -0.06 | 0.14 | 0.055 | 18° |
| m_sweep_mini | keep explicit | keep explicit | keep explicit | keep explicit | keep 16° |

Keep the remaining defaults unless a test shows a sign or stability problem.
Values are initial estimates sized to tail volume and sweep, not wind-tunnel
data; the existing stability tests must still pass.

## 6. Visual and UI changes

### 6.1 Model alignment

Measured current spans (after the existing rotation/scale):

| Aircraft | Current visual span | TOML span | New visual scale |
|---|---:|---:|---:|
| MQI | 4.75 m | 7.8 m | 0.575 |
| TwinEngine | 2.11 m | 26.0 m | 1.97 |
| Engine (procedural) | 21.1 m | 16.5 m | rebuild wing |
| m_sweep_mini (procedural) | 2.88 m | 2.7 m | rebuild wing |

- Update `aircraft_view.gd` `ALIGN` scales and `main_menu.gd` `MODEL_ALIGN`
  scales/camera distances (`MQI` ~12 m, `TwinEngine` ~38 m, `Engine` ~32 m,
  `m_sweep_mini` ~8 m).
- MQI propeller: wrap each propeller mesh in a pivot at its local AABB centre so
  the blade spins about its hub instead of orbiting its mesh origin.
- TwinEngine propellers: replace the ineffective `["Cylinder","Cone"]` leaf
  search with the two explicit hub/spinner/blade assemblies; at the corrected
  scale the engines sit at ±4.8 m, so set `engine_lateral_arm=4.8` to match.
- Add a headless model-dimension check to the Godot tests so visual span stays
  within tolerance of the TOML span.

### 6.2 Engine factory

- Preserve all control-surface pivots: rudder in `ailerons`, elevators in
  `flaps`, plus the existing ailerons/flaps. Today the final assignments
  overwrite the rudder and elevators, so they never move.
- Rotate fan and stator blades about X so blade span is radial.
- Rebuild each wing from the root: half-span 8.25 m, average chord 1.576 m,
  area 26 m² total, swept 28° about a root pivot.
- Put red nav light on the left (`-Z`) and green on the right (`+Z`).
- Set `thrust_arm = 0.55` to match the nacelles mounted 0.55 m below the CG, or
  move the nacelles to the CG plane and keep zero; document the choice.

### 6.3 m_sweep_mini factory

- Build inner fixed wings from the root to ±0.9 m and outer wings from ±0.9 m to
  ±1.35 m on pivots, matching the TOML `inner_span_frac` and sweep pivots.
- Replace the box approximation with a real tapered wing (root 0.48 m, tip
  ~0.42 m, average chord ~0.45 m) so area is 1.22 m².
- Move the skyhook ring/pylon/strop to the physics hook location
  `[-1.9, 0.08, 0]` in visual coordinates; optionally draw a cable when active.
- Put the pusher prop on the centreline and remove the 0.18 m visual offset.
- Swap nav-light colours to red-left/green-right.

### 6.4 Copy and menus

- `main_menu.gd`:
  - TwinEngine description: replace the vacuous "counter-rotating propellers
    cancel net torque" claim (the torque coefficient is zero) with a factual
    asymmetric-thrust/engine-out statement.
  - Aircraft page: say four aircraft are selectable and that the Cessna-like
    `aircraft.toml` is the non-previewed avionics/RL default.
  - Add AR, wing loading, stall speed, and T/W to the spec table/description so
    the design intent is checkable.
- `weather_menu.gd`: add `m_sweep_mini` to the aircraft selector if its weather
  path supports it (feature gap, not a bogus entry).
- `rl_agent/src/main.rs` help: `--model` lists the five algorithms plus
  eval-only `heuristic`/`hybrid`, not `ppo|heuristic`.

## 7. Stale documentation and artifacts

- `docs/rl_agent_guide.md`: 32 → 35 channels; `--log-std-init` default
  `-0.5` → `-0.2`; `src/trainer.rs` → `src/trainer/`; describe all five
  algorithms consistently.
- `docs/rl_mission_guide.md`: remove "PPO only"/future-algorithm claims; 32 → 35
  channels; correct the checkpoint path example.
- `docs/superpowers/specs/2026-11-04-rl-mission-zoo-design.md`: add a short
  status note that it is a historical plan and that the implementation lives in
  `rl_agent/src/*.rs` + `rl_agent/src/trainer/`.
- `README.md`: replace "PPO trainer/agent" shorthand with the algorithm set.
- `docs/MISSION_PPO_HANDOFF.md` and `docs/rl_mission_guide.md`: fix stale
  `checkpoints/mission_ppo` paths or mark them as examples.
- Local ignored checkpoints: move `checkpoints/expert.json`, `mission.json`,
  `reward.json`, `policy.bin`, and `tgt.bin` to a backup outside the repo. They
  are stale D3QN/mission artifacts inconsistent with the current `algo.json` /
  `net.json` / `normalizer.json`. Do not touch `runs/` or source files.

## 8. Verification

Required after implementation:

1. `cargo fmt --all --check`
2. `cargo clippy -p flight_core --all-targets -- -D warnings`
3. `cargo clippy -p flight_core --all-targets --features full-avionics -- -D warnings`
4. `cargo clippy -p rl_dash --all-targets -- -D warnings`
5. `cargo clippy -p rl_agent --all-targets -- -D warnings`
6. `cargo test --workspace --no-fail-fast`
7. All six `godot/tests/validate_*.gd` scripts, including the new
   model-dimension check
8. Main scene headless run with no `SCRIPT ERROR` / `ERROR` lines
9. Manual visual smoke check of all four aircraft in the menu and flight scene

## 9. Risks

- **Dynamics changes invalidate existing `m_sweep_mini` checkpoints.** They are
  local, ignored artifacts; training must restart after the retune.
- **Sweep coefficient effects are approximate.** They make the feature real
  without claiming CFD fidelity.
- **TwinEngine scale increases to ~1.97.** Camera framing and menu preview
  distances must be updated with it.
- **Per-aircraft derivative values are estimates.** Existing stability tests are
  the gate; revert individual values if they create a sign or divergence
  regression.
- **Historical specs are intentionally not rewritten into current docs.**

## 10. Approval

Approval of this document authorizes creating the implementation plan and then
editing physics, configs, visuals, tests, docs, and local ignored checkpoints as
described above.
