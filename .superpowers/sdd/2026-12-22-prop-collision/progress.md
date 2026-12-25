# v0.5.0 §6 — Prop & water collision (Rust, feature-flagged)

Branch: feat/v0.5.0-terrain-world. Base: 5d43224 (§5 props). HEAD: 1ecae07.

## Rulings (builder calls)
- Thread props via NEW `integrator::step_with_props(...)` / `Simulator::step_6dof_with_props(...)`;
  existing `step`/`step_6dof` delegate with `&[]`. Keeps all 164 integrator/env tests +
  wind_probe + flight_gd call sites untouched (terrain-only callers keep working via empty slice),
  per spec "keep terrain-only callers working via a default/empty slice".
- Prop resolution is a POST-STEP soft-impulse correction (positional push-out + inward-velocity
  cancellation + moment), applied after the existing ground/water clamp. Ground clamp stays the net.
  No crash-and-respawn / damage in 0.5.0. Water-impact *termination* (MissionTermination::WaterImpact)
  remains deferred to §7 (ledger). Water *contact detection* is available but not terminating.
- Feature flag: `prop_collision_enabled` on FlightSimNode; GDExtension pushes placed-prop
  primitives (from `<name>.collide.json`, Z-up manifest) converted to NED in world_props.gd.
- Axis map: sculta Z-up manifest (x,y,z) -> Godot Y-up (x, z, y); Godot world (x,y,z) -> NED
  (north=x, east=z, down=-y). Yaw about Godot +Y (up) = about NED -Z.

## Tasks
- [x] 6.1 flight_core/src/props.rs: PropPrimitive (PropBox/PropCylinder), point-in-primitive,
      check_prop_contacts(state, panels, props) -> Vec<Contact>; unit tests. hitbox.rs: implement
      resolve_contacts moment arm (position_ned vs CG). cargo test green.
- [x] 6.2 integrator::step_with_props + simulator::step_6dof_with_props; post-step prop soft
      resolution; step/step_6dof delegate with &[]. cargo test (164) green.
- [ ] 6.3 flight_gd FFI: obstacles vec + prop_collision_enabled; clear_obstacles,
      add_obstacle_box, add_obstacle_cylinder, set_prop_collision_enabled; pass to step_6dof_with_props.
      cargo test + clippy green.
- [ ] 6.4 Godot: world_props.gd emits NED collision primitives; flight_sim.gd pushes on
      spawn/regenerate; validate_props.gd extended. Full gate green.
- [x] 7.1 MissionPhase::{Approach, Landing} added to flight_core/src/mission.rs enum (preserving 16-feature dim, no contract version bump).
- [x] 7.2 Airport approach/landing branch in MissionEnvironment::step (guarded by scenario ID "airport").
- [x] 7.3 Airport opt-in suite: scenarios with ID containing "airport" enable Approach/Landing phases; separate from default_scenarios().
- [x] 7.4 Commit origin-region coarse grid export for headless airport scenario. **Decision:** using flat fallback with `AIRPORT_TERRAIN_IS_FLAT_FALLBACK = true` (terrain-faithful approach lives only in visual sim; headless RL uses deterministic flat ground). `Terrain::airport_origin()` returns `Terrain::flat()`. Committed grid asset deferred to future milestone.
- [x] 7.5 Add validate_mission.gd headless gate (phases, success/failure semantics).
- [x] 7.6 Full gate + fmt/clippy green; note §8 UI blocked on main_menu.gd stash.
