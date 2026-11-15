# Frame v2 + 3D Flight Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bump the live flight-frame stream to schema v2 with G-load, AGL, mission phase, and target/home geometry, then add a native 3D flight-path tab to `rl_dash` that renders Ace Combat-style ribbons from it.

**Architecture:** `flight_core` captures two new true-state values (`g_load`, `agl`) and exposes mission geometry on `MissionContext`; `rl_agent::stream` appends nine fields to `Frame` and publishes `rl_agent.stream.v2`; mission runs begin streaming by delegating `MissionEnv::frame()`; `rl_dash` gains a self-contained `flight` module with a validating wire reader, a live-ring/episode reader, and a custom perspective painter.

**Tech Stack:** Rust workspace (`flight_core`, `rl_agent`, `rl_dash`), egui/eframe 0.35 `Painter`, no new crates. GDScript reader in `godot/scripts/rl_frame_reader.gd`.

**Spec:** This document (Options A/B/C analysis and the chosen Option C are in the session record; the decisions are restated below).

## Global Constraints

- No new crate dependencies in any workspace member.
- `Frame` stays `#[repr(C)]` with 4-byte scalar fields only; `FRAME_BYTES` is derived from `size_of`.
- Schema string becomes exactly `rl_agent.stream.v2`; `RING_SLOTS` stays `65536`.
- New frame fields append after `reward`; all existing offsets stay unchanged.
- Little-endian on disk; readers decode at published offsets, never by casting.
- Mission runs must stream frames after this change; avionics runs must keep streaming exactly as before.
- `cargo test -p rl_agent -p rl_dash` and `cargo clippy -p rl_agent -p rl_dash --all-targets -- -D warnings` must pass.
- `godot/scripts/rl_frame_reader.gd` must validate the v2 manifest and hard-fail on v1.

## Frame v2 Layout

Appended after `reward` (offset 120):

| Offset | Field | Type | Meaning |
| --- | --- | --- | --- |
| 124 | `g_load` | f32 | Signed body-normal load factor (`specific_force.z / g0`), 1.0 level |
| 128 | `agl` | f32 | Height above the ground datum (m) |
| 132 | `target_north` | f32 | Mission pickup north (m), 0 when none |
| 136 | `target_east` | f32 | Mission pickup east (m) |
| 140 | `target_altitude` | f32 | Mission pickup altitude (m) |
| 144 | `home_north` | f32 | Episode home/start north (m) |
| 148 | `home_east` | f32 | Episode home/start east (m) |
| 152 | `phase` | u32 | 0 outbound, 1 capture, 2 return, 3 done, `u32::MAX` none |
| 156 | `mission_flags` | u32 | bit0 has_mission, bit1 captured |

`FRAME_BYTES = 160`, `FRAME_FIELD_COUNT = 41`, ring file = 10,485,760 bytes.

## Review Focus

- **Ring wrap while the reader is attached:** frames near `head % RING_SLOTS` must decode oldest-first with no duplicate or torn frame.
- **Mission baseline:** an avionics run must not suddenly report `g_load = 0` or `phase = outbound`; non-mission frames must use `phase = u32::MAX`, `mission_flags = 0`.
- **Specific-force sign convention:** level flight must read about `+1.0`, a pull must increase it, and a push must go negative.
- **AGL on the ground:** a frame at the crash altitude must read near `0`, not near `altitude`.
- **v1 file encountered by a v2 reader:** must report a clear schema error and draw nothing, never guess offsets.
- **Missing/empty ring:** a run with `--stream off` or zero frames must show an actionable message.

---

### Task 1: `flight_core` true-state additions (`g_load`, `agl`) and specific-force plumbing

**Files:**
- Modify: `flight_core/src/frame.rs`
- Modify: `flight_core/src/integrator.rs`
- Modify: `flight_core/src/simulator.rs`
- Modify: `flight_core/src/env.rs`
- Test: inline `#[cfg(test)]` modules in `frame.rs`, `integrator.rs`, `env.rs`

**Interfaces:**
- Consumes: existing `AircraftState`, `Simulator`, `AvionicsEnvironment`.
- Produces: `FlightFrame.g_load: f64`, `FlightFrame.agl: f64`; `integrator::step(...) -> nalgebra::Vector3<f64>` (body specific force); `Simulator.last_specific_force_body`; `AvionicsEnvironment::frame()` populates both fields.

- [ ] **Step 1:** In `integrator.rs`, change `derivatives` to return `(DynState, Vector3<f64>)` where the second value is `(forces - gravity_body) / mass`, and change `pub fn step(...)` to return the k1 specific force. Update the four `derivatives` call sites in `step`.
- [ ] **Step 2:** Add a failing test `step_returns_level_flight_specific_force` in `integrator.rs`: trim at 1000 m / 60 m/s, step once, assert `sf.z / G` is within `0.9..=1.1`. Run it and watch it fail to compile/pass.
- [ ] **Step 3:** Add `last_specific_force_body: Vector3<f64>` to `Simulator`, initialize to `[0,0,G]` in `new`, and store the `step` return in `step_6dof`.
- [ ] **Step 4:** Add `g_load: f64` and `agl: f64` to `FlightFrame`; `capture` fills `g_load: 1.0` and `agl: state.altitude()` as flat-ground defaults.
- [ ] **Step 5:** Add `last_specific_force_body` to `AvionicsEnvironment`; initialize to `[0,0,G]` in `with_config`, reset to the same in `reset_trimmed`, store the `step` return, and set `f.g_load = self.last_specific_force_body.z / G; f.agl = self.sim.state.altitude() - self.config.ground_altitude;` in `frame()`.
- [ ] **Step 6:** Add failing tests in `env.rs`: `frame_reports_level_flight_g_load` (≈1.0) and `frame_reports_agl_above_ground_datum` (altitude − ground_altitude).
- [ ] **Step 7:** Run `cargo test -p flight_core`; commit.

### Task 2: Mission geometry and mission frame streaming

**Files:**
- Modify: `flight_core/src/mission.rs`
- Modify: `rl_agent/src/mission_env.rs`
- Test: inline tests in `mission.rs` and `mission_env.rs`

**Interfaces:**
- Consumes: Task 1's `AvionicsEnvironment::frame()`.
- Produces: `MissionContext { phase, step, captured, pickup_north, pickup_east, pickup_altitude, home_north, home_east }`; `MissionEnvironment::frame() -> FlightFrame`; `MissionEnv::frame() -> Some(...)`.

- [ ] **Step 1:** Add the five `f64` geometry fields to `MissionContext`; fill pickup from `self.scenario` and home from `start_north`/`start_east` captured during `reset_with_scenario` (store as `home_north`/`home_east` fields on `MissionEnvironment`).
- [ ] **Step 2:** Add `pub fn frame(&self) -> FlightFrame { self.inner.frame() }` to `MissionEnvironment`.
- [ ] **Step 3:** Change `MissionEnv::frame()` to `Some(self.inner.frame())`.
- [ ] **Step 4:** Failing test in `mission.rs`: after `reset_with_scenario`, `context()` reports the scenario pickup and the reset position as home.
- [ ] **Step 5:** Failing test in `mission_env.rs`: `env.frame()` is `Some`, finite, and has `agl >= 0` at reset.
- [ ] **Step 6:** Run `cargo test -p flight_core -p rl_agent`; commit.

### Task 3: `Frame` v2 wire format

**Files:**
- Modify: `rl_agent/src/stream.rs`
- Test: inline tests in `stream.rs`

**Interfaces:**
- Produces: `STREAM_SCHEMA = "rl_agent.stream.v2"`, nine new `Frame` fields, `FRAME_BYTES = 160`, updated `FRAME_FIELD_OFFSETS`/`FRAME_FIELD_NAMES`, `Frame::from_flight` defaulting mission fields to none, and `Frame::apply_mission(&mut self, ctx: &MissionContext)`.

- [ ] **Step 1:** Bump `STREAM_SCHEMA`; add the nine fields in the documented order; update the offset and name tables and `FRAME_FIELD_COUNT`.
- [ ] **Step 2:** In `from_flight`, set `g_load` from `f.g_load`, `agl` from `f.agl`, `target_*`/`home_*` to `0.0`, `phase` to `u32::MAX`, and `mission_flags` to `0`.
- [ ] **Step 3:** Add `pub fn apply_mission(&mut self, ctx: &flight_core::MissionContext)` setting phase (cast), `mission_flags = HAS_MISSION | captured<<1`, and the five geometry fields.
- [ ] **Step 4:** Failing tests: `frame_v2_is_160_bytes`, `published_field_offsets_match_the_real_on_disk_layout` (extend the probe), `manifest_is_v2`, and `non_mission_frame_has_no_phase`.
- [ ] **Step 5:** Run `cargo test -p rl_agent stream::`; commit.

### Task 4: Populate mission fields and stream mission frames in the trainer

**Files:**
- Modify: `rl_agent/src/trainer.rs`
- Test: `rl_agent/tests/mission_training_cli.rs` (or a new inline/focused integration test)

**Interfaces:**
- Consumes: Task 2's mission context and Task 3's `apply_mission`.
- Produces: mission `frames.bin`, `episodes/`, and `env` telemetry populated like avionics runs.

- [ ] **Step 1:** At the frame-push site, build the frame mutably and call `apply_mission` when `env.mission_context()` is `Some`.
- [ ] **Step 2:** Failing integration test: run a tiny mission training config with `--stream on`, then assert `frames.bin` has a non-zero head and `episodes/` contains at least one file whose frames have `phase != u32::MAX` and a non-zero pickup target.
- [ ] **Step 3:** Run the mission CLI tests; commit.

### Task 5: Godot v2 reader

**Files:**
- Modify: `godot/scripts/rl_frame_reader.gd`

**Interfaces:**
- Consumes: Task 3 layout.
- Produces: `EXPECTED_SCHEMA = "rl_agent.stream.v2"`, `FRAME_BYTES = 160`, new offsets, and extended `latest`/trail dictionaries.

- [ ] **Step 1:** Update the schema, stride, and offset constants; add `O_G_LOAD`, `O_AGL`, `O_TARGET_N/E/ALT`, `O_HOME_N/E`, `O_PHASE`, `O_MISSION_FLAGS`.
- [ ] **Step 2:** Extend `_append` to store `g_load`, `agl`, `phase`, `mission_flags`, and the target/home values.
- [ ] **Step 3:** Verify with a small GDScript-free sanity check: parse the shipped `stream.json`-shaped JSON produced by the Rust test (offsets count 41, last offset 156). Record the check in the commit message.
- [ ] **Step 4:** Commit.

### Task 6: `rl_dash` flight wire + readers

**Files:**
- Create: `rl_dash/src/flight/mod.rs`
- Create: `rl_dash/src/flight/wire.rs`
- Create: `rl_dash/src/flight/reader.rs`
- Modify: `rl_dash/src/main.rs` (`mod flight;` only)
- Test: inline tests in `wire.rs` and `reader.rs`

**Interfaces:**
- Produces: `wire::{validate_manifest, read_head, decode, Sample, SamplePath}`; `reader::{LiveRing, EpisodeMeta, list_episodes, load_episode, EpisodeCache}`.

- [ ] **Step 1 (wire):** Write failing tests for manifest validation (v2 pass, v1/stride/offset-count fail), head decoding, and a 160-byte decode round-trip at every field offset.
- [ ] **Step 2:** Implement `wire.rs` to pass them.
- [ ] **Step 3 (reader):** Write failing tests for: seeding the last N ring frames oldest-first, incremental poll returning only new frames, wrap-around, head reset detection, episode change producing a new segment, `episodes.jsonl` metadata parsing, and truncated episode files.
- [ ] **Step 4:** Implement `reader.rs` to pass them.
- [ ] **Step 5:** Run `cargo test -p rl_dash flight::`; commit.

### Task 7: `rl_dash` 3D view and tab

**Files:**
- Create: `rl_dash/src/flight/view.rs`
- Modify: `rl_dash/src/flight/mod.rs`
- Modify: `rl_dash/src/main.rs` (tab enum, app field, tab button, dispatch)
- Test: inline tests in `view.rs` and `mod.rs`

**Interfaces:**
- Consumes: Task 6 readers.
- Produces: `ViewState::draw(ui, &[SamplePath], Option<&Sample>, &FlightMeta)`, `Camera` projection/orbit/zoom/fit, and `FlightTab::ui(ui, &[(String, PathBuf, bool)])`.

- [ ] **Step 1:** Write failing camera tests: a point in front projects inside the rect, a point behind returns `None`, `fit` centers non-degenerate bounds, and a single-point path fits without NaN.
- [ ] **Step 2:** Implement `view.rs`: orbit camera, NED→altitude-up transform, ground grid, depth-sorted segments, altitude/phase color, markers, HUD, error states.
- [ ] **Step 3:** Implement `FlightTab`: run/source selectors, live/episode polling at the dashboard cadence, episode picker with reward/termination, fit/reset/grid toggles.
- [ ] **Step 4:** Add `DetailTab::Flight`, the "3D Flight" button, the app field, and the dispatch in `main.rs`.
- [ ] **Step 5:** Write a headless integration test that builds a temporary v2 run dir, opens it through `FlightTab`, and asserts the live trail and episode list are non-empty.
- [ ] **Step 6:** Run `cargo test -p rl_dash`; commit.

### Task 8: Documentation and final verification

**Files:**
- Modify: `docs/rl_agent_guide.md`
- Modify: `docs/plans/rl_dash_improvements.md`
- Modify: `CHANGELOG.md`

- [ ] **Step 1:** Document the v2 layout, the `rl_agent.stream.v2` bump, the 10 MiB ring, mission frame streaming, and the new 3D Flight tab with its `--stream on` requirement.
- [ ] **Step 2:** Run `cargo fmt --all`, `cargo test -p flight_core -p rl_agent -p rl_dash`, and `cargo clippy -p flight_core -p rl_agent -p rl_dash --all-targets -- -D warnings`.
- [ ] **Step 3:** Manual smoke test: `cargo run -p rl_dash -- --runs <original>/runs`, open the 3D Flight tab against the existing v1 run and confirm a clear schema error; then run a short v2 training run and confirm live and episode rendering.
- [ ] **Step 4:** Commit.

## Notes

- Existing v1 runs are intentionally unreadable by the v2 reader. The dashboard reports this instead of decoding garbage.
- `g_load` carries a one-step lag (captured from the pre-step specific force). This is invisible at 30 Hz.
- Terrain is not wired into `AvionicsEnvironment` today; `agl` is height above the flat ground datum, which is exact for the current simulator.
