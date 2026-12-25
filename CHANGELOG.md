# Changelog

All notable changes to ProjectRAPTORM86 are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions before `0.2.0` were never tagged or published. `0.2.0` (2026-11-05)
and `0.3.0` (2026-12-07) are the tagged builds of the workspace.

## [Unreleased]

## 0.5.0 — 2026-12-25

Realistic terrain & interactive world: the flat color-banded landscape is replaced by a finite, seeded, eroded landmass with real hydrology and physical water, a retro pixelated look, biome vegetation, deterministic building/airport placement, and an airport approach/landing mission scenario. Everything is generated offline from a seed; the 6-DOF core, RK4 step, and observation contracts are unchanged.

### Added

- **Finite bounded world** — ~40 km square, seeded, origin-centered; domain-warped ridged-multifractal height noise, a tectonic-style world-shape composition stack, and a seeded coarse-grid thermal + hydraulic erosion pass; height mapping now reaches below the water table so basins and coastlines are real depressions; world edges fall away into surrounding ocean with no hard boundary. The 11 world-shape knobs persist across relaunches.
- **Real hydrology** — Planchon–Darboux depression fill produces honest standing water (ocean and inland lakes); river reaches traced on the filled grid with Chaikin smoothing and deterministic meander; river beds carved along the traced reaches with water-grid recompute.
- **Physical water** — `WaterGrid` + integrator water-surface floor: contact with ocean, lake, or river ends the flight (ditching). `configure_water` FFI pushes the grid from Godot; a pixelated water plane renders ocean and lakes.
- **Retro pixelated terrain** — procedural pixel-texture atlas + splat shader blending grass/rock/sand/snow/dirt by slope, altitude, and moisture (nearest filtering, no mip blur), replacing the vertex-color bands.
- **Biome-driven vegetation** — sculta-generated conifer/broadleaf/shrub/rock meshes placed by altitude, moisture, and slope rules (nothing on steep slopes, above the snow line, or below the water table); MultiMesh-instanced per chunk, distance-culled, visual-only.
- **Buildings & airports (sculta build-time kit)** — parametric `.sculta` scripts for buildings (house/warehouse/tower/silo) and airports (runway strip, taxiway, hangar, tower, terminal, approach lights, windsock) built by `scripts/build_props.sh` into committed `.glb` + collision manifests; deterministic placement on flattened sites, kept clear of runways and mission zones. sculta remains a build-time-only tool — no GPL code is linked into the MIT workspace.
- **Prop collision in Rust** — `PropBox`/`PropCylinder` primitives, `check_prop_contacts`, and soft-impulse `resolve_contacts` with real moment arms wired into the integrator (`Simulator::step_6dof_with_props`); the prop kit emits collision manifests. The Godot sim places buildings visual-only for now; the GDExtension push bridge is the remaining wiring.
- **Airport mission scenario (§7, opt-in)** — `MissionKind::Airport` with `MissionPhase::{Approach, Landing}` on the unchanged 35-channel `mission.v1` contract (no channel or version bump — trained checkpoints and the published 30-scenario exam baseline are intact); runway-aligned gate; touchdown = AGL ≤ threshold + low sink rate + inside the runway footprint, then dwell ⇒ `MissionTermination::Landed`; `airport_scenarios()` + `--mission-suite airport` eval suite with scenario-aware success semantics; heuristic baseline flies the flare and a sink-controlled landing; the headless env runs on deterministic, seed-independent origin terrain.
- **Terrain-tab world knobs (§8)** — world size, erosion, river density, water level, vegetation density, prop density, and airport-site count exposed in the Godot Terrain tab, with a zoomed-out full-landmass preview.

## 0.4.1 — 2026-12-20

Stable dashboard/UI refresh for the GPUI `rl_dash` build.

### Changed

- **Compact dashboard shell** — top bar split into a slim global header and a contextual detail-tab row shown only in Detailed Analysis, removing the oversized/gappy header.
- **Denser Main Dashboard** — tighter spacing scale, responsive trend cards, and cleaner command-center grouping to reduce dead space.
- **Godot dashboard launcher rebuilds before launch** — the RL tab's "Open desktop dashboard" button now runs `cargo build -p rl_dash` first and replaces a stale running instance, so Godot always opens the newest build. The training-start auto-launch still uses the newest compiled binary without waiting on cargo.
- **De-slopped Godot menus** — removed the uppercase accent eyebrows and decorative middle-dot/em-dash copy, unified corner radii onto a single 4/8/12 scale, toned down over-accented card and section headings, and rebuilt the About page header as plain documentation instead of a centered release banner.

### Fixed

- **Panel control wiring** — removed the mislabeled header button that sent `ToggleSummary`; panel visibility now uses a single local toggle and summary remains a run-summary control.
- **UI cleanup** — removed duplicate top-bar metric/status controls, fixed duplicate KPI tile IDs, and cleaned manifest hover note formatting.
- **3D flight trail projection** — the flight view projected with a nominal viewport instead of the real canvas, so the trail was mis-scaled/mis-centred and ran off screen (and disagreed with the ground grid). It now projects viewport-independently and maps to the actual bounds at paint time.
- **Menu version stamps** — the nav bar and About page showed stale hardcoded versions (`v0.1` / `v0.2.0`); both now read a single `APP_VERSION` constant (`0.4.1`), and the About subtitle is a real project description rather than an old release note.

## 0.4.0 — 2026-12-18

First stable build of the new UI tech: `rl_dash` ships on the GPUI stack (replacing the previous egui UI), with the visual Explain dashboard and supporting build/CI updates.

### Added

- **Visual Explain dashboard (`rl_dash`)** — the Explain tab is now a visual dashboard: episode overview strip, ranked concept/driver/violation bars, a drawn ontology decision tree for the selected `(episode, rollout step, action dimension)`, a clickable notable-decision timeline, and a collapsed Details panel.
- **Shared episode overview** — the dashboard snapshot and episode report Overview section use the same `episode_overview` computation.
- **Versioned UAV feature ontology with contract-aware binding and loud mismatch errors**; concept roll-up with net/magnitude/coverage; Quick Rationale concept paths; episode concept summary; decision card and notable timeline; concept reliance trend; export provenance and concept/appendix/limitations sections with byte-identical reports.

### Changed

- **Explain guide/spec** — `docs/rl_explainability_guide.md` documents the visual dashboard; the visual-dashboard design spec is marked implemented.

### Fixed

- **Explain fidelity/label correctness** — action dimensions past the fourth are labeled `action {n}` consistently; trace driver bars name the stored feature index (not rank position); ranked bars render inside their panel with char-safe labels; ontology node fill/coverage/edges match the spec encodings.

## 0.3.0 — 2026-12-07

### Added

- **3D Flight tab in `rl_dash`** — a perspective flight-path viewport drawn
  with egui's painter (no GPU pipeline, no new dependencies). Replays the
  run's live `frames.bin` ring or any finished `episodes/ep_NNNNNN.f32`;
  orbit/zoom/fit/follow, altitude or mission-phase colouring, HOME/PICKUP
  markers, episode-end dots, and a HUD with speed, altitude, AGL and G-load.

- **G-load and AGL telemetry** — `FlightFrame` now carries the signed
  body-normal load factor and height above the ground datum, captured from the
  integrator's specific force and the configured ground altitude.

- **Mission geometry in the frame stream** — mission runs publish pickup and
  home positions, the current phase, and captured/has-mission flags.

- **Mission runs stream frames** — `MissionEnvironment::frame()` delegates to
  the avionics environment instead of returning `None`.

- **Decision tracing** (`decision_trace` in `metrics.jsonl`, telemetry v2) —
  up to five rollout steps per iteration are attributed with gradient×input
  and reported as `(feature index, attribution)` pairs, alongside policy entropy
  and the action-distribution statistics for that step. The trace is computed
  **before** `agent.update`, so it describes the policy that actually acted.
  `sample_episodes` / `sample_episode_steps` identify each sample, because a
  global rollout step is ambiguous once episodes repeat steps. Disable with
  `--no-trace`; tune with `--trace-samples N` / `--trace-top-k K`.
- **Conformance guidelines** — rules authored in TOML
  (`rl_agent/guidelines/default.toml`, override with `--guidelines PATH`) are
  evaluated against `stream::Frame` fields on every rollout step, live in the
  trainer, and summarized per iteration. A rule naming a metric the frame does
  not carry fails at load time with the rule id and metric, rather than being
  silently skipped. `--guidelines ""` disables the checks entirely.
- **Observation sidecar (stream v3)** — `obs.bin`, `obs_head.bin` and
  `episodes/ep_NNNNNN.obs.f32` record the **post-normalization** observation
  the policy actually consumed, keyed by `(episode, step)`. This is what makes
  retrospective attribution possible; it is not recoverable from a frame.
- **Attribution engine (`rl_agent::explain`, cargo feature `explain`)** — loads
  a checkpoint and computes integrated-gradients and counterfactual policy
  means. The `dim` parameter selects which action dimension is explained, and
  every API is also available in normalized space
  (`normalized_saliency` / `normalized_ig` / `normalized_counterfactual`)
  because `obs.bin` already holds normalized values. CI compiles and tests the
  `explain` feature.
- **Explain tab in `rl_dash`** — Quick Rationale (top drivers per traced step,
  with feature names and entropy), an integrated-gradients attribution heatmap
  computed on a worker thread, a counterfactual explorer, per-rule violation
  trend charts, and Markdown + HTML episode report export.
- **Observation feature-name tables** — `rl_agent::contracts` publishes the 19
  avionics and 16 mission channel names so traces and reports can name features
  rather than indices.

### Changed

- **Breaking: mission observation contract is now 35 channels** (was 32).
  Added bearing-rate, climb-rate and phase-aware speed-error features so a
  feedforward policy can observe the hand-tuned controller's damping memory
  and the speed setpoint it must track. Mission checkpoints trained before
  this change are incompatible with the exam.

- **Known issue: the action mapping applies `tanh` twice.** `act()` and
  `deterministic_action()` return tanh-space actions, but `action_to_avionics`
  applies another `tanh`. This caps pitch at ±0.305 rad and puts a 0.12 floor
  under throttle, so no cloned policy can reach capture speed. See
  `docs/MISSION_PPO_HANDOFF.md` for the diagnosis and the minimal fix. Mission
  PPO training is blocked on it; the avionics weights are untouched.

- **Breaking: frame stream schema is now `rl_agent.stream.v3`.** The 160-byte
  frame layout is unchanged (41 fields, identical offsets); v3 adds only the
  observation sidecar. `stream.json` now also publishes `obs_dim`,
  `obs_bytes_per_frame` and `obs_ring_slots`, and the manifest an avionics run
  writes says `obs_dim: 19` rather than the hardcoded 35.
- **Both readers accept stream v2 and v3.** The 160-byte layout is identical,
  so `rl_dash` and the Godot panel no longer reject new runs.
- **Trace sampling can no longer divide by zero.** `--rollout 4` with five
  samples used to panic inside `step % stride`; sampling is now exactly
  `min(sample_steps, rollout_steps)` evenly spread indices.
- **Telemetry schema is now `rl_agent.telemetry.v2`.** Additive only: old
  readers ignore the new optional keys and old runs parse unchanged. A run with
  `--no-trace` and `--guidelines ""` still writes v1-shaped records.
- `rl_dash` depends on `rl_agent` (with the `explain` feature) so the
  observation record layout has a single owner instead of a mirrored copy.

### Fixed

- **Mission reward no longer opposes completion.** The capture and return
  bonuses are one-shot transition events instead of being re-paid on every
  remaining step; `progress_inbound` is derived from decreasing home distance;
  outbound progress is gated off during Return; and altitude/speed setpoints
  follow the active phase (pickup/capture vs cruise/transit). Dwell progress now
  feeds `capture_alignment`. Transit speed is only penalised below target, so
  the agent can outrun the 150 s exam clock.

- **Stale checkpoint metadata removed from the root directory** and replaced
  with a fresh heuristic baseline scorecard. A short-run smoke `mission.json`
  (`max_steps: 64`, `trained_steps: 0`) had been mistaken for a mission model.

- **Dashboards showed every emphasis tag as literal text.** `markdown_inline`
  inserted `<strong>`/`<em>`/`<code>` and then HTML-escaped the whole string,
  so exported reports rendered as markup, not formatting; pairing was broken
  (`**a**` produced `<strong>a<strong>`) and table state leaked across rows.
- **The Explain tab was empty by default.** Run resolution used the active
  *group* key (a model label) instead of a run id. Quick Rationale and
  violations were static labels, and the "Compute Heatmap" button set a
  `computing` flag and then never cleared it — a wedged button that could not
  report failure.
- **`Engine::saliency` attributed the wrong thing.** It passed a fixed zero
  action into `explain_forward`, which for a Gaussian policy makes
  `log π(μ|s)` constant in the observation and its gradient exactly zero. It
  now attributes the per-action-dimension policy mean, and the two numeric
  tests (finite difference, integrated-gradients completeness) assert real
  numbers instead of `is_finite()`.
- **Out-of-range inputs now error instead of silently doing nothing.**
  Counterfactual patch indices are validated, an unsupported checkpoint
  observation width is rejected with the width in the message, and a malformed
  trace (fewer `topk_features` than `sample_steps`) renders a short table
  instead of panicking the GUI.
- **Episode reports are now deterministic and honest.** Conformance rows are
  sorted by rule id rather than iterated in `HashMap` order, and the "Anomalies"
  section labels attitude/airspeed as *state* rather than "actions".
- **The CLI trace test never drove the CLI.** `rl_agent/tests/trace_cli.rs` now
  runs the real binary and asserts the telemetry v2 keys, and that `--no-trace`
  plus `--guidelines ""` produces a v1-shaped record.
- **Stream observations are drained alongside frames.** Waiting on a channel
  timeout let an 8192-slot channel fill and drop records during a burst, and
  the in-flight obs episode was chosen by the *frame's* episode rather than the
  observation's own.
- **Episode replay files can no longer be read out of order.** The
  `episodes/` directory now distinguishes `ep_NNNNNN.f32` from the obs
  sidecar's `ep_NNNNNN.obs.f32`.
- **`markdown_to_html` no longer loops forever** on a separator row, and
  `--guidelines` with a bad path now names the file instead of emitting an
  opaque `No such file or directory`.

### Known limitations

- **Heavy attribution needs a recorded observation sidecar.** Runs recorded
  before stream v3, or with `--stream off`, have no `obs.bin`; the Explain tab
  says so explicitly instead of computing something else.
- **The dashboard does not re-check old runs against guidelines.**
  `rl_agent::guidelines::Guidelines::evaluate` reads only `stream::Frame`
  fields, so it can be pointed at any old `frames.bin`, but no dashboard
  control invokes it: the Violations panel renders what `metrics.jsonl`
  recorded, and a pre-remediation run reads "No conformance data in this
  run." Retroactive guideline checking is a follow-up.

- **Attribution is per-episode, not per-step in the GUI.** The heatmap renders
  one summarized cell per (episode step, action dimension); per-step
  tooltips remain post-v1.
- **The engine uses the run's final normalizer.** Raw-unit counterfactuals
  therefore use the final statistics; the stored observations are already
  normalized, so IG and saliency on them are exact.
- **KernelSHAP, CART surrogates, and PDF export are not implemented.**

## 0.2.0 — 2026-11-05

The first stable build. Everything below shipped together as one release:
a pure-Rust reinforcement-learning trainer with five working algorithms, the
telemetry/dashboard toolchain around it, and the mission/weather curricula
the models are trained against.

### Added

- **`rl_agent`** — a pure-Rust [burn](https://burn.dev) trainer for the
  `flight_core` avionics environment, with a CPU (`ndarray`) and GPU
  (`wgpu`) backend selected at runtime (`--backend cpu|gpu|auto`).
- **Pluggable algorithm layer** — one `Algorithm<B>` trait, one `AlgoSpec`
  registry, five models: PPO (reference), A2C, SAC, TD3, D3QN. The model is
  chosen at runtime with `--algo`.
- **On-policy / off-policy seam** — `is_off_policy`, `observe_transition`,
  `gradient_steps_per_env_step` and `set_normalizer` let the shared trainer
  drive both families from one loop.
- **Mission curriculum** — an out-and-back pickup mission in `flight_core`
  with a `mission.v1` observation/action contract, a `MissionEnv` adapter,
  and reward profiles.
- **Weather curriculum** — an RL-ready weather system (turbulence,
  precipitation, visibility, updraft/shear, curriculum stages) plus a
  weather exam suite.
- **Structured training telemetry** — per-iteration metrics, environment
  telemetry, run manifests and a live observation stream.
- **`rl_dash`** — a native desktop dashboard (egui) with a live-follow view,
  run comparison, a KDE-style live strip, and a CPU/RAM status panel.
- **Godot integration** — an RL trainer tab with per-algorithm
  hyper-parameter fields, a live RL chart, and a one-click launch of
  `rl_dash`.
- **Hybrid phase selector** and a **learned gate** for the mission phases.

### Fixed

- **SAC, TD3 and D3QN now actually train.** Target networks are exact
  copies of the online networks (burn's `Param::clone` re-initializes an
  unmaterialized parameter, so a cloned target used to be a *different*
  network), target updates are real Polyak averages, the actor's action
  stays attached to the autodiff graph, and the Bellman target is built
  from real rewards, next observations and done flags.
- **A2C no longer diverges** — one gradient pass per rollout, and the
  learnable policy `log_std` is clamped so an entropy bonus cannot turn
  the policy into pure noise.
- **The observation normalizer is frozen for the whole rollout** and
  refreshed afterwards, so the PPO importance ratio is exactly `1.0` on the
  first epoch and a replayed transition's `obs`/`next_obs` are scaled
  consistently.
- **Truncation bootstraps again** — only a real termination stops the
  bootstrap.
- **D3QN** — separate dueling critic and policy networks, double-Q
  targets, a working prioritized replay (sub-unit priorities were being
  truncated to zero), and a non-zero TD target.
- **TD3** — delayed actor updates, target-policy smoothing noise scaled by
  the action-noise standard deviation, and a configurable Polyak rate.
- **GPU auto-detection** now validates the device with a real training
  workload instead of a trivial probe.

### Known issues

- **Godot trainer tab** — the mission dropdown does not refresh after a new
  run appears; you must click **Rescan** or restart the editor.
- **rl_dash export** — CSV download does not downsample, so large runs
  produce very large files.
- **Module organisation** — `rl_agent` is still a monolith and `flight_core`
  has several shallow modules that should be consolidated.
