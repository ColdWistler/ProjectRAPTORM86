# Changelog

All notable changes to ProjectRAPTORM86 are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions before `0.2.0` were never tagged or published; `0.2.0` is the
first tagged build of the workspace.

## Unreleased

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
- **Decision tracing and conformance review (in progress)** — additive
  telemetry v2 (`rl_agent.telemetry.v2`) that carries an optional
  `decision_trace` (top-k salient features via gradient×input, policy entropy,
  action-distribution stats) and an optional `conformance` summary per training
  iteration. Tracing is on by default and can be disabled in `trainer.json`;
  the fields are `Option` + `skip_serializing_if`, so with tracing off the
  records are byte-identical to v1 and old runs parse unchanged.
- **Conformance guidelines** — rules authored in TOML
  (`rl_agent/guidelines/default.toml`, override with `--guidelines PATH`)
  evaluate against `stream::Frame` fields per step, live in the trainer. A rule
  naming a metric the frame does not carry fails at load time with the rule id
  and metric, rather than being silently skipped.
- **Observation feature-name tables** — `rl_agent::contracts` publishes the 19
  avionics and 16 mission channel names so traces and reports can name features
  rather than indices.
- **Attribution engine (`rl_agent::explain`, cargo feature `explain`)** —
  available as a library behind the `explain` feature, but **not yet usable end
  to end**: the observation sidecar it reads is not yet written by the trainer,
  and no UI calls it. Treat as scaffolding, not a shipping feature. See
  <https://github.com/ColdWistler/ProjectRAPTORM86/issues/37> and
  <https://github.com/ColdWistler/ProjectRAPTORM86/issues/38> for what remains.

### Fixed

- **Mission reward no longer opposes completion.** The capture and return
  bonuses are one-shot transition events instead of being re-paid on every
  remaining step; `progress_inbound` is derived from decreasing home distance;
  outbound progress is gated off during Return; and altitude/speed setpoints
  follow the active phase (pickup/capture vs cruise/transit). Dwell progress now
  feeds `capture_alignment`. Transit speed is only penalised below target, so
  the agent can outrun the 150 s exam clock.
- **Mission config plumbing.** Mission training defaults to the mission's
  4500-step budget instead of the avionics 2000-step default, `--env-dt` now
  reaches mission physics, periodic eval uses the mission budget, `eval-suite`
  rejects 19-channel avionics checkpoints with an explicit error, and
  non-finite reward samples can no longer poison scorecards.
- **Stale checkpoint metadata removed from the root directory** and replaced
  with a fresh heuristic baseline scorecard. A short-run smoke `mission.json`
  (`max_steps: 64`, `trained_steps: 0`) had been mistaken for a mission model.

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
- **Breaking: frame stream schema is now `rl_agent.stream.v2`.** Frames grew
  from 124 to 160 bytes (41 fields) with nine fields appended after `reward`:
  `g_load`, `agl`, `target_north`, `target_east`, `target_altitude`,
  `home_north`, `home_east`, `phase`, `mission_flags`. The ring is now
  ~10 MiB. Readers (`rl_dash`, the Godot frame reader) validate `stream.json`
  and reject v1 runs with an explicit schema error rather than decoding them.
- The frame writer now publishes `stream.json` alongside `frames.bin` and
  `stream_head.bin` so consumers can verify stride, ring size and every field
  offset before decoding.
- **Telemetry schema is now `rl_agent.telemetry.v2`.** Additive only: old
  readers ignore the new optional keys and old runs parse unchanged.
- **Known issue: the frame stream schema is `rl_agent.stream.v3` but neither
  existing reader accepts it.** `frames.bin` is byte-for-byte the v2 layout
  (160 B, 41 fields) — v3 only adds the still-unwritten observation sidecar —
  so this is a version-string mismatch with zero format change. Until the
  readers are taught to accept v3, newly recorded runs cannot be opened by the
  `rl_dash` Flight tab or the Godot panel. See
  <https://github.com/ColdWistler/ProjectRAPTORM86/issues/36>.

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
