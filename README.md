# ProjectRAPTORM86

<p align="center">
  <img src="docs/assets/logo.svg" alt="ProjectRAPTORM86" width="160" />
</p>

<p align="center">
  <strong>A pure-Rust 6-DOF fixed-wing flight dynamics engine, exposed to Godot 4 via GDExtension, with a full RL stack for autonomy research.</strong>
</p>

<p align="center">
  <a href="https://github.com/ColdWistler/ProjectRAPTORM86/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/ColdWistler/ProjectRAPTORM86/ci.yml?branch=main&label=build"></a>
  <a href="https://github.com/ColdWistler/ProjectRAPTORM86/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/ColdWistler/ProjectRAPTORM86"></a>
  <a href="https://rust-lang.org"><img alt="Rust" src="https://img.shields.io/badge/rust-2021%20edition-orange?logo=rust"></a>
  <a href="https://godotengine.org"><img alt="Godot" src="https://img.shields.io/badge/Godot-4.8-blue?logo=godotengine"></a>
  <a href="https://github.com/ColdWistler/ProjectRAPTORM86/releases"><img alt="Version" src="https://img.shields.io/github/v/release/ColdWistler/ProjectRAPTORM86?label=v0.5.0"></a>
</p>

---

## Why This Exists

Most flight simulators are either **game-first** (physics approximated for fun) or **tool-first** (heavy, closed, hard to embed). ProjectRAPTORM86 sits in the middle:

- **Physics runs in Rust** — zero engine dependencies, deterministic, fast, testable.
- **Godot only does visuals** — camera, HUD, terrain, procedural models, GPU particles.
- **RL is a first-class citizen** — not bolted on. The observation/action contracts are versioned, the trainer is algorithm-agnostic, and telemetry is structured from day one.

If you're building a **learned autopilot**, testing **variable-sweep wing designs**, or need a **reproducible headless flight dynamics backend**, this is for you.

---

## Architecture at a Glance

### System Context (C4)

```mermaid
C4Context
    accTitle: ProjectRAPTORM86 System Context
    accDescr: High-level context showing user, Godot visualization, Rust physics core, and RL training stack

    Person(user, "User", "Flies, trains, analyzes")
    System(godot, "Godot 4.8", "Visualization, input, scenes")
    System_Ext(gdext, "flight_gd (GDExtension)", "Rust→Godot bridge")
    System(core, "flight_core", "Pure Rust 6-DOF physics, world collision, missions, weather, trim")
    System(rl, "rl_agent", "Burn RL trainer (PPO/A2C/D3QN/SAC/TD3)")

    Rel(user, godot, "Flies / configures", "Keyboard, UI")
    Rel(godot, gdext, "Calls step_6dof", "GDExtension FFI")
    Rel(gdext, core, "Delegates physics", "Rust fn")
    Rel(rl, core, "Steps env / trains", "CLI + files")
    Rel(rl, godot, "Optional: launches via RL tab", "Subprocess")
```

### RL Training Pipeline

```mermaid
flowchart LR
    subgraph Rust["Rust (flight_core)"]
        Physics["⚙️ 6-DOF Physics\nRK4 @ 60 Hz"]
        Aero["🌪️ Aerodynamics\nPost-stall, flaps, wind"]
        Weather["🌧️ Weather Layer\nDryden turbulence, curriculum"]
    end

    subgraph Bridge["Rust GDExtension (flight_gd)"]
        SimNode["🕹️ FlightSimNode\nstep_6dof, NED↔Godot"]
        TunnelNode["💨 WindTunnelNode\nSmoke field + CL/CD"]
        WeatherNode["🌤️ WeatherSystem\nObs, reward, termination"]
    end

    subgraph Godot["Godot 4.8"]
        Scenes["🎮 flight_sim.tscn\nwind_tunnel.tscn"]
        Visuals["🎥 Camera, HUD, Terrain\nSmoke MultiMesh, Particles"]
        Menu["📋 Main Menu\nAircraft, Terrain, RL, Weather tabs"]
    end

    subgraph RL["RL Stack (rl_agent)"]
        Trainer["🧠 Trainer\nPPO/A2C/D3QN/SAC/TD3"]
        Env["🎯 Environments\nAvionics (19-ch) / Mission (35-ch + airport)"]
        Metrics["📊 Telemetry\nmetrics.jsonl + run.json"]
    end

    Physics --> SimNode
    Aero --> SimNode
    Aero --> TunnelNode
    Weather --> WeatherNode
    SimNode --> Scenes
    TunnelNode --> Scenes
    WeatherNode --> Scenes
    Scenes --> Visuals
    Visuals --> Menu
    Trainer -.-> Env
    Env -.-> Physics
    Env -.-> Aero
    Env -.-> Weather
    Trainer --> Metrics
    Metrics -.-> Dashboard["📈 rl_dash (GPUI)\nLive follow, compare, heatmap"]
```

---

## Visual Preview

Screenshots from the Flight Lab front-end — launch it with `godot --path godot`.

| Main Menu | Flight Simulator |
|:---:|:---:|
| <img src="docs/assets/screenshots/main-menu.png" alt="RAPTOR M86 Flight Lab main menu" width="420" /> | <img src="docs/assets/screenshots/flight-sim.png" alt="Flight simulator — chase camera, terrain, avionics stack" width="420" /> |
| Lab home — pick a mode, an aircraft, and its conditions | Chase camera over generated terrain with the full avionics readout |

| RL Trainer | Terrain Generator |
|:---:|:---:|
| <img src="docs/assets/screenshots/rl-tab.png" alt="RL Trainer tab — algorithm, backend, hyper-parameters" width="420" /> | <img src="docs/assets/screenshots/terrain.png" alt="Terrain Generator — procedural landmass preview and wind controls" width="420" /> |
| Algorithm, backend, and hyper-parameters — training launches as a subprocess | Shape the world — erosion, rivers, water level, vegetation — and set the steady wind before launch |

> **Tip:** `1` Flight Sim · `2` Wind Tunnel · `3` Aircraft · `4` Terrain · `5` RL · `6` About — or click a card. Esc returns to the menu from any mode.

---

## Workspace

| Crate | Role |
|-------|------|
| `flight_core/` | Physics engine, terrain/water/prop collision, mission scenarios, RL weather layer. Zero deps on Godot. |
| `flight_gd/` | `godot-rust` GDExtension — `FlightSimNode`, `WindTunnelNode`, `WeatherSystem`. |
| `rl_agent/` | Burn-based RL trainer (PPO, A2C, D3QN, SAC, TD3 + `heuristic`/`hybrid` eval). CPU ndarray / GPU wgpu, auto backend. |
| `rl_dash/` | Native GPUI desktop dashboard — live-follows runs, comparison charts, heatmaps, summary tables. All IO/sysinfo/flight decoding happens on a worker thread; the UI only renders snapshots. |
| `godot/` | Godot 4.8 project — scenes, procedural models, camera, HUD, terrain world, vegetation, props, water, smoke. |

**Configuration:** All aircraft mass/aero/geometry lives in TOML (`aircraft.toml`, `m_sweep_mini.toml`, `TwinEngine.toml`, `Engine.toml`, `MQI.toml`).

---

## Key Features

### Flight Physics
- ✅ Full 6-DOF quaternion rigid-body dynamics (elevator, aileron, rudder, throttle, flaps)
- ✅ Trailing-edge flap aero: lift, drag, nose-down pitching moment, stall-angle reduction
- ✅ Air-relative aerodynamics — wind acts on true airspeed; trajectory integrates ground speed
- ✅ 1976 US Standard Atmosphere (Mach, calibrated airspeed, dynamic pressure)
- ✅ Nonlinear post-stall aero with configurable stall angles
- ✅ RK4 integration at 60 Hz
- ✅ Level-flight trimming + altitude/flight-path autopilot assist
- ✅ **Variable-sweep wing** (M-SWEEP Mini): live sweep angle, aero + collision panel updates

### Wind & Weather (RL-Ready)
- Steady wind, altitude shear, Dryden turbulence — **seed-reproducible**
- Precipitation (rain/snow/hail GPU particles), visibility fog, updrafts/downdrafts
- 12-channel weather observation vector → shaped reward penalties
- 4-phase curriculum: Clear → Turbulence → Rain → Storm
- Deterministic or stochastic scene re-rolls
- Extreme-weather termination

### World, Terrain & Water (v0.5.0)

- ✅ **Finite bounded world** (~40 km square, seeded, origin-centered) — domain-warped ridged noise, tectonic-style shape stack, thermal + hydraulic erosion
- ✅ **Real hydrology** — Planchon–Darboux depression fill feeds the ocean, lakes, and traced meandering rivers; river beds carved along the flow paths
- ✅ **Water is physical** — the `WaterGrid` rides into the integrator as a water-surface floor: ditching into ocean, lake, or river ends the flight
- ✅ **Retro pixelated look** — procedural pixel-texture atlas + splat shader (slope/altitude/moisture → rock, sand, grass, snow), nearest-filtered; pixelated water plane with shoreline foam
- ✅ **Biome-driven vegetation** — conifers, broadleaf, shrubs, and rocks placed by altitude, moisture, and slope; MultiMesh-instanced per chunk and distance-culled (visual-only)
- ✅ **Buildings & airports** — sculta-authored prop kit (build-time tool, MIT-clean boundary), deterministically placed on flattened sites and kept clear of runways and mission zones
- ✅ **Prop collision in Rust** — box/cylinder primitives and soft-impulse contact resolution with real moment arms in `flight_core`; collision manifests ship with the prop kit (buildings are visual-only in the sim until the GDExtension push bridge lands)
- ✅ **Terrain-tab world knobs** — world size, erosion, river density, water level, vegetation density, prop density, and airport-site count, all exposed in the Godot Terrain tab

### RL Stack

<p align="center">
  <img src="https://img.shields.io/badge/PPO-available-brightgreen?logo=python" alt="PPO"/>
  <img src="https://img.shields.io/badge/A2C-available-blue?logo=python" alt="A2C"/>
  <img src="https://img.shields.io/badge/D3QN-available-purple?logo=python" alt="D3QN"/>
  <img src="https://img.shields.io/badge/SAC-available-orange?logo=python" alt="SAC"/>
  <img src="https://img.shields.io/badge/TD3-available-red?logo=python" alt="TD3"/>
  <img src="https://img.shields.io/badge/heuristic-eval--only-lightgrey?logo=checkmarx" alt="heuristic"/>
  <img src="https://img.shields.io/badge/hybrid-eval--only-lightgrey?logo=checkmarx" alt="hybrid"/>
</p>

| Component | Details |
|-----------|---------|
| **Algorithms** | PPO (reference), A2C, D3QN, SAC, TD3 — all behind `Algorithm<B>` trait |
| **Eval-only** | `heuristic` (deterministic pursuit+energy), `hybrid` (rule-based phase selector) |
| **Environments** | `AvionicsEnvironment` (19-ch attitude/altitude) • `MissionEnvironment` (35-ch out-and-back skyhook + opt-in airport approach/landing scenario) |
| **Backends** | CPU (ndarray) / GPU (wgpu/Vulkan) — `--backend auto` probes & picks |
| **Telemetry** | `runs/<run_id>/` → `metrics.jsonl` + `run.json` manifest |
| **Explainability** | Per-iteration decision traces, conformance guidelines, an obs sidecar for exact attribution, and an Explain tab in `rl_dash` (rationale, IG heatmaps, counterfactuals, Markdown/HTML audit export) — see [`docs/rl_explainability_guide.md`](docs/rl_explainability_guide.md) |
| **Dashboards** | Godot live chart • `rl_dash` native GPUI app • browser HTML report |

### Decision Tracing & Explainability

Every trained run carries enough information to explain itself, and the trainer
never waits on a human to ask.

| Layer | What you get |
|---|---|
| **Decision trace** | Each iteration's `metrics.jsonl` record names the top-k input features that drove the policy, with feature *names* (not indices), entropy, and the action distribution — computed **before** `agent.update`, so it describes the policy that actually acted |
| **Conformance guidelines** | TOML rules evaluated against flight-frame metrics on **every rollout step**: *"no steep bank below 100 m AGL"*. A rule naming a metric the frame doesn't carry fails loudly at load time rather than being silently skipped |
| **Observation sidecar** (stream v3) | The **post-normalization observation the policy actually consumed**, keyed by `(episode, step)` — the one thing a frame can never tell you after the fact |
| **Attribution engine** (`rl_agent::explain`) | Integrated-gradients and counterfactual policy means, per action dimension, loadable from any checkpoint |
| **Explain tab** | `rl_dash` GUI: Quick Rationale, an IG heatmap computed on a worker thread, a counterfactual explorer, violation trends, and Markdown + HTML audit export |

```bash
# explain while training (tracing is on by default)
cargo run -p rl_agent -- --mission mission --iterations 300

# read the newest trace straight off the log
jq -c 'select(.decision_trace) | .decision_trace' runs/<run_id>/metrics.jsonl | tail -1

# then open the dashboard and switch to the Explain tab
cargo run -p rl_dash --release
```

Frame layout, join keys, the shipped-vs-planned split, and every known
limitation are documented in full at
[`docs/rl_explainability_guide.md`](docs/rl_explainability_guide.md).

### Mission Contract (`mission.v1`)

```mermaid
stateDiagram-v2
    [*] --> Outbound: Reset (home, trimmed cruise)
    Outbound --> Capture: Inside pickup zone
    Capture --> Return: Captured (dwell latched)
    Capture --> Outbound: Drift out / timeout
    Return --> [*]: Home gate reached
    Outbound --> [*]: Crash / Timeout
    Return --> [*]: Crash / Timeout

    state Outbound {
        [*] --> NavigateToPickup
        NavigateToPickup --> [*]: Zone entered
    }
    state Capture {
        [*] --> SlowApproach
        SlowApproach --> Dwell: Zone held
        Dwell --> [*]: 15-step dwell complete
    }
    state Return {
        [*] --> NavigateHome
        NavigateHome --> [*]: Gate crossed
    }
```

**Observation:** 35 channels (19 avionics + 16 mission features)  
**Action:** 4-D continuous (roll, pitch, yaw-rate, throttle) → tanh-squashed  
**Reward:** Phase-weighted (outbound progress + capture precision + return efficiency)

#### Airport scenario (v0.5.0, opt-in)

The same 35-channel contract carries a second scenario kind — an **approach and landing at the origin airfield**:

```mermaid
stateDiagram-v2
    [*] --> Outbound: Reset (home, trimmed cruise)
    Outbound --> Approach: Runway-aligned gate entered
    Approach --> Landing: Low, settled, over the runway
    Landing --> [*]: Touchdown dwell complete (Landed)
    Outbound --> [*]: Crash / Timeout
    Approach --> [*]: Crash / Timeout
    Landing --> [*]: Crash / Timeout
```

Touchdown = AGL ≤ threshold + low sink rate + inside the runway footprint, then dwell ⇒ `MissionTermination::Landed`. **No channel or version bump** — skyhook phase encodings, trained checkpoints, and the published 30-scenario exam baseline are untouched. Airport scenarios live in a separate suite (`--mission-suite airport`) with a heuristic baseline that flies the flare and a sink-controlled landing, on deterministic seed-independent origin terrain for headless training.

### Visualization
- **Wind Tunnel** — fixed aircraft, volumetric smoke driven by *actual* `CL` (upwash/downwash, tip vortices react to AoA)
- **Flight Sim** — chase camera, HUD, pixelated terrain world with rivers, lakes, and ocean, biome vegetation, buildings & airports, procedural sky
- **Weather Visualizer** — rain/snow/hail particles, fog, wind arrow, updraft arrows, storm dimming

---

## Quick Start

```bash
# 1. Build the GDExtension (release for speed, debug for the editor)
scripts/build_gdext.sh            # debug → godot/bin/libflight_gd.debug.so
scripts/build_gdext.sh --release  # release → godot/bin/libflight_gd.release.so

# 2. Launch
godot --path godot
```

The build uses godot-rust's `api-custom` feature: the extension API JSON is
dumped from the local Godot binary (path in `.cargo/config.toml`), so the bindings
always match the engine that opens the project. The engine must therefore be
present on every machine that builds the workspace — bump the path or run
`export GDRUST_GODOT_BIN=/path/to/godot` if Godot lives elsewhere.

The main menu opens. Pick **Flight Sim** (trimmed cruise at 1000 m / 60 m/s) or **Wind Tunnel**.

---

## Controls

### Flight Simulator
| Action | Keys |
|--------|------|
| Pitch | `W` / `S` (or `↑` / `↓`) |
| Roll | `A` / `D` (or `←` / `→`) |
| Rudder | `Q` / `E` (or `Z` / `C`) |
| Flaps | `F` (0° → 15° → 30°) |
| Trim | `[` / `]` |
| Throttle | `Shift` / `Ctrl` |
| Autopilot (level hold) | `H` or `T` |
| Reset | `R` |
| Menu / Quit mode | `Esc` |

### Wind Tunnel
| Action | Keys |
|--------|------|
| Orbit camera | Click + drag |
| Zoom | Scroll wheel |
| Pitch | `W` / `S` |
| Yaw (sideslip) | `A` / `D` |
| Roll | `↑` / `↓` |
| Aileron | `Q` / `E` |
| Rudder | `Z` / `C` |
| Flaps | `F` |
| Wind speed | `Shift` / `Ctrl` |
| Wind direction | `R` / `T` |
| Reset | `Space` |
| Menu | `Esc` |

---

## Aircraft Fleet (v0.2.0)

| Aircraft | Type | Span | Area | Mass | Thrust | T/W | Notes |
|----------|------|------|------|------|--------|-----|-------|
| **MQI** | Prop UAV | 11.5 m | 16.2 m² | 1100 kg | 1800 N | 0.17 | High-AR, trimmed cruise |
| **TwinEngine** | Twin-prop UAV | 26.0 m | 34.0 m² | 1700 kg | 2×2000 N | 0.24 | Asymmetric thrust, engine-out logic |
| **Engine** | Turbofan jet | 16.5 m | 26.0 m² | 4400 kg | 2×18000 N | 0.83 | Swept wing, rudder-in-ailerons |
| **M-SWEEP Mini** | Variable-sweep delivery | 2.7 m | 1.22 m² | 11 kg | 90 N | 0.83 | Skyhook capture, live sweep (0–24°) |

All configs are TOML — edit and hot-reload from the main menu **Aircraft** tab.

---

## RL Training (CLI)

```bash
# Avionics attitude-control (19-ch) — PPO, CPU, 3 iters
cargo run -p rl_agent --release -- --mode train --algo ppo --backend cpu --iterations 3 --rollout 128

# Mission out-and-back (35-ch) — PPO, GPU auto
cargo run -p rl_agent --release -- --mode train --algo ppo --backend auto --mission mission --iterations 50

# Evaluate heuristic baseline on mission (no checkpoint needed)
cargo run -p rl_agent --release -- --mode eval-suite --mission mission --model heuristic

# Airport approach/landing eval suite (v0.5.0, opt-in) — heuristic baseline
cargo run -p rl_agent --release -- --mode eval-suite --mission mission --mission-suite airport --model heuristic

# Launch native dashboard (live-follows newest run, or compare any runs)
# GPUI needs the usual Linux desktop deps (X11/Wayland, Vulkan, fontconfig).
cargo run -p rl_dash --release
```

See [`docs/rl_agent_guide.md`](docs/rl_agent_guide.md) for full CLI reference, hyper-parameters, and the mission contract.

---

## Training Results (Recent Runs)

| Run ID | Algo | Backend | Contract | Iters | Final Reward/Step | Alt Err (m) | Speed Err (m/s) | Crashes | Status |
|--------|------|---------|----------|-------|-------------------|-------------|-----------------|---------|--------|
| `20261202_095221_296_ppo_seed42` | PPO | CPU (ndarray) | avionics (19-ch) | 2 | 0.85 | 91.8 | 4.3 | 0 | ✅ Completed |
| `20261202_095017_364_ppo_seed42` | PPO | CPU (ndarray) | avionics (19-ch) | 2 | 0.84 | 92.1 | 4.4 | 0 | ✅ Completed |
| `20261201_100008_605_ppo_seed42` | PPO | CPU (ndarray) | avionics (19-ch) | 2 | 0.88 | 91.5 | 4.3 | 0 | ✅ Completed |
| `20261129_083325_963_d3qn_seed42` | D3QN | CPU (ndarray) | avionics (19-ch) | — | — | — | — | — | 📁 Archived |
| `20261129_081702_829_a2c_seed42` | A2C | CPU (ndarray) | avionics (19-ch) | — | — | — | — | — | 📁 Archived |

> **Notes:** Recent runs use the validation smoke-test config (2 iterations, rollout 64). For full training, increase `--iterations` (50–200+). The avionics contract (19-ch) trains attitude/altitude hold; the mission contract (35-ch) trains the out-and-back skyhook task. Heuristic baseline completes the mission in calm air at step ~4304.

---

## Using `flight_core` as a Library

```rust
use flight_core::Simulator;

let mut sim = Simulator::new("aircraft.toml");
let (elev_trim, throttle_trim) = sim.trim_level_flight(1000.0, 60.0);

// One 60 Hz physics step at trim (still air)
let obs = sim.step_6dof(elev_trim, 0.0, 0.0, throttle_trim, 0.0, None, 1.0 / 60.0);
// obs: [pos(3), vel(3), quat(4), ang_vel(3), ...] — ready for RL loops
```

`step_6dof(elevator, aileron, rudder, throttle, flaps, wind, dt)` — `flaps` in radians, `wind` is Earth-frame NED `Vector3<f64>` (m/s), `None` = still air.

---

## Wind via Environment Variables (no recompile)

```bash
# 12 m/s crosswind from East, moderate turbulence
RAPTOR_WIND_SPEED=12 RAPTOR_WIND_DIR_DEG=90 RAPTOR_TURBULENCE=moderate godot --path godot
```

| Variable | Meaning | Default |
|----------|---------|---------|
| `RAPTOR_WIND_SPEED` | Steady wind speed (m/s) | `0` |
| `RAPTOR_WIND_DIR_DEG` | True bearing wind blows **toward** (°) | `0` |
| `RAPTOR_WIND_SHEAR` | Enable boundary-layer shear (`1`/`0`) | `0` |
| `RAPTOR_TURBULENCE` | `light` / `moderate` / `severe` | `light` |

---

## Testing

```bash
# Flight physics (191 tests)
cargo test -p flight_core

# RL agent (215 lib + integration tests)
cargo test -p rl_agent

# GDExtension
cargo test -p flight_gd

# Dashboard
cargo test -p rl_dash

# All workspace
cargo test --workspace --no-fail-fast
```

Godot validation scripts (headless):

```bash
godot --headless --path godot --script res://tests/validate_aircraft_models.gd
godot --headless --path godot --script res://tests/validate_sweep.gd
# ...validate_chart_streams, validate_import, validate_particles, validate_rl_layout, validate_rl_menu_e2e, validate_terrain
```

---

## Documentation

| Guide | Scope |
|-------|-------|
| [`docs/rl_explainability_guide.md`](docs/rl_explainability_guide.md) | Decision traces, conformance guidelines, obs sidecar, attribution, visual Explain dashboard **(0.4.0, first stable build of the new GPUI UI)** |
| [`docs/rl_agent_guide.md`](docs/rl_agent_guide.md) | Trainer CLI, algorithms, hyper-parameters, telemetry, dashboard |
| [`docs/rl_mission_guide.md`](docs/rl_mission_guide.md) | 35-ch mission contract, scenarios, heuristic, evaluation |
| [`docs/rl_weather_guide.md`](docs/rl_weather_guide.md) | Weather observation/reward/curriculum integration |
| [`docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md`](docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md) | v0.5.0 realistic terrain & interactive world design (§1–§9) |
| [`docs/superpowers/specs/2026-12-01-aircraft-design-full-pass.md`](docs/superpowers/specs/2026-12-01-aircraft-design-full-pass.md) | Full-pass design spec (Tasks 1–10) |

---

## Version History

| Version | Date | Highlights |
|---------|------|------------|
| **v0.5.0** | 2026-12-25 | Realistic terrain & interactive world: finite eroded landmass with ocean, lakes, and traced rivers; physical water (ditching crash); retro pixelated splat terrain; biome-driven vegetation; sculta buildings & airports with Rust prop collision; airport approach/landing mission scenario (opt-in suite); Terrain-tab world knobs |
| **v0.4.1** | 2026-12-20 | Dashboard UI stabilization: compact two-level header (detail tabs only in Detailed view), denser main dashboard layout, fixed miswired/duplicate panel controls, and minor UI cleanup |
| **v0.4.0** | 2026-12-18 | First stable build of the new GPUI UI tech. Visual Explain dashboard: episode overview, ranked concept/driver/violation bars, drawn ontology decision tree (IG complete per action dim), clickable notable-decision timeline, and shared report/snapshot overview |
| **v0.3.0** | 2026-12-07 | Decision tracing and explainability: per-iteration decision traces, obs sidecar (stream v3), Explain tab with IG/saliency heatmaps and counterfactuals, conformance guidelines, audit export |
| **v0.2.0** | 2026-12-02 | Variable sweep (M-SWEEP Mini), engine-out thrust logic, 35-ch mission contract, 5 training algos, native dashboard, full validation suite |
| v0.1.x | 2026-10 | Initial physics, GDExtension, PPO avionics training, wind tunnel |

---

## License

MIT — see [`LICENSE`](LICENSE).

---

<p align="center">
  <sub>Built with <a href="https://www.rust-lang.org">Rust</a> • <a href="https://godotengine.org">Godot 4</a> • <a href="https://github.com/burn-rs/burn">Burn</a> • <a href="https://github.com/godot-rust/godot-rust">godot-rust</a></sub>
</p>