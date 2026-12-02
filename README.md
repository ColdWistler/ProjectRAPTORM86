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
  <a href="https://godotengine.org"><img alt="Godot" src="https://img.shields.io/badge/Godot-4.7-blue?logo=godotengine"></a>
  <a href="https://github.com/ColdWistler/ProjectRAPTORM86/releases"><img alt="Version" src="https://img.shields.io/github/v/release/ColdWistler/ProjectRAPTORM86?label=v0.2.0"></a>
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

### Interactive Flight Test Rig (Anatomy)

_A minimalist isometric figure built with the [Anatomy](https://github.com/wheresryan22/anatomy) skill — each layer is a physical component on a flight test rig. The base plate is the Godot visualization layer, the vertical post is the GDExtension bridge (flight_gd), the horizontal arm carries the flight_gd nodes, the version dial reads v0.2.0, the CL gauge reads the lift coefficient from flight_core, and the base panel names the physics engine._

<details>
<summary><strong>🔬 Open interactive figure (dark theme)</strong> — hover to inspect, subtle needle motion</summary>

![ProjectRAPTORM86 Flight Test Rig](docs/anatomy/flight-test-rig/flight-test-rig.html)

</details>

<details>
<summary><strong>☀️ Open interactive figure (light theme)</strong></summary>

![ProjectRAPTORM86 Flight Test Rig Light](docs/anatomy/flight-test-rig/flight-test-rig-light.html)

</details>

*Built with [Anatomy](https://github.com/wheresryan22/anatomy) — `docs/anatomy/flight-test-rig/build.mjs` generates standalone HTML with embedded SVG, CSS, and calm JavaScript motion. No external dependencies.*

### Layered System View (Block Diagram)

_ProjectRAPTORM86 is a four-layer system: pure-Rust physics at the bottom, a GDExtension bridge, an optional RL stack running in parallel, and Godot handling all visualization._

```mermaid
block-beta
    columns 4

    block:physics:4
        columns 4
        core["⚙️ flight_core\nPure Rust 6-DOF Physics"]
        aero["🌪️ Aerodynamics\nPost-stall, flaps, wind"]
        weather["🌧️ RL Weather Layer\nSeeded storms, curriculum"]
        trim["🎯 Trim & Autopilot\nLevel-flight, altitude hold"]
    end

    space:4

    block:bridge:4
        columns 3
        gdext["🔌 flight_gd\nGDExtension (godot-rust)"]
        simnode["🕹️ FlightSimNode\n6-DOF step, NED↔Godot"]
        tunnel["💨 WindTunnelNode\nSmoke field + aero HUD"]
        wnode["🌤️ WeatherSystem\nObs/reward/termination"]
    end

    space:4

    block:rlstack:4
        columns 4
        agent["🧠 rl_agent\nPPO/A2C/D3QN/SAC/TD3"]
        dash["📊 rl_dash\nLive dashboard (egui)"]
        mission["🎯 Mission Env\n35-ch skyhook contract"]
        avionics["📡 Avionics Env\n19-ch attitude control"]
    end

    space:4

    block:godot:4
        columns 4
        scenes["🎮 Godot Scenes\nflight_sim, wind_tunnel"]
        models["✈️ Procedural Aircraft\n4 airframes, live sweep"]
        camera["🎥 Camera & HUD\nChase/orbit, telemetry"]
        terrain["🌍 Terrain & Sky\nProcedural, runway, fog"]
    end

    core --> gdext
    aero --> simnode
    weather --> wnode
    trim --> simnode
    simnode --> scenes
    tunnel --> scenes
    wnode --> scenes
    agent -.-> core
    dash -.-> agent
    mission -.-> core
    avionics -.-> core
```

### Runtime Container View (C4)

_The system at runtime: user interacts with Godot, which loads the Rust GDExtension; the RL agent runs as a separate process communicating via files/CLI._

```mermaid
C4Container
    accTitle: ProjectRAPTORM86 Runtime Architecture
    accDescr: C4 container diagram showing the Godot editor/player, the Rust GDExtension bridge, the physics core, and the optional RL training stack

    Person(user, "User", "Flies, trains, analyzes")
    
    Container_Boundary(godot_runtime, "Godot 4.7 Runtime") {
        Container(editor, "Godot Editor", "GDScript", "Scene authoring, debugging")
        Container(player, "Game Player", "GDScript + GDExtension", "Runs flight_sim.tscn / wind_tunnel.tscn")
        Container(visuals, "Visuals", "GDScript + Shaders", "Camera, HUD, terrain, smoke, particles")
    }

    Container_Boundary(rust_bridge, "Rust GDExtension (flight_gd)") {
        Container(sim_node, "FlightSimNode", "Rust", "6-DOF step, controls, transform")
        Container(tunnel_node, "WindTunnelNode", "Rust", "Flow field smoke, aero forces")
        Container(weather_node, "WeatherSystem", "Rust", "RL weather obs/reward/curriculum")
    }

    Container_Boundary(physics_core, "flight_core (Pure Rust)") {
        Container(physics, "Physics Engine", "Rust", "Quaternion 6-DOF, RK4, atmosphere")
        Container(aero, "Aerodynamics", "Rust", "Nonlinear post-stall, flaps, wind")
        Container(weather_mod, "Weather Module", "Rust", "Dryden turbulence, precip, curriculum")
    }

    Container_Boundary(rl_stack, "RL Stack (Separate Process)") {
        Container(rl_agent, "rl_agent", "Rust + Burn", "PPO/A2C/D3QN/SAC/TD3 trainer")
        Container(rl_dash, "rl_dash", "Rust + egui", "Live telemetry dashboard")
        ContainerDb(checkpoints, "Checkpoints", "JSON + Burn tensors", "Model weights, normalizer, metrics")
    }

    System_Ext(godot_engine, "Godot Engine", "C++", "Rendering, input, scene tree")

    Rel(user, editor, "Authors scenes", "UI")
    Rel(user, player, "Flies aircraft", "Keyboard/Gamepad")
    Rel(user, rl_dash, "Monitors training", "Desktop app")
    Rel(player, sim_node, "Calls step_6dof", "GDExtension FFI")
    Rel(player, tunnel_node, "Requests smoke field", "GDExtension FFI")
    Rel(player, weather_node, "Queries weather obs", "GDExtension FFI")
    Rel(sim_node, physics, "Delegates physics", "Rust fn call")
    Rel(tunnel_node, aero, "Queries CL/CD", "Rust fn call")
    Rel(weather_node, weather_mod, "Delegates weather", "Rust fn call")
    Rel(rl_agent, physics, "Steps environment", "CLI subprocess + files")
    Rel(rl_agent, checkpoints, "Reads/writes weights", "File I/O")
    Rel(rl_dash, checkpoints, "Reads metrics", "File I/O")
    Rel(player, godot_engine, "Renders via", "Engine API")
    Rel(visuals, godot_engine, "Uses", "RenderingServer")

    UpdateRelStyle(user, editor, $offsetY="-30", $offsetX="-20")
    UpdateRelStyle(user, player, $offsetY="-30", $offsetX="20")
    UpdateRelStyle(player, sim_node, $offsetY="-20")
    UpdateRelStyle(rl_agent, physics, $offsetY="-40", $offsetX="-50")
    UpdateRelStyle(rl_dash, checkpoints, $offsetY="-20")
```

---

## Workspace

| Crate | Role |
|-------|------|
| `flight_core/` | Physics engine + RL weather layer. Zero deps on Godot. |
| `flight_gd/` | `godot-rust` GDExtension — `FlightSimNode`, `WindTunnelNode`, `WeatherSystem`. |
| `rl_agent/` | Burn-based RL trainer (PPO, A2C, D3QN, SAC, TD3 + `heuristic`/`hybrid` eval). CPU ndarray / GPU wgpu, auto backend. |
| `rl_dash/` | Native egui desktop dashboard — live-follows runs, comparison charts, heatmaps, summary tables. |
| `godot/` | Godot 4.7 project — scenes, procedural models, camera, HUD, terrain, smoke. |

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

### RL Stack
| Component | Details |
|-----------|---------|
| **Algorithms** | PPO (reference), A2C, D3QN, SAC, TD3 — all behind `Algorithm<B>` trait |
| **Eval-only** | `heuristic` (deterministic pursuit+energy), `hybrid` (rule-based phase selector) |
| **Environments** | `AvionicsEnvironment` (19-ch attitude/altitude) • `MissionEnvironment` (35-ch out-and-back skyhook) |
| **Backends** | CPU (ndarray) / GPU (wgpu/Vulkan) — `--backend auto` probes & picks |
| **Telemetry** | `runs/<run_id>/` → `metrics.jsonl` + `run.json` manifest |
| **Dashboards** | Godot live chart • `rl_dash` native egui app • browser HTML report |

### Visualization
- **Wind Tunnel** — fixed aircraft, volumetric smoke driven by *actual* `CL` (upwash/downwash, tip vortices react to AoA)
- **Flight Sim** — chase camera, HUD, terrain, runway, procedural sky
- **Weather Visualizer** — rain/snow/hail particles, fog, wind arrow, updraft arrows, storm dimming

---

## Quick Start

```bash
# 1. Build the GDExtension (release for speed, debug for editor)
cargo build -p flight_gd --release
mkdir -p godot/bin
cp target/release/libflight_gd.so godot/bin/libflight_gd.release.so

# 2. Launch
godot --path godot
```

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

# Launch native dashboard (live-follows newest run, or compare any runs)
cargo run -p rl_dash --release
```

See [`docs/rl_agent_guide.md`](docs/rl_agent_guide.md) for full CLI reference, hyper-parameters, and the mission contract.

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
# Flight physics (164 tests)
cargo test -p flight_core

# RL agent (146 lib + integration tests)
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
| [`docs/rl_agent_guide.md`](docs/rl_agent_guide.md) | Trainer CLI, algorithms, hyper-parameters, telemetry, dashboard |
| [`docs/rl_mission_guide.md`](docs/rl_mission_guide.md) | 35-ch mission contract, scenarios, heuristic, evaluation |
| [`docs/rl_weather_guide.md`](docs/rl_weather_guide.md) | Weather observation/reward/curriculum integration |
| [`docs/superpowers/specs/2026-12-01-aircraft-design-full-pass.md`](docs/superpowers/specs/2026-12-01-aircraft-design-full-pass.md) | Full-pass design spec (Tasks 1–10) |

---

## Version History

| Version | Date | Highlights |
|---------|------|------------|
| **v0.2.0** | 2026-12-02 | Variable sweep (M-SWEEP Mini), engine-out thrust logic, 35-ch mission contract, 5 training algos, native dashboard, full validation suite |
| v0.1.x | 2026-10 | Initial physics, GDExtension, PPO avionics training, wind tunnel |

---

## License

MIT — see [`LICENSE`](LICENSE).

---

<p align="center">
  <sub>Built with <a href="https://www.rust-lang.org">Rust</a> • <a href="https://godotengine.org">Godot 4</a> • <a href="https://github.com/burn-rs/burn">Burn</a> • <a href="https://github.com/godot-rust/godot-rust">godot-rust</a></sub>
</p>