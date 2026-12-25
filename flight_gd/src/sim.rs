//! Interactive 6-DOF flight simulation bridge.
//!
//! Kinematics/forces run inside Rust (`flight_core`); Godot only reads the
//! resulting transform + telemetry and writes control inputs. `flight_core`
//! body frame is nose +X / right +Y / down +Z (see `state.rs`); Godot world
//! is Y-up with the visual model built nose +X / up +Y / right +Z. All
//! coordinates handed to Godot convert via NED Earth (North, East, Down)
//! to world `(north, -down, east)` plus the body-axis rotation below.
//!
//! # Conventions
//! - Angles between GDScript and Rust are radians except where noted (°).
//! - Telemetry layout is index-fixed and documented on [`FlightSimNode::telemetry`].
//! - Environment variables (`RAPTOR_*`) tune the wind without recompiling;
//!   see [`wind_config_from_env`].

use flight_core::avionics::{standard_stack, AvionicsSystem, FaultFlag};
use flight_core::{
    nalgebra::Vector3 as NVec3, AircraftConfig, AircraftState, Atmosphere, Simulator, Terrain,
    TurbulenceIntensity, WaterGrid, WindConfig, WindEnvironment,
};
use godot::builtin::{PackedFloat64Array, Transform3D, Vector2, Vector3};
use godot::classes::Node3D;
use godot::prelude::*;

/// Candidate directories (relative to the Godot working directory) that may
/// contain aircraft config TOML files. When launched via `godot --path godot`
/// the CWD is `godot/`, so the workspace root is two levels up. When run from
/// the editor the CWD is the project root, so `..` and `../..` cover that too.
const CONFIG_PATHS: [&str; 6] = [
    "",
    "..",
    "../..",
    "../../..",
    "../../../..",
    "../../../../..",
];
/// Max elevator/aileron/rudder deflection (radians).
const MAX_ELEVATOR: f64 = 0.35;
const MAX_AILERON: f64 = 0.35;
const MAX_RUDDER: f64 = 0.35;

/// Search the known candidate directories (relative to the Godot working
/// directory) for a config file called `file_name`, returning its path if
/// found.
fn resolve_config_in(file_name: &str) -> Option<String> {
    for p in CONFIG_PATHS {
        let candidate = if p.is_empty() {
            file_name.to_string()
        } else {
            format!("{p}/{file_name}")
        };
        if std::path::Path::new(&candidate).exists() {
            return Some(candidate);
        }
    }
    None
}

/// Build a [`WindConfig`] from environment variables so the air model can be
/// tweaked without recompiling:
///   RAPTOR_WIND_SPEED    m/s (default 0 = still air)
///   RAPTOR_WIND_DIR_DEG  true bearing the wind blows TOWARD (default 0)
///   RAPTOR_WIND_SHEAR    "1" enables altitude shear (default off)
///   RAPTOR_TURBULENCE    light | moderate | severe (default light)
fn wind_config_from_env() -> WindConfig {
    let env = |k: &str| std::env::var(k).ok();
    let speed = env("RAPTOR_WIND_SPEED")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    let dir_deg = env("RAPTOR_WIND_DIR_DEG")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    let shear = env("RAPTOR_WIND_SHEAR").map(|v| v == "1").unwrap_or(false);
    let turbulence = match env("RAPTOR_TURBULENCE").as_deref() {
        Some("moderate") => TurbulenceIntensity::Moderate,
        Some("severe") => TurbulenceIntensity::Severe,
        _ => TurbulenceIntensity::Light,
    };
    WindConfig {
        wind_speed: speed,
        wind_direction: dir_deg.to_radians(),
        reference_altitude: 1000.0,
        wind_shear: shear,
        turbulence,
        turbulence_scale: 533.0,
        turbulence_scale_lat: 0.0,
        turbulence_scale_vert: 0.0,
        seed: 0x9E37_79B9_7F4A_7C15,
    }
}

/// Default cruise altitude (m above datum). Raised well above the generated
/// terrain (default mountains top out near 500 m) so the drone always spawns
/// above the ground, never buried inside a peak.
const DEFAULT_CRUISE_ALTITUDE: f64 = 800.0;

/// A 6-DOF flight dynamics node. Create it in a scene (or `add_child`), then
/// call [`FlightSimNode::start`] with a path to `aircraft.toml`.
#[derive(GodotClass)]
#[class(base = Node3D, init)]
struct FlightSimNode {
    sim: Option<(Simulator, WindEnvironment)>,
    last_wind: NVec3<f64>,
    /// Avionics hardware stack (sensors → PID flight controller → servos/ESC
    /// → battery). Built in [`FlightSimNode::start`]; the main control mode.
    avionics: Option<AvionicsSystem>,
    /// True while `step` flies through the avionics stack. Calling
    /// [`FlightSimNode::set_avionics_command`] enables it;
    /// [`FlightSimNode::set_controls`] bypasses it for direct manual control.
    avionics_active: bool,
    /// Manual stick input (radians).
    elevator: f64,
    /// Baseline pitch trim tab (radians).
    elevator_trim: f64,
    aileron: f64,
    rudder: f64,
    /// Trailing-edge flap deployment (0, 15, 30 degrees).
    flaps_deg: f64,
    /// Normalized wing sweep (0 = unswept, 1 = fully swept).
    wing_sweep: f64,
    /// Engine thrust setting (0..=1).
    throttle: f64,
    /// Asymmetric engine throttle split (-1 = right engine out, +1 = left out).
    throttle_split: f64,
    /// Wing-leveler / altitude-hold assist.
    auto_level: bool,
    target_alt: f64,
    /// Physical ground: sampled grid / analytic hills. `flat()` disables
    /// terrain collision, ground effect and orographic wind.
    terrain: Terrain,
    /// Master switch; the airport runway stays flat while the rest bumps.
    terrain_enabled: bool,
    /// Physical water: a depth grid (physical-water Task 3) the integrator
    /// samples to floor the aircraft on `terrain_height + depth` where depth > 0.
    water: Option<WaterGrid>,
    /// Master switch for the water-surface floor (feature flag — disable if it
    /// ever destabilizes the integrator). Disabled = the grid is ignored.
    water_enabled: bool,
    /// External wind override (NED m/s) set by the WeatherSystem plugin via
    /// `set_external_wind`. When present it replaces the self-contained
    /// `WindEnvironment` so the aircraft visibly flies through the weather.
    external_wind: Option<NVec3<f64>>,
    base: Base<Node3D>,
}

#[godot_api]
impl FlightSimNode {
    /// Load the aircraft config and initialize a trimmed level-flight state at
    /// [`DEFAULT_CRUISE_ALTITUDE`] m, 60 m/s. Returns `false` if the config
    /// file could not be loaded.
    #[func]
    fn start(&mut self, config_path: GString) -> bool {
        let file_name = if !config_path.is_empty() {
            config_path.to_string()
        } else {
            "aircraft.toml".to_string()
        };
        godot_warn!(
            "FlightSimNode: searching for '{file_name}' in {:?}",
            CONFIG_PATHS
        );
        let path = match resolve_config_in(&file_name) {
            Some(p) => {
                godot_warn!("FlightSimNode: found '{file_name}' at '{p}'");
                p
            }
            None => {
                godot_error!("FlightSimNode: '{file_name}' not found in search paths");
                return false;
            }
        };
        let Ok(config) = AircraftConfig::from_file(&path) else {
            godot_error!("FlightSimNode: failed to parse config {path}");
            return false;
        };
        let mut state = AircraftState::default();
        let (trim_elev, trim_throttle) =
            state.trim_level_flight(&config, DEFAULT_CRUISE_ALTITUDE, 60.0);
        self.sim = Some((
            Simulator {
                config,
                state,
                last_specific_force_body: NVec3::new(0.0, 0.0, -flight_core::aero::G),
            },
            self.wind_environment(),
        ));
        self.avionics = Some(Self::build_avionics());
        self.avionics_active = true;
        if let Some(av) = self.avionics.as_mut() {
            av.bus_mut().cmd_throttle = trim_throttle;
        }
        self.elevator = 0.0;
        self.elevator_trim = trim_elev;
        self.aileron = 0.0;
        self.rudder = 0.0;
        self.flaps_deg = 0.0;
        self.throttle = trim_throttle;
        self.auto_level = false;
        self.target_alt = DEFAULT_CRUISE_ALTITUDE;
        self.last_wind = NVec3::zeros();
        true
    }

    /// True once [`start`](Self::start) has initialized the simulation.
    #[func]
    fn is_ready(&self) -> bool {
        self.sim.is_some()
    }

    /// Advance the 6-DOF simulation by `dt` seconds (0 => 1/60 s). By default
    /// the aircraft flies through the avionics stack (sensors → PID flight
    /// controller → servos/ESC → battery); direct manual surface control is
    /// used instead only while [`set_controls`](Self::set_controls) bypasses it.
    #[func]
    fn step(&mut self, dt: f64) {
        let Some((sim, wind)) = self.sim.as_mut() else {
            return;
        };
        let dt = dt.clamp(0.0, 0.1).max(1e-4);

        let avionics_active = self.avionics_active && self.avionics.is_some();

        // Autopilot: wing leveler + altitude/pitch hold (manual path only;
        // the flight controller already stabilizes attitude in avionics mode).
        if self.auto_level && !avionics_active {
            let (roll, pitch, _) = sim.state.euler_angles();
            let state = &sim.state;

            let roll_cmd = (-0.75 * roll - 0.35 * state.p).clamp(-MAX_AILERON, MAX_AILERON);
            self.aileron = roll_cmd;

            let alt_error = self.target_alt - state.altitude();
            let target_climb_pitch = (alt_error * 0.003).clamp(-0.12, 0.12);
            let pitch_error = target_climb_pitch - pitch;
            let pitch_cmd =
                (0.6 * pitch_error - 0.45 * state.q).clamp(-MAX_ELEVATOR * 0.6, MAX_ELEVATOR * 0.6);
            self.elevator = pitch_cmd;
        }

        // Total elevator = stick + trim, clamped like the legacy visualizer.
        let total_elevator =
            (self.elevator + self.elevator_trim).clamp(-MAX_ELEVATOR, MAX_ELEVATOR);

        let vt_air = sim.state.airspeed();
        // External wind (set by the WeatherSystem node) supersedes the
        // self-contained wind field so the aircraft flies through the weather.
        let wind_earth = match self.external_wind {
            Some(w) => {
                self.last_wind = w;
                w
            }
            None => {
                let w = wind.total_wind(&sim.state, vt_air, dt);
                self.last_wind = w;
                w
            }
        };
        // Apply the asymmetric engine split (engine-out) to the active config.
        sim.config.throttle_split = self.throttle_split;

        let terrain = if self.terrain_enabled {
            Some(&self.terrain)
        } else {
            None
        };
        let water = if self.water_enabled {
            self.water.as_ref()
        } else {
            None
        };

        // Avionics path (main mode): the FC reads the attitude commands, the
        // sensor→controller→actuator→battery chain runs, and the resulting
        // surface deflections + ESC throttle drive the 6-DOF physics.
        if avionics_active {
            if let Some(av) = self.avionics.as_mut() {
                let tas = sim.state.true_airspeed(&wind_earth);
                let q_dynamic = Atmosphere::at_altitude(sim.state.altitude()).dynamic_pressure(tas);
                av.bus_mut()
                    .write_true_state(&sim.state, &wind_earth, q_dynamic);
                av.step();
                let (elev, ail, rud, thr) = av.bus().read_actuator_outputs();
                sim.step_6dof(
                    elev,
                    ail,
                    rud,
                    thr,
                    self.flaps_deg.to_radians(),
                    self.wing_sweep,
                    Some(&wind_earth),
                    dt,
                    terrain,
                    water,
                );
                return;
            }
        }

        sim.step_6dof(
            total_elevator,
            self.aileron,
            self.rudder,
            self.throttle,
            self.flaps_deg.to_radians(),
            self.wing_sweep,
            Some(&wind_earth),
            dt,
            terrain,
            water,
        );
    }

    /// Replace the physical ground with a sampled height grid from an imported
    /// terrain mesh. `north0`/`east0` are the NED (north, east) coordinates of
    /// cell (0,0), `spacing` the cell size (m), `nx`/`nz` the dimensions, and
    /// `heights` the row-major surface altitudes in m above datum.
    ///
    /// The grid maps Godot world `(x, z)` to NED `(north, east)` and the world
    /// `y` of the sampled mesh to the surface altitude.
    #[func]
    fn configure_terrain(
        &mut self,
        north0: f64,
        east0: f64,
        spacing: f64,
        nx: i64,
        nz: i64,
        heights: PackedFloat64Array,
    ) {
        let nx = nx.max(2) as usize;
        let nz = nz.max(2) as usize;
        if heights.len() < nx * nz {
            godot_error!(
                "configure_terrain: got {} heights, need {} ({}x{})",
                heights.len(),
                nx * nz,
                nx,
                nz
            );
            return;
        }
        let mut h = Vec::with_capacity(nx * nz);
        for i in 0..nx * nz {
            h.push(heights.get(i).unwrap_or(0.0));
        }
        self.terrain = Terrain::from_grid(north0, east0, spacing, nx, nz, h);
        godot_print!("FlightSimNode: terrain grid {nx}x{nz} @ {spacing:.1} m set");
    }

    /// Enable/disable the physical terrain (collision + ground effect +
    /// orographic wind). Disabled = flat infinite floor, the historical mode.
    #[func]
    fn set_terrain_enabled(&mut self, enabled: bool) {
        self.terrain_enabled = enabled;
    }

    /// Replace the physical water depth grid (row-major `j*nx + i`, metres).
    /// Mirrors [`configure_terrain`]: a too-short array is rejected (the prior
    /// grid is kept), so a bad push can never corrupt the water hazard. The
    /// integrator floors the aircraft on `terrain_height + depth` where depth > 0.
    #[func]
    fn configure_water(
        &mut self,
        north0: f64,
        east0: f64,
        spacing: f64,
        nx: i64,
        nz: i64,
        depths: PackedFloat64Array,
    ) {
        let nx = nx.max(2) as usize;
        let nz = nz.max(2) as usize;
        if !grid_has_enough(depths.len(), nx, nz) {
            godot_error!(
                "configure_water: got {} depths, need {} ({}x{})",
                depths.len(),
                nx * nz,
                nx,
                nz
            );
            return;
        }
        let mut d = Vec::with_capacity(nx * nz);
        for i in 0..nx * nz {
            d.push(depths.get(i).unwrap_or(0.0));
        }
        self.water = Some(WaterGrid::new(north0, east0, spacing, nx, nz, d));
    }

    /// Enable/disable the water-surface floor (feature flag). Disabled = the
    /// integrator ignores the water grid (dry-land behaviour).
    #[func]
    fn set_water_enabled(&mut self, enabled: bool) {
        self.water_enabled = enabled;
    }

    /// Height of the physical terrain (m above datum) at a NED (north, east)
    /// position. Returns 0 when terrain is flat/disabled, which also lets
    /// callers compute AGL: `altitude - terrain_height_at(...)`.
    #[func]
    fn terrain_height_at(&self, north: f64, east: f64) -> f64 {
        if !self.terrain_enabled {
            return 0.0;
        }
        self.terrain.height(north, east)
    }

    /// Replace all control inputs in one call (angles in radians, flaps in °).
    /// This bypasses the avionics stack and drives the surfaces directly.
    #[func]
    fn set_controls(
        &mut self,
        elevator: f64,
        aileron: f64,
        rudder: f64,
        throttle: f64,
        flaps_deg: f64,
    ) {
        self.elevator = elevator.clamp(-MAX_ELEVATOR, MAX_ELEVATOR);
        self.aileron = aileron.clamp(-MAX_AILERON, MAX_AILERON);
        self.rudder = rudder.clamp(-MAX_RUDDER, MAX_RUDDER);
        self.throttle = throttle.clamp(0.0, 1.0);
        self.flaps_deg = flaps_deg.clamp(0.0, 40.0);
        self.avionics_active = false;
    }

    /// Command the flight controller's attitude setpoints and switch to the
    /// avionics path (the main mode): `roll`/`pitch` in radians, `yaw_rate`
    /// in rad/s, `throttle` 0..=1. `step` then flies through the sensors,
    /// PID flight controller, servos/ESC and battery.
    #[func]
    fn set_avionics_command(&mut self, roll: f64, pitch: f64, yaw_rate: f64, throttle: f64) {
        if let Some(av) = self.avionics.as_mut() {
            let bus = av.bus_mut();
            bus.cmd_roll = roll;
            bus.cmd_pitch = pitch;
            bus.cmd_yaw_rate = yaw_rate;
            bus.cmd_throttle = throttle.clamp(0.0, 1.0);
            self.avionics_active = true;
        }
    }

    /// True while `step` flies through the avionics stack (main mode).
    #[func]
    fn is_avionics_active(&self) -> bool {
        self.avionics_active && self.avionics.is_some()
    }

    /// Inject a named fault into the avionics stack, e.g. `"imu"`, `"gps"`,
    /// `"baro"`, `"mag"`, `"airspeed"`, `"servo_elevator"`,
    /// `"servo_aileron"`, `"servo_rudder"`, `"esc"` or
    /// `"battery_depleted"`. Returns `false` if the name is not recognised.
    #[func]
    fn inject_fault(&mut self, name: GString) -> bool {
        let Some(flag) = fault_flag_from_str(&name.to_string()) else {
            return false;
        };
        if let Some(av) = self.avionics.as_mut() {
            av.inject_fault(flag, true);
            return true;
        }
        false
    }

    /// Clear a previously injected fault. Returns `false` if the name is not
    /// recognised.
    #[func]
    fn clear_fault(&mut self, name: GString) -> bool {
        let Some(flag) = fault_flag_from_str(&name.to_string()) else {
            return false;
        };
        if let Some(av) = self.avionics.as_mut() {
            av.inject_fault(flag, false);
            return true;
        }
        false
    }

    /// The 19-channel noisy sensor observation from the avionics bus. See the
    /// layout documented on `flight_core::avionics::AvionicsBus::sensor_observation`.
    /// Returns an empty array before [`start`](Self::start).
    #[func]
    fn avionics_observation(&self) -> PackedFloat64Array {
        let Some(av) = &self.avionics else {
            return PackedFloat64Array::new();
        };
        PackedFloat64Array::from(av.bus().sensor_observation().to_vec())
    }

    /// Full snapshot of the avionics bus for the component-visualization panel.
    /// Every component's live readback is included, plus the agent commands,
    /// flight-controller mode and fault flags. Returns an empty array before
    /// [`start`](Self::start). Layout (angles in degrees, SI otherwise):
    /// ```text
    ///   0  cmd_roll (rad)           23 baro_altitude (m)
    ///   1  cmd_pitch (rad)          24-26 mag field body (nT)
    ///   2  cmd_yaw_rate (rad/s)     27 airspeed_indicated (m/s)
    ///   3  cmd_throttle (0..1)      28 battery_voltage (V)
    ///   4  fc_mode (0 rate / 1 att) 29 battery_current (A)
    ///   5  fc_servo_elevator (deg)  30 battery_capacity (pct)
    ///   6  fc_servo_aileron (deg)   31 actual_elevator (deg)
    ///   7  fc_servo_rudder (deg)    32 actual_aileron (deg)
    ///   8  fc_esc_throttle (0..1)   33 actual_rudder (deg)
    ///   9-11 gyro p/q/r (rad/s)     34 actual_esc_output (0..1)
    ///   12-14 accel x/y/z (m/s²)    35 imu_failed
    ///   15-17 gps pos N/E/alt (m)   36 gps_failed
    ///   18-20 gps vel N/E/D (m/s)   37 baro_failed
    ///   21 gps_fix_quality          38 mag_failed
    ///   22 gps_hdop                 39 airspeed_failed
    ///                               40 servo_elev_failed
    ///                               41 servo_ail_failed
    ///                               42 servo_rud_failed
    ///                               43 esc_failed
    ///                               44 battery_depleted
    ///                               45 sim_time (s)
    /// ```
    #[func]
    fn avionics_snapshot(&self) -> PackedFloat64Array {
        let Some(av) = &self.avionics else {
            return PackedFloat64Array::new();
        };
        let bus = av.bus();
        let f = &bus.fc_fault_flags;
        PackedFloat64Array::from(vec![
            bus.cmd_roll,
            bus.cmd_pitch,
            bus.cmd_yaw_rate,
            bus.cmd_throttle,
            bus.fc_mode as u8 as f64,
            bus.fc_servo_elevator,
            bus.fc_servo_aileron,
            bus.fc_servo_rudder,
            bus.fc_esc_throttle,
            bus.gyro.x,
            bus.gyro.y,
            bus.gyro.z,
            bus.accel.x,
            bus.accel.y,
            bus.accel.z,
            bus.gps_position_ned.x,
            bus.gps_position_ned.y,
            -bus.gps_position_ned.z,
            bus.gps_velocity_ned.x,
            bus.gps_velocity_ned.y,
            bus.gps_velocity_ned.z,
            bus.gps_fix_quality as f64,
            bus.gps_hdop,
            bus.baro_altitude,
            bus.mag_field_body.x,
            bus.mag_field_body.y,
            bus.mag_field_body.z,
            bus.airspeed_indicated,
            bus.battery_voltage,
            bus.battery_current,
            bus.battery_capacity_remaining_pct,
            bus.actual_elevator_deg,
            bus.actual_aileron_deg,
            bus.actual_rudder_deg,
            bus.actual_esc_output,
            f.imu_failed as u8 as f64,
            f.gps_failed as u8 as f64,
            f.baro_failed as u8 as f64,
            f.mag_failed as u8 as f64,
            f.airspeed_failed as u8 as f64,
            f.servo_elevator_failed as u8 as f64,
            f.servo_aileron_failed as u8 as f64,
            f.servo_rudder_failed as u8 as f64,
            f.esc_failed as u8 as f64,
            f.battery_depleted as u8 as f64,
            bus.sim_time,
        ])
    }

    /// Set the asymmetric engine throttle split (`-1..=1`). `0` runs both
    /// engines together; `-1` shuts the right engine down, `+1` the left
    /// (matching `flight_core` `throttle_split` convention).
    #[func]
    fn set_throttle_split(&mut self, split: f64) {
        self.throttle_split = split.clamp(-1.0, 1.0);
    }

    /// Set normalized wing sweep (`0` = unswept, `1` = fully swept). Values
    /// outside that range are clamped; fixed-wing configs ignore the input.
    #[func]
    fn set_wing_sweep(&mut self, fraction: f64) {
        self.wing_sweep = fraction.clamp(0.0, 1.0);
    }

    /// Switch the active aircraft configuration by name (e.g. `"MQI"` or
    /// `"TwinEngine"`) and re-trim to level flight. Returns `true` on success.
    /// The name is mapped to a `<name>.toml` in the same search locations as
    /// the default `aircraft.toml`.
    #[func]
    fn switch_aircraft(&mut self, name: GString) -> bool {
        let name = name.to_string();
        let file_name = format!("{name}.toml");
        let Some(path) = resolve_config_in(&file_name) else {
            godot_error!("FlightSimNode: no config for aircraft '{name}'");
            return false;
        };
        let Ok(config) = AircraftConfig::from_file(&path) else {
            godot_error!("FlightSimNode: failed to parse config {path}");
            return false;
        };
        let mut state = AircraftState::default();
        let (trim_elev, trim_throttle) =
            state.trim_level_flight(&config, DEFAULT_CRUISE_ALTITUDE, 60.0);
        self.sim = Some((
            Simulator {
                config,
                state,
                last_specific_force_body: NVec3::new(0.0, 0.0, -flight_core::aero::G),
            },
            self.wind_environment(),
        ));
        self.avionics = Some(Self::build_avionics());
        self.avionics_active = true;
        if let Some(av) = self.avionics.as_mut() {
            av.bus_mut().cmd_throttle = trim_throttle;
        }
        self.elevator = 0.0;
        self.elevator_trim = trim_elev;
        self.aileron = 0.0;
        self.rudder = 0.0;
        self.flaps_deg = 0.0;
        self.throttle = trim_throttle;
        self.throttle_split = 0.0;
        self.auto_level = false;
        self.target_alt = DEFAULT_CRUISE_ALTITUDE;
        true
    }

    #[func]
    fn set_elevator_trim(&mut self, radians: f64) {
        self.elevator_trim = radians.clamp(-0.15, 0.15);
    }

    /// Enable/disable the auto-level altitude/pitch hold. Enabling snapshots the
    /// current altitude as the hold target.
    #[func]
    fn set_auto_level(&mut self, on: bool) {
        self.auto_level = on;
        if on {
            if let Some((sim, _)) = &self.sim {
                self.target_alt = sim.state.altitude();
            }
        }
    }

    #[func]
    fn is_auto_level(&self) -> bool {
        self.auto_level
    }

    #[func]
    fn set_target_altitude(&mut self, altitude: f64) {
        self.target_alt = altitude;
    }

    /// Re-trim to straight and level flight at `altitude` / `speed` (m/s).
    /// Returns the required `(elevator_trim_rad, throttle_trim)`.
    #[func]
    fn trim(&mut self, altitude: f64, speed: f64) -> Vector2 {
        let Some((sim, _)) = self.sim.as_mut() else {
            return Vector2::ZERO;
        };
        let (e, t) = sim.trim_level_flight(altitude, speed);
        self.elevator = 0.0;
        self.elevator_trim = e;
        self.throttle = t;
        Vector2::new(e as f32, t as f32)
    }

    /// Reset to trimmed cruise flight. Returns `(elevator_trim_rad, throttle_trim)`.
    #[func]
    fn reset(&mut self) -> Vector2 {
        let Some((sim, _)) = self.sim.as_mut() else {
            return Vector2::ZERO;
        };
        let (e, t) = sim.trim_level_flight(DEFAULT_CRUISE_ALTITUDE, 60.0);
        self.avionics = Some(Self::build_avionics());
        self.avionics_active = true;
        if let Some(av) = self.avionics.as_mut() {
            av.bus_mut().cmd_throttle = t;
        }
        self.elevator = 0.0;
        self.elevator_trim = e;
        self.aileron = 0.0;
        self.rudder = 0.0;
        self.flaps_deg = 0.0;
        self.throttle = t;
        self.throttle_split = 0.0;
        self.auto_level = false;
        self.target_alt = DEFAULT_CRUISE_ALTITUDE;
        Vector2::new(e as f32, t as f32)
    }

    /// Override the wind without restarting the sim. `dir_deg` is the true
    /// bearing the wind blows **toward** (north = 0, clockwise).
    #[func]
    fn set_wind(&mut self, speed: f64, dir_deg: f64) {
        let Some((_, wind)) = self.sim.as_mut() else {
            return;
        };
        let mut cfg = wind_config_from_env();
        cfg.wind_speed = speed;
        cfg.wind_direction = dir_deg.to_radians();
        *wind = WindEnvironment::new(cfg);
    }

    /// Route the aircraft through an externally managed wind field (NED m/s)
    /// instead of the self-contained `WindEnvironment`. The WeatherSystem node
    /// calls this each physics frame: `north`/`east`/`down` are the NED
    /// components of `get_wind_vector()` — feed `(v.x, v.z, -v.y)` for a world
    /// Y-up vector. `enabled = false` restores the internal wind model.
    #[func]
    fn set_external_wind(&mut self, enabled: bool, north: f64, east: f64, down: f64) {
        self.external_wind = if enabled {
            Some(NVec3::new(north, east, down))
        } else {
            None
        };
    }

    /// True while the sim is flying through an externally set wind field.
    #[func]
    fn is_external_wind_enabled(&self) -> bool {
        self.external_wind.is_some()
    }

    /// Aircraft transform in Godot world space (Y-up). The model must be built
    /// with its nose toward local **+X**, top toward +Y, right wing toward +Z.
    #[func]
    fn get_drone_transform(&self) -> Transform3D {
        let Some((sim, _)) = &self.sim else {
            return Transform3D::IDENTITY;
        };
        let state = &sim.state;
        origin_and_basis(state)
    }

    /// Full telemetry vector for the HUD. Layout (all SI unless noted):
    ///   0  altitude m,         1  altitude ft,
    ///   2  TAS m/s,            3  TAS kts,
    ///   4  ground speed m/s,   5  IAS kts,
    ///   6  Mach,               7  dynamic pressure Pa,
    ///   8  OAT °C,             9  AoA °,
    ///   10 sideslip °,         11 pitch °,
    ///   12 roll °,             13 heading °,
    ///   14 climb angle °,      15 throttle %,
    ///   16 flaps °,            17 aileron °,
    ///   18 elevator (trimmed) °, 19 trim tab °,
    ///   20 rudder °,           21 wind speed m/s,
    ///   22 wind direction °,   23 stall flag (0/1),
    ///   24 autopilot flag (0/1).
    ///
    /// When the avionics stack is active, channels 25..=43 are appended (the
    /// noisy sensor observation, see
    /// `flight_core::avionics::AvionicsBus::sensor_observation`); HUD indices
    /// 0..=24 never change.
    #[func]
    fn telemetry(&self) -> PackedFloat64Array {
        let Some((sim, _)) = &self.sim else {
            return PackedFloat64Array::new();
        };
        let state = &sim.state;

        let alt_m = state.altitude();
        let tas_ms = state.true_airspeed(&self.last_wind);
        // Horizontal ground speed (NED north/east), not total inertial speed.
        let body_vel = NVec3::new(state.u, state.v, state.w);
        let earth_vel = state
            .rotation_earth_to_body()
            .inverse()
            .transform_vector(&body_vel);
        let gs_ms = (earth_vel.x * earth_vel.x + earth_vel.y * earth_vel.y).sqrt();
        let atm = Atmosphere::at_altitude(alt_m);
        let ias_kts = atm.calibrated_airspeed(tas_ms) * 1.94384;
        let mach = atm.mach_number(tas_ms);
        let q_dyn = atm.dynamic_pressure(tas_ms);
        let oat = atm.temperature_c;

        let alpha = state.air_angle_of_attack(&self.last_wind).to_degrees();
        let beta = state.air_sideslip_angle(&self.last_wind).to_degrees();
        let (roll, pitch, yaw) = state.euler_angles();
        let climb = state.flight_path_angle().to_degrees();
        let wind_ms = self.last_wind.norm();
        let wind_dir = (self.last_wind.y.atan2(self.last_wind.x).to_degrees() + 360.0) % 360.0;

        let total_elev = (self.elevator + self.elevator_trim).clamp(-MAX_ELEVATOR, MAX_ELEVATOR);

        let stall = if alpha > 14.5 { 1.0 } else { 0.0 };
        let ap = if self.auto_level { 1.0 } else { 0.0 };

        // Append the noisy avionics sensor observation (25..=43) when the
        // stack is active; base HUD indices 0..=24 stay stable.
        let mut t = vec![
            alt_m,
            alt_m * 3.28084,
            tas_ms,
            tas_ms * 1.94384,
            gs_ms,
            ias_kts,
            mach,
            q_dyn,
            oat,
            alpha,
            beta,
            pitch.to_degrees(),
            roll.to_degrees(),
            (yaw.to_degrees() + 360.0) % 360.0,
            climb,
            self.throttle * 100.0,
            self.flaps_deg,
            self.aileron.to_degrees(),
            total_elev.to_degrees(),
            self.elevator_trim.to_degrees(),
            self.rudder.to_degrees(),
            wind_ms,
            wind_dir,
            stall,
            ap,
        ];
        if let Some(av) = &self.avionics {
            t.extend_from_slice(&av.bus().sensor_observation());
        }

        PackedFloat64Array::from(t)
    }
}

impl FlightSimNode {
    fn wind_environment(&self) -> WindEnvironment {
        WindEnvironment::new(wind_config_from_env())
    }

    /// Build the standard avionics hardware stack at the default 60 Hz step,
    /// initialised, mirroring the RL environment's exact component order.
    fn build_avionics() -> AvionicsSystem {
        let mut av = standard_stack(1.0 / 60.0);
        av.init();
        av
    }
}

/// Map a fault name (`"imu"`, `"gps"`, `"esc"`, …) to a [`FaultFlag`], used
/// by [`FlightSimNode::inject_fault`] / [`FlightSimNode::clear_fault`].
fn fault_flag_from_str(name: &str) -> Option<FaultFlag> {
    Some(match name {
        "imu" => FaultFlag::Imu,
        "gps" => FaultFlag::Gps,
        "baro" => FaultFlag::Baro,
        "mag" | "magnetometer" => FaultFlag::Mag,
        "airspeed" => FaultFlag::Airspeed,
        "servo_elevator" | "servo_elev" => FaultFlag::ServoElevator,
        "servo_aileron" | "servo_ail" => FaultFlag::ServoAileron,
        "servo_rudder" | "servo_rud" => FaultFlag::ServoRudder,
        "esc" => FaultFlag::Esc,
        "battery_depleted" | "battery" => FaultFlag::BatteryDepleted,
        _ => return None,
    })
}

/// Map an NED `AircraftState` to a Godot `Transform3D`. The NED→Godot frame
/// conversion is `(north, -down, east)`, and the three body axes are rotated
/// into Godot's world frame so a +X-nose model matches the physics exactly.
pub(crate) fn origin_and_basis(state: &AircraftState) -> Transform3D {
    let world = |v: NVec3<f64>| Vector3::new(v.x as f32, -v.z as f32, v.y as f32);

    let (fwd, right, down) = state.body_axes_in_earth();
    let fwd = world(fwd).normalized();
    let up = world(-down).normalized();
    let right = world(right).normalized();

    let origin = world(NVec3::new(state.pos_x, state.pos_y, state.pos_z));
    Transform3D::from_cols(fwd, up, right, origin)
}

/// True when a packed grid array carries at least `nx * nz` samples — the
/// dimension guard for [`FlightSimNode::configure_water`] (physical-water
/// Task 3). A free function so the guard is unit-testable headlessly (the
/// `#[func]` itself needs the Godot runtime to construct).
fn grid_has_enough(len: usize, nx: usize, nz: usize) -> bool {
    len >= nx * nz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_has_enough_dimension_guard() {
        // configure_water rejects a too-short packed grid (physical-water Task
        // 3). The guard is a free function so it is unit-testable headlessly —
        // the #[func] itself needs the Godot runtime to construct.
        assert!(grid_has_enough(9, 3, 3), "exact fit (9 == 3*3) is enough");
        assert!(
            grid_has_enough(10, 3, 3),
            "oversize is enough (extras ignored)"
        );
        assert!(!grid_has_enough(5, 3, 3), "too-short (5 < 9) is rejected");
        assert!(!grid_has_enough(0, 2, 2), "empty is rejected");
        assert!(grid_has_enough(4, 2, 2), "2x2 minimum exact fit");
    }
}
