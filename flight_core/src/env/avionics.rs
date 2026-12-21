use crate::integrator::step;
use crate::{
    atmosphere::Atmosphere,
    avionics::{AvionicsSystem, FaultFlag, FaultFlags},
    AvionicsObservation, ControlInputs, Simulator, WeatherSystem, WindEnvironment, WEATHER_OBS_DIM,
};
use nalgebra::Vector3;

use super::{shaped_reward, EnvConfig, RewardBreakdown};

/// The continuous control action applied to the **flight controller**, not
/// directly to the aircraft. Commands are attitude setpoints:
/// roll/pitch angles, yaw rate, and throttle.
#[cfg(feature = "full-avionics")]
#[derive(Debug, Clone, Copy)]
pub struct AvionicsAction {
    /// Commanded roll attitude offset (radians), clamped internally to ±45°.
    pub roll_cmd: f64,
    /// Commanded pitch attitude offset (radians), clamped internally to ±45°.
    pub pitch_cmd: f64,
    /// Commanded yaw rate (radians/second).
    pub yaw_rate_cmd: f64,
    /// Throttle setting, clamped internally to `[0.0, 1.0]`.
    pub throttle: f64,
}

#[cfg(feature = "full-avionics")]
impl AvionicsAction {
    /// A level-flight cruise command: wings level, zero yaw rate, mid throttle.
    pub fn level_cruise(throttle: f64) -> Self {
        Self {
            roll_cmd: 0.0,
            pitch_cmd: 0.0,
            yaw_rate_cmd: 0.0,
            throttle,
        }
    }
}

/// Outcome of a single [`AvionicsEnvironment::step`] with a full avionics
/// observation.
#[cfg(feature = "full-avionics")]
#[derive(Debug, Clone, Copy)]
pub struct AvionicsEnvStep {
    pub observation: AvionicsObservation,
    pub reward: f64,
    /// `true` if the episode ended because the aircraft crashed.
    pub terminated: bool,
    /// `true` if the episode ended because the step budget was exhausted.
    pub truncated: bool,
    pub reward_breakdown: RewardBreakdown,
}

/// A GPS-style continuous-control environment that flies through the simulated
/// avionics stack: the action is an attitude command, sensors observe the
/// noisy bus, the PID flight controller drives servos/ESC, and the actuator
/// outputs feed the 6-DOF physics. Failures can be injected with
/// [`AvionicsEnvironment::inject_fault`].
#[cfg(feature = "full-avionics")]
pub struct AvionicsEnvironment {
    pub sim: Simulator,
    avionics: AvionicsSystem,
    pub config: EnvConfig,
    step_count: usize,
    wind: Option<WindEnvironment>,
    /// RL weather system; when present it supplies the wind the physics flies
    /// through and its penalties are folded into the reward.
    pub weather: Option<WeatherSystem>,
    /// Body-frame specific force from the most recent step (m/s²).
    last_specific_force_body: Vector3<f64>,
}

#[cfg(feature = "full-avionics")]
impl AvionicsEnvironment {
    /// Load the aircraft config from `config_path` and build a fully-connected
    /// avionics stack (IMU/GPS/baro/mag/airspeed sensors, attitude PID FC,
    /// servo suite, ESC, battery) with default hardware characteristics.
    pub fn new(config_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_config(config_path, EnvConfig::default())
    }

    /// Create an avionics environment with a custom [`EnvConfig`].
    pub fn with_config(
        config_path: &str,
        config: EnvConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let sim = Simulator::new(config_path)?;
        let wind = config.wind_config.clone().map(WindEnvironment::new);
        let weather = config.weather_config.clone().map(WeatherSystem::new);
        let mut avionics = Self::make_avionics(config.dt);
        avionics.init();
        Ok(Self {
            sim,
            avionics,
            config,
            step_count: 0,
            wind,
            weather,
            last_specific_force_body: Vector3::new(0.0, 0.0, -crate::aero::G),
        })
    }

    /// Build the default hardware stack, sharing the exact same component
    /// order as the Godot bridge via [`crate::avionics::standard_stack`].
    fn make_avionics(dt: f64) -> AvionicsSystem {
        crate::avionics::standard_stack(dt)
    }

    /// Reset to trimmed level flight at an arbitrary altitude and airspeed.
    pub fn reset_trimmed(&mut self, altitude: f64, airspeed: f64) -> (AvionicsObservation, usize) {
        let prev_steps = self.step_count;
        self.sim.reset();
        self.sim.trim_level_flight(altitude, airspeed);
        self.avionics.reset();
        self.step_count = 0;
        self.avionics.bus_mut().fc_fault_flags = FaultFlags::default();
        self.last_specific_force_body = Vector3::new(0.0, 0.0, -crate::aero::G);
        if let Some(wx) = &mut self.weather {
            wx.reset();
        }
        (self.observation(), prev_steps)
    }

    /// Mutable physics state, for scenario placement and tests.
    pub fn state_mut(&mut self) -> &mut crate::state::AircraftState {
        &mut self.sim.state
    }

    /// Loaded airframe configuration.
    pub fn aircraft_config(&self) -> &crate::config::AircraftConfig {
        &self.sim.config
    }

    /// The live 6-DOF physics state.
    pub fn aircraft_state(&self) -> &crate::state::AircraftState {
        &self.sim.state
    }

    /// Ground-truth flight frame for the current step.
    pub fn frame(&self) -> crate::frame::FlightFrame {
        let mut frame = crate::frame::FlightFrame::capture(&self.sim.state, self.avionics.bus());
        // Body +Z points down; a positive normal load is upward specific force.
        frame.g_load = -self.last_specific_force_body.z / crate::aero::G;
        frame.agl = self.sim.state.altitude() - self.config.ground_altitude;
        frame
    }

    /// Reset to trimmed level flight and clear all injected faults.
    pub fn reset(&mut self) -> (AvionicsObservation, usize) {
        self.reset_trimmed(1000.0, 60.0)
    }

    /// Apply an attitude command, run the avionics stack, advance the physics
    /// by `dt`, and return the next noisy observation / reward / done-flags.
    pub fn step(&mut self, action: AvionicsAction) -> AvionicsEnvStep {
        // 1. Feed the agent command into the bus (the FC will read it).
        let bus = self.avionics.bus_mut();
        bus.cmd_roll = action.roll_cmd;
        bus.cmd_pitch = action.pitch_cmd;
        bus.cmd_yaw_rate = action.yaw_rate_cmd;
        bus.cmd_throttle = action.throttle.clamp(0.0, 1.0);

        // 2. Compute wind + dynamic pressure for the true-state write.
        let wind_vec = if let Some(wx) = &mut self.weather {
            let vt_air = self.sim.state.true_airspeed(&Vector3::zeros());
            wx.step(self.sim.state.altitude(), vt_air, self.config.dt)
        } else if let Some(wind_env) = &mut self.wind {
            let vt_air = self.sim.state.true_airspeed(&Vector3::zeros());
            wind_env.total_wind(&self.sim.state, vt_air, self.config.dt)
        } else {
            Vector3::zeros()
        };
        let tas = self.sim.state.true_airspeed(&wind_vec);
        let q_dynamic = Atmosphere::at_altitude(self.sim.state.altitude()).dynamic_pressure(tas);

        // 3. Sample the sim state, run sensors → FC → actuators → devices.
        self.avionics
            .bus_mut()
            .write_true_state(&self.sim.state, &wind_vec, q_dynamic);
        self.avionics.step();

        // 4. Feed actual actuator outputs back into the physics.
        let (elev, ail, rud, thr) = self.avionics.bus().read_actuator_outputs();
        let controls = ControlInputs {
            elevator: elev,
            aileron: ail,
            rudder: rud,
            throttle: thr,
            flap: 0.0,
            wing_sweep: 0.0,
        };
        self.last_specific_force_body = step(
            &mut self.sim.state,
            &self.sim.config,
            controls,
            Some(&wind_vec),
            self.config.dt,
            None,
            None,
        );

        // 5. Bookkeeping, observation, reward, termination.
        self.step_count += 1;
        let observation = self.observation();
        let weather_penalty = self
            .weather
            .as_ref()
            .map(|wx| wx.reward_penalty_total())
            .unwrap_or(0.0);
        let flight_reward = shaped_reward(&self.sim.state, &self.config);
        let reward = flight_reward + weather_penalty;
        let terminated = self.sim.state.altitude() <= self.config.ground_altitude
            || self
                .weather
                .as_ref()
                .map(|wx| wx.is_terminated())
                .unwrap_or(false);
        let truncated = self.step_count >= self.config.max_steps;

        AvionicsEnvStep {
            observation,
            reward,
            terminated,
            truncated,
            reward_breakdown: RewardBreakdown {
                flight: flight_reward,
                weather: weather_penalty,
                terminal: 0.0,
                total: reward,
            },
        }
    }

    /// The flat `[WEATHER_OBS_DIM]` weather observation channel vector.
    pub fn weather_observation_array(&self) -> Option<[f64; WEATHER_OBS_DIM]> {
        self.weather.as_ref().map(|wx| wx.observation_array())
    }

    /// Sum of weather penalty terms for the most recent step (≤ 0).
    pub fn weather_penalty(&self) -> f64 {
        self.weather
            .as_ref()
            .map(|wx| wx.reward_penalty_total())
            .unwrap_or(0.0)
    }

    /// Build the current observation array from the noisy bus sensor outputs.
    pub fn observation(&self) -> AvionicsObservation {
        self.avionics.bus().sensor_observation()
    }

    /// Inject a fault; components apply their own failure behaviour.
    pub fn inject_fault(&mut self, flag: FaultFlag) {
        self.avionics.inject_fault(flag, true);
    }

    /// Clear a previously injected fault.
    pub fn clear_fault(&mut self, flag: FaultFlag) {
        self.avionics.inject_fault(flag, false);
    }

    /// Snapshot of the currently injected faults.
    pub fn faults(&self) -> FaultFlags {
        self.avionics.faults()
    }

    /// The crash penalty applied when the episode terminates by impact.
    pub fn crash_penalty(&self) -> f64 {
        -self.config.w_crash
    }

    /// Canonical terminal penalty for a terminated episode step.
    pub fn terminal_penalty(&self) -> f64 {
        self.crash_penalty()
    }

    /// Current step index within the episode (0-based).
    pub fn step_count(&self) -> usize {
        self.step_count
    }
}
