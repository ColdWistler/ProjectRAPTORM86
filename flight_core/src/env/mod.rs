//! Reinforcement-learning environment wrapper around [`crate::Simulator`].
//!
//! Implements a Gymnasium-compatible single-agent interface
//! (`reset` / `step` / `observation` / `reward` / `terminated` / `truncated`)
//! so the flight dynamics engine can be trained with RL libraries
//! (e.g. stable-baselines3 via a Python bridge).
//!
//! # Standards References
//! - Environment API shape follows the OpenAI Gymnasium environment interface
//!   (Farama Foundation, gymnasium v1.0+ specification).

use crate::integrator::step;
use crate::{
    ControlInputs, Simulator, WeatherConfig, WeatherObservation, WeatherSystem, WindConfig,
    WindEnvironment, WEATHER_OBS_DIM,
};
use nalgebra::Vector3;

#[cfg(feature = "full-avionics")]
use crate::atmosphere::Atmosphere;
#[cfg(feature = "full-avionics")]
use crate::avionics::{AvionicsSystem, FaultFlag, FaultFlags};

/// A 12-component observation vector (same layout as
/// [`crate::AircraftState::to_observation_array`]).
pub type Observation = [f64; 12];

/// The continuous control action applied to the aircraft on a single step.
#[derive(Debug, Clone, Copy)]
pub struct ControlAction {
    /// Elevator deflection in radians.
    pub elevator: f64,
    /// Aileron deflection in radians.
    pub aileron: f64,
    /// Rudder deflection in radians.
    pub rudder: f64,
    /// Throttle setting, clamped internally to `[0.0, 1.0]`.
    pub throttle: f64,
    /// Flap (trailing-edge) deflection in radians.
    pub flaps: f64,
}

impl ControlAction {
    /// A no-op / neutral action: all control surfaces centered, throttle mid.
    pub fn neutral() -> Self {
        Self {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flaps: 0.0,
        }
    }
}

/// Reward components for a single step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RewardBreakdown {
    pub flight: f64,
    pub weather: f64,
    pub terminal: f64,
    pub total: f64,
}

/// Outcome of a single [`Environment::step`].
#[derive(Debug, Clone, Copy)]
pub struct EnvStep {
    pub observation: Observation,
    pub reward: f64,
    /// `true` if the episode ended because the aircraft crashed.
    pub terminated: bool,
    /// `true` if the episode ended because the step budget was exhausted.
    pub truncated: bool,
    pub reward_breakdown: RewardBreakdown,
}

/// Tuning parameters for the reward function and episode termination.
#[derive(Debug, Clone)]
pub struct EnvConfig {
    /// Target cruise altitude in meters.
    pub target_altitude: f64,
    /// Target cruise airspeed in m/s.
    pub target_airspeed: f64,
    /// Altitude (m) below which the aircraft is considered crashed.
    pub ground_altitude: f64,
    /// Maximum elevator deflection magnitude (radians) the agent may use.
    pub max_elevator: f64,
    /// Maximum aileron deflection magnitude (radians).
    pub max_aileron: f64,
    /// Maximum rudder deflection magnitude (radians).
    pub max_rudder: f64,
    /// Maximum number of steps per episode.
    pub max_steps: usize,
    /// Physics time step per `step()` call (seconds).
    pub dt: f64,

    /// Optional atmospheric wind configuration. `None` (default) disables
    /// wind entirely (still air), preserving prior behaviour. Superseded by
    /// `weather_config` when both are set (the weather system owns its own
    /// embedded wind field).
    pub wind_config: Option<WindConfig>,

    /// Optional RL weather system configuration (turbulence scene management,
    /// precipitation/visibility/updraft, seeded reproducibility, curriculum).
    /// When set, [`Environment::step`] drives the aircraft through the
    /// weather-system wind and adds its penalty terms to the reward.
    pub weather_config: Option<WeatherConfig>,

    /// Per-step survival bonus.
    pub w_time: f64,
    /// Altitude error weight.
    pub w_alt: f64,
    /// Scale (meters) dividing the altitude error.
    pub scale_alt: f64,
    /// Airspeed error weight.
    pub w_spd: f64,
    /// Scale (m/s) dividing the airspeed error.
    pub scale_spd: f64,
    /// Pitch-away-from-level penalty weight (per rad²).
    pub w_pitch: f64,
    /// Roll-away-from-wings-level penalty weight (per rad²).
    pub w_roll: f64,
    /// Crash termination penalty.
    pub w_crash: f64,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            target_altitude: 1000.0,
            target_airspeed: 60.0,
            ground_altitude: 0.0,
            max_elevator: 0.35,
            max_aileron: 0.35,
            max_rudder: 0.35,
            max_steps: 2000,
            dt: 1.0 / 30.0,
            wind_config: None,
            weather_config: None,
            w_time: 1.0,
            w_alt: 2.0,
            scale_alt: 50.0,
            w_spd: 1.0,
            scale_spd: 10.0,
            w_pitch: 1.0,
            w_roll: 1.0,
            w_crash: 200.0,
        }
    }
}

/// A Gymnasium-style single-agent environment.
pub struct Environment {
    sim: Simulator,
    pub config: EnvConfig,
    step_count: usize,
    wind: Option<WindEnvironment>,
    /// RL weather system; when present it supplies the wind the physics flies
    /// through and its penalties are folded into the reward.
    pub weather: Option<WeatherSystem>,
}

impl Environment {
    /// Create an environment, loading the aircraft config from
    /// `config_path` and using default reward tuning.
    pub fn new(config_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_config(config_path, EnvConfig::default())
    }

    /// Create an environment with a custom [`EnvConfig`].
    pub fn with_config(
        config_path: &str,
        config: EnvConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let sim = Simulator::new(config_path)?;
        let wind = config.wind_config.clone().map(WindEnvironment::new);
        let weather = config.weather_config.clone().map(WeatherSystem::new);
        Ok(Self {
            sim,
            config,
            step_count: 0,
            wind,
            weather,
        })
    }

    /// Reset the aircraft to steady level flight and return the initial
    /// observation.
    pub fn reset(&mut self) -> (Observation, usize) {
        let prev_steps = self.step_count;
        self.sim.reset();
        self.step_count = 0;
        if let Some(w) = &mut self.weather {
            w.reset();
        }
        (self.sim.state.to_observation_array(), prev_steps)
    }

    /// Apply an action, advance the physics by `dt`, and return the next
    /// observation, reward, and episode-done flags.
    pub fn step(&mut self, action: ControlAction) -> EnvStep {
        let alt_before = self.sim.state.altitude();

        let elevator = action
            .elevator
            .clamp(-self.config.max_elevator, self.config.max_elevator);
        let aileron = action
            .aileron
            .clamp(-self.config.max_aileron, self.config.max_aileron);
        let rudder = action
            .rudder
            .clamp(-self.config.max_rudder, self.config.max_rudder);
        let throttle = action.throttle.clamp(0.0, 1.0);
        let flaps = action.flaps.clamp(0.0, 0.7);

        // Compute the total wind (steady + turbulence) in the Earth NED frame.
        // The weather system supersedes the plain wind config when present.
        let mut wind_vec: Option<Vector3<f64>> = None;
        let mut weather_penalty = 0.0;
        if let Some(wx) = &mut self.weather {
            let vt_air = self.sim.state.true_airspeed(&Vector3::zeros());
            let wv = wx.step(self.sim.state.altitude(), vt_air, self.config.dt);
            wind_vec = Some(wv);
            weather_penalty = wx.reward_penalty_total();
        } else if let Some(wind_env) = &mut self.wind {
            let vt_air = self.sim.state.true_airspeed(&Vector3::zeros());
            wind_vec = Some(wind_env.total_wind(&self.sim.state, vt_air, self.config.dt));
        }

        let controls = ControlInputs {
            elevator,
            aileron,
            rudder,
            throttle,
            flap: flaps,
            wing_sweep: 0.0,
        };
        step(
            &mut self.sim.state,
            &self.sim.config,
            controls,
            wind_vec.as_ref(),
            self.config.dt,
            None,
        );

        self.step_count += 1;
        let observation = self.sim.state.to_observation_array();

        // The shaped flight reward plus the weather penalties (≤ 0). Crash /
        // extreme-weather termination penalties are applied by the caller via
        // `crash_penalty()` / `weather_crash_penalty()`, as before.
        let flight_reward = self.compute_reward(alt_before);
        let reward = flight_reward + weather_penalty;

        // Termination: ground impact, plus extreme-weather termination.
        let terminated = self.sim.state.altitude() <= self.config.ground_altitude
            || self
                .weather
                .as_ref()
                .map(|wx| wx.is_terminated())
                .unwrap_or(false);
        // Truncation: step budget exhausted.
        let truncated = self.step_count >= self.config.max_steps;

        EnvStep {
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

    /// Shaped reward for the *current* aircraft state plus a crash penalty
    /// handled by the caller via `terminated`.
    fn compute_reward(&self, _alt_before: f64) -> f64 {
        shaped_reward(&self.sim.state, &self.config)
    }

    /// The crash penalty applied when the episode terminates by impact.
    pub fn crash_penalty(&self) -> f64 {
        -self.config.w_crash
    }

    /// Weather-termination bonus a caller adds when `EnvStep::terminated`
    /// fired from extreme weather.
    pub fn weather_crash_penalty(&self) -> f64 {
        self.weather
            .as_ref()
            .map(|wx| wx.weather_crash_penalty())
            .unwrap_or(0.0)
    }

    /// Canonical terminal penalty for a terminated episode step.
    ///
    /// This bundles ground-impact crash penalty and any weather-triggered
    /// termination penalty. Callers should apply this once when
    /// `EnvStep.terminated` is true to avoid inconsistent reward accounting.
    pub fn terminal_penalty(&self) -> f64 {
        self.crash_penalty() + self.weather_crash_penalty()
    }

    /// Current step index within the episode (0-based).
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    // -----------------------------------------------------------------
    // RL weather integration
    // -----------------------------------------------------------------

    /// The structured weather observation of the *current* step, or `None`
    /// when no weather system is configured.
    pub fn weather_observation(&self) -> Option<WeatherObservation> {
        self.weather.as_ref().map(|wx| wx.observation())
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

    /// Concatenated `[flight (12) ‖ weather (DIM)]` observation — convenient
    /// when the policy consumes one flat vector.
    pub fn full_observation(&self) -> Vec<f64> {
        let mut out = self.sim.state.to_observation_array().to_vec();
        if let Some(arr) = self.weather_observation_array() {
            out.extend_from_slice(&arr);
        }
        out
    }
}

/// Shaped reward for the current aircraft state: survival time bonus minus
/// weighted errors on altitude, airspeed, and away-from-level attitude.
/// Shared by [`Environment`] and [`AvionicsEnvironment`].
fn shaped_reward(s: &crate::AircraftState, cfg: &EnvConfig) -> f64 {
    let alt = s.altitude();
    let airspeed = s.airspeed();
    let (roll, pitch, _yaw) = s.euler_angles();

    let mut reward = cfg.w_time;
    reward -= cfg.w_alt * (alt - cfg.target_altitude).abs() / cfg.scale_alt;
    reward -= cfg.w_spd * (airspeed - cfg.target_airspeed).abs() / cfg.scale_spd;
    reward -= cfg.w_pitch * pitch * pitch;
    reward -= cfg.w_roll * roll * roll;
    reward
}

/// Size of [`AvionicsObservation`].
#[cfg(feature = "full-avionics")]
pub const AVIONICS_OBS_DIM: usize = crate::avionics::bus::SENSOR_OBSERVATION_DIM;

/// Observation vector from the *noisy* avionics sensors on the bus (not the
/// true physics state), so the agent learns to fly on what hardware would
/// actually report.
///
/// Layout (SI unless noted):
/// ```text
///  0  gyro_p (rad/s)         10 baro_altitude (m)
///  1  gyro_q (rad/s)         11 airspeed_indicated (m/s)
///  2  gyro_r (rad/s)         12 battery_voltage (V)
///  3  accel_x (m/s²)         13 battery_capacity_remaining_pct (%)
///  4  accel_y (m/s²)         14 actual_elevator_deg (°)
///  5  accel_z (m/s²)         15 actual_aileron_deg (°)
///  6  gps_north (m, NED)     16 actual_rudder_deg (°)
///  7  gps_east (m, NED)      17 actual_esc_output (0..1)
///  8  gps_altitude (m)       18 sim_time (s)
///  9  gps_fix_quality (0..3)
/// ```
#[cfg(feature = "full-avionics")]
pub type AvionicsObservation = [f64; AVIONICS_OBS_DIM];


#[cfg(feature = "full-avionics")]
mod avionics;
#[cfg(feature = "full-avionics")]
pub use avionics::*;

#[cfg(test)]
mod tests;
