//! Out-and-back fixed-wing mission types, defaults, and stall-speed geometry.
//!
//! Provides [`MissionConfig`], [`MissionPhase`], [`MissionTermination`], and
//! seedable pickup sampling for the fixed-wing RL mission. Fixed-wing only —
//! no landing, taxi, or true hover.

use crate::atmosphere::Atmosphere;
use crate::config::AircraftConfig;
use crate::terrain::Terrain;
use nalgebra::Vector3;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const MISSION_FEATURE_DIM: usize = 16;

/// Wrap an angle to `(-pi, pi]`.
///
/// `rem_euclid(2pi) - pi` would map a straight-ahead bearing of `0` to `-pi`,
/// which reads as "the target is behind" and sends every steering law into a
/// permanent turn-around.
fn wrap_pi(angle: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let wrapped = angle.rem_euclid(two_pi);
    if wrapped > std::f64::consts::PI {
        wrapped - two_pi
    } else {
        wrapped
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MissionPhase {
    #[default]
    Outbound,
    Capture,
    Approach,
    Landing,
    Return,
    Done,
}

/// Unified phase-index encoding — the single source of truth for every
/// phase-index consumer (the mission `phase` feature channel, stream frames,
/// trainer stats, and the learned-gate label table).
///
/// Fixed values:
///
/// | Phase     | Index |
/// |-----------|-------|
/// | Outbound  | 0     |
/// | Capture   | 1     |
/// | Return    | 2     |
/// | Done      | 2     |
/// | Approach  | 3     |
/// | Landing   | 4     |
///
/// The skyhook encoding (`Outbound → Capture → Return`, 0/1/2) is unchanged
/// and `Done` shares `Return`'s index 2, matching the skyhook feature channel
/// and every pre-§7 checkpoint. `Approach`/`Landing` (3/4) are scenario-scoped:
/// only [`MissionKind::Airport`] scenarios activate them, so they cannot
/// collide with the skyhook values in practice.
pub fn mission_phase_index(p: MissionPhase) -> usize {
    match p {
        MissionPhase::Outbound => 0,
        MissionPhase::Capture => 1,
        MissionPhase::Return => 2,
        // Done shares Return's index: the skyhook encoding is unchanged.
        MissionPhase::Done => 2,
        MissionPhase::Approach => 3,
        MissionPhase::Landing => 4,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MissionTermination {
    #[default]
    None,
    GroundImpact,
    OutOfBounds,
    Timeout,
    CapturedAndReturned,
    /// Airport mission completed with touchdown on the runway.
    Landed,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MissionSignals {
    pub progress_outbound: f64,
    pub progress_inbound: f64,
    pub altitude_error: f64,
    pub speed_error: f64,
    /// 0.0 when perfectly aligned; positive when outside the zone or too fast.
    pub capture_alignment: f64,
    pub dwell_fraction: f64,
    pub time_penalty: f64,
    pub energy_penalty: f64,
    pub crash: bool,
    pub captured: bool,
    pub returned: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MissionFeatures {
    pub pickup_distance_norm: f64,
    pub pickup_bearing_sin: f64,
    pub pickup_bearing_cos: f64,
    pub pickup_altitude_error_norm: f64,
    pub home_distance_norm: f64,
    pub home_bearing_sin: f64,
    pub home_bearing_cos: f64,
    pub phase: f64,
    pub speed_margin_norm: f64,
    pub time_remaining_fraction: f64,
    pub capture_dwell_fraction: f64,
    pub horizontal_offset_norm: f64,
    pub vertical_offset_norm: f64,
    /// Rate of change of the *active* bearing error (rad/s, scaled by 1/2).
    ///
    /// The hand-tuned heuristic damps its turn with `bank_damp × bearing_rate`.
    /// Without this channel a feedforward clone cannot reproduce that term: it
    /// is a function of the previous observation, not of the current one, and
    /// a small trajectory divergence otherwise compounds into a spiral. Zero
    /// on reset and on a phase change, matching the heuristic's memory reset.
    pub bearing_rate_norm: f64,
    /// Filtered climb rate (m/s, scaled by 1/2), matching the heuristic's
    /// `climb_rate` low-pass filter. Exposed for the same observability reason.
    pub climb_rate_norm: f64,
    /// Signed airspeed error against the phase-appropriate target, scaled by
    /// that target: `(v − v_target) / v_target`.
    ///
    /// Capture is speed-gated, so a feedforward policy has to know when the
    /// target switches from the fast transit speed to the slow capture speed.
    /// Raw airspeed plus phase is not enough — the switch also depends on the
    /// distance to the pickup. Exposing the error directly makes the speed
    /// control loop learnable from demonstrations.
    pub speed_target_error_norm: f64,
}

impl MissionFeatures {
    pub fn to_array(self) -> [f64; MISSION_FEATURE_DIM] {
        [
            self.pickup_distance_norm,
            self.pickup_bearing_sin,
            self.pickup_bearing_cos,
            self.pickup_altitude_error_norm,
            self.home_distance_norm,
            self.home_bearing_sin,
            self.home_bearing_cos,
            self.phase,
            self.speed_margin_norm,
            self.time_remaining_fraction,
            self.capture_dwell_fraction,
            self.horizontal_offset_norm,
            self.vertical_offset_norm,
            self.bearing_rate_norm,
            self.climb_rate_norm,
            self.speed_target_error_norm,
        ]
    }
}

/// Scenario family, the typed gate for the §7 airport phases.
///
/// [`MissionKind::Skyhook`] is the default and the only kind the published
/// 30-scenario exam uses (`Outbound → Capture → Return`). [`MissionKind::Airport`]
/// scenarios are opt-in (via `rl_agent`'s `--mission-suite airport`) and may
/// activate [`MissionPhase::Approach`] / [`MissionPhase::Landing`]. The field
/// is `#[serde(default)]` on [`MissionScenario`], so pre-§7 scenario JSON
/// without a `kind` key still deserializes as skyhook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissionKind {
    #[default]
    Skyhook,
    Airport,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MissionScenario {
    pub id: String,
    pub pickup_north: f64,
    pub pickup_east: f64,
    pub pickup_altitude: f64,
    #[serde(default)]
    pub initial_phase: MissionPhase,
    #[serde(default)]
    pub initial_north: Option<f64>,
    #[serde(default)]
    pub initial_east: Option<f64>,
    #[serde(default)]
    pub initial_altitude: Option<f64>,
    #[serde(default)]
    pub initial_airspeed: Option<f64>,
    /// Scenario family gate (skyhook vs airport). Defaults to
    /// [`MissionKind::Skyhook`] so existing scenario files load unchanged.
    #[serde(default)]
    pub kind: MissionKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionConfig {
    pub cruise_altitude: f64,
    pub cruise_airspeed: f64,
    pub pickup_radius: f64,
    pub pickup_vertical_tolerance: f64,
    pub capture_speed: Option<f64>,
    pub capture_dwell_steps: usize,
    pub home_radius: f64,
    pub home_vertical_tolerance: f64,
    pub pickup_distance_min: f64,
    pub pickup_distance_max: f64,
    pub pickup_altitude_min: f64,
    pub pickup_altitude_max: f64,
    pub max_steps: usize,
    pub max_range: f64,
    pub min_altitude: f64,
    pub max_altitude: f64,
    pub ground_altitude: f64,
    pub dt: f64,
    // Task 3: Airport runway and touchdown constants
    /// Runway bearing in radians (0 = north-aligned).
    pub runway_bearing_rad: f64,
    /// Runway half-width in meters (perpendicular to bearing).
    pub runway_half_width_m: f64,
    /// Runway half-length in meters (along bearing direction).
    pub runway_half_length_m: f64,
    /// Touchdown maximum AGL (above ground level) in meters.
    pub touchdown_agl_m: f64,
    /// Maximum sink rate (downward vertical speed) for touchdown in m/s.
    pub touchdown_max_sink_ms: f64,
    /// Number of consecutive steps in touchdown zone required for completion.
    pub touchdown_dwell_steps: usize,
    /// Glide slope angle in radians (descent angle during approach).
    pub glide_slope_rad: f64,
}

impl Default for MissionConfig {
    fn default() -> Self {
        Self {
            cruise_altitude: 1000.0,
            cruise_airspeed: 55.0,
            pickup_radius: 40.0,
            pickup_vertical_tolerance: 15.0,
            capture_speed: None,
            capture_dwell_steps: 15,
            home_radius: 100.0,
            home_vertical_tolerance: 20.0,
            pickup_distance_min: 1000.0,
            pickup_distance_max: 2000.0,
            pickup_altitude_min: 800.0,
            pickup_altitude_max: 1200.0,
            max_steps: 4500,
            max_range: 5000.0,
            min_altitude: 100.0,
            max_altitude: 3000.0,
            ground_altitude: 0.0,
            dt: 1.0 / 30.0,
            // Task 3: Airport runway and touchdown constants
            // North-south runway aligned with bearing 0 (north)
            runway_bearing_rad: 0.0,
            // Runway half-width 90m matches airport apron constraint |east| < 90
            runway_half_width_m: 90.0,
            // Runway half-length 650m matches airport apron constraint |north| < 650
            runway_half_length_m: 650.0,
            // Touchdown AGL threshold: 20m is reasonable for approach zone
            touchdown_agl_m: 20.0,
            // Maximum sink rate: 5 m/s downward prevents crash landings
            touchdown_max_sink_ms: 5.0,
            // Dwell steps: 10 steps to confirm stable touchdown
            touchdown_dwell_steps: 10,
            // Glide slope: 3 degrees (standard ILS glide slope)
            glide_slope_rad: 0.0523599, // ~3 degrees in radians
        }
    }
}

impl MissionConfig {
    /// `capture_speed` when set, otherwise `1.15 × stall_speed(aircraft, cruise_altitude)`.
    pub fn resolve_capture_speed(&self, aircraft: &AircraftConfig) -> f64 {
        self.capture_speed
            .unwrap_or_else(|| 1.15 * stall_speed(aircraft, self.cruise_altitude))
    }
}

/// Clean-config stall speed at `altitude`, using `cl0 + cla·alpha_stall_pos`.
pub fn stall_speed(aircraft: &AircraftConfig, altitude: f64) -> f64 {
    let cl_max = (aircraft.cl0 + aircraft.cla * aircraft.alpha_stall_pos).max(0.1);
    let density = Atmosphere::at_altitude(altitude).density;
    (2.0 * aircraft.mass * 9.80665 / (density * aircraft.wing_area * cl_max)).sqrt()
}

/// Uniform pickup sample in polar coordinates. Returns `(north, east, altitude)`.
pub fn sample_pickup(config: &MissionConfig, rng: &mut impl Rng) -> (f64, f64, f64) {
    let bearing = rng.gen::<f64>() * std::f64::consts::TAU;
    let distance = rng.gen_range(config.pickup_distance_min..=config.pickup_distance_max);
    let altitude = rng.gen_range(config.pickup_altitude_min..=config.pickup_altitude_max);
    (distance * bearing.cos(), distance * bearing.sin(), altitude)
}

#[derive(Debug, Clone)]
pub struct MissionReset {
    pub avionics: crate::env::AvionicsObservation,
    pub features: MissionFeatures,
    pub phase: MissionPhase,
}

#[derive(Debug, Clone, Copy)]
pub struct MissionStep {
    pub avionics: crate::env::AvionicsObservation,
    pub features: MissionFeatures,
    pub signals: MissionSignals,
    pub termination: MissionTermination,
    pub terminated: bool,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MissionContext {
    pub phase: MissionPhase,
    pub step: usize,
    pub captured: bool,
    /// Mission pickup north position (m).
    pub pickup_north: f64,
    /// Mission pickup east position (m).
    pub pickup_east: f64,
    /// Mission pickup altitude (m).
    pub pickup_altitude: f64,
    /// Heading-independent home/start north position for this episode (m).
    pub home_north: f64,
    /// Heading-independent home/start east position for this episode (m).
    pub home_east: f64,
}

use crate::env::{AvionicsAction, AvionicsEnvironment, EnvConfig};
use rand::SeedableRng;

pub struct MissionEnvironment {
    inner: AvionicsEnvironment,
    config: MissionConfig,
    scenario: MissionScenario,
    phase: MissionPhase,
    captured: bool,
    /// One-shot guards so the terminal bonuses are paid on the transition
    /// step only, not on every remaining step of the phase.
    capture_bonus_paid: bool,
    return_bonus_paid: bool,
    /// Capture-phase dwell: consecutive steps held inside the pickup zone at
    /// capture speed. Skyhook only.
    dwell_steps: usize,
    /// Airport touchdown dwell: consecutive steps held within the touchdown
    /// conditions (AGL, sink rate, runway footprint) during `Landing`. Kept
    /// separate from `dwell_steps` so a scenario that visits both phases cannot
    /// have the two counters bleed into each other.
    touchdown_dwell: usize,
    step_count: usize,
    capture_attempts: u32,
    previous_pickup_distance: f64,
    previous_home_distance: f64,
    capture_speed: f64,
    v_stall: f64,
    rng: rand::rngs::StdRng,
    last_signals: MissionSignals,
    termination: MissionTermination,
    cached_features: MissionFeatures,
    /// Previous active bearing and the phase it was measured in, used to
    /// derive the observable bearing-rate feature.
    prev_bearing: Option<f64>,
    prev_bearing_phase: Option<MissionPhase>,
    /// Filtered climb rate and the last baro altitude, used to derive the
    /// observable climb-rate feature.
    climb_rate: f64,
    prev_altitude: Option<f64>,
    tension: f64,
    tension_stable_steps: usize,
    /// Episode home (reset position) north coordinate, captured at reset so the
    /// stream can draw a return leg even after the aircraft has moved.
    home_north: f64,
    /// Episode home east coordinate.
    home_east: f64,
    /// Terrain surface used for airport AGL.
    ///
    /// Airport scenarios get [`Terrain::airport_origin()`] (currently a flat
    /// fallback per [`crate::terrain::AIRPORT_TERRAIN_IS_FLAT_FALLBACK`]);
    /// skyhook scenarios keep [`Terrain::flat()`]. Every AGL read in the
    /// airport branches goes through [`Self::agl_ms`], so the phase logic
    /// never touches raw altitude directly.
    terrain: Terrain,
}

impl MissionEnvironment {
    pub fn new(
        config_path: &str,
        config: MissionConfig,
        seed: u64,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_weather(config_path, config, seed, None)
    }

    pub fn new_with_weather(
        config_path: &str,
        config: MissionConfig,
        seed: u64,
        weather_config: Option<crate::weather::WeatherConfig>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let env_config = EnvConfig {
            target_altitude: config.cruise_altitude,
            target_airspeed: config.cruise_airspeed,
            ground_altitude: config.ground_altitude,
            max_steps: config.max_steps,
            dt: config.dt,
            weather_config,
            ..Default::default()
        };
        let avionics = AvionicsEnvironment::with_config(config_path, env_config)?;

        let capture_speed = config.resolve_capture_speed(avionics.aircraft_config());
        let v_stall = stall_speed(avionics.aircraft_config(), config.cruise_altitude);

        let scenario = MissionScenario {
            id: "random".into(),
            pickup_north: 0.0,
            pickup_east: 0.0,
            pickup_altitude: 1000.0,
            initial_phase: MissionPhase::Outbound,
            initial_north: None,
            initial_east: None,
            initial_altitude: None,
            initial_airspeed: None,
            kind: MissionKind::Skyhook,
        };

        Ok(Self {
            inner: avionics,
            config,
            scenario,
            phase: MissionPhase::Outbound,
            captured: false,
            capture_bonus_paid: false,
            return_bonus_paid: false,
            dwell_steps: 0,
            touchdown_dwell: 0,
            step_count: 0,
            capture_attempts: 0,
            previous_pickup_distance: 0.0,
            previous_home_distance: 0.0,
            capture_speed,
            v_stall,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            last_signals: MissionSignals::default(),
            termination: MissionTermination::None,
            cached_features: MissionFeatures::default(),
            prev_bearing: None,
            prev_bearing_phase: None,
            climb_rate: 0.0,
            prev_altitude: None,
            tension: 0.0,
            tension_stable_steps: 0,
            home_north: 0.0,
            home_east: 0.0,
            terrain: Terrain::flat(),
        })
    }

    pub fn reset(&mut self) -> MissionReset {
        let (north, east, altitude) = sample_pickup(&self.config, &mut self.rng);
        let s = MissionScenario {
            id: "random".into(),
            pickup_north: north,
            pickup_east: east,
            pickup_altitude: altitude,
            initial_phase: MissionPhase::Outbound,
            initial_north: Some(0.0),
            initial_east: Some(0.0),
            initial_altitude: Some(self.config.cruise_altitude),
            initial_airspeed: None,
            kind: MissionKind::Skyhook,
        };
        self.reset_with_scenario(&s)
    }

    pub fn reset_with_scenario(&mut self, scenario: &MissionScenario) -> MissionReset {
        let start_north = scenario.initial_north.unwrap_or(0.0);
        let start_east = scenario.initial_east.unwrap_or(0.0);
        let start_alt = scenario
            .initial_altitude
            .unwrap_or(self.config.cruise_altitude);
        let start_speed = scenario
            .initial_airspeed
            .unwrap_or(self.capture_speed)
            .max(1.0);
        self.inner.reset_trimmed(start_alt, start_speed);
        {
            let sm = self.inner.state_mut();
            sm.pos_x = start_north;
            sm.pos_y = start_east;
            sm.pos_z = -start_alt;
            sm.u = start_speed;
            sm.v = 0.0;
            sm.w = 0.0;
        }
        self.scenario = scenario.clone();
        self.home_north = start_north;
        self.home_east = start_east;
        self.phase = scenario.initial_phase;
        self.captured = self.phase == MissionPhase::Return || self.phase == MissionPhase::Done;
        // A scenario that starts in Return already earned its capture bonus
        // before the episode; only pay the return bonus when it completes.
        self.capture_bonus_paid = self.captured;
        self.return_bonus_paid = self.phase == MissionPhase::Done;
        self.dwell_steps = 0;
        self.touchdown_dwell = 0;
        self.step_count = 0;
        self.capture_attempts = 0;
        self.last_signals = MissionSignals::default();
        self.termination = MissionTermination::None;
        {
            let s = self.inner.aircraft_state();
            self.previous_pickup_distance = ((s.pos_x - self.scenario.pickup_north).powi(2)
                + (s.pos_y - self.scenario.pickup_east).powi(2))
            .sqrt();
            self.previous_home_distance = (s.pos_x * s.pos_x + s.pos_y * s.pos_y).sqrt();
        }
        self.tension = 0.0;
        self.tension_stable_steps = 0;
        self.prev_bearing = None;
        self.prev_bearing_phase = None;
        self.climb_rate = 0.0;
        self.prev_altitude = None;
        // Task 4: Wire airport origin terrain for airport scenarios.
        // Skyhook scenarios keep the default flat terrain from construction.
        self.terrain = if scenario.kind == MissionKind::Airport {
            Terrain::airport_origin()
        } else {
            Terrain::flat()
        };
        self.cached_features = self.compute_features();
        MissionReset {
            avionics: self.inner.observation(),
            features: self.cached_features,
            phase: self.phase,
        }
    }

    /// Mission features for the current state.
    ///
    /// The reset observation used to carry a zeroed feature block, which told
    /// the agent it was already sitting on the pickup. The reset and every
    /// step now share this computation, so the features always describe the
    /// state the observation was taken in.
    fn compute_features(&mut self) -> MissionFeatures {
        let s = self.inner.aircraft_state();
        let heading = s.euler_angles().2;
        let pickup_bearing = f64::atan2(
            self.scenario.pickup_east - s.pos_y,
            self.scenario.pickup_north - s.pos_x,
        ) - heading;
        let pickup_bearing = wrap_pi(pickup_bearing);
        let home_bearing = f64::atan2(-s.pos_y, -s.pos_x) - heading;
        let home_bearing = wrap_pi(home_bearing);
        let pickup_distance = ((s.pos_x - self.scenario.pickup_north).powi(2)
            + (s.pos_y - self.scenario.pickup_east).powi(2))
        .sqrt();

        // The two rate channels make the hand-tuned controller's memory
        // observable to a feedforward policy. Both use the same constants as
        // `HeuristicPolicy` (dt from MissionConfig, climb low-pass α=0.05) so
        // behaviour cloning can reproduce its commands exactly.
        let active_bearing = if matches!(self.phase, MissionPhase::Return | MissionPhase::Done) {
            home_bearing
        } else {
            pickup_bearing
        };
        let bearing_rate = if self.prev_bearing_phase != Some(self.phase) {
            self.prev_bearing_phase = Some(self.phase);
            self.prev_bearing = None;
            0.0
        } else {
            self.prev_bearing
                .map(|prev| wrap_pi(active_bearing - prev) / self.config.dt)
                .unwrap_or(0.0)
        };
        self.prev_bearing = Some(active_bearing);

        let baro_altitude = self.inner.observation()[10];
        let climb_rate = match self.prev_altitude {
            Some(prev) => {
                let raw = (baro_altitude - prev) / self.config.dt;
                self.climb_rate += 0.05 * (raw - self.climb_rate);
                self.climb_rate
            }
            None => {
                self.climb_rate = 0.0;
                0.0
            }
        };
        self.prev_altitude = Some(baro_altitude);

        MissionFeatures {
            pickup_distance_norm: pickup_distance / 2500.0,
            pickup_bearing_sin: pickup_bearing.sin(),
            pickup_bearing_cos: pickup_bearing.cos(),
            pickup_altitude_error_norm: (self.scenario.pickup_altitude - s.altitude()) / 500.0,
            home_distance_norm: (s.pos_x * s.pos_x + s.pos_y * s.pos_y).sqrt()
                / self.config.home_radius,
            home_bearing_sin: home_bearing.sin(),
            home_bearing_cos: home_bearing.cos(),
            // Unified encoding via [`mission_phase_index`]: skyhook stays
            // 0/1/2 (Done shares 2); airport-only Approach/Landing carry the
            // scenario-scoped 3/4 instead of collapsing onto 0.
            phase: mission_phase_index(self.phase) as f64,
            speed_margin_norm: (s.airspeed() - self.v_stall) / 10.0,
            time_remaining_fraction: (1.0
                - (self.step_count as f64 / self.config.max_steps.max(1) as f64))
                .clamp(0.0, 1.0),
            capture_dwell_fraction: self.dwell_steps as f64
                / self.config.capture_dwell_steps as f64,
            horizontal_offset_norm: pickup_distance / self.config.pickup_radius.max(1e-6),
            vertical_offset_norm: (s.altitude() - self.scenario.pickup_altitude).abs()
                / self.config.pickup_vertical_tolerance.max(1e-6),
            bearing_rate_norm: (bearing_rate / 2.0).clamp(-5.0, 5.0),
            climb_rate_norm: (climb_rate / 2.0).clamp(-5.0, 5.0),
            speed_target_error_norm: {
                let target = if matches!(self.phase, MissionPhase::Capture)
                    || (self.phase == MissionPhase::Outbound
                        && pickup_distance <= 4.0 * self.config.pickup_radius)
                {
                    self.capture_speed
                } else {
                    self.travel_speed()
                }
                .max(1.0);
                ((s.airspeed() - target) / target).clamp(-5.0, 5.0)
            },
        }
    }

    pub fn step(&mut self, action: AvionicsAction) -> MissionStep {
        let inner_step = self.inner.step(action);
        self.step_count += 1;
        let inner_terminated = inner_step.terminated;
        let inner_truncated = inner_step.truncated;

        // Snapshot plane geometry up front (NED frame) so later code doesn't hold
        // an immutable borrow across the mutable cable-force application below.
        // Also compute home_dist once and reuse it throughout the function.
        let (pickup_distance, pickup_altitude, current_speed, capture_speed, home_dist) = {
            let s = self.inner.aircraft_state();
            (
                ((s.pos_x - self.scenario.pickup_north).powi(2)
                    + (s.pos_y - self.scenario.pickup_east).powi(2))
                .sqrt(),
                self.scenario.pickup_altitude,
                s.airspeed(),
                self.capture_speed,
                (s.pos_x * s.pos_x + s.pos_y * s.pos_y).sqrt(),
            )
        };

        let termination = if inner_terminated
            || self.inner.aircraft_state().altitude() <= self.config.ground_altitude
        {
            self.termination = MissionTermination::GroundImpact;
            MissionTermination::GroundImpact
        } else {
            let s_term = self.inner.aircraft_state();
            if s_term.pos_x.abs() > self.config.max_range
                || s_term.pos_y.abs() > self.config.max_range
            {
                self.termination = MissionTermination::OutOfBounds;
                MissionTermination::OutOfBounds
            } else if inner_truncated {
                self.termination = MissionTermination::Timeout;
                MissionTermination::Timeout
            } else {
                match self.phase {
                    MissionPhase::Outbound => {
                        if self.scenario.kind == MissionKind::Airport {
                            // Airport flow: Outbound → Approach once the aircraft is
                            // established on the runway corridor and slow enough to fly
                            // a descent. No Capture gate: an airport scenario never
                            // latches a payload, so it skips straight to the approach.
                            let s = self.inner.aircraft_state();
                            if self.within_runway_footprint(s) && current_speed < 40.0 {
                                self.phase = MissionPhase::Approach;
                            }
                        } else {
                            // Skyhook flow: Outbound → Capture when in pickup zone
                            if pickup_distance <= self.config.pickup_radius {
                                self.phase = MissionPhase::Capture;
                                self.capture_attempts += 1;
                            }
                        }
                    }
                    MissionPhase::Capture => {
                        // Skyhook only: capture logic with cable tension
                        let within_capture = pickup_distance <= self.config.pickup_radius
                            && current_speed <= capture_speed;
                        if pickup_distance > 2.0 * self.config.pickup_radius {
                            self.phase = MissionPhase::Outbound;
                            self.dwell_steps = 0;
                        } else if within_capture {
                            self.dwell_steps += 1;
                        } else {
                            self.dwell_steps = 0;
                        }
                    }
                    MissionPhase::Approach => {
                        // Airport only: glide-slope descent toward the origin apron.
                        // Hand over to Landing once the aircraft is low, settled and
                        // over the runway — the same predicate Landing gates on.
                        if self.scenario.kind == MissionKind::Airport {
                            let s = self.inner.aircraft_state();
                            if self.touchdown_conditions_met(s) {
                                self.phase = MissionPhase::Landing;
                            }
                        }
                    }
                    MissionPhase::Landing => {
                        if self.scenario.kind == MissionKind::Airport {
                            // Airport touchdown: hold the AGL / sink / footprint
                            // conditions for `touchdown_dwell_steps` consecutive steps,
                            // then the mission is Done + Landed. Any step that breaks a
                            // condition resets the dwell, so a bounce or a drift off the
                            // runway never completes the landing.
                            let s = self.inner.aircraft_state();
                            if self.touchdown_conditions_met(s) {
                                self.touchdown_dwell += 1;
                                if self.touchdown_dwell >= self.config.touchdown_dwell_steps {
                                    self.phase = MissionPhase::Done;
                                    self.termination = MissionTermination::Landed;
                                }
                            } else {
                                self.touchdown_dwell = 0;
                            }
                        } else {
                            // Skyhook: Landing is not part of the skyhook flow, but a
                            // legacy scenario may still name it. Treat it as Return.
                            let s = self.inner.aircraft_state();
                            if home_dist <= self.config.home_radius
                                && (s.altitude() - self.config.cruise_altitude).abs()
                                    <= self.config.home_vertical_tolerance
                            {
                                self.phase = MissionPhase::Return;
                            }
                        }
                    }
                    MissionPhase::Return => {
                        // Skyhook only: return home
                        let s = self.inner.aircraft_state();
                        if home_dist <= self.config.home_radius
                            && (s.altitude() - self.config.cruise_altitude).abs()
                                <= self.config.home_vertical_tolerance
                        {
                            self.phase = MissionPhase::Done;
                            self.termination = MissionTermination::CapturedAndReturned;
                        }
                    }
                    MissionPhase::Done => {}
                }

                self.termination
            }
        };

        // Cable-tension physics, driven by SkyhookConfig fields taken from
        // `m_sweep_mini.toml` [skyhook]: stiffness 1000, damping 65,
        // breakaway 2200 N. Applied as a force when inside the pickup zone
        // during Capture phase; capture fires only once the tension has been
        // stable for the full dwell window. If the tension exceeds the
        // breakaway load the mission terminates with a crash.
        if self.phase == MissionPhase::Capture {
            let skyhook = self.aircraft_config().skyhook.as_ref();
            if let Some(cfg) = skyhook {
                let rest_length = cfg.cable_length_max;
                let stiffness = cfg.cable_stiffness;
                let damping = cfg.cable_damping;
                let breakaway = cfg.tension_breakaway;
                let s = self.inner.aircraft_state();
                let within_zone = pickup_distance <= self.config.pickup_radius;
                let pickup_alt = self.scenario.pickup_altitude;
                if within_zone
                    && (s.altitude() - pickup_alt).abs() <= self.config.pickup_vertical_tolerance
                    && current_speed <= capture_speed
                {
                    let cable_vec = Vector3::new(
                        self.scenario.pickup_north - s.pos_x,
                        self.scenario.pickup_east - s.pos_y,
                        -(pickup_alt - s.altitude()),
                    );
                    let d = cable_vec.norm();
                    if d > 1e-6 && rest_length > 0.0 {
                        let cable_dir = cable_vec / d;
                        let extension = d - rest_length;
                        let vel_along = s.velocity_ned().dot(&cable_dir);
                        let tension = (stiffness * extension - damping * vel_along).max(0.0);
                        self.tension = tension;
                        // Apply the tension as an acceleration over dt into the
                        // body-frame velocity.
                        let tension_force = cable_dir * tension;
                        let force_body = s
                            .rotation_earth_to_body()
                            .inverse()
                            .transform_vector(&tension_force);
                        let dt = self.config.dt;
                        let mass = self.aircraft_config().mass.max(1e-6);
                        self.inner.state_mut().u += force_body.x * dt / mass;
                        self.inner.state_mut().v += force_body.y * dt / mass;
                        self.inner.state_mut().w += force_body.z * dt / mass;
                        if tension > breakaway {
                            self.termination = MissionTermination::GroundImpact;
                        }
                        if tension > 10.0 {
                            self.tension_stable_steps += 1;
                        } else {
                            self.tension_stable_steps = 0;
                        }
                    }
                }
            }
            // Transition to Return requires stable tension AND dwell completion.
            let stable = self.tension_stable_steps >= self.config.capture_dwell_steps
                || (self.tension == 0.0 && self.dwell_steps > 0);
            if self.dwell_steps >= self.config.capture_dwell_steps && stable {
                self.phase = MissionPhase::Return;
                // Latch the capture: `MissionContext.captured` reports it for
                // the rest of the episode (telemetry and gating both rely on
                // this being true after the capture transition).
                self.captured = true;
            }
        } else if self.phase == MissionPhase::Return {
            let s = self.inner.aircraft_state();
            let home_dist = (s.pos_x * s.pos_x + s.pos_y * s.pos_y).sqrt();
            if home_dist <= self.config.home_radius
                && (s.altitude() - self.config.cruise_altitude).abs()
                    <= self.config.home_vertical_tolerance
            {
                self.phase = MissionPhase::Done;
                self.termination = MissionTermination::CapturedAndReturned;
            }
        }

        let s = self.inner.aircraft_state();
        let home_distance = (s.pos_x * s.pos_x + s.pos_y * s.pos_y).sqrt();
        let airspeed = s.airspeed();
        let altitude = s.altitude();

        // Outbound shaping applies only while the pickup is still the goal.
        // Paying it during Return would subtract a metre for every metre flown
        // away from the pickup — i.e. punish the entire home leg.
        let travelling_to_pickup =
            matches!(self.phase, MissionPhase::Outbound | MissionPhase::Capture);
        let progress_outbound = if travelling_to_pickup {
            self.previous_pickup_distance.max(0.0) - pickup_distance.max(0.0)
        } else {
            0.0
        };

        // Return is the mirror image: decreasing home distance is progress.
        let heading_home = matches!(self.phase, MissionPhase::Return | MissionPhase::Done);
        let progress_inbound = if heading_home {
            self.previous_home_distance.max(0.0) - home_distance.max(0.0)
        } else {
            0.0
        };

        // The altitude setpoint follows the active gate: line up with the
        // pickup on the way out, with the home gate on the way back.
        let target_altitude = if heading_home {
            self.config.cruise_altitude
        } else {
            pickup_altitude
        };
        let altitude_error = (target_altitude - altitude).abs() / 500.0;

        // Capture is speed-sensitive; transit legs only punish being too slow
        // (faster is never penalised, so the agent can outrun the exam clock).
        // Close to the pickup on Outbound the target ramps to capture speed.
        let travel_speed = self.travel_speed().max(1.0);
        let (target_speed, two_sided) = if self.phase == MissionPhase::Capture
            || (self.phase == MissionPhase::Outbound
                && pickup_distance <= 4.0 * self.config.pickup_radius)
        {
            (capture_speed, true)
        } else {
            (travel_speed, false)
        };
        let speed_error = if two_sided {
            (airspeed - target_speed).abs() / target_speed.max(1.0)
        } else {
            (target_speed - airspeed).max(0.0) / target_speed
        };

        let dwell_fraction = (self.dwell_steps as f64
            / self.config.capture_dwell_steps.max(1) as f64)
            .clamp(0.0, 1.0);
        let misalignment = if pickup_distance > self.config.pickup_radius {
            0.0
        } else {
            ((pickup_distance - self.config.pickup_radius).max(0.0) / self.config.pickup_radius)
                + ((airspeed - capture_speed).max(0.0) / capture_speed)
        };
        let dwell_penalty = if self.phase == MissionPhase::Capture {
            1.0 - dwell_fraction
        } else {
            0.0
        };

        // Terminal bonuses fire on the transition step only. `captured` stays
        // latched in MissionContext for telemetry and gating.
        let captured_event = self.captured && !self.capture_bonus_paid;
        let returned_event = self.phase == MissionPhase::Done && !self.return_bonus_paid;
        self.capture_bonus_paid |= captured_event;
        self.return_bonus_paid |= returned_event;

        let signals = MissionSignals {
            progress_outbound,
            progress_inbound,
            altitude_error,
            speed_error,
            capture_alignment: misalignment + dwell_penalty,
            dwell_fraction,
            time_penalty: 1.0,
            energy_penalty: action.throttle.clamp(0.0, 1.0),
            crash: matches!(
                termination,
                MissionTermination::GroundImpact | MissionTermination::OutOfBounds
            ),
            captured: captured_event,
            returned: returned_event,
        };

        let features = self.compute_features();
        self.previous_pickup_distance = pickup_distance;
        self.previous_home_distance = home_distance;
        self.cached_features = features;
        self.last_signals = signals;
        MissionStep {
            avionics: self.inner.observation(),
            features,
            signals,
            termination,
            // Both mission completions end the episode: the skyhook
            // payload return and the airport runway touchdown.
            terminated: matches!(
                termination,
                MissionTermination::GroundImpact
                    | MissionTermination::OutOfBounds
                    | MissionTermination::CapturedAndReturned
                    | MissionTermination::Landed
            ),
            truncated: termination == MissionTermination::Timeout,
        }
    }

    pub fn phase(&self) -> MissionPhase {
        self.phase
    }
    pub fn capture_attempts(&self) -> u32 {
        self.capture_attempts
    }
    pub fn capture_speed(&self) -> f64 {
        self.capture_speed
    }

    /// Practical fast-transit airspeed used for outbound/return shaping.
    ///
    /// The config's nominal `cruise_airspeed` (55 m/s) is a design target,
    /// not something this airframe's controller sustains in the exam. Using a
    /// multiple of the physically derived capture speed keeps the shaping
    /// achievable while still giving the agent room to fly faster than the
    /// heuristic's 18 m/s cruise and finish the 1.5/2 km legs in time.
    fn travel_speed(&self) -> f64 {
        2.5 * self.capture_speed
    }

    /// Height above the ground surface (metres) at the aircraft's current
    /// position.
    ///
    /// This is the **single** AGL seam for the airport branches: `Approach`
    /// and `Landing` both call it, so they can never disagree about what "AGL"
    /// means. The surface height comes from [`Self::terrain`], which is
    /// [`Terrain::airport_origin()`] for airport scenarios and [`Terrain::flat()`]
    /// for skyhook. With the flat fallback (current default), this equals
    /// `altitude - ground_altitude` when `ground_altitude` is 0; with a
    /// non-zero `ground_altitude` or a real terrain grid, the terrain surface
    /// takes precedence over the config constant.
    fn agl_ms(&self, s: &crate::state::AircraftState) -> f64 {
        self.terrain
            .altitude_above_ground(s.pos_x, s.pos_y, s.altitude())
    }

    /// Is the aircraft inside the runway footprint — the rectangle swept by
    /// `runway_half_length_m` along `runway_bearing_rad` and
    /// `runway_half_width_m` across it, centred on the origin apron?
    ///
    /// Projects the NED position onto the runway axis (`along`) and its
    /// perpendicular (`cross`). Shared by the `Outbound` gate and both the
    /// `Approach` and `Landing` touchdown checks so all three agree.
    fn within_runway_footprint(&self, s: &crate::state::AircraftState) -> bool {
        let bearing = self.config.runway_bearing_rad;
        // Unit vector along the runway (north, east) and its perpendicular.
        let (along_dir_n, along_dir_e) = (bearing.cos(), bearing.sin());
        let along = s.pos_x * along_dir_n + s.pos_y * along_dir_e;
        let cross = (-s.pos_x * along_dir_e + s.pos_y * along_dir_n).abs();
        cross <= self.config.runway_half_width_m && along.abs() <= self.config.runway_half_length_m
    }

    /// Downward vertical speed (m/s, positive = descending) in the NED frame.
    ///
    /// `AircraftState::velocity_ned` rotates the body velocity by the current
    /// attitude, so this is the true earth-frame sink rate rather than the
    /// body `w` component alone.
    fn sink_rate_ms(&self, s: &crate::state::AircraftState) -> f64 {
        s.velocity_ned().z
    }

    /// Do the three touchdown conditions hold: AGL at or below the threshold,
    /// sink rate at or below the limit, and inside the runway footprint?
    ///
    /// `Approach` uses this to decide when to enter `Landing`; `Landing` uses
    /// it to decide whether the dwell counter advances. Sharing the predicate
    /// is what keeps the two phases consistent.
    fn touchdown_conditions_met(&self, s: &crate::state::AircraftState) -> bool {
        self.agl_ms(s) <= self.config.touchdown_agl_m
            && self.sink_rate_ms(s).abs() <= self.config.touchdown_max_sink_ms
            && self.within_runway_footprint(s)
    }

    pub fn aircraft_config(&self) -> &AircraftConfig {
        self.inner.aircraft_config()
    }
    pub fn mission_config(&self) -> &MissionConfig {
        &self.config
    }
    pub fn scenario(&self) -> &MissionScenario {
        &self.scenario
    }
    pub fn pickup(&self) -> (f64, f64, f64) {
        let s = self.inner.aircraft_state();
        (s.pos_x, s.pos_y, s.pos_z)
    }
    pub fn signals(&self) -> MissionSignals {
        self.last_signals
    }
    pub fn termination(&self) -> MissionTermination {
        self.termination
    }
    pub fn context(&self) -> MissionContext {
        MissionContext {
            phase: self.phase,
            step: self.step_count,
            captured: self.captured,
            pickup_north: self.scenario.pickup_north,
            pickup_east: self.scenario.pickup_east,
            pickup_altitude: self.scenario.pickup_altitude,
            home_north: self.home_north,
            home_east: self.home_east,
        }
    }
    pub fn features(&self) -> MissionFeatures {
        self.cached_features
    }
    pub fn step_count(&self) -> usize {
        self.step_count
    }
    pub fn state(&self) -> &crate::state::AircraftState {
        self.inner.aircraft_state()
    }
    pub fn state_mut(&mut self) -> &mut crate::state::AircraftState {
        self.inner.state_mut()
    }
    /// Terrain surface used for airport AGL queries.
    pub fn terrain(&self) -> &Terrain {
        &self.terrain
    }
    /// Ground-truth flight frame for the current step.
    ///
    /// Delegates to the inner avionics environment so mission runs stream the
    /// same true-state telemetry (position, attitude, G-load, AGL) as ordinary
    /// avionics runs. Mission-specific geometry rides on
    /// [`Self::context`] instead.
    pub fn frame(&self) -> crate::frame::FlightFrame {
        self.inner.frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn mini() -> AircraftConfig {
        let path = if std::path::Path::new("../m_sweep_mini.toml").exists() {
            "../m_sweep_mini.toml"
        } else {
            "m_sweep_mini.toml"
        };
        AircraftConfig::from_file(path).expect("m_sweep_mini.toml should load")
    }

    #[test]
    fn wrap_pi_keeps_a_straight_ahead_bearing_at_zero() {
        // A target exactly ahead must report a bearing of 0, not +/-pi, or
        // every steering law reads it as "behind".
        let pi = std::f64::consts::PI;
        assert!(wrap_pi(0.0).abs() < 1e-12, "wrap_pi(0) = {}", wrap_pi(0.0));
        assert!((wrap_pi(pi) - pi).abs() < 1e-12);
        assert!((wrap_pi(-pi) - pi).abs() < 1e-12);
        assert!((wrap_pi(3.0 * pi) - pi).abs() < 1e-12);
        assert!((wrap_pi(2.5 * pi) - 0.5 * pi).abs() < 1e-12);
        assert!((wrap_pi(-0.25 * pi) + 0.25 * pi).abs() < 1e-12);
    }

    #[test]
    fn mission_config_defaults_are_sane() {
        let c = MissionConfig::default();
        assert_eq!(c.cruise_altitude, 1000.0);
        assert_eq!(c.cruise_airspeed, 55.0);
        assert_eq!(c.pickup_radius, 40.0);
        assert_eq!(c.capture_dwell_steps, 15);
        assert_eq!(c.max_steps, 4500);
        assert_eq!(c.dt, 1.0 / 30.0);
        assert!(c.pickup_distance_min < c.pickup_distance_max);
        assert!(c.pickup_altitude_min < c.pickup_altitude_max);
        assert!(c.min_altitude < c.max_altitude);
    }

    #[test]
    fn stall_speed_matches_m_sweep_expectation() {
        let v = stall_speed(&mini(), 1000.0);
        assert!((9.0..=11.0).contains(&v), "stall speed was {v}");
    }

    #[test]
    fn capture_speed_defaults_to_stall_margin() {
        let c = MissionConfig::default();
        let v = c.resolve_capture_speed(&mini());
        assert!((v - 1.15 * stall_speed(&mini(), c.cruise_altitude)).abs() < 1e-9);
    }

    #[test]
    fn explicit_capture_speed_overrides_stall() {
        let c = MissionConfig {
            capture_speed: Some(13.0),
            ..Default::default()
        };
        assert_eq!(c.resolve_capture_speed(&mini()), 13.0);
    }

    #[test]
    fn seeded_pickup_is_reproducible_and_in_range() {
        let c = MissionConfig::default();
        let mut a = StdRng::seed_from_u64(7);
        let mut b = StdRng::seed_from_u64(7);
        let mut different = StdRng::seed_from_u64(8);
        let pa = sample_pickup(&c, &mut a);
        let pb = sample_pickup(&c, &mut b);
        let pc = sample_pickup(&c, &mut different);
        assert_eq!(pa, pb);
        assert_ne!(pa, pc);
        let dist = (pa.0 * pa.0 + pa.1 * pa.1).sqrt();
        assert!((c.pickup_distance_min..=c.pickup_distance_max).contains(&dist));
        assert!((c.pickup_altitude_min..=c.pickup_altitude_max).contains(&pa.2));
    }

    fn mission_env() -> MissionEnvironment {
        MissionEnvironment::new(
            if std::path::Path::new("../m_sweep_mini.toml").exists() {
                "../m_sweep_mini.toml"
            } else {
                "m_sweep_mini.toml"
            },
            MissionConfig::default(),
            7,
        )
        .expect("mission env")
    }

    fn scenario_at_pickup(phase: MissionPhase, speed: f64) -> MissionScenario {
        MissionScenario {
            id: "test".into(),
            pickup_north: 0.0,
            pickup_east: 0.0,
            pickup_altitude: 1000.0,
            initial_phase: phase,
            initial_north: Some(0.0),
            initial_east: Some(0.0),
            initial_altitude: Some(1000.0),
            initial_airspeed: Some(speed),
            kind: MissionKind::Skyhook,
        }
    }

    /// An airport scenario whose gate is the origin apron, starting the
    /// episode in the given phase over the runway.
    fn airport_scenario(
        phase: MissionPhase,
        north: f64,
        altitude: f64,
        speed: f64,
    ) -> MissionScenario {
        MissionScenario {
            id: "airport_test".into(),
            pickup_north: 0.0,
            pickup_east: 0.0,
            pickup_altitude: 0.0,
            initial_phase: phase,
            initial_north: Some(north),
            initial_east: Some(0.0),
            initial_altitude: Some(altitude),
            initial_airspeed: Some(speed),
            kind: MissionKind::Airport,
        }
    }

    /// Force the aircraft into an exact kinematic state: wings level, at a NED
    /// position, with a specified body-frame vertical rate.
    ///
    /// The quaternion matters. `AircraftState::velocity_ned` rotates the body
    /// velocity by the current attitude, so `w` only becomes a NED sink rate
    /// when the aircraft is wings-level (`q = identity`). Setting `w` against a
    /// trimmed pitch attitude would report a different vertical speed and make
    /// the touchdown checks read a value the test never asked for.
    fn pin_state(
        env: &mut MissionEnvironment,
        north: f64,
        east: f64,
        altitude_m: f64,
        forward_ms: f64,
        sink_ms: f64,
    ) {
        let sm = env.state_mut();
        sm.pos_x = north;
        sm.pos_y = east;
        sm.pos_z = -altitude_m; // NED: altitude is -pos_z
        sm.u = forward_ms;
        sm.v = 0.0;
        sm.w = sink_ms; // body-down; equals NED down when level
        sm.q0 = 1.0; // wings level, nose level
        sm.q1 = 0.0;
        sm.q2 = 0.0;
        sm.q3 = 0.0;
        sm.p = 0.0;
        sm.q = 0.0;
        sm.r = 0.0;
    }

    /// Step once while re-pinning the state, so the RK4 integrator's drift
    /// during the physics step cannot move the aircraft out from under the
    /// touchdown conditions the test is pinning.
    fn pinned_step(
        env: &mut MissionEnvironment,
        north: f64,
        east: f64,
        altitude_m: f64,
        forward_ms: f64,
        sink_ms: f64,
    ) -> MissionStep {
        pin_state(env, north, east, altitude_m, forward_ms, sink_ms);
        env.step(AvionicsAction::level_cruise(0.0))
    }

    #[test]
    fn reset_reproduces_seed_geometry() {
        let mut a = mission_env();
        let mut b = mission_env();
        let ra = a.reset();
        let _rb = b.reset();
        assert_eq!(ra.phase, MissionPhase::Outbound);
        assert_eq!(a.scenario().pickup_north, b.scenario().pickup_north);
        assert_eq!(a.scenario().pickup_east, b.scenario().pickup_east);
        assert!(ra.features.pickup_distance_norm.is_finite());
    }

    #[test]
    fn rate_features_are_observable_and_finite() {
        let mut env = mission_env();
        let r = env.reset();
        assert_eq!(MISSION_FEATURE_DIM, 16);
        assert_eq!(r.features.bearing_rate_norm, 0.0);
        assert_eq!(r.features.climb_rate_norm, 0.0);
        assert!(r.features.speed_target_error_norm.is_finite());
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert!(out.features.bearing_rate_norm.is_finite());
        assert!(out.features.climb_rate_norm.is_finite());
        assert!(out.features.speed_target_error_norm.is_finite());
    }

    #[test]
    fn context_reports_pickup_and_home_geometry() {
        let mut env = mission_env();
        let s = MissionScenario {
            id: "geometry".into(),
            pickup_north: 1200.0,
            pickup_east: -800.0,
            pickup_altitude: 1400.0,
            initial_phase: MissionPhase::Outbound,
            initial_north: Some(300.0),
            initial_east: Some(-200.0),
            initial_altitude: Some(1000.0),
            initial_airspeed: Some(60.0),
            kind: MissionKind::Skyhook,
        };
        env.reset_with_scenario(&s);

        let ctx = env.context();
        assert_eq!(ctx.pickup_north, 1200.0);
        assert_eq!(ctx.pickup_east, -800.0);
        assert_eq!(ctx.pickup_altitude, 1400.0);
        assert_eq!(ctx.home_north, 300.0);
        assert_eq!(ctx.home_east, -200.0);
    }

    #[test]
    fn reset_with_scenario_pins_geometry() {
        let mut env = mission_env();
        let s = scenario_at_pickup(MissionPhase::Capture, 12.0);
        let r = env.reset_with_scenario(&s);
        assert_eq!(r.phase, MissionPhase::Capture);
        assert_eq!(env.scenario().pickup_north, 0.0);
        assert_eq!(
            env.capture_speed(),
            1.15 * stall_speed(env.aircraft_config(), 1000.0)
        );
    }

    #[test]
    fn entering_the_pickup_zone_switches_to_capture() {
        let mut env = mission_env();
        env.reset_with_scenario(&scenario_at_pickup(MissionPhase::Outbound, 55.0));
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert_eq!(env.phase(), MissionPhase::Capture);
        assert_eq!(env.capture_attempts(), 1);
        assert!(!out.signals.captured);
    }

    #[test]
    fn capture_requires_the_full_dwell() {
        let mut env = mission_env();
        let cfg = MissionConfig::default();
        let start = env.capture_speed() - 0.5;
        env.reset_with_scenario(&scenario_at_pickup(MissionPhase::Capture, start));
        for _ in 0..cfg.capture_dwell_steps - 1 {
            let out = env.step(AvionicsAction::level_cruise(0.0));
            assert!(!out.signals.captured);
        }
        let out = env.step(AvionicsAction::level_cruise(0.0));
        assert!(out.signals.captured);
        assert_eq!(out.signals.dwell_fraction, 1.0);
        assert_eq!(env.phase(), MissionPhase::Return);
        assert!(
            env.context().captured,
            "capture must latch in the mission context"
        );
    }

    #[test]
    fn captured_aircraft_returns_home_and_finishes() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Capture, 11.0);
        s.initial_phase = MissionPhase::Return;
        s.initial_north = Some(0.0);
        s.initial_east = Some(0.0);
        env.reset_with_scenario(&s);
        // Force the captured latch for the return leg; reset_with_scenario does it.
        let out = env.step(AvionicsAction::level_cruise(0.0));
        assert_eq!(env.phase(), MissionPhase::Done);
        assert_eq!(out.termination, MissionTermination::CapturedAndReturned);
        assert!(out.terminated);
        assert!(!out.truncated);
        assert!(out.signals.returned);
    }

    #[test]
    fn ground_impact_terminates() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Outbound, 55.0);
        s.initial_altitude = Some(0.0);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.0));
        assert_eq!(out.termination, MissionTermination::GroundImpact);
        assert!(out.terminated);
        assert!(out.signals.crash);
    }

    #[test]
    fn out_of_bounds_terminates() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Outbound, 55.0);
        s.initial_north = Some(6000.0);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert_eq!(out.termination, MissionTermination::OutOfBounds);
        assert!(out.signals.crash);
    }

    #[test]
    fn zero_budget_times_out_without_panicking() {
        let mut env = MissionEnvironment::new(
            if std::path::Path::new("../m_sweep_mini.toml").exists() {
                "../m_sweep_mini.toml"
            } else {
                "m_sweep_mini.toml"
            },
            MissionConfig {
                max_steps: 1,
                ..Default::default()
            },
            7,
        )
        .expect("mission env");
        env.reset();
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert_eq!(out.termination, MissionTermination::Timeout);
        assert!(out.truncated);
        assert!(!out.terminated);
    }

    #[test]
    fn on_target_features_stay_finite_at_zero_airspeed() {
        let mut env = mission_env();
        env.reset_with_scenario(&scenario_at_pickup(MissionPhase::Capture, 12.0));
        {
            // Zero body velocity makes both bearing and airspeed degenerate.
            let s = env.state_mut();
            s.u = 0.0;
            s.v = 0.0;
            s.w = 0.0;
        }
        let features = env.features();
        for v in features.to_array() {
            assert!(v.is_finite(), "non-finite feature: {v}");
        }
        assert_eq!(features.pickup_distance_norm, 0.0);
    }

    // ---- Reward-semantics regression tests (mission-ppo Phase 1) ----

    #[test]
    fn capture_bonus_is_paid_once() {
        let mut env = mission_env();
        let cfg = MissionConfig::default();
        let start = env.capture_speed() - 0.5;
        env.reset_with_scenario(&scenario_at_pickup(MissionPhase::Capture, start));
        let mut capture_events = 0;
        for _ in 0..cfg.capture_dwell_steps + 3 {
            let out = env.step(AvionicsAction::level_cruise(0.0));
            if out.signals.captured {
                capture_events += 1;
            }
        }
        assert_eq!(
            capture_events, 1,
            "capture bonus must fire exactly once, not once per Return step"
        );
        assert!(
            env.context().captured,
            "capture must still latch in context"
        );
    }

    #[test]
    fn return_bonus_is_paid_once() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Return, 20.0);
        s.initial_north = Some(0.0);
        s.initial_east = Some(0.0);
        env.reset_with_scenario(&s);
        let mut return_events = 0;
        for _ in 0..3 {
            let out = env.step(AvionicsAction::level_cruise(0.0));
            if out.signals.returned {
                return_events += 1;
            }
        }
        assert_eq!(return_events, 1, "return bonus must fire exactly once");
    }

    #[test]
    fn inbound_progress_rewards_homeward_flight() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Return, 20.0);
        s.initial_north = Some(-800.0);
        s.initial_east = Some(0.0);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert!(
            out.signals.progress_inbound > 0.0,
            "flying home must produce positive inbound progress, got {}",
            out.signals.progress_inbound
        );
    }

    #[test]
    fn outbound_progress_is_zero_during_return() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Return, 20.0);
        s.initial_north = Some(-800.0);
        s.initial_east = Some(0.0);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert_eq!(
            out.signals.progress_outbound, 0.0,
            "outbound shaping must not punish the return leg"
        );
    }

    #[test]
    fn return_altitude_error_targets_cruise_altitude() {
        let mut env = mission_env();
        let cfg = MissionConfig::default();
        let mut s = scenario_at_pickup(MissionPhase::Return, 20.0);
        s.pickup_altitude = 1200.0;
        s.initial_north = Some(-800.0);
        s.initial_east = Some(0.0);
        s.initial_altitude = Some(cfg.cruise_altitude);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert!(
            out.signals.altitude_error < 0.05,
            "return altitude error {} should target cruise altitude, not pickup altitude",
            out.signals.altitude_error
        );
    }

    #[test]
    fn outbound_altitude_error_still_targets_pickup_altitude() {
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Outbound, 20.0);
        s.pickup_altitude = 1200.0;
        s.initial_north = Some(-800.0);
        s.initial_east = Some(0.0);
        env.reset_with_scenario(&s);
        let out = env.step(AvionicsAction::level_cruise(0.5));
        assert!(
            out.signals.altitude_error > 0.3,
            "outbound should still align with pickup altitude, got {}",
            out.signals.altitude_error
        );
    }

    #[test]
    fn capture_alignment_improves_with_dwell_progress() {
        let mut env = mission_env();
        let start = env.capture_speed() - 0.5;
        env.reset_with_scenario(&scenario_at_pickup(MissionPhase::Capture, start));
        let a = env
            .step(AvionicsAction::level_cruise(0.0))
            .signals
            .capture_alignment;
        let b = env
            .step(AvionicsAction::level_cruise(0.0))
            .signals
            .capture_alignment;
        assert!(
            b < a,
            "capture alignment should improve as dwell accrues: {a} -> {b}"
        );
    }

    // ---- Typed scenario kind (v0.5.0 §7 airport opt-in) ----

    #[test]
    fn airport_scenario_kind_is_opt_in() {
        // The default scenario kind is skyhook: the published exam and every
        // pre-§7 scenario file stay skyhook without carrying an explicit
        // `kind` field.
        assert_eq!(MissionScenario::default().kind, MissionKind::Skyhook);

        // Legacy JSON without a `kind` field still deserializes unchanged.
        let legacy =
            r#"{"id":"exam_000","pickup_north":1000.0,"pickup_east":0.0,"pickup_altitude":800.0}"#;
        let s: MissionScenario =
            serde_json::from_str(legacy).expect("legacy scenario JSON must deserialize");
        assert_eq!(s.kind, MissionKind::Skyhook);

        // An airport scenario round-trips through serde JSON as "airport".
        let airport = MissionScenario {
            kind: MissionKind::Airport,
            ..MissionScenario::default()
        };
        let json = serde_json::to_string(&airport).expect("serialize airport scenario");
        assert!(
            json.contains("\"kind\":\"airport\""),
            "unexpected JSON: {json}"
        );
        let back: MissionScenario = serde_json::from_str(&json).expect("round-trip");
        assert_eq!(back.kind, MissionKind::Airport);
    }

    #[test]
    fn mission_phase_index_pins_the_unified_encoding() {
        // Skyhook encoding unchanged: Done shares Return's index 2, so
        // pre-§7 scenarios and checkpoints behave identically.
        assert_eq!(mission_phase_index(MissionPhase::Outbound), 0);
        assert_eq!(mission_phase_index(MissionPhase::Capture), 1);
        assert_eq!(mission_phase_index(MissionPhase::Return), 2);
        assert_eq!(mission_phase_index(MissionPhase::Done), 2);
        // Airport-only phases: scenario-scoped indices, no collision with
        // the skyhook values 0/1/2.
        assert_eq!(mission_phase_index(MissionPhase::Approach), 3);
        assert_eq!(mission_phase_index(MissionPhase::Landing), 4);
    }

    // ---- Task 3: Airport flow and touchdown semantics ----

    #[test]
    fn airport_flow_skips_capture_and_return() {
        // Drives a real airport episode Outbound → Approach → Landing → Done
        // and asserts the aircraft never visits Capture or Return.
        //
        // Mutation-sensitive: deleting the airport `Outbound` branch (the
        // within_runway_footprint + speed gate) leaves the episode stuck in
        // Outbound forever and this test fails on the first assertion.
        let mut env = mission_env();
        let cfg = MissionConfig::default();

        // Start on the runway centreline, slow enough to be gate-eligible.
        env.reset_with_scenario(&airport_scenario(MissionPhase::Outbound, 300.0, 60.0, 30.0));
        assert_eq!(env.phase(), MissionPhase::Outbound);

        let mut visited = Vec::new();
        let mut saw_approach = false;
        let mut saw_landing = false;
        let mut completed = None;

        for _ in 0..500 {
            visited.push(env.phase());

            // Once in Approach/Landing, hold the touchdown conditions so the
            // dwell can accrue; while in Outbound, sit in the corridor.
            let sink = match env.phase() {
                MissionPhase::Outbound => 0.0,
                _ => 0.0,
            };
            let alt = match env.phase() {
                // High enough that Approach does not instantly become Landing.
                MissionPhase::Outbound => 60.0,
                _ => 15.0,
            };
            let out = pinned_step(&mut env, 300.0, 0.0, alt, 30.0, sink);

            match env.phase() {
                MissionPhase::Approach => saw_approach = true,
                MissionPhase::Landing => saw_landing = true,
                MissionPhase::Done => {
                    completed = Some(out.termination);
                    break;
                }
                other => {
                    // Any other phase after the first step is a flow violation.
                    panic!("airport episode entered unexpected phase {other:?}");
                }
            }
        }

        assert!(
            saw_approach,
            "airport episode never reached Approach; visited {visited:?}"
        );
        assert!(saw_landing, "airport episode never reached Landing");
        assert!(
            !visited.contains(&MissionPhase::Capture),
            "airport flow must skip Capture, visited {visited:?}"
        );
        assert!(
            !visited.contains(&MissionPhase::Return),
            "airport flow must skip Return, visited {visited:?}"
        );
        assert_eq!(
            completed,
            Some(MissionTermination::Landed),
            "airport touchdown must terminate as Landed"
        );
        // Sanity: the episode had to pass through more than one phase.
        assert!(cfg.touchdown_dwell_steps >= 1);
    }

    #[test]
    fn touchdown_rejects_high_sink_rate() {
        // Within the footprint at a valid AGL, but sinking faster than
        // `touchdown_max_sink_ms`: the dwell must never accrue and the episode
        // must never complete.
        //
        // Mutation-sensitive: dropping `sink_rate.abs() <= touchdown_max_sink_ms`
        // from the touchdown predicate makes this complete with Landed.
        let mut env = mission_env();
        let cfg = MissionConfig::default();

        env.reset_with_scenario(&airport_scenario(MissionPhase::Landing, 0.0, 15.0, 18.0));

        // AGL 15 m ≤ touchdown_agl_m (20), on the centreline, but sinking at
        // 8 m/s — well over the 5 m/s limit.
        let hot_sink = cfg.touchdown_max_sink_ms + 3.0;
        assert!(hot_sink > cfg.touchdown_max_sink_ms);

        for i in 0..(cfg.touchdown_dwell_steps * 3) {
            let out = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, hot_sink);
            assert_ne!(
                out.termination,
                MissionTermination::Landed,
                "high sink rate must not complete the landing (step {i})"
            );
            assert_eq!(
                env.phase(),
                MissionPhase::Landing,
                "high sink rate must hold the aircraft in Landing (step {i})"
            );
        }
    }

    #[test]
    fn touchdown_rejects_outside_runway_footprint() {
        // Correct AGL and sink rate, but laterally off the runway: the dwell
        // must never accrue.
        //
        // Mutation-sensitive: dropping `within_runway_footprint` from the
        // touchdown predicate makes this complete with Landed.
        let mut env = mission_env();
        let cfg = MissionConfig::default();

        env.reset_with_scenario(&airport_scenario(MissionPhase::Landing, 400.0, 15.0, 18.0));

        // 400 m north is inside the 650 m half-length but 150 m east is well
        // outside the 90 m half-width — laterally off the runway.
        let off_runway_east = cfg.runway_half_width_m + 60.0;

        for i in 0..(cfg.touchdown_dwell_steps * 3) {
            let out = pinned_step(&mut env, 0.0, off_runway_east, 15.0, 18.0, 0.0);
            assert_ne!(
                out.termination,
                MissionTermination::Landed,
                "outside the runway footprint must not complete the landing (step {i})"
            );
            assert_eq!(
                env.phase(),
                MissionPhase::Landing,
                "outside the runway footprint must hold the aircraft in Landing (step {i})"
            );
        }
    }

    #[test]
    fn touchdown_requires_dwell() {
        // Satisfies AGL/sink/footprint: not done at dwell_steps - 1, done +
        // Landed at exactly dwell_steps.
        //
        // Mutation-sensitive: removing the dwell threshold (completing on the
        // first valid step) fails the pre-threshold assertion.
        let mut env = mission_env();
        let cfg = MissionConfig::default();

        env.reset_with_scenario(&airport_scenario(MissionPhase::Landing, 0.0, 15.0, 18.0));

        // Valid touchdown: AGL 15 ≤ 20, sink 0 ≤ 5, on the centreline.
        for i in 0..cfg.touchdown_dwell_steps - 1 {
            let _ = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, 0.0);
            assert_eq!(
                env.phase(),
                MissionPhase::Landing,
                "should still be Landing at step {i}"
            );
        }

        // The dwell_steps-th consecutive valid step completes the landing.
        let out = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, 0.0);
        assert_eq!(env.phase(), MissionPhase::Done);
        assert_eq!(out.termination, MissionTermination::Landed);
        assert!(out.terminated, "Landed must end the episode");
    }

    #[test]
    fn touchdown_dwell_resets_when_conditions_break() {
        // A bounce that breaks the AGL condition mid-dwell must restart the
        // count rather than cash in the steps already banked.
        let mut env = mission_env();
        let cfg = MissionConfig::default();

        env.reset_with_scenario(&airport_scenario(MissionPhase::Landing, 0.0, 15.0, 18.0));

        // Bank most of the dwell, then break the AGL condition.
        for _ in 0..cfg.touchdown_dwell_steps - 2 {
            let _ = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, 0.0);
        }
        // Climb back above the touchdown AGL threshold.
        let high = cfg.touchdown_agl_m + 50.0;
        let _ = pinned_step(&mut env, 0.0, 0.0, high, 18.0, 0.0);
        assert_eq!(
            env.phase(),
            MissionPhase::Landing,
            "go-around must not complete"
        );

        // Back to a valid state: the count restarts from zero, so the episode
        // cannot finish on the strength of the pre-bounce steps.
        for _ in 0..cfg.touchdown_dwell_steps - 1 {
            let _ = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, 0.0);
        }
        assert_eq!(env.phase(), MissionPhase::Landing);
        let out = pinned_step(&mut env, 0.0, 0.0, 15.0, 18.0, 0.0);
        assert_eq!(env.phase(), MissionPhase::Done);
        assert_eq!(out.termination, MissionTermination::Landed);
    }

    #[test]
    fn skyhook_flow_unchanged() {
        // The airport refactor must not leak airport semantics into the
        // skyhook path. Two things are pinned here:
        //
        //  1. A skyhook episode inside the runway footprint still uses the
        //     pickup-radius gate, so it goes Outbound → Capture and never
        //     Approach/Landing. (Full Capture → Return → Done progression is
        //     already covered by `capture_requires_the_full_dwell` and
        //     `captured_aircraft_returns_home_and_finishes`.)
        //  2. The same geometry under `MissionKind::Airport` goes to Approach
        //     instead — the kind gate, not the geometry, picks the flow.
        //
        // Mutation-sensitive: routing skyhook Outbound through
        // `within_runway_footprint` makes case 1 enter Approach and fail.
        let cfg = MissionConfig::default();

        // --- case 1: skyhook over the runway uses the pickup gate ---------
        let mut env = mission_env();
        let mut s = scenario_at_pickup(MissionPhase::Outbound, 30.0);
        s.pickup_north = 0.0;
        s.pickup_east = 0.0;
        s.pickup_altitude = 1000.0;
        s.initial_north = Some(0.0);
        s.initial_east = Some(0.0);
        s.initial_altitude = Some(1000.0);
        s.kind = MissionKind::Skyhook;
        env.reset_with_scenario(&s);

        // Origin is inside both the pickup radius (40 m) and the runway
        // footprint (90 m × 650 m), so the two gates disagree — the phase
        // taken proves which one the skyhook branch consults.
        let out = pinned_step(&mut env, 0.0, 0.0, 1000.0, 30.0, 0.0);
        assert_eq!(
            env.phase(),
            MissionPhase::Capture,
            "skyhook inside the runway footprint must use the pickup gate"
        );
        assert_eq!(out.termination, MissionTermination::None);
        assert_eq!(env.capture_attempts(), 1);

        // --- case 2: identical geometry under Airport goes to Approach ----
        let mut airport_env = mission_env();
        airport_env.reset_with_scenario(&airport_scenario(
            MissionPhase::Outbound,
            300.0,
            60.0,
            30.0,
        ));
        let _ = pinned_step(&mut airport_env, 300.0, 0.0, 60.0, 30.0, 0.0);
        assert_eq!(
            airport_env.phase(),
            MissionPhase::Approach,
            "airport over the runway must transition to Approach"
        );

        // The two flows terminate differently.
        assert_ne!(
            MissionTermination::CapturedAndReturned,
            MissionTermination::Landed
        );
        assert!(cfg.runway_half_width_m > 0.0);
    }

    #[test]
    fn airport_phases_never_activate_for_skyhook() {
        // This test verifies that skyhook scenarios NEVER enter Approach/Landing
        // phases, even when they are inside the runway footprint at low speeds
        // that would trigger those phases in an airport scenario. This proves the
        // opt-in gating works: only MissionKind::Airport scenarios can activate
        // the airport-only phases.
        //
        // Test strategy: Run a skyhook scenario through the exact flight profile
        // that would trigger Approach/Landing in an airport scenario, then verify
        // the phase never leaves {Outbound, Capture, Return, Done}.
        let mut env = mission_env();

        // Create a skyhook scenario positioned at the origin (inside runway footprint)
        // at a low altitude and speed that would trigger airport approach/landing.
        let mut s = scenario_at_pickup(MissionPhase::Outbound, 30.0);
        s.pickup_north = 0.0;
        s.pickup_east = 0.0;
        s.pickup_altitude = 0.0; // Ground level, matching airport config
        s.initial_north = Some(0.0);
        s.initial_east = Some(0.0);
        s.initial_altitude = Some(100.0); // Low altitude, within touchdown AGL threshold
        s.initial_airspeed = Some(30.0); // Slow speed, below 40 m/s trigger threshold
        s.kind = MissionKind::Skyhook; // Explicitly skyhook

        env.reset_with_scenario(&s);

        // Step through multiple iterations, checking that phase never enters
        // Approach or Landing. We use pinned_step to maintain exact conditions
        // that would trigger airport phases if the gating were broken.
        let cfg = MissionConfig::default();

        // First step: should enter Capture (inside pickup radius) or stay Outbound
        let _ = pinned_step(&mut env, 0.0, 0.0, 100.0, 30.0, 0.0);
        assert!(
            !matches!(env.phase(), MissionPhase::Approach | MissionPhase::Landing),
            "skyhook must never enter Approach/Landing phase, got {:?}",
            env.phase()
        );

        // Continue stepping for several iterations to ensure no phase leak
        for _ in 0..20 {
            let _ = pinned_step(&mut env, 0.0, 0.0, 100.0, 30.0, 0.0);

            // Verify phase is still in the allowed set for skyhook
            match env.phase() {
                MissionPhase::Outbound
                | MissionPhase::Capture
                | MissionPhase::Return
                | MissionPhase::Done => {
                    // These are the only valid skyhook phases
                }
                MissionPhase::Approach => {
                    panic!("skyhook scenario entered Approach phase - airport gating is broken")
                }
                MissionPhase::Landing => {
                    panic!("skyhook scenario entered Landing phase - airport gating is broken")
                }
            }
        }

        // Also verify that the airport-only conditions (within_runway_footprint + low speed)
        // are met, which would trigger Approach if gating were broken
        let state = env.state();
        let within_runway = env.within_runway_footprint(state);
        let low_speed = state.airspeed() < 40.0;
        let low_agl = env.agl_ms(state) <= cfg.touchdown_agl_m;

        // If all three airport conditions are met but we're still not in Approach/Landing,
        // the gating is working correctly
        if within_runway && low_speed && low_agl {
            assert!(
                !matches!(env.phase(), MissionPhase::Approach | MissionPhase::Landing),
                "airport conditions met but skyhook still in non-airport phase (gating working)"
            );
        }
    }

    /// Task 4: Verify that airport environments use deterministic origin terrain.
    ///
    /// Per spec §7, airport headless terrain must be fixed and seed-independent.
    /// This test verifies two `MissionEnvironment` instances with `MissionKind::Airport`
    /// report identical terrain heights at sample origin points.
    #[expect(clippy::assertions_on_constants)]
    #[test]
    fn airport_env_uses_deterministic_origin_terrain() {
        // Per spec §7 line 131, the committed precomputed coarse origin grid is preferred.
        // However, for now we use the flat fallback with an explicit constant.
        assert!(
            crate::terrain::AIRPORT_TERRAIN_IS_FLAT_FALLBACK,
            "airport terrain must document that it is the flat fallback"
        );

        // Create two airport environments with the same seed.
        let config_path = if std::path::Path::new("../m_sweep_mini.toml").exists() {
            "../m_sweep_mini.toml"
        } else {
            "m_sweep_mini.toml"
        };
        let env1 = MissionEnvironment::new(config_path, MissionConfig::default(), 7)
            .expect("mission env 1");
        let env2 = MissionEnvironment::new(config_path, MissionConfig::default(), 7)
            .expect("mission env 2");

        // Create airport scenarios for both.
        let scenario1 = MissionScenario {
            id: "airport_test_1".into(),
            pickup_north: 0.0,
            pickup_east: 0.0,
            pickup_altitude: 100.0,
            initial_phase: MissionPhase::Approach,
            initial_north: Some(0.0),
            initial_east: Some(0.0),
            initial_altitude: Some(100.0),
            initial_airspeed: Some(30.0),
            kind: MissionKind::Airport,
        };
        let scenario2 = MissionScenario {
            id: "airport_test_2".into(),
            pickup_north: 0.0,
            pickup_east: 0.0,
            pickup_altitude: 100.0,
            initial_phase: MissionPhase::Approach,
            initial_north: Some(0.0),
            initial_east: Some(0.0),
            initial_altitude: Some(100.0),
            initial_airspeed: Some(30.0),
            kind: MissionKind::Airport,
        };

        // Reset both with airport scenarios.
        let mut env1 = env1;
        let mut env2 = env2;
        env1.reset_with_scenario(&scenario1);
        env2.reset_with_scenario(&scenario2);

        // Sample origin points and verify terrain heights are identical.
        let sample_points = [(0.0, 0.0), (100.0, -50.0), (-75.0, 200.0)];
        for &(north, east) in sample_points.iter() {
            let h1 = env1.terrain.height(north, east);
            let h2 = env2.terrain.height(north, east);
            assert_eq!(
                h1, h2,
                "airport terrain must be deterministic at ({}, {})",
                north, east
            );

            // Flat fallback: all heights should be 0.
            assert_eq!(
                h1, 0.0,
                "flat fallback: height at ({}, {}) should be 0",
                north, east
            );
        }
    }

    /// Task 4: Verify that skyhook environments still use flat terrain (unchanged).
    #[test]
    fn skyhook_env_keeps_flat_terrain() {
        let config_path = if std::path::Path::new("../m_sweep_mini.toml").exists() {
            "../m_sweep_mini.toml"
        } else {
            "m_sweep_mini.toml"
        };
        let mut env =
            MissionEnvironment::new(config_path, MissionConfig::default(), 7).expect("mission env");

        // Reset with a skyhook scenario.
        let scenario = MissionScenario {
            id: "skyhook_test".into(),
            pickup_north: 1000.0,
            pickup_east: 500.0,
            pickup_altitude: 1000.0,
            initial_phase: MissionPhase::Outbound,
            initial_north: Some(0.0),
            initial_east: Some(0.0),
            initial_altitude: Some(1000.0),
            initial_airspeed: Some(55.0),
            kind: MissionKind::Skyhook,
        };
        env.reset_with_scenario(&scenario);

        // Verify terrain is flat (all heights 0).
        let sample_points = [(0.0, 0.0), (500.0, 250.0), (-200.0, 100.0)];
        for &(north, east) in sample_points.iter() {
            let h = env.terrain.height(north, east);
            assert_eq!(
                h, 0.0,
                "skyhook terrain must remain flat at ({}, {})",
                north, east
            );
        }
    }
}
