use nalgebra::{DVector, Vector3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

use crate::wind::{WindConfig, WindEnvironment};

use super::{
    turbulence_sigma_u, ObservationNormalizer, PrecipitationType, TerminationReason, TurbulenceLevel,
    WeatherConfig, WeatherCurriculum, WeatherObservation, WeatherPreset, WeatherSeverity,
    WEATHER_OBS_DIM, REFERENCE_SHEAR_GRADIENT, REFERENCE_TURBULENCE_SIGMA, REFERENCE_VISIBILITY,
};


/// Internal target of the active weather scene (what the smoothed fields ramp
/// toward).
#[derive(Debug, Clone)]
struct SceneParams {
    wind_speed: f64,
    wind_dir_deg: f64,
    rain: f64,
    visibility: f64,
    updraft: f64,
    turbulence: TurbulenceLevel,
    gust_magnitude: f64,
    precipitation: PrecipitationType,
    severity: WeatherSeverity,
}

impl SceneParams {
    fn from_preset(preset: WeatherPreset) -> Self {
        let cfg = WeatherConfig::from_preset(preset, 0);
        Self {
            wind_speed: cfg.mean_wind_speed,
            wind_dir_deg: cfg.wind_direction_deg,
            rain: cfg.rain_intensity,
            visibility: cfg.visibility,
            updraft: cfg.updraft_strength,
            turbulence: cfg.turbulence,
            gust_magnitude: cfg.gust_magnitude,
            precipitation: cfg.precipitation,
            severity: cfg.severity,
        }
    }

    /// Nominal (mid-band) scene for the configured severity — used by the
    /// deterministic recipe and as the base of stochastic re-rolls.
    fn from_severity(severity: WeatherSeverity) -> Self {
        let preset = match severity {
            WeatherSeverity::Clear => WeatherPreset::Clear,
            WeatherSeverity::Light => WeatherPreset::LightTurb,
            WeatherSeverity::Moderate => WeatherPreset::Rain,
            WeatherSeverity::Severe => WeatherPreset::Storm,
        };
        Self::from_preset(preset)
    }
}

/// Climbs clear → light → moderate → storm. The stochastic scene re-roll path:
/// keeps the severity band fixed but perturbs each parameter with a seeded
/// draw, so a seed reproduces the exact sequence of scenes.
fn randomise_scene(base: &SceneParams, rng: &mut StdRng) -> SceneParams {
    let mut jitter = |spread: f64| -> f64 { spread * (2.0 * rng.gen::<f64>() - 1.0) };
    let mut s = base.clone();
    s.wind_speed = (s.wind_speed + jitter(2.0)).max(0.0);
    s.wind_dir_deg = (s.wind_dir_deg + jitter(40.0)).rem_euclid(360.0);
    s.rain = (s.rain + jitter(0.15)).clamp(0.0, 1.0);
    s.visibility = (s.visibility + jitter(1500.0)).max(200.0);
    s.updraft += jitter(1.5);
    s.precipitation = match base.precipitation {
        PrecipitationType::None => PrecipitationType::None,
        _ => {
            let roll = rng.gen::<f64>();
            if roll < 0.15 {
                PrecipitationType::Snow
            } else if roll < 0.25 {
                PrecipitationType::Hail
            } else {
                PrecipitationType::Rain
            }
        }
    };
    s
}

/// The weather state machine + wind/penalty source for RL.
#[derive(Debug)]
pub struct WeatherSystem {
    pub(crate) config: WeatherConfig,
    /// Embedded Dryden turbulence + steady wind (seeded, see [`crate::wind`]).
    wind: WindEnvironment,
    /// Seedable PRNG driving scene re-rolls and the gust envelope.
    rng: StdRng,
    /// Active scene targets.
    scene: SceneParams,
    scene_index: u64,
    time_in_scene: f64,
    sim_time: f64,

    // Smoothed / current values.
    rain_current: f64,
    visibility_current: f64,
    updraft_current: f64,
    envelope: f64,
    pub(crate) sigma_effective: f64,
    turb_level: TurbulenceLevel,
    severity: WeatherSeverity,
    precipitation: PrecipitationType,

    // Wind state.
    pub(crate) last_wind: Vector3<f64>,
    last_gust: Vector3<f64>,
    last_altitude: f64,
    /// Additive wind bias the agent can command via `modify_wind_vector`.
    wind_offset: Vector3<f64>,

    // Exposure / termination.
    severe_elapsed: f64,
    visibility_violation_elapsed: f64,
    terminated: TerminationReason,

    // Evasive maneuver state.
    evasive_timer: f64,

    // Curriculum (optional).
    curriculum: Option<WeatherCurriculum>,
    curriculum_seed: u64,
}

impl WeatherSystem {
    /// Build a weather system from a config. The scene, PRNG stream and
    /// embedded Dryden gusts are all seeded — two systems with the same
    /// [`WeatherConfig`] behave identically step-for-step.
    pub fn new(config: WeatherConfig) -> Self {
        let base = SceneParams::from_severity(config.severity);
        let scene = Self::initial_scene(&config, &base);
        let scene_copy = scene.clone();
        let (sigma0, level0) = Self::scene_sigma(&config, &scene, 1.0);
        Self {
            config: config.clone(),
            wind: Self::build_wind(&config, &scene, config.seed),
            rng: StdRng::seed_from_u64(config.seed),
            scene,
            scene_index: 0,
            time_in_scene: 0.0,
            sim_time: 0.0,
            rain_current: scene_copy.rain,
            visibility_current: scene_copy.visibility,
            updraft_current: scene_copy.updraft,
            envelope: 1.0,
            sigma_effective: sigma0,
            turb_level: level0,
            severity: scene_copy.severity,
            precipitation: scene_copy.precipitation,
            last_wind: Vector3::zeros(),
            last_gust: Vector3::zeros(),
            last_altitude: config.reference_altitude,
            wind_offset: Vector3::zeros(),
            severe_elapsed: 0.0,
            visibility_violation_elapsed: 0.0,
            terminated: TerminationReason::None,
            evasive_timer: 0.0,
            curriculum: None,
            curriculum_seed: config.seed,
        }
    }

    /// The episode-start scene: the severity band's nominal profile, or its
    /// seeded randomisation in stochastic mode (fixed draw order so `new()` and
    /// `reset()` coincide).
    fn initial_scene(config: &WeatherConfig, base: &SceneParams) -> SceneParams {
        if config.deterministic {
            return base.clone();
        }
        let mut rng = StdRng::seed_from_u64(config.seed);
        let mut s = randomise_scene(base, &mut rng);
        // Keep a precipitation band for Moderate/Severe nominal scenes.
        if s.precipitation == PrecipitationType::None
            && matches!(
                config.severity,
                WeatherSeverity::Moderate | WeatherSeverity::Severe
            )
        {
            s.precipitation = base.precipitation;
        }
        s
    }

    fn build_wind(config: &WeatherConfig, scene: &SceneParams, seed: u64) -> WindEnvironment {
        let wc = WindConfig {
            wind_speed: scene.wind_speed,
            wind_direction: scene.wind_dir_deg.to_radians(),
            reference_altitude: config.reference_altitude,
            wind_shear: config.wind_shear,
            turbulence: crate::wind::TurbulenceIntensity::Custom(0.1),
            turbulence_scale: config.length_scales.x,
            turbulence_scale_lat: config.length_scales.y,
            turbulence_scale_vert: config.length_scales.z,
            seed,
        };
        WindEnvironment::new(wc)
    }

    /// Gust RMS target for a scene and envelope factor. The **band** RMS is the
    /// primary driver; the configured `gust_magnitude` (peak ≈ 3·σ) acts as a
    /// ceiling so `gust_magnitude` limits are honoured without overruling the
    /// severity band.
    fn scene_sigma(
        config: &WeatherConfig,
        scene: &SceneParams,
        envelope: f64,
    ) -> (f64, TurbulenceLevel) {
        let base = scene.turbulence.sigma_u();
        let floor = 0.3;
        let sigma = (base * envelope).max(floor);
        if config.gust_magnitude > 0.0 && scene.gust_magnitude > 0.0 {
            let ceiling = config.gust_magnitude.max(scene.gust_magnitude) / 3.0;
            let sigma = sigma.min(ceiling).max(floor);
            (sigma, TurbulenceLevel::from_sigma(sigma))
        } else {
            (sigma, TurbulenceLevel::from_sigma(sigma))
        }
    }

    // -----------------------------------------------------------------
    // Lifecycle
    // -----------------------------------------------------------------

    /// Reset to the episode start: re-seed everything, rebuild the wind field,
    /// re-initialise the scene and zero all exposure timers. Same seed ⇒ same
    /// episode weather (both recipes).
    pub fn reset(&mut self) {
        self.rng = StdRng::seed_from_u64(self.config.seed);
        let base = SceneParams::from_severity(self.config.severity);
        let scene = Self::initial_scene(&self.config, &base);
        self.scene = scene;
        self.scene_index = 0;
        self.time_in_scene = 0.0;
        self.sim_time = 0.0;
        self.wind = Self::build_wind(&self.config, &self.scene, self.config.seed);
        self.rain_current = self.scene.rain;
        self.visibility_current = self.scene.visibility;
        self.updraft_current = self.scene.updraft;
        self.envelope = 1.0;
        self.severity = self.scene.severity;
        self.config.severity = self.scene.severity;
        self.precipitation = self.scene.precipitation;
        let (sigma0, level0) = Self::scene_sigma(&self.config, &self.scene, 1.0);
        self.sigma_effective = sigma0;
        self.turb_level = level0;
        self.last_wind = Vector3::zeros();
        self.last_gust = Vector3::zeros();
        self.last_altitude = self.config.reference_altitude;
        self.wind_offset = Vector3::zeros();
        self.severe_elapsed = 0.0;
        self.visibility_violation_elapsed = 0.0;
        self.terminated = TerminationReason::None;
        self.evasive_timer = 0.0;
        if let Some(c) = &mut self.curriculum {
            c.step_count = 0;
            c.current = super::CurriculumPhase::Phase1Clear;
            c.done = false;
        }
    }

    /// Install a curriculum; its phases then drive the scene progression and
    /// override both the stochastic auto-change and deterministic recipes.
    pub fn with_curriculum(mut self, curriculum: WeatherCurriculum, seed: u64) -> Self {
        self.curriculum_seed = seed;
        let preset = curriculum.phase().preset();
        self.curriculum = Some(curriculum);
        self.apply_preset(preset);
        self
    }

    fn apply_preset(&mut self, preset: WeatherPreset) {
        self.scene = SceneParams::from_preset(preset);
        self.severity = self.scene.severity;
        self.config.severity = self.scene.severity;
        self.precipitation = self.scene.precipitation;
        self.rain_current = self.scene.rain;
        self.visibility_current = self.scene.visibility;
        self.updraft_current = self.scene.updraft;
        self.time_in_scene = 0.0;
    }

    // -----------------------------------------------------------------
    // Core step
    // -----------------------------------------------------------------

    /// Advance the weather by `dt` seconds at the given geometric altitude and
    /// true airspeed, returning the total wind in the **NED** frame (m/s)
    /// exactly as the flight dynamics expects it. Call once per physics step
    /// *before* integrating the aircraft.
    pub fn step(&mut self, altitude_m: f64, vt_air: f64, dt: f64) -> Vector3<f64> {
        let dt = dt.max(1e-4);
        self.sim_time += dt;
        self.time_in_scene += dt;
        self.last_altitude = altitude_m;

        // Curriculum drives the scene even in deterministic mode.
        if let Some(c) = &mut self.curriculum {
            if let Some(new_phase) = c.step() {
                self.apply_preset(new_phase.preset());
                self.scene_index += 1;
            }
        } else if !self.config.deterministic
            && self.config.auto_change_interval > 0.0
            && self.time_in_scene >= self.config.auto_change_interval
        {
            self.scene_index += 1;
            self.time_in_scene = 0.0;
            self.scene = randomise_scene(&self.scene, &mut self.rng);
            if self.scene.precipitation == PrecipitationType::None
                && matches!(
                    self.scene.severity,
                    WeatherSeverity::Moderate | WeatherSeverity::Severe
                )
            {
                self.scene.precipitation = PrecipitationType::Rain;
            }
            self.severity = self.scene.severity;
        }

        // First-order ramp toward the scene targets (perceptual smoothness).
        let tau = self.config.transition_time.max(0.5);
        let a = 1.0 - (-dt / tau).exp();
        self.rain_current += a * (self.scene.rain - self.rain_current);
        self.visibility_current += a * (self.scene.visibility - self.visibility_current);
        self.updraft_current += a * (self.scene.updraft - self.updraft_current);
        self.precipitation = self.scene.precipitation;

        // Gust envelope: OU random walk at gust_frequency, or a fixed-time
        // deterministic oscillation in the deterministic recipe.
        self.envelope = self.update_envelope(dt);

        // Effective gust RMS → Dryden filter target.
        let (sigma, level) = Self::scene_sigma(&self.config, &self.scene, self.envelope);
        let evasive = self.evasive_timer > 0.0;
        let sigma = if evasive {
            sigma * self.config.evasive_sigma_factor
        } else {
            sigma
        };
        self.sigma_effective = sigma;
        self.turb_level = if evasive { self.turb_level } else { level };
        self.wind.set_sigma(sigma);

        // Push the scene into the embedded wind field.
        self.wind.config.wind_speed = self.scene.wind_speed;
        self.wind.config.wind_direction = self.scene.wind_dir_deg.to_radians();
        self.wind.config.wind_shear = self.config.wind_shear;
        self.wind.config.reference_altitude = self.config.reference_altitude;
        self.wind.config.turbulence_scale = self.config.length_scales.x;
        self.wind.config.turbulence_scale_lat = self.config.length_scales.y;
        self.wind.config.turbulence_scale_vert = self.config.length_scales.z;

        // Total wind: steady shear wind + Dryden gusts + agent offset +
        // scene updraft (upward ≡ negative NED down).
        let steady = self.wind.steady_wind(altitude_m);
        let gust = self.wind.turbulence(vt_air, dt);
        self.last_gust = gust;
        let mut total = steady + gust + self.wind_offset;
        total.z -= self.updraft_current;
        self.last_wind = total;

        // Exposure tracking.
        if self.severity >= WeatherSeverity::Severe {
            self.severe_elapsed += dt;
        } else {
            self.severe_elapsed = 0.0;
        }
        if self.visibility_current < self.config.min_visibility {
            self.visibility_violation_elapsed += dt;
        } else {
            self.visibility_violation_elapsed = 0.0;
        }
        if self.evasive_timer > 0.0 {
            self.evasive_timer -= dt;
        }

        self.terminated = self.evaluate_termination();
        total
    }

    /// Advance the gust envelope one step, returning the new envelope. The
    /// deterministic recipe uses a closed-form sine (no RNG draws, so the same
    /// seed reproduces the exact envelope); the stochastic recipe uses an
    /// Ornstein–Uhlenbeck walk driven by the seeded PRNG.
    fn update_envelope(&mut self, dt: f64) -> f64 {
        let freq = self.config.gust_frequency.max(1e-3);
        if self.config.deterministic {
            let phase = self.config.seed as f64 * 0.000_123_456_789;
            let env = 1.0 + 0.35 * (std::f64::consts::TAU * freq * self.sim_time + phase).sin();
            env.clamp(0.5, 1.35)
        } else {
            let mean = 1.0;
            let rate = freq;
            let sig = 0.12;
            let noise: f64 = StandardNormal.sample(&mut self.rng);
            let next = self.envelope + rate * (mean - self.envelope) * dt + sig * dt.sqrt() * noise;
            next.clamp(0.5, 1.5)
        }
    }

    /// Evaluate extreme-weather termination against the configured limits.
    fn evaluate_termination(&self) -> TerminationReason {
        if !self.config.extreme_weather_termination {
            return TerminationReason::None;
        }
        if self.last_gust.norm() > self.config.gust_termination_limit {
            return TerminationReason::GustLimit;
        }
        if self.visibility_current < self.config.min_visibility
            && self.visibility_violation_elapsed > self.config.visibility_timeout
        {
            return TerminationReason::VisibilityLimit;
        }
        if self.severe_elapsed > self.config.severe_exposure_limit {
            return TerminationReason::SevereExposure;
        }
        TerminationReason::None
    }

    // -----------------------------------------------------------------
    // RL interface: observations
    // -----------------------------------------------------------------

    /// Full structured observation snapshot (see [`WeatherObservation`]).
    pub fn observation(&self) -> WeatherObservation {
        let shear = self.shear_gradient(self.last_altitude);
        WeatherObservation {
            wind: self.last_wind,
            turbulence_level: self.turb_level.index(),
            gust_rms: self.sigma_effective,
            rain_intensity: self.rain_current,
            visibility: self.visibility_current,
            shear_gradient: shear,
            updraft_strength: self.updraft_current,
            precipitation: self.precipitation,
            severity: self.severity,
            wind_speed: self.scene.wind_speed,
            timestamp: self.sim_time,
        }
    }

    /// Flat `[WEATHER_OBS_DIM]` observation vector `f64` (channel layout on
    /// [`WEATHER_OBS_DIM`]). This is the array an RL library consumes directly.
    pub fn observation_array(&self) -> [f64; WEATHER_OBS_DIM] {
        let o = self.observation();
        let [r, s, h] = o.precipitation.one_hot();
        [
            o.wind.x,
            o.wind.y,
            o.wind.z,
            (o.gust_rms / REFERENCE_TURBULENCE_SIGMA).clamp(0.0, 1.0),
            o.rain_intensity.clamp(0.0, 1.0),
            (o.visibility / REFERENCE_VISIBILITY).clamp(0.0, 1.0),
            (o.shear_gradient.abs() / REFERENCE_SHEAR_GRADIENT).clamp(0.0, 1.0),
            o.updraft_strength,
            r,
            s,
            h,
            o.severity.normalized(),
        ]
    }

    /// Observation as `Vec<f32>` — the typical RL-library input format.
    pub fn observation_vec_f32(&self) -> Vec<f32> {
        self.observation_array().iter().map(|&v| v as f32).collect()
    }

    /// Observation as an `nalgebra::DVector<f32>` (tch-rs / custom PPO-A2C).
    pub fn to_dvector(&self) -> DVector<f32> {
        DVector::from(self.observation_vec_f32())
    }

    // -----------------------------------------------------------------
    // RL interface: rewards
    // -----------------------------------------------------------------

    /// Negative penalty for penetrating the current weather severity band
    /// (`-w_weather · severity_01`).
    pub fn weather_penalty(&self) -> f64 {
        -self.config.w_weather * self.severity.normalized()
    }

    /// Negative penalty proportional to the squared gust RMS (turbulence).
    pub fn turbulence_penalty(&self) -> f64 {
        let r = (self.sigma_effective / REFERENCE_TURBULENCE_SIGMA).clamp(0.0, 1.0);
        -self.config.w_turbulence * r * r
    }

    /// Negative penalty growing with lost visibility
    /// (`-w_visibility · (1 − visibility_01)²`).
    pub fn visibility_penalty(&self) -> f64 {
        let v = (self.visibility_current / REFERENCE_VISIBILITY).clamp(0.0, 1.0);
        -self.config.w_visibility * (1.0 - v) * (1.0 - v)
    }

    /// Negative penalty for strong steady wind loading (crosswind/headwind).
    pub fn wind_penalty(&self) -> f64 {
        let ref_speed = 20.0;
        let r = (self.scene.wind_speed / ref_speed).clamp(0.0, 1.0);
        -self.config.w_wind * r * r
    }

    /// Sum of all weather penalties for this step (≤ 0). Add to the flight
    /// reward. Halved while an evasive maneuver is active.
    pub fn reward_penalty_total(&self) -> f64 {
        let mut p = self.weather_penalty();
        p -= self.config.w_weather * 0.5 * self.rain_current; // precipitation exposure
        p += self.turbulence_penalty() + self.visibility_penalty() + self.wind_penalty();
        if self.evasive_timer > 0.0 {
            p *= 0.5;
        }
        p
    }

    /// Large negative bonus applied when the episode terminates on extreme
    /// weather (weather analogue of the crash penalty).
    pub fn weather_crash_penalty(&self) -> f64 {
        -4.0 * self.config.w_weather
    }

    // -----------------------------------------------------------------
    // RL interface: actions
    // -----------------------------------------------------------------

    /// Force the weather to the given severity band (scene targets snap to the
    /// band's nominal profile). Used by agents/environments that modulate
    /// weather severity (adversarial scenarios, robustness sweeps).
    pub fn set_severity(&mut self, severity: WeatherSeverity) {
        self.apply_preset(match severity {
            WeatherSeverity::Clear => WeatherPreset::Clear,
            WeatherSeverity::Light => WeatherPreset::LightTurb,
            WeatherSeverity::Moderate => WeatherPreset::Rain,
            WeatherSeverity::Severe => WeatherPreset::Storm,
        });
    }

    /// Apply an additive wind perturbation (m/s, NED) — the agent's
    /// `modify_wind_vector(delta)` action. Clamped to ±30 m/s per axis.
    pub fn modify_wind_vector(&mut self, delta: Vector3<f64>) {
        const MAX_OFFSET: f64 = 30.0;
        let clamp = |v: f64| v.clamp(-MAX_OFFSET, MAX_OFFSET);
        self.wind_offset = Vector3::new(
            clamp(self.wind_offset.x + delta.x),
            clamp(self.wind_offset.y + delta.y),
            clamp(self.wind_offset.z + delta.z),
        );
    }

    /// Reset the agent wind bias to zero.
    pub fn clear_wind_offset(&mut self) {
        self.wind_offset = Vector3::zeros();
    }

    /// The agent's evasive-maneuver action: temporarily (for
    /// [`WeatherConfig::evasive_duration`]) find smoother air — gust RMS and
    /// the weather penalty are reduced by the configured factor.
    pub fn trigger_evasive_maneuver(&mut self) {
        self.evasive_timer = self.config.evasive_duration;
    }

    pub fn is_evasive(&self) -> bool {
        self.evasive_timer > 0.0
    }

    // -----------------------------------------------------------------
    // RL interface: termination & curriculum
    // -----------------------------------------------------------------

    /// Current weather termination reason ([`TerminationReason::None`] when the
    /// weather is benign).
    pub fn termination(&self) -> TerminationReason {
        self.terminated
    }

    /// True once a termination reason is active.
    pub fn is_terminated(&self) -> bool {
        self.terminated != TerminationReason::None
    }

    // -----------------------------------------------------------------
    // Getters (bridge / diagnostics)
    // -----------------------------------------------------------------

    pub fn config(&self) -> &WeatherConfig {
        &self.config
    }

    pub fn severity(&self) -> WeatherSeverity {
        self.severity
    }

    pub fn turbulence_level(&self) -> TurbulenceLevel {
        self.turb_level
    }

    pub fn rain_intensity(&self) -> f64 {
        self.rain_current
    }

    pub fn visibility(&self) -> f64 {
        self.visibility_current
    }

    pub fn updraft_strength(&self) -> f64 {
        self.updraft_current
    }

    pub fn precipitation(&self) -> PrecipitationType {
        self.precipitation
    }

    pub fn gust_rms(&self) -> f64 {
        self.sigma_effective
    }

    pub fn total_wind(&self) -> Vector3<f64> {
        self.last_wind
    }

    pub fn gust_vector(&self) -> Vector3<f64> {
        self.last_gust
    }

    pub fn wind_offset(&self) -> Vector3<f64> {
        self.wind_offset
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn scene_index(&self) -> u64 {
        self.scene_index
    }

    /// Wind-shear gradient magnitude `|dW/dh|` in `(m/s)/m` at `altitude_m`
    /// (finite-difference of the embedded steady field). Zero when shearing
    /// is disabled.
    pub fn shear_gradient(&self, altitude_m: f64) -> f64 {
        self.shear_gradient_vector(altitude_m).norm()
    }

    /// Wind-shear gradient as a `Vector3` — the rate of change of each NED
    /// wind component with altitude `(m/s)/m`.
    pub fn shear_gradient_vector(&self, altitude_m: f64) -> Vector3<f64> {
        if !self.config.wind_shear {
            return Vector3::zeros();
        }
        let dh = 5.0;
        let lo = self.wind.steady_wind(altitude_m - dh);
        let hi = self.wind.steady_wind(altitude_m + dh);
        (hi - lo) / (2.0 * dh)
    }

    // -----------------------------------------------------------------
    // Seed / config control (bridge)
    // -----------------------------------------------------------------

    /// Change the seed and restart the episode. Same seed ⇒ same weather.
    pub fn set_seed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.reset();
    }

    /// Switch deterministic/stochastic recipe and restart the episode.
    /// Stochastic keeps the same seed stream for reproducibility.
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.config.deterministic = deterministic;
        self.reset();
    }

    pub fn set_auto_change_interval(&mut self, seconds: f64) {
        self.config.auto_change_interval = seconds.max(0.0);
    }

    // -----------------------------------------------------------------
    // Curriculum bridge
    // -----------------------------------------------------------------

    /// Explicitly advance to the next curriculum phase; returns the new phase
    /// index (0-based, 0 = Phase 1 · Clear).
    pub fn next_curriculum_phase(&mut self) -> i32 {
        if let Some(c) = &mut self.curriculum {
            let next = c.next_phase();
            self.apply_preset(next.preset());
            self.scene_index += 1;
            next.index()
        } else {
            self.severity.index()
        }
    }

    pub fn curriculum_phase(&self) -> i32 {
        self.curriculum
            .as_ref()
            .map(|c| c.phase().index())
            .unwrap_or(0)
    }

    pub fn is_curriculum_complete(&self) -> bool {
        self.curriculum
            .as_ref()
            .map(|c| c.is_complete())
            .unwrap_or(true)
    }

    pub fn curriculum_progress(&self) -> f64 {
        self.curriculum
            .as_ref()
            .map(|c| c.progress())
            .unwrap_or(1.0)
    }
}

