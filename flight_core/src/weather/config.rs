use nalgebra::Vector3;


/// Dimension of the compact agent observation vector produced by
/// [`WeatherSystem::observation_array`]. Channel layout (SI unless noted):
/// ```text
///   0  wind_north (m/s, NED)
///   1  wind_east  (m/s, NED)
///   2  wind_down  (m/s, NED)
///   3  turbulence_01  (0 = light … 1 = extreme, RMS σ/9.0)
///   4  rain_intensity (0..1)
///   5  visibility_01  (1 = clear … 0 = zero visibility)
///   6  shear_01       (|dW/dh| normalised, 1 = 0.05 (m/s)/m)
///   7  updraft_strength (m/s, positive = up)
///   8  precipitation: rain (0/1)
///   9  precipitation: snow (0/1)
///  10  precipitation: hail (0/1)
///  11  weather_severity_01 (0 = Clear … 1 = Severe)
/// ```
pub const WEATHER_OBS_DIM: usize = 12;

/// Reference visibility (m) treated as "full / unlimited" for normalization.
/// A GA-type clear day is 20 km.
pub const REFERENCE_VISIBILITY: f64 = 20_000.0;

/// Reference turbulence RMS (m/s) (the `Extreme` band σ_u) used to normalise
/// `turbulence_01` to `[0, 1]`.
pub const REFERENCE_TURBULENCE_SIGMA: f64 = 9.0;

/// Reference shear gradient `(m/s)/m` treated as "severe" for `shear_01`.
pub const REFERENCE_SHEAR_GRADIENT: f64 = 0.05;

/// Default auto-change interval (s) between weather scenes.
pub const DEFAULT_AUTO_CHANGE_INTERVAL: f64 = 30.0;

/// Gust `σ_u` (m/s) of each [`TurbulenceLevel`] band.
pub fn turbulence_sigma_u(level: TurbulenceLevel) -> f64 {
    match level {
        TurbulenceLevel::Light => 1.5,
        TurbulenceLevel::Moderate => 3.0,
        TurbulenceLevel::Severe => 5.5,
        TurbulenceLevel::Extreme => REFERENCE_TURBULENCE_SIGMA,
    }
}


/// Turbulence severity band for the agent observation
/// (`Light = 0` … `Extreme = 3`). Extends the flight-core categories with the
/// `Extreme` band used for RL stress testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum TurbulenceLevel {
    Light = 0,
    Moderate = 1,
    Severe = 2,
    Extreme = 3,
}

impl TurbulenceLevel {
    /// Index in the enum declaration order (`Light = 0`).
    pub fn index(self) -> i32 {
        self as i32
    }

    pub fn from_index(i: i32) -> Self {
        match i {
            0 => TurbulenceLevel::Light,
            1 => TurbulenceLevel::Moderate,
            2 => TurbulenceLevel::Severe,
            _ => TurbulenceLevel::Extreme,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            TurbulenceLevel::Light => "light",
            TurbulenceLevel::Moderate => "moderate",
            TurbulenceLevel::Severe => "severe",
            TurbulenceLevel::Extreme => "extreme",
        }
    }

    /// RMS `σ_u` (m/s) of this band.
    pub fn sigma_u(self) -> f64 {
        turbulence_sigma_u(self)
    }

    /// Heuristic band for a measured RMS gust `σ` (m/s).
    pub fn from_sigma(sigma: f64) -> Self {
        let s = sigma.abs();
        if s <= 1.65 {
            TurbulenceLevel::Light
        } else if s <= 3.3 {
            TurbulenceLevel::Moderate
        } else if s <= 6.05 {
            TurbulenceLevel::Severe
        } else {
            TurbulenceLevel::Extreme
        }
    }
}

/// Overall weather severity. `Clear = 0` … `Severe = 3` (matches the exported
/// `WeatherSeverity` enum used by the Godot bridge; `turbulence_01` /
/// `severity_01` in the observation are normalized from these ranks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum WeatherSeverity {
    Clear = 0,
    Light = 1,
    Moderate = 2,
    Severe = 3,
}

impl WeatherSeverity {
    pub fn index(self) -> i32 {
        self as i32
    }

    pub fn from_index(i: i32) -> Self {
        match i {
            0 => WeatherSeverity::Clear,
            1 => WeatherSeverity::Light,
            2 => WeatherSeverity::Moderate,
            _ => WeatherSeverity::Severe,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WeatherSeverity::Clear => "clear",
            WeatherSeverity::Light => "light",
            WeatherSeverity::Moderate => "moderate",
            WeatherSeverity::Severe => "severe",
        }
    }

    /// Normalized `[0, 1]` rank suitable for reward shaping / observation.
    pub fn normalized(self) -> f64 {
        self.index() as f64 / 3.0
    }
}

/// Precipitation the agent can condition its policy on. Three one-hot channels
/// (rain / snow / hail) are packed into the observation vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PrecipitationType {
    None = 0,
    Rain = 1,
    Snow = 2,
    Hail = 3,
}

impl PrecipitationType {
    pub fn index(self) -> i32 {
        self as i32
    }

    pub fn from_index(i: i32) -> Self {
        match i {
            1 => PrecipitationType::Rain,
            2 => PrecipitationType::Snow,
            3 => PrecipitationType::Hail,
            _ => PrecipitationType::None,
        }
    }

    /// One-hot `[rain, snow, hail]` (all zeros for `None`).
    pub fn one_hot(self) -> [f64; 3] {
        match self {
            PrecipitationType::Rain => [1.0, 0.0, 0.0],
            PrecipitationType::Snow => [0.0, 1.0, 0.0],
            PrecipitationType::Hail => [0.0, 0.0, 1.0],
            PrecipitationType::None => [0.0, 0.0, 0.0],
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PrecipitationType::None => "none",
            PrecipitationType::Rain => "rain",
            PrecipitationType::Snow => "snow",
            PrecipitationType::Hail => "hail",
        }
    }
}

/// Ready-made weather profiles. `from_preset` produces a full
/// [`WeatherConfig`]; also used by [`WeatherCurriculum`] phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherPreset {
    /// VFR, light breeze.
    Clear,
    /// Still visual but noticeably rough air.
    LightTurb,
    /// Moderate rain, reduced visibility, bumps.
    Rain,
    /// Storm: heavy rain/hail, strong gusts, updrafts, sheared flow.
    Storm,
    /// Worst-case stress test: extreme gusts, IFR visibility, hail.
    ExtremeStorm,
}

impl WeatherPreset {
    pub fn name(self) -> &'static str {
        match self {
            WeatherPreset::Clear => "clear",
            WeatherPreset::LightTurb => "light_turb",
            WeatherPreset::Rain => "rain",
            WeatherPreset::Storm => "storm",
            WeatherPreset::ExtremeStorm => "extreme_storm",
        }
    }

    pub fn severity(self) -> WeatherSeverity {
        match self {
            WeatherPreset::Clear => WeatherSeverity::Clear,
            WeatherPreset::LightTurb => WeatherSeverity::Light,
            WeatherPreset::Rain => WeatherSeverity::Moderate,
            WeatherPreset::Storm | WeatherPreset::ExtremeStorm => WeatherSeverity::Severe,
        }
    }
}

/// Curriculum phase. `PHASE_1_CLEAR` … `PHASE_4_STORM`, climbing severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum CurriculumPhase {
    Phase1Clear = 0,
    Phase2LightTurb = 1,
    Phase3Rain = 2,
    Phase4Storm = 3,
}

impl CurriculumPhase {
    pub fn index(self) -> i32 {
        self as i32
    }

    pub fn from_index(i: i32) -> Self {
        match i {
            1 => CurriculumPhase::Phase2LightTurb,
            2 => CurriculumPhase::Phase3Rain,
            3 => CurriculumPhase::Phase4Storm,
            _ => CurriculumPhase::Phase1Clear,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CurriculumPhase::Phase1Clear => "phase_1_clear",
            CurriculumPhase::Phase2LightTurb => "phase_2_light_turb",
            CurriculumPhase::Phase3Rain => "phase_3_rain",
            CurriculumPhase::Phase4Storm => "phase_4_storm",
        }
    }

    /// The [`WeatherPreset`] this phase flies.
    pub fn preset(self) -> WeatherPreset {
        match self {
            CurriculumPhase::Phase1Clear => WeatherPreset::Clear,
            CurriculumPhase::Phase2LightTurb => WeatherPreset::LightTurb,
            CurriculumPhase::Phase3Rain => WeatherPreset::Rain,
            CurriculumPhase::Phase4Storm => WeatherPreset::Storm,
        }
    }
}

/// Why the episode terminated on weather grounds. `None` = weather is benign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum TerminationReason {
    None = 0,
    /// Instantaneous combined gust exceeded `gust_termination_limit` m/s.
    GustLimit = 1,
    /// Visibility sat below `min_visibility` for longer than `visibility_timeout`.
    VisibilityLimit = 2,
    /// The agent remained in Severe weather longer than `severe_exposure_limit`.
    SevereExposure = 3,
}

impl TerminationReason {
    pub fn index(self) -> i32 {
        self as i32
    }

    pub fn name(self) -> &'static str {
        match self {
            TerminationReason::None => "none",
            TerminationReason::GustLimit => "gust_limit",
            TerminationReason::VisibilityLimit => "visibility_limit",
            TerminationReason::SevereExposure => "severe_exposure",
        }
    }
}


/// Configuration of the weather layer. Every parameter the agent can observe
/// (or the trainer wants to control) is here; all numeric fields are SI.
#[derive(Debug, Clone)]
pub struct WeatherConfig {
    /// PRNG seed — same seed ⇒ byte-identical weather (RL reproducibility).
    /// Changing it re-rolls the scene sequence and gust stream.
    pub seed: u64,
    /// `true`: weather follows a **fixed pattern** for the whole episode
    /// (no auto scene changes); same seed = same weather every restart.
    /// `false`: re-rolls a new scene every `auto_change_interval` seconds.
    pub deterministic: bool,
    /// Seconds between weather scene changes in stochastic mode.
    pub auto_change_interval: f64,
    /// Overall severity band the scenes sample within.
    pub severity: WeatherSeverity,
    /// Steady wind speed (m/s) at `reference_altitude`.
    pub mean_wind_speed: f64,
    /// True bearing (deg, north=0, clockwise) the wind blows **toward**.
    pub wind_direction_deg: f64,
    /// Enable boundary-layer power-law shear (wind grows near the ground).
    pub wind_shear: bool,
    /// Altitude (m) at which `mean_wind_speed` is exact.
    pub reference_altitude: f64,
    /// Turbulence band; the Dryden gust RMS is scaled from this band and
    /// modulated by `gust_magnitude` / `gust_frequency`.
    pub turbulence: TurbulenceLevel,
    /// Integral length scales `(longitudinal, lateral, vertical)` in metres —
    /// the two-axis tuple the agent observes for gust decorrelation.
    pub length_scales: Vector3<f64>,
    /// Gust envelope frequency (Hz): how fast the gust RMS walks (0.2 ≈ one
    /// gust every 5 s). Drives the Ornstein–Uhlenbeck envelope.
    pub gust_frequency: f64,
    /// Peak gust magnitude (m/s) the envelope modulates to (~3·σ_u).
    pub gust_magnitude: f64,
    /// Target rain intensity `[0, 1]` for the active scene.
    pub rain_intensity: f64,
    /// Target visibility (m) for the active scene.
    pub visibility: f64,
    /// Target updraft (m/s, positive = up; may be negative = downdraft).
    pub updraft_strength: f64,
    /// Target precipitation for the active scene.
    pub precipitation: PrecipitationType,
    /// Seconds taken to ramp rain/visibility/updraft toward the scene target.
    pub transition_time: f64,

    // -- Reward shaping weights (all ≥ 0; each penalty ≤ 0) --
    /// Coefficient of the severity/procipitation weather-penetration penalty.
    pub w_weather: f64,
    /// Coefficient of the gust-RMS turbulence penalty.
    pub w_turbulence: f64,
    /// Coefficient of the reduced-visibility penalty.
    pub w_visibility: f64,
    /// Coefficient of the steady-wind (crosswind/headwind loading) penalty.
    pub w_wind: f64,

    // -- Extreme-weather termination --
    /// Master switch for the weather-based episode `done` signals.
    pub extreme_weather_termination: bool,
    /// Instantaneous 3-axis gust magnitude (m/s) above which the episode ends.
    pub gust_termination_limit: f64,
    /// Visibility (m) below which exposure begins counting toward termination.
    pub min_visibility: f64,
    /// Seconds of continuous sub-`min_visibility` flight before termination.
    pub visibility_timeout: f64,
    /// Seconds of continuous Severe weather before termination.
    pub severe_exposure_limit: f64,

    // -- Evasive maneuver (agent action) --
    /// How long (s) a `trigger_evasive_maneuver()` command mitigates exposure.
    pub evasive_duration: f64,
    /// Gust-RMS multiplier while an evasive maneuver is active (e.g. 0.4 =
    /// the maneuver finds 60 % smoother air).
    pub evasive_sigma_factor: f64,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        WeatherConfig::from_preset(WeatherPreset::Clear, 0)
    }
}

impl WeatherConfig {
    /// Build a config from a named profile (severity, wind, rain, visibility,
    /// turbulence, updraft and precipitation are all consistent).
    pub fn from_preset(preset: WeatherPreset, seed: u64) -> Self {
        let (severity, wind, rain, visibility, turb, gust, updraft, precip, shear) = match preset {
            WeatherPreset::Clear => (
                WeatherSeverity::Clear,
                2.0,
                0.0,
                20_000.0,
                TurbulenceLevel::Light,
                4.5,
                0.0,
                PrecipitationType::None,
                false,
            ),
            WeatherPreset::LightTurb => (
                WeatherSeverity::Light,
                5.0,
                0.05,
                12_000.0,
                TurbulenceLevel::Light,
                7.5,
                1.0,
                PrecipitationType::None,
                false,
            ),
            WeatherPreset::Rain => (
                WeatherSeverity::Moderate,
                10.0,
                0.5,
                5_000.0,
                TurbulenceLevel::Moderate,
                13.5,
                2.5,
                PrecipitationType::Rain,
                true,
            ),
            WeatherPreset::Storm => (
                WeatherSeverity::Severe,
                18.0,
                0.8,
                2_500.0,
                TurbulenceLevel::Severe,
                21.0,
                5.0,
                PrecipitationType::Hail,
                true,
            ),
            WeatherPreset::ExtremeStorm => (
                WeatherSeverity::Severe,
                25.0,
                1.0,
                1_200.0,
                TurbulenceLevel::Extreme,
                30.0,
                8.0,
                PrecipitationType::Hail,
                true,
            ),
        };
        Self {
            seed,
            deterministic: false,
            auto_change_interval: DEFAULT_AUTO_CHANGE_INTERVAL,
            severity,
            mean_wind_speed: wind,
            wind_direction_deg: 0.0,
            wind_shear: shear,
            reference_altitude: 800.0,
            turbulence: turb,
            length_scales: Vector3::new(533.0, 533.0, 266.5),
            gust_frequency: 0.2,
            gust_magnitude: gust,
            rain_intensity: rain,
            visibility,
            updraft_strength: updraft,
            precipitation: precip,
            transition_time: 10.0,
            w_weather: 1.0,
            w_turbulence: 2.0,
            w_visibility: 1.5,
            w_wind: 0.5,
            extreme_weather_termination: false,
            gust_termination_limit: 35.0,
            min_visibility: 500.0,
            visibility_timeout: 30.0,
            severe_exposure_limit: 120.0,
            evasive_duration: 6.0,
            evasive_sigma_factor: 0.4,
        }
    }

    /// Builder: override the seed (re-rolls everything).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Builder: switch deterministic / stochastic recipe.
    pub fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.deterministic = deterministic;
        self
    }

    /// Builder: set the auto-change interval (seconds).
    pub fn with_auto_change(mut self, seconds: f64) -> Self {
        self.auto_change_interval = seconds.max(0.0);
        self
    }

    /// Builder: override the overall severity band.
    pub fn with_severity(mut self, severity: WeatherSeverity) -> Self {
        self.severity = severity;
        self
    }
}

