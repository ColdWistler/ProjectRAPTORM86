use nalgebra::{DVector, Vector3};

use super::{
    turbulence_sigma_u, PrecipitationType, TurbulenceLevel, WeatherSeverity, REFERENCE_SHEAR_GRADIENT,
    REFERENCE_TURBULENCE_SIGMA, REFERENCE_VISIBILITY, WEATHER_OBS_DIM,
};


/// Snapshot of the weather the RL agent observes on one step. All vectors in
/// the Earth NED frame; `visibility` in metres; `updraft_strength` positive =
/// up. The identical data is packed into the flat
/// [`WEATHER_OBS_DIM`]-channel array [`WeatherSystem::observation_array`].
#[derive(Debug, Clone)]
pub struct WeatherObservation {
    /// Total wind (steady + gusts + agent offset) in the NED frame (m/s).
    pub wind: Vector3<f64>,
    /// Current turbulence band index (`TurbulenceLevel::Light = 0` … `Extreme = 3`).
    pub turbulence_level: i32,
    /// Effective gust RMS σ_u (m/s).
    pub gust_rms: f64,
    /// Rain intensity `[0, 1]`.
    pub rain_intensity: f64,
    /// Visibility distance (m).
    pub visibility: f64,
    /// Wind-shear gradient magnitude `|dW/dh|` in `(m/s)/m`.
    pub shear_gradient: f64,
    /// Updraft strength (m/s, positive = up, negative = downdraft).
    pub updraft_strength: f64,
    /// Current precipitation type.
    pub precipitation: PrecipitationType,
    /// Current overall severity.
    pub severity: WeatherSeverity,
    /// Steady wind speed of the active scene (m/s).
    pub wind_speed: f64,
    /// Simulation time elapsed in this episode (s).
    pub timestamp: f64,
}

/// Running min/max normaliser for the weather observation vector. Keeps
/// per-channel `[min, max]` so the agent input lands in `[0, 1]`; seeded with
/// documented physical bounds and updated online from observed values.
#[derive(Debug, Clone)]
pub struct ObservationNormalizer {
    min: [f64; WEATHER_OBS_DIM],
    max: [f64; WEATHER_OBS_DIM],
}

/// Physical default observation bounds (wind ±30 m/s, updraft ±20 m/s).
pub const DEFAULT_NORMALIZER_MIN: [f64; WEATHER_OBS_DIM] = [
    -30.0, -30.0, -30.0, 0.0, 0.0, 0.0, 0.0, -20.0, 0.0, 0.0, 0.0, 0.0,
];
/// Physical default observation bounds (upper).
pub const DEFAULT_NORMALIZER_MAX: [f64; WEATHER_OBS_DIM] = [
    30.0, 30.0, 30.0, 1.0, 1.0, 1.0, 1.0, 20.0, 1.0, 1.0, 1.0, 1.0,
];

impl ObservationNormalizer {
    /// Start from the documented physical bounds in
    /// [`DEFAULT_NORMALIZER_MIN`] / [`DEFAULT_NORMALIZER_MAX`].
    pub fn from_default_bounds() -> Self {
        Self {
            min: DEFAULT_NORMALIZER_MIN,
            max: DEFAULT_NORMALIZER_MAX,
        }
    }

    /// Start from a compact `[[min0, max0], …]` bound table.
    pub fn from_bounds(min: [f64; WEATHER_OBS_DIM], max: [f64; WEATHER_OBS_DIM]) -> Self {
        Self { min, max }
    }

    /// Fold one observation into the running min/max.
    pub fn update(&mut self, obs: &[f64; WEATHER_OBS_DIM]) {
        for ((lo, hi), &value) in self.min.iter_mut().zip(self.max.iter_mut()).zip(obs) {
            *lo = lo.min(value);
            *hi = hi.max(value);
        }
    }

    /// Normalise one observation to `[0, 1]` per channel (one-hot / already
    /// unit channels pass through unchanged).
    pub fn normalize(&self, obs: &[f64; WEATHER_OBS_DIM]) -> [f64; WEATHER_OBS_DIM] {
        let mut out = [0.0; WEATHER_OBS_DIM];
        for i in 0..WEATHER_OBS_DIM {
            let lo = self.min[i];
            let hi = self.max[i];
            out[i] = if (hi - lo).abs() < 1e-9 {
                0.0
            } else {
                ((obs[i] - lo) / (hi - lo)).clamp(0.0, 1.0)
            };
        }
        out
    }

    pub fn min(&self) -> &[f64; WEATHER_OBS_DIM] {
        &self.min
    }

    pub fn max(&self) -> &[f64; WEATHER_OBS_DIM] {
        &self.max
    }

    pub fn reset(&mut self) {
        *self = Self::from_default_bounds();
    }
}


impl From<&WeatherObservation> for Vec<f32> {
    fn from(o: &WeatherObservation) -> Self {
        let [r, s, h] = o.precipitation.one_hot();
        vec![
            o.wind.x as f32,
            o.wind.y as f32,
            o.wind.z as f32,
            (o.gust_rms / REFERENCE_TURBULENCE_SIGMA).clamp(0.0, 1.0) as f32,
            o.rain_intensity.clamp(0.0, 1.0) as f32,
            (o.visibility / REFERENCE_VISIBILITY).clamp(0.0, 1.0) as f32,
            (o.shear_gradient.abs() / REFERENCE_SHEAR_GRADIENT).clamp(0.0, 1.0) as f32,
            o.updraft_strength as f32,
            r as f32,
            s as f32,
            h as f32,
            o.severity.normalized() as f32,
        ]
    }
}

impl From<&WeatherObservation> for DVector<f32> {
    fn from(o: &WeatherObservation) -> Self {
        DVector::from(Vec::<f32>::from(o))
    }
}

