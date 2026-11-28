//! # RL-Ready Weather System
//!
//! A stochastic, seed-reproducible **weather and turbulence layer** for the
//! fixed-wing flight dynamics engine, designed as an observation/reward source
//! for Rust reinforcement-learning agents (tch-rs, rust-rl, custom PPO/A2C, …).
//!
//! The weather system stacks on top of the Dryden turbulence model in
//! [`crate::wind`]:
//!
//! * **Steady wind** with power-law altitude shear (boundary layer).
//! * **Dryden-style time-correlated gusts** (AR-1 spectral shaping), whose
//!   RMS envelope is driven by a slow Ornstein–Uhlenbeck random walk at a
//!   configurable `gust_frequency` so "gusts come in waves".
//! * **Precipitation** (rain / snow / hail), reduced **visibility**, and
//!   **updraft/downdraft** vertical wind that observably shear the flow.
//!
//! The whole field is driven by a [`rand::SeedableRng`] stream so any two runs
//! with the same seed produce byte-identical wind — the reproducibility RL
//! experiment comparison needs. Two recipe modes are provided:
//!
//! * `deterministic = true` — a **fixed pattern** for the whole episode:
//!   same seed = the exact same weather time-series every episode restart
//!   (perfect A/B agent comparison).
//! * `deterministic = false` — weather re-rolls to a new scene every
//!   `auto_change_interval` seconds; still fully reproducible (same RNG
//!   stream), but exercises the agent across varying conditions.
//!
//! For curriculum learning a [`WeatherCurriculum`] climbs through
//! clear → light turbulence → rain → storm phases, and `WeatherConfig::from_preset`
//! provides fixed stress-test profiles (e.g. [`WeatherPreset::ExtremeStorm`]).
//!
//! # Frames & units
//! All winds are in the Earth **NED** frame `(north, east, down)` in m/s,
//! matching [`crate::wind::WindEnvironment`] and [`crate::AircraftState`].
//! Updraft strength is reported as *positive = up* (NED down component is
//! negated for the vertical). Visibility is in metres, `rain_intensity` and all
//! `*_01` normalized observations in `[0, 1]`.
//!
//! # Observation (RL)
//! [`WeatherSystem::observation_array`] packages a fixed 12-channel vector
//! (see [`WEATHER_OBS_DIM`] and the channel table on
//! [`WeatherObservation`]); [`WeatherSystem::to_dvector`] yields an
//! `nalgebra::DVector<f32>` for tensor-backed RL libraries, and
//! [`ObservationNormalizer`] tracks running min/max for input scaling.
//!
//! # Standards references
//! - Turbulence spectra — MIL-F-8785C / MIL-HDBK-1797 (Dryden), implemented in
//!   [`crate::wind`]; severe/extreme bands extend the standard categories to
//!   UAV-stress-test magnitudes.
//! - Boundary-layer shear — power-law `V(h) = V_ref·(h/h_ref)^p` profile, p≈0.2
//!   over open terrain (ESDU micrometeorology).
//! - Reward shaping follows the standard RL flight-env structure: negative
//!   penalties for weather penetration (see the `*_penalty` methods).

mod config;
mod curriculum;
mod observation;
mod system;

pub use config::*;
pub use curriculum::*;
pub use observation::*;
pub use system::*;

#[cfg(test)]
mod tests;
