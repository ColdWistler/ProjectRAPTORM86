#![allow(unused_imports)]
//! Training loop and environment plumbing.
//!
//! [`run`] is the generic (backend-agnostic) training loop over an
//! [`EnvSpec`] (by default the [`AvionicsEnv`] wrapper around
//! [`AvionicsEnvironment`]):
//!
//! 1. **Rollout**: collect `rollout_steps` transitions, observing the
//!    normalizer during resets, sampling stochastic actions host-side.
//! 2. **Values**: predict V(s) for the whole normalized batch and for the
//!    trailing observation, then compute GAE advantages host-side.
//! 3. **Update**: one [`Algorithm::update`] pass over shuffled minibatches.
//! 4. Periodically evaluate and save a checkpoint
//!    (weights + JSON configs; optimizer state is not persisted in v1).

use crate::algo::{make_algorithm, AlgoSpec, Algorithm, UpdateBatch, UpdateStats};
use crate::buffer::{RolloutBuffer, Transition};
use crate::contracts::action_to_avionics;
use crate::gae::compute_gae;
use crate::net::NetConfig;
use crate::normalize::RunningNormalizer;
use crate::ppo::PpoConfig;
use crate::telemetry::{
    EnvSummary, EpisodeRecord, IterationRecord, RunMeta, TelemetryConfig, TelemetryWriter,
    WeatherSummary,
};
use crate::tracer::TraceConfig;
use crate::{ACTION_DIM, AVIONICS_OBS_DIM};
use burn::tensor::backend::AutodiffBackend;
use flight_core::{
    AvionicsEnvironment, EnvConfig, FlightFrame, TerminationReason, WeatherObservation,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Outcome of a single environment step (generic over the concrete env).
#[derive(Debug, Clone)]
pub struct StepOutcome {
    /// Next observation.
    pub obs: Vec<f64>,
    /// Scalar reward (before any crash penalty).
    pub reward: f64,
    /// Episode ended by termination (crash).
    pub terminated: bool,
    /// Episode ended by exhausting the step budget.
    pub truncated: bool,
}

/// Minimal environment interface the trainer needs.
pub trait EnvSpec {
    /// Observation dimension.
    fn obs_dim(&self) -> usize;
    /// Action dimension.
    fn action_dim(&self) -> usize;
    /// Reset to a fresh episode; returns the initial observation.
    fn reset(&mut self) -> Vec<f64>;
    /// Apply a continuous action (tanh-space), advancing the sim one `dt`.
    fn step(&mut self, action: &[f32]) -> StepOutcome;
    /// Penalty added when a step ends in termination (≤ 0).
    fn terminal_penalty(&self) -> f64;
    fn crash_penalty(&self) -> f64 {
        self.terminal_penalty()
    }
    /// Target cruise altitude (m) — used by the evaluator.
    fn target_altitude(&self) -> f64;
    /// Target cruise airspeed (m/s) — used by the evaluator.
    fn target_airspeed(&self) -> f64;

    /// Ground-truth flight state for visualising the current step.
    ///
    /// Defaults to `None` because the observation vector is all an RL
    /// algorithm is strictly entitled to: it carries the noisy sensor bus and
    /// nothing else, so an env that exposes only `obs` (a bandit, a toy grid,
    /// a wrapped third-party gym) needs no work to satisfy this trait.
    ///
    /// Environments that *can* report state — anything wrapping a physics
    /// simulator — should override it so a live viewer can draw what is
    /// happening. See [`flight_core::FlightFrame`].
    fn frame(&self) -> Option<flight_core::FlightFrame> {
        None
    }

    /// Terrain elevation treated as ground impact (m).
    ///
    /// Only used to name an episode's termination cause in telemetry; the env
    /// itself owns the actual crash test.
    fn ground_altitude(&self) -> f64 {
        0.0
    }

    /// Structured weather observation for the current step, if the env has a
    /// weather system.
    ///
    /// Defaults to `None`, matching [`Self::frame`]: a generic env has no
    /// weather, and the trainer simply omits the weather block.
    fn weather(&self) -> Option<WeatherObservation> {
        None
    }

    /// Active weather termination reason, if the weather system ended the
    /// episode. [`TerminationReason::None`] means benign weather.
    fn weather_termination(&self) -> Option<TerminationReason> {
        None
    }

    fn mission_context(&self) -> Option<flight_core::MissionContext> {
        None
    }
}

/// The default training target: `flight_core::AvionicsEnvironment`.
pub struct AvionicsEnv {
    inner: AvionicsEnvironment,
}

impl AvionicsEnv {
    /// Load the aircraft config and build an avionics environment with the
    /// given physics step and episode budget.
    pub fn new(
        config_path: &str,
        dt: f64,
        max_steps: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let env = AvionicsEnvironment::with_config(
            config_path,
            EnvConfig {
                dt,
                max_steps,
                ..Default::default()
            },
        )?;
        Ok(Self { inner: env })
    }
}

impl EnvSpec for AvionicsEnv {
    fn obs_dim(&self) -> usize {
        AVIONICS_OBS_DIM
    }

    fn action_dim(&self) -> usize {
        ACTION_DIM
    }

    fn reset(&mut self) -> Vec<f64> {
        self.inner.reset().0.to_vec()
    }

    fn step(&mut self, action: &[f32]) -> StepOutcome {
        let out = self.inner.step(action_to_avionics(action));
        StepOutcome {
            obs: out.observation.to_vec(),
            reward: out.reward,
            terminated: out.terminated,
            truncated: out.truncated,
        }
    }

    fn terminal_penalty(&self) -> f64 {
        self.inner.terminal_penalty()
    }

    fn target_altitude(&self) -> f64 {
        self.inner.config.target_altitude
    }

    fn target_airspeed(&self) -> f64 {
        self.inner.config.target_airspeed
    }

    fn frame(&self) -> Option<flight_core::FlightFrame> {
        Some(self.inner.frame())
    }

    fn ground_altitude(&self) -> f64 {
        self.inner.config.ground_altitude
    }

    fn weather(&self) -> Option<WeatherObservation> {
        self.inner.weather.as_ref().map(|wx| wx.observation())
    }

    fn weather_termination(&self) -> Option<TerminationReason> {
        self.inner.weather.as_ref().map(|wx| wx.termination())
    }
}

/// Trainer-level hyper-parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerConfig {
    /// Number of PPO iterations (rollout + update).
    pub iterations: usize,
    /// Steps collected per iteration (episodes continue across the boundary).
    pub rollout_steps: usize,
    /// Per-episode step budget.
    pub env_max_steps: usize,
    /// Physics time step per env step (seconds).
    pub env_dt: f64,
    /// Expert episodes to roll out before mission PPO (0 disables warm-start).
    /// Only used by mission training with an algorithm that implements
    /// [`Algorithm::imitate`](crate::algo::Algorithm::imitate).
    pub imitate_episodes: usize,
    /// Number of DAgger rounds after the initial cloning pass. Each round
    /// rolls the current policy, labels the states it visits with the
    /// heuristic, and retrains on the combined batch. 0 disables DAgger.
    pub dagger_rounds: usize,
    /// Freeze observation statistics after the supervised warm-start.
    ///
    /// PPO rollouts visit a different state distribution than the heuristic
    /// demos (especially early on, when the cloned policy is still imperfect).
    /// Letting the running normalizer follow that distribution shifts the
    /// actor's inputs out of the coordinate system it was cloned in and can
    /// destroy the warm start within a few iterations. Freezing keeps training
    /// and evaluation in one frame. Off by default for from-scratch runs.
    pub freeze_normalizer: bool,
    /// Seed for the agent RNG + deterministic net init.
    pub seed: u64,
    /// Save a checkpoint every N iterations (0 = never).
    pub save_every: usize,
    /// Print per-iteration stats every N iterations (0 = silent).
    pub print_every: usize,
    /// Run this many deterministic eval episodes every `eval_every`.
    pub eval_episodes: usize,
    /// Evaluate every N iterations (0 = never).
    pub eval_every: usize,
    /// Directory for checkpoints.
    pub checkpoint_dir: String,
    /// Decision tracing configuration (gradient×input attributions per iteration).
    #[serde(default)]
    pub decision_trace: TraceConfig,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            iterations: 300,
            rollout_steps: 2048,
            env_max_steps: 2000,
            env_dt: 1.0 / 30.0,
            imitate_episodes: 0,
            dagger_rounds: 0,
            freeze_normalizer: false,
            seed: 42,
            save_every: 100,
            print_every: 1,
            eval_episodes: 3,
            eval_every: 100,
            checkpoint_dir: "checkpoints".to_string(),
            decision_trace: TraceConfig::default(),
        }
    }
}
