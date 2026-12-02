//! Training loop and environment plumbing.
//!
//! [`run`] is the generic (backend-agnostic) training loop over an
//! [`EnvSpec`] (by default the [`AvionicsEnv`] wrapper around
//! [`AvionicsEnvironment`]).

mod checkpoint;
mod env;
mod observer;
mod run;
mod stats;
#[cfg(test)]
mod tests;

pub use checkpoint::{load_checkpoint, save_checkpoint, Checkpoint, CheckpointMeta};
pub use env::{AvionicsEnv, EnvSpec, StepOutcome, TrainerConfig};
pub use observer::TrainObserver;
pub use run::{evaluate, run, run_mission, run_with_env, run_with_observer};
pub use stats::{
    EnvStats, EvalMetrics, MissionCounters, RolloutStats, Series, TrainingOutcome, WeatherStats,
};
