#![allow(unused_imports)]
use super::env::EnvSpec;
use crate::algo::Algorithm;
use crate::normalize::RunningNormalizer;
use crate::telemetry::{EnvSummary, WeatherSummary};
use burn::tensor::backend::AutodiffBackend;
use flight_core::{FlightFrame, TerminationReason, WeatherObservation};
use serde::Serialize;
use std::path::PathBuf;

/// Aggregated evaluation metrics.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct EvalMetrics {
    /// Mean per-step |baro_altitude − target| over all eval steps.
    pub alt_err: f32,
    /// Mean per-step |airspeed_indicated − target| over all eval steps.
    pub spd_err: f32,
    /// Mean per-episode cumulative reward (crash penalties included).
    pub total_reward: f32,
    /// Number of episodes that ended by crashing.
    pub crashes: usize,
    /// Number of episodes evaluated.
    pub episodes: usize,
    /// Mean steps per episode.
    pub mean_steps: f32,
}

/// Aggregated per-rollout statistics (rewards, episodes, throughput).
#[derive(Debug, Clone, Copy, Default)]
pub struct RolloutStats {
    /// Total reward over the rollout (crash penalties included).
    pub reward_sum: f64,
    /// Episodes finished this rollout (crash or step-budget).
    pub completed_episodes: usize,
    /// Of the finished episodes, how many ended by crashing.
    pub crash_count: usize,
    /// Sum of steps across finished episodes, for the mean.
    pub episode_len_sum: usize,
}

impl RolloutStats {
    /// Mean per-step reward, crash penalties included.
    pub fn mean_reward_per_step(&self, steps: usize) -> f32 {
        (self.reward_sum / steps.max(1) as f64) as f32
    }

    /// Mean steps per finished episode (episodes may span iteration
    /// boundaries; the length is the whole episode, not the tail in this
    /// rollout).
    pub fn mean_episode_steps(&self) -> f32 {
        (self.episode_len_sum as f64 / self.completed_episodes.max(1) as f64) as f32
    }

    /// Crash rate over finished episodes (0..=1). `0` when nothing finished.
    pub fn crash_rate(&self) -> f32 {
        self.crash_count as f32 / self.completed_episodes.max(1) as f32
    }
}

/// Running count/sum/min/max for one scalar channel.
///
/// Non-finite samples are ignored rather than poisoning the aggregate, so one
/// bad physics step cannot turn a whole iteration's telemetry into `NaN`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Series {
    pub count: u64,
    pub sum: f64,
    pub min: f64,
    pub max: f64,
}

impl Series {
    pub(crate) fn observe(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        if self.count == 0 {
            self.min = v;
            self.max = v;
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
        self.count += 1;
        self.sum += v;
    }

    pub(crate) fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    pub(crate) fn min(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.min
        }
    }

    pub(crate) fn max(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.max
        }
    }
}

/// Accumulates the weather half of the environment telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeatherStats {
    pub(crate) samples: u64,
    wind_speed: Series,
    gust_rms: Series,
    turbulence: Series,
    severity: Series,
    rain: Series,
    visibility: Series,
    updraft_abs: Series,
    shear_abs: Series,
}

impl WeatherStats {
    pub(crate) fn observe(&mut self, wx: &WeatherObservation) {
        self.samples += 1;
        self.wind_speed.observe(wx.wind_speed);
        self.gust_rms.observe(wx.gust_rms);
        self.turbulence.observe(wx.turbulence_level as f64);
        self.severity.observe(wx.severity.index() as f64);
        self.rain.observe(wx.rain_intensity);
        self.visibility.observe(wx.visibility);
        self.updraft_abs.observe(wx.updraft_strength.abs());
        self.shear_abs.observe(wx.shear_gradient.abs());
    }

    pub fn summary(&self) -> Option<WeatherSummary> {
        (self.samples > 0).then(|| WeatherSummary {
            samples: self.samples,
            wind_speed_mean: self.wind_speed.mean(),
            gust_rms_mean: self.gust_rms.mean(),
            gust_rms_max: self.gust_rms.max(),
            turbulence_mean: self.turbulence.mean(),
            severity_mean: self.severity.mean(),
            rain_mean: self.rain.mean(),
            visibility_min: self.visibility.min(),
            updraft_abs_mean: self.updraft_abs.mean(),
            shear_abs_mean: self.shear_abs.mean(),
        })
    }
}

/// Accumulates the flight half of the environment telemetry.
///
/// One instance spans a rollout (for the `env` block on an iteration record);
/// a second spans an episode (for `episodes.jsonl`). Episodes can straddle
/// iteration boundaries, so the episode accumulator lives outside the
/// per-iteration loop.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnvStats {
    pub(crate) samples: u64,
    alt: Series,
    pub(crate) airspeed: Series,
    climb: Series,
    ground_speed: Series,
    roll_abs: Series,
    pitch_abs: Series,
    aoa: Series,
    pub(crate) sideslip_abs: Series,
    pub(crate) wind: Series,
    pub(crate) throttle: Series,
    pub(crate) surface_effort: Series,
    pub(crate) baro_err_abs: Series,
    pub(crate) airspeed_err_abs: Series,
    pub(crate) battery_pct: Series,
    pub(crate) weather: WeatherStats,
}

impl EnvStats {
    pub(crate) fn observe(&mut self, frame: &FlightFrame, weather: Option<&WeatherObservation>) {
        self.samples += 1;
        self.alt.observe(frame.altitude);
        self.airspeed.observe(frame.airspeed);
        self.climb.observe(frame.climb_rate());
        self.ground_speed.observe(frame.ground_speed());
        self.roll_abs.observe(frame.roll.abs());
        self.pitch_abs.observe(frame.pitch.abs());
        self.aoa.observe(frame.alpha);
        self.sideslip_abs.observe(frame.beta.abs());
        self.wind.observe(
            (frame.wind_north * frame.wind_north
                + frame.wind_east * frame.wind_east
                + frame.wind_down * frame.wind_down)
                .sqrt(),
        );
        self.throttle.observe(frame.cmd_throttle);
        self.surface_effort.observe(
            (frame.elevator_deg.abs() + frame.aileron_deg.abs() + frame.rudder_deg.abs()) / 3.0,
        );
        self.baro_err_abs.observe(frame.baro_altitude_error().abs());
        self.airspeed_err_abs.observe(frame.airspeed_error().abs());
        self.battery_pct.observe(frame.battery_pct);
        if let Some(wx) = weather {
            self.weather.observe(wx);
        }
    }

    pub fn summary(&self) -> Option<EnvSummary> {
        (self.samples > 0).then(|| EnvSummary {
            samples: self.samples,
            alt_mean: self.alt.mean(),
            alt_min: self.alt.min(),
            alt_max: self.alt.max(),
            airspeed_mean: self.airspeed.mean(),
            airspeed_min: self.airspeed.min(),
            airspeed_max: self.airspeed.max(),
            climb_mean: self.climb.mean(),
            climb_min: self.climb.min(),
            climb_max: self.climb.max(),
            ground_speed_mean: self.ground_speed.mean(),
            roll_abs_mean: self.roll_abs.mean(),
            pitch_abs_mean: self.pitch_abs.mean(),
            aoa_mean: self.aoa.mean(),
            sideslip_abs_mean: self.sideslip_abs.mean(),
            wind_mean: self.wind.mean(),
            wind_max: self.wind.max(),
            throttle_mean: self.throttle.mean(),
            surface_effort_mean: self.surface_effort.mean(),
            baro_err_abs_mean: self.baro_err_abs.mean(),
            airspeed_err_abs_mean: self.airspeed_err_abs.mean(),
            battery_pct_min: self.battery_pct.min(),
            weather: self.weather.summary(),
        })
    }
}

/// Per-iteration mission counters (telemetry only).
///
/// Counters reset at every iteration boundary; `phase_steps` buckets the
/// mission phases as `[outbound, capture, return]`, with the terminal `Done`
/// phase folded into `return`, so every mission step lands in exactly one
/// bucket.
#[derive(Default)]
pub struct MissionCounters {
    pub(crate) captures: usize,
    pub(crate) returns: usize,
    pub(crate) successes: usize,
    pub(crate) phase_steps: [usize; 3],
}

/// Phase bucket index, delegating to [`flight_core::mission_phase_index`] —
/// the single source of truth shared with the feature channel and stream.
///
/// `Return` and `Done` share bucket 2, restoring the pre-§7 skyhook stats
/// compatibility: [`MissionCounters::phase_steps`] has three buckets and a
/// skyhook step can never index out of range.
pub(crate) fn phase_index(phase: flight_core::MissionPhase) -> usize {
    flight_core::mission_phase_index(phase)
}

/// Human-readable cause for a finished episode, used in `episodes.jsonl`.
///
/// Weather wins over ground impact when both are true on the same step: the
/// extreme-weather limit is the more specific explanation, and the simulator
/// treats it as the terminating condition.
pub(crate) fn episode_termination(
    env: &dyn EnvSpec,
    terminated: bool,
    truncated: bool,
) -> &'static str {
    if truncated {
        return "step_budget";
    }
    if terminated {
        if let Some(reason) = env.weather_termination() {
            if reason != TerminationReason::None {
                return reason.name();
            }
        }
        return "ground_impact";
    }
    "unknown"
}

/// What `run` hands back for tests / the CLI.
/// What `run` hands back for tests / the CLI.
pub struct TrainingOutcome<B: AutodiffBackend<FloatElem = f32>> {
    /// Trained algorithm (final params after all iterations).
    pub algorithm: Box<dyn Algorithm<B>>,
    /// Normalizer with the final running stats.
    pub normalizer: RunningNormalizer,
    /// Last completed eval, if any eval episode ran.
    pub last_eval: Option<EvalMetrics>,
    /// Directory this run's telemetry and stream artifacts live in.
    ///
    /// `None` when telemetry is disabled. Exposed because the run id embeds a
    /// millisecond timestamp and is therefore only knowable from inside the
    /// run — a caller that wants to watch or steer the run has to be told
    /// where it went.
    pub run_dir: Option<std::path::PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_index_agrees_with_core_builder() {
        let phases = [
            flight_core::MissionPhase::Outbound,
            flight_core::MissionPhase::Capture,
            flight_core::MissionPhase::Return,
            flight_core::MissionPhase::Done,
            flight_core::MissionPhase::Approach,
            flight_core::MissionPhase::Landing,
        ];
        for p in phases {
            assert_eq!(
                phase_index(p),
                flight_core::mission_phase_index(p),
                "stats phase_index disagrees with mission_phase_index for {p:?}"
            );
        }
    }

    #[test]
    fn phase_index_keeps_skyhook_done_in_the_return_bucket() {
        // Skyhook stats compatibility: `Done` folds into the return bucket
        // (index 2), the pre-§7 behavior. `MissionCounters::phase_steps` has
        // exactly three buckets, so a skyhook run can never index out of
        // range.
        assert_eq!(phase_index(flight_core::MissionPhase::Outbound), 0);
        assert_eq!(phase_index(flight_core::MissionPhase::Capture), 1);
        assert_eq!(phase_index(flight_core::MissionPhase::Return), 2);
        assert_eq!(phase_index(flight_core::MissionPhase::Done), 2);
    }
}
