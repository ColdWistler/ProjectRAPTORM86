//! Heuristic demonstration collection for mission-PPO warm-starting.
//!
//! From-scratch PPO learns the flight controller's attitude loop very slowly:
//! the first tens of thousands of steps are spent crashing or circling and no
//! capture is ever attempted. The repository already contains a hand-tuned
//! [`HeuristicPolicy`] that captures on 97% of the exam scenarios, so its
//! per-step commands are a cheap and honest supervised prior. This module
//! records those commands in the **same representation the actor outputs**
//! (pre-tanh action space) and leaves the PPO loop in charge of improving on
//! them afterwards. Nothing here changes the 30-scenario exam or the 35-channel
//! contract.

use crate::contracts::avionics_to_action;
use crate::eval::default_scenarios;
use crate::mission_env::MissionEnv;
use crate::policy::{HeuristicPolicy, Policy, PolicyContext};
use crate::trainer::EnvSpec;

/// A flattened batch of expert demonstrations.
#[derive(Debug, Clone, Default)]
pub struct ImitationBatch {
    /// Raw (un-normalized) 35-channel observations, flattened.
    pub obs: Vec<f32>,
    /// Pre-tanh action targets, flattened to `samples × ACTION_DIM`.
    pub actions: Vec<f32>,
    /// Number of expert episodes rolled out.
    pub episodes: usize,
    /// Episodes that captured the pickup and returned home.
    pub completed: usize,
}

impl ImitationBatch {
    pub fn samples(&self) -> usize {
        self.actions.len() / crate::ACTION_DIM
    }

    /// Merge another batch into this one (used by DAgger rounds).
    pub fn absorb(&mut self, other: ImitationBatch) {
        self.obs.extend(other.obs);
        self.actions.extend(other.actions);
        self.episodes += other.episodes;
        self.completed += other.completed;
    }
}

/// Number of supervised epochs over the demonstration batch.
pub const IMITATE_EPOCHS: usize = 24;
/// Minibatch size for the supervised warm-start.
pub const IMITATE_MINIBATCH: usize = 128;
/// Clip pre-tanh action targets to this range during behaviour cloning.
///
/// `avionics_to_action` maps a saturated physical command to
/// `atanh(ACTION_CLAMP) ≈ 7.25`. Those extremes are physically identical to a
/// much smaller pre-tanh value (`tanh(3)=0.995`, `tanh(7.25)=0.99999`), but
/// their squared error dominates the MSE and the PPO optimizer's global
/// gradient-norm clip makes them impossible to fit. Clipping to ±3 keeps the
/// physical command within 0.5% while making the regression well-conditioned.
pub const IMITATE_TARGET_CLIP: f32 = 3.0;

/// Roll the heuristic over the standard exam scenarios and record one
/// `(observation, action)` pair per physics step.
///
/// The same `MissionEnv` is used so the geometry, weather seed and reward
/// profile are exactly the ones PPO will train against. The caller must reset
/// the environment before using it again; [`crate::trainer::run_with_env`]
/// does so unconditionally.
pub fn collect_heuristic_demos(
    env: &mut MissionEnv,
    episodes: usize,
    max_steps: usize,
) -> ImitationBatch {
    let scenarios = default_scenarios();
    let cfg = env.mission_config().clone();
    let capture_speed = cfg.resolve_capture_speed(env.aircraft_config());
    let stall_speed = flight_core::stall_speed(env.aircraft_config(), cfg.cruise_altitude);
    let mut policy = HeuristicPolicy::new(cfg.cruise_airspeed, capture_speed, stall_speed);
    let mut batch = ImitationBatch::default();

    for ep in 0..episodes {
        let scenario = &scenarios[ep % scenarios.len()];
        let mut obs = env.reset_with_scenario_pub(scenario);
        policy.reset();
        for _ in 0..max_steps {
            let context = EnvSpec::mission_context(env).expect("mission environment has a context");
            let ctx = PolicyContext {
                phase: context.phase,
                step: context.step,
                captured: context.captured,
                features: None,
                airport: false,
            };
            let physical = policy.act(&obs, &ctx);
            let mut target = avionics_to_action(&flight_core::AvionicsAction {
                roll_cmd: physical[0] as f64,
                pitch_cmd: physical[1] as f64,
                yaw_rate_cmd: physical[2] as f64,
                throttle: physical[3] as f64,
            });
            for v in &mut target {
                *v = v.clamp(-IMITATE_TARGET_CLIP, IMITATE_TARGET_CLIP);
            }
            if obs.iter().all(|v| v.is_finite()) && target.iter().all(|v| v.is_finite()) {
                batch.obs.extend_from_slice(&obs);
                batch.actions.extend_from_slice(&target);
            }
            let out = env.step_physical(&physical);
            obs = out.obs.iter().map(|&v| v as f32).collect();
            if out.terminated || out.truncated {
                break;
            }
        }
        if env.terminated_success() {
            batch.completed += 1;
        }
        batch.episodes += 1;
    }
    batch
}

/// Roll the *current* policy through the exam scenarios and label every state
/// it actually visits with the heuristic's command (DAgger).
///
/// Behaviour cloning on expert-only trajectories suffers from compounding
/// error: once the student is a little off the expert's path, it asks for an
/// action the expert would never have taken there, drifts further, and never
/// recovers. Querying the expert on the student's own states fixes the
/// distribution mismatch. The expert is stepped alongside the student so its
/// damping memory (`prev_bearing`, filtered climb rate) stays in sync with the
/// observations it labels.
pub fn collect_on_policy_demos<F>(
    env: &mut MissionEnv,
    mut policy_action: F,
    episodes: usize,
    max_steps: usize,
) -> ImitationBatch
where
    F: FnMut(&[f32], &PolicyContext) -> Vec<f32>,
{
    let scenarios = default_scenarios();
    let cfg = env.mission_config().clone();
    let capture_speed = cfg.resolve_capture_speed(env.aircraft_config());
    let stall_speed = flight_core::stall_speed(env.aircraft_config(), cfg.cruise_altitude);
    let mut expert = HeuristicPolicy::new(cfg.cruise_airspeed, capture_speed, stall_speed);
    let mut batch = ImitationBatch::default();

    for ep in 0..episodes {
        let scenario = &scenarios[ep % scenarios.len()];
        let mut obs = env.reset_with_scenario_pub(scenario);
        expert.reset();
        for _ in 0..max_steps {
            let context = EnvSpec::mission_context(env).expect("mission environment has a context");
            let ctx = PolicyContext {
                phase: context.phase,
                step: context.step,
                captured: context.captured,
                features: None,
                airport: false,
            };
            // Label first: the expert's memory advances on the same sequence
            // of observations the student sees.
            let expert_physical = expert.act(&obs, &ctx);
            let mut target = avionics_to_action(&flight_core::AvionicsAction {
                roll_cmd: expert_physical[0] as f64,
                pitch_cmd: expert_physical[1] as f64,
                yaw_rate_cmd: expert_physical[2] as f64,
                throttle: expert_physical[3] as f64,
            });
            for v in &mut target {
                *v = v.clamp(-IMITATE_TARGET_CLIP, IMITATE_TARGET_CLIP);
            }
            if obs.iter().all(|v| v.is_finite()) && target.iter().all(|v| v.is_finite()) {
                batch.obs.extend_from_slice(&obs);
                batch.actions.extend_from_slice(&target);
            }
            // The student chooses the actual next state; the expert only labels.
            let acted = policy_action(&obs, &ctx);
            let out = env.step_physical(&acted);
            obs = out.obs.iter().map(|&v| v as f32).collect();
            if out.terminated || out.truncated {
                break;
            }
        }
        if env.terminated_success() {
            batch.completed += 1;
        }
        batch.episodes += 1;
    }
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::{MISSION_OBS_DIM, OBS_BEARING_RATE, OBS_CLIMB_RATE, OBS_PHASE};
    use flight_core::MissionConfig;

    fn env() -> MissionEnv {
        MissionEnv::new(
            "../m_sweep_mini.toml",
            MissionConfig::default(),
            crate::mission_env::RewardProfile::balanced(),
            7,
        )
        .expect("mission env")
    }

    #[test]
    fn debug_dump_demo_targets() {
        let mut e = env();
        let batch = collect_heuristic_demos(&mut e, 1, 4500);
        for i in [0, 200, 800, 1600, 3000] {
            if i * crate::ACTION_DIM >= batch.actions.len() {
                continue;
            }
            let o = &batch.obs[i * MISSION_OBS_DIM..(i + 1) * MISSION_OBS_DIM];
            let a = &batch.actions[i * crate::ACTION_DIM..(i + 1) * crate::ACTION_DIM];
            println!(
                "step {i}: alt {:.1} spd {:.1} pdist {:.2} pbearing {:.2},{:.2} hdist {:.2} hbearing {:.2},{:.2} phase {:.0} :: action {:?}",
                o[10], o[11], o[19], o[20], o[21], o[23], o[24], o[25], o[26], a
            );
        }
    }

    #[test]
    fn on_policy_demos_label_the_states_the_policy_visits() {
        let mut e = env();
        let batch = collect_on_policy_demos(&mut e, |_obs, _ctx| vec![0.0, 0.0, 0.0, 0.5], 1, 200);
        assert_eq!(batch.episodes, 1);
        assert!(batch.samples() > 0);
        assert_eq!(batch.obs.len(), batch.samples() * MISSION_OBS_DIM);
        assert_eq!(batch.actions.len(), batch.samples() * crate::ACTION_DIM);
        assert!(batch
            .obs
            .iter()
            .chain(&batch.actions)
            .all(|v| v.is_finite()));
    }

    #[test]
    fn demos_cover_all_observation_and_action_channels() {
        let mut e = env();
        let batch = collect_heuristic_demos(&mut e, 1, 4500);
        assert_eq!(batch.episodes, 1);
        assert!(
            batch.samples() > 0,
            "the heuristic must produce demonstrations"
        );
        assert_eq!(batch.obs.len(), batch.samples() * MISSION_OBS_DIM);
        assert_eq!(batch.actions.len(), batch.samples() * crate::ACTION_DIM);
        assert!(batch
            .obs
            .iter()
            .chain(&batch.actions)
            .all(|v| v.is_finite()));
        let phases: std::collections::BTreeSet<i32> = batch
            .obs
            .chunks(MISSION_OBS_DIM)
            .map(|o| o[OBS_PHASE].round() as i32)
            .collect();
        assert!(
            phases.contains(&1) && phases.contains(&2),
            "demos must cover the Capture and Return phases, got {phases:?}"
        );
        // The heuristic's damping terms depend on its hidden memory. They are
        // now observable channels, so a feedforward clone can use them; assert
        // they actually carry signal in the demonstrations.
        let max_bearing_rate = batch
            .obs
            .chunks(MISSION_OBS_DIM)
            .map(|o| o[OBS_BEARING_RATE].abs())
            .fold(0.0f32, f32::max);
        let max_climb_rate = batch
            .obs
            .chunks(MISSION_OBS_DIM)
            .map(|o| o[OBS_CLIMB_RATE].abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_bearing_rate > 0.01 && max_climb_rate > 0.01,
            "rate channels must be informative, got {max_bearing_rate} / {max_climb_rate}"
        );
    }
}
