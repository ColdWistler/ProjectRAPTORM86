#![allow(unused_imports)]
use crate::algo::{make_algorithm, AlgoSpec, Algorithm, UpdateBatch, UpdateStats};
use crate::buffer::{RolloutBuffer, Transition};
use crate::contracts::action_to_avionics;
use crate::gae::compute_gae;
use crate::guidelines::Guidelines;
use crate::net::NetConfig;
use crate::normalize::RunningNormalizer;
use crate::telemetry::{
    EnvSummary, EpisodeRecord, IterationRecord, RunMeta, TelemetryConfig, TelemetryWriter,
    WeatherSummary,
};
use crate::tracer::{trace_iteration, Sample, TraceConfig};
use crate::{ACTION_DIM, AVIONICS_OBS_DIM};
use burn::tensor::backend::AutodiffBackend;
use flight_core::FlightFrame;
use std::path::Path;

use super::checkpoint::{save_checkpoint, CheckpointMeta};
use super::env::{AvionicsEnv, EnvSpec, StepOutcome, TrainerConfig};
use super::observer::TrainObserver;
use super::stats::{
    episode_termination, phase_index, EnvStats, EvalMetrics, MissionCounters, RolloutStats,
    TrainingOutcome,
};

/// Run `tcfg.iterations` training iterations on the avionics environment.
///
/// The algorithm is built from `spec` through the [`make_algorithm`]
/// registry, so the loop itself stays algorithm-agnostic. When `telemetry`
/// is enabled, every iteration is appended (flushed) to the run's
/// `metrics.jsonl` and the run manifest (`run.json`) is finished on exit.
#[allow(clippy::too_many_arguments)]
pub fn run<B: AutodiffBackend<FloatElem = f32>>(
    tcfg: &TrainerConfig,
    telemetry: &TelemetryConfig,
    ncfg: &NetConfig,
    spec: &AlgoSpec,
    device: &B::Device,
    config_path: &str,
) -> Result<TrainingOutcome<B>, Box<dyn std::error::Error>> {
    run_with_observer(
        tcfg,
        telemetry,
        ncfg,
        spec,
        device,
        config_path,
        None,
        &mut TrainObserver::disabled(),
    )
}

/// [`run`], with live frame streaming and GUI control enabled.
///
/// The two differ only in what they pass down; the training loop itself is
/// shared so a streamed run trains identically to an unstreamed one.
#[allow(clippy::too_many_arguments)]
pub fn run_with_observer<B: AutodiffBackend<FloatElem = f32>>(
    tcfg: &TrainerConfig,
    telemetry: &TelemetryConfig,
    ncfg: &NetConfig,
    spec: &AlgoSpec,
    device: &B::Device,
    config_path: &str,
    guidelines: Option<Guidelines>,
    obs: &mut TrainObserver,
) -> Result<TrainingOutcome<B>, Box<dyn std::error::Error>> {
    let mut env = AvionicsEnv::new(config_path, tcfg.env_dt, tcfg.env_max_steps)?;
    run_with_env(
        tcfg, telemetry, ncfg, spec, device, None, &mut env, None, None, None, None, None,
        guidelines, obs,
    )
}

/// Rebuild the normalizer over a (possibly DAgger-augmented) demonstration
/// batch and run one supervised pass. Shared by the initial clone and each
/// DAgger round so both use exactly the same coordinate system.
fn train_clone<B: AutodiffBackend<FloatElem = f32>>(
    batch: &crate::imitate::ImitationBatch,
    agent: &mut Box<dyn Algorithm<B>>,
    normalizer: &mut RunningNormalizer,
    obs_dim: usize,
) {
    *normalizer = RunningNormalizer::new(obs_dim);
    for o in batch.obs.chunks_exact(obs_dim) {
        normalizer.observe_f32(o);
    }
    let obs_norm = normalizer.normalize_batch(&batch.obs);
    agent.imitate(
        &obs_norm,
        &batch.actions,
        crate::imitate::IMITATE_EPOCHS,
        crate::imitate::IMITATE_MINIBATCH,
    );
}

/// Train on the 35-channel mission adapter.
///
/// Mission mode used to build the network for the wrong adapter and then hand
/// the trainer the 19-channel [`AvionicsEnv`], panicking on the first
/// normalizer update.
/// The env and its summary are constructed here so the rest of the loop is
/// identical to avionics training.
#[allow(clippy::too_many_arguments)]
pub fn run_mission<B: AutodiffBackend<FloatElem = f32>>(
    tcfg: &TrainerConfig,
    telemetry: &TelemetryConfig,
    ncfg: &NetConfig,
    spec: &AlgoSpec,
    device: &B::Device,
    config_path: &str,
    mission_cfg: &flight_core::MissionConfig,
    reward: &crate::mission_env::RewardProfile,
    specialization: Option<&str>,
    guidelines: Option<Guidelines>,
    obs: &mut TrainObserver,
) -> Result<TrainingOutcome<B>, Box<dyn std::error::Error>> {
    // `--env-dt` is a trainer flag, but mission physics reads the step size
    // from MissionConfig. Carry it across so the CLI flag is not silently
    // ignored (telemetry durations already assume tcfg.env_dt).
    let mut mission_cfg = mission_cfg.clone();
    mission_cfg.dt = tcfg.env_dt;
    let mut env = crate::mission_env::MissionEnv::new(
        config_path,
        mission_cfg.clone(),
        reward.clone(),
        tcfg.seed,
    )?;
    let capture_speed = mission_cfg.resolve_capture_speed(env.aircraft_config());
    let airframe = std::path::Path::new(config_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let mission = crate::contracts::MissionSummary::from_config(
        airframe,
        &mission_cfg,
        capture_speed,
        &reward.name,
    );

    // Optional supervised warm-start. Recording is done here because only the
    // concrete MissionEnv exposes the physical-action step a hand-tuned policy
    // needs; run_with_env stays agnostic of the environment implementation.
    let mut imitation = if tcfg.imitate_episodes > 0 {
        Some(crate::imitate::collect_heuristic_demos(
            &mut env,
            tcfg.imitate_episodes,
            mission_cfg.max_steps,
        ))
    } else {
        None
    };

    // DAgger: clone the expert, fly the student, then label the states the
    // student actually visits. This repairs the distribution mismatch that
    // makes expert-only behaviour cloning drift off the exam paths.
    let mut pretrained: Option<Box<dyn Algorithm<B>>> = None;
    if tcfg.dagger_rounds > 0 {
        if let Some(batch) = imitation.as_mut() {
            let mut agent = make_algorithm(spec, ncfg, tcfg.seed, device);
            let mut norm = RunningNormalizer::new(ncfg.obs_dim);
            train_clone(batch, &mut agent, &mut norm, ncfg.obs_dim);
            for round in 0..tcfg.dagger_rounds {
                let extra = {
                    let snapshot = norm.clone();
                    let a: &dyn Algorithm<B> = agent.as_ref();
                    crate::imitate::collect_on_policy_demos(
                        &mut env,
                        |obs, _ctx| {
                            let x = snapshot.normalize_f32(obs);
                            let tanh = a.deterministic_action(&x);
                            let physical = action_to_avionics(&tanh);
                            vec![
                                physical.roll_cmd as f32,
                                physical.pitch_cmd as f32,
                                physical.yaw_rate_cmd as f32,
                                physical.throttle as f32,
                            ]
                        },
                        tcfg.imitate_episodes,
                        mission_cfg.max_steps,
                    )
                };
                batch.absorb(extra);
                train_clone(batch, &mut agent, &mut norm, ncfg.obs_dim);
                println!(
                    "[rl_agent] dagger   round {}/{}  {} samples",
                    round + 1,
                    tcfg.dagger_rounds,
                    batch.samples()
                );
            }
            pretrained = Some(agent);
        }
    }

    run_with_env(
        tcfg,
        telemetry,
        ncfg,
        spec,
        device,
        pretrained,
        &mut env,
        Some(&mission),
        None,
        imitation.as_ref(),
        Some(reward),
        specialization,
        guidelines,
        obs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_with_env<B: AutodiffBackend<FloatElem = f32>>(
    tcfg: &TrainerConfig,
    telemetry: &TelemetryConfig,
    ncfg: &NetConfig,
    spec: &AlgoSpec,
    device: &B::Device,
    pretrained: Option<Box<dyn Algorithm<B>>>,
    env: &mut dyn EnvSpec,
    mission: Option<&crate::contracts::MissionSummary>,
    expert: Option<&crate::policy::ExpertCard>,
    imitation: Option<&crate::imitate::ImitationBatch>,
    reward: Option<&crate::mission_env::RewardProfile>,
    specialization: Option<&str>,
    guidelines: Option<Guidelines>,
    obs: &mut TrainObserver,
) -> Result<TrainingOutcome<B>, Box<dyn std::error::Error>> {
    assert!(tcfg.rollout_steps > 0, "rollout_steps must be > 0");

    let mut agent: Box<dyn Algorithm<B>> =
        pretrained.unwrap_or_else(|| make_algorithm(spec, ncfg, tcfg.seed, device));
    let mut normalizer = RunningNormalizer::new(ncfg.obs_dim);
    let (gamma, lambda) = agent.td_params();

    // Optional supervised warm-start from the hand-tuned mission heuristic.
    // Demonstration observations feed the *same* running normalizer the PPO
    // rollouts use, so the expert's action targets and the policy's inputs are
    // expressed in one coordinate system at evaluation time too.
    let mut total_steps = 0usize;
    if let Some(batch) = imitation {
        for o in batch.obs.chunks_exact(ncfg.obs_dim) {
            normalizer.observe_f32(o);
        }
        let obs_norm = normalizer.normalize_batch(&batch.obs);
        if let Some(mse) = agent.imitate(
            &obs_norm,
            &batch.actions,
            crate::imitate::IMITATE_EPOCHS,
            crate::imitate::IMITATE_MINIBATCH,
        ) {
            total_steps += batch.samples();
            println!(
                "[rl_agent] imitation   {} samples from {} expert episodes ({} returned), final mse {:.4}",
                batch.samples(),
                batch.episodes,
                batch.completed,
                mse
            );
        }
    }

    let contract = if mission.is_some() {
        crate::contracts::MISSION_CONTRACT
    } else {
        "avionics"
    };

    // Mission runs need an expert card even before one exists on disk, so it
    // is materialised here and persisted with the first checkpoint. Avionics
    // runs stay metadata-free for 0.2.0 compatibility.
    let fallback_card;
    let expert: Option<&crate::policy::ExpertCard> = match expert {
        Some(e) => Some(e),
        None if mission.is_some() => {
            fallback_card = crate::policy::ExpertCard::for_training(
                agent.id(),
                ncfg.obs_dim,
                reward.map(|r| r.name.as_str()).unwrap_or("balanced"),
                specialization.unwrap_or("full"),
                tcfg.seed,
            );
            Some(&fallback_card)
        }
        None => None,
    };
    // Owned so the step counter can be refreshed at every checkpoint without
    // mutating the caller's card (avionics has none, so this is a no-op there).
    let mut trained_card = expert.cloned();

    let meta = RunMeta {
        algo: agent.id(),
        backend: std::any::type_name::<B::Device>(),
        tcfg,
        ncfg,
        spec,
        mission,
        reward_profile: reward.map(|r| r.name.as_str()),
        specialization,
        contract,
        expert,
        feature_names: crate::contracts::feature_names_for(ncfg.obs_dim),
    };
    let mut tele = TelemetryWriter::start(telemetry, &meta)?;
    if let Some(w) = tele.as_ref() {
        println!("[rl_agent] telemetry  run: {}", w.run_id());
    }
    // The run directory now exists, so live observation can be attached. Doing
    // it here rather than before the run means the stream always lands in the
    // same directory the manifest describes — no predicted run id.
    if let Some(w) = tele.as_ref() {
        obs.bind(w.run_dir(), ncfg.obs_dim)?;
    }

    let mut obs_vec = env.reset();
    if !tcfg.freeze_normalizer {
        normalizer.observe(&obs_vec);
    }

    // The env block is the ground-truth record of how the aircraft flew, so it
    // is sampled whenever telemetry is on — not only when a live viewer also
    // wants frames (`--stream off` must still produce it).
    let telemetry_on = tele.is_some();
    // Mission-mode runs expose a phase/capture context; avionics runs return
    // `None`, which keeps their telemetry schema unchanged.
    let mission_mode = env.mission_context().is_some();
    // Episodes can straddle iteration boundaries, so their length, reward total
    // and accumulator all live outside the per-iteration loop. Keeping
    // `ep_steps` here also makes the episode's reported length its true length,
    // not just the part collected since the last iteration boundary.
    let mut episode_stats = EnvStats::default();
    let mut episode_reward = 0.0f64;
    let mut ep_steps = 0usize;

    let mut last_eval: Option<EvalMetrics> = None;
    let run_start = std::time::Instant::now();
    let mut last_iter_at = run_start;
    // Monotonic across the whole run; frames carry it so a viewer can segment
    // the ring by episode rather than inferring boundaries from flags alone.
    let mut episode_id: u32 = 0;
    let mut stop_requested = false;

    for it in 0..tcfg.iterations {
        // ---- Control gate: iteration boundary ----
        // Polling here rather than inside the rollout means a pause can never
        // strand a half-collected rollout, and the inbox costs one directory
        // scan per iteration instead of per step.
        let mut force_eval = false;
        let mut force_save = false;
        for action in obs.control.poll() {
            match action {
                crate::stream::ControlAction::EvaluateNow => force_eval = true,
                crate::stream::ControlAction::SaveCheckpoint => force_save = true,
                crate::stream::ControlAction::Stop => stop_requested = true,
                // Pause/Resume mutate the channel's own state; nothing to do.
                crate::stream::ControlAction::Pause | crate::stream::ControlAction::Resume => {}
            }
        }
        // Park here until resumed. Backs off so a long pause does not spin.
        let mut paused_for = std::time::Duration::ZERO;
        while obs.control.is_paused() && !stop_requested {
            crate::stream::pause_sleep(paused_for);
            paused_for += std::time::Duration::from_millis(100);
            // Keep honouring commands while parked, so a Resume (or Stop)
            // queued during the pause is picked up without the GUI having to
            // signal out-of-band.
            for action in obs.control.poll() {
                if matches!(action, crate::stream::ControlAction::Stop) {
                    stop_requested = true;
                }
            }
        }
        if stop_requested {
            println!("[rl_agent] stop requested via control channel");
            break;
        }
        total_steps += tcfg.rollout_steps;

        let mut buffer = RolloutBuffer::new(ncfg.obs_dim, ncfg.action_dim);
        let mut final_obs: Option<Vec<f32>> = None;
        let mut roll = RolloutStats::default();
        // Mission counters are per-iteration: a run that never finishes an
        // episode in an iteration reports zeros rather than a stale total.
        let mut mission_iter = MissionCounters::default();

        // `streaming` hoisted out of the loop: it is a plain bool, so the inner
        // loop reads a register instead of chasing the observer's Option.
        let streaming = obs.frames.is_enabled();

        // The normalizer's statistics are **frozen** for the whole rollout and
        // only refreshed afterwards.
        //
        // If they moved mid-rollout, the policy that sampled the data and the
        // policy that trains on it would see differently scaled observations.
        // For PPO that breaks the importance ratio, which must be exactly 1.0
        // at the first epoch; for the off-policy algorithms it breaks the
        // Bellman target, because `obs` and `next_obs` of one transition must
        // be scaled with the same statistics.
        let frozen = normalizer.clone();
        agent.set_normalizer(frozen.clone());

        // Off-policy algorithms (SAC / TD3 / D3QN) learn from their own replay
        // buffer and run their own update schedule — one gradient step per
        // collected transition (spec §9.3). On-policy algorithms take exactly
        // one update per rollout.
        let off_policy = agent.is_off_policy();
        let grad_per_step = agent.gradient_steps_per_env_step();
        let mut grad_debt = 0.0f32;
        let mut stats = UpdateStats::default();
        let empty_batch = UpdateBatch {
            obs: Vec::new(),
            actions: Vec::new(),
            old_log_probs: Vec::new(),
            advantages: Vec::new(),
            returns: Vec::new(),
        };

        // ---- 1. Rollout ----
        let mut env_stats = EnvStats::default();
        // Trace samples collected during rollout (for post-rollout attribution)
        let mut trace_samples: Vec<Sample> = Vec::new();
        // Steps to trace this rollout. Precomputed so the hot loop only advances
        // a cursor, and so `rollout_steps < sample_steps` cannot divide by zero.
        let sample_indices = if telemetry_on && tcfg.decision_trace.enabled {
            crate::tracer::trace_sample_indices(
                tcfg.rollout_steps,
                tcfg.decision_trace.sample_steps,
            )
        } else {
            Vec::new()
        };
        let mut next_sample = 0usize;
        // Conformance violations: (step, rule_id)
        let mut violations: Vec<(u32, String)> = Vec::new();
        // Per-rule violation counts
        use std::collections::HashMap;
        let mut violations_per_rule: HashMap<String, u32> = HashMap::new();

        for step in 0..tcfg.rollout_steps {
            let obs_f32: Vec<f32> = obs_vec.iter().map(|&x| x as f32).collect();
            let norm = frozen.normalize_f32(&obs_f32);
            let (action, log_prob) = agent.act(&norm);
            let outcome = env.step(&action);

            if mission_mode {
                if let Some(ctx) = env.mission_context() {
                    mission_iter.phase_steps[phase_index(ctx.phase)] += 1;
                }
            }

            let mut reward = outcome.reward;
            if outcome.terminated {
                reward += env.terminal_penalty();
            }
            // Sample the true state once per step when any consumer needs
            // it. `env.step` has already run, so the frame reports the state
            // this action produced, and `action` is still ours to borrow — no
            // clone, no extra allocation. The telemetry accumulators, the
            // live ring, guidelines evaluator, and tracer all get the same frame,
            // so the views can never disagree about what happened.
            //
            // `try_send` is non-blocking, so the streaming cost is one atomic
            // increment in the common case, or a dropped frame when the
            // writer falls behind. Training throughput never waits on the GUI.
            let needs_frame = streaming || telemetry_on;
            if needs_frame {
                if let Some(ff) = env.frame() {
                    if telemetry_on {
                        let wx = env.weather();
                        env_stats.observe(&ff, wx.as_ref());
                        episode_stats.observe(&ff, wx.as_ref());
                    }

                    // Build the frame once for all consumers (streaming, guidelines, tracing)
                    let mut frame = crate::stream::Frame::from_flight(
                        &ff,
                        &action,
                        reward as f32,
                        it as u32,
                        step as u32,
                        episode_id,
                        0, // worker_id: the rollout is serial today.
                        outcome.terminated,
                        outcome.truncated,
                    );
                    if let Some(ctx) = env.mission_context() {
                        frame.apply_mission(&ctx);
                    }

                    // Evaluate conformance guidelines
                    if telemetry_on {
                        if let Some(ref g) = guidelines {
                            let violated = g.evaluate(&frame);
                            for rule in violated {
                                violations.push((step as u32, rule.id.clone()));
                                *violations_per_rule.entry(rule.id.clone()).or_insert(0) += 1;
                            }
                        }
                    }

                    // Collect trace samples for decision tracing
                    if next_sample < sample_indices.len() && step == sample_indices[next_sample] {
                        trace_samples.push(Sample {
                            step: step as u32,
                            episode: frame.episode,
                            // `ep_steps` counts the steps already taken in
                            // this episode (it is incremented at the end of
                            // the loop body), so it is the 0-based step within
                            // the episode — not the rollout step `frame.step`
                            // carries. The two differ as soon as an episode
                            // starts partway through a rollout.
                            episode_step: ep_steps as u32,
                            obs_raw: obs_f32.clone(),
                            action: action.clone(),
                        });
                        next_sample += 1;
                    }

                    if streaming {
                        obs.frames.push(frame);
                        // The exact vector the policy consumed, not a
                        // re-normalized copy: `norm` was frozen for this
                        // rollout, so it is what the action was chosen from.
                        let mut values = [0.0f32; crate::contracts::MISSION_OBS_DIM];
                        let n = norm.len().min(values.len());
                        values[..n].copy_from_slice(&norm[..n]);
                        obs.obs.push(crate::stream::ObsRecord {
                            episode: episode_id,
                            step: step as u32,
                            values,
                        });
                    }
                }
            }

            let next_f32: Vec<f32> = outcome.obs.iter().map(|&x| x as f32).collect();
            let transition = Transition {
                obs: obs_f32,
                action,
                log_prob,
                reward: reward as f32,
                terminated: outcome.terminated,
                truncated: outcome.truncated,
                next_obs: next_f32.clone(),
            };
            buffer.push(transition.clone());
            // Off-policy algorithms keep their own copy of the transition and
            // sample from it; on-policy algorithms ignore this.
            agent.observe_transition(&transition);

            // Off-policy: one gradient step per collected transition.
            if off_policy {
                grad_debt += grad_per_step;
                while grad_debt >= 1.0 {
                    grad_debt -= 1.0;
                    stats = agent.update(&empty_batch);
                }
            }

            roll.reward_sum += reward;
            episode_reward += reward;
            ep_steps += 1;
            final_obs = Some(next_f32);

            if outcome.terminated || outcome.truncated {
                roll.completed_episodes += 1;
                roll.crash_count += usize::from(outcome.terminated);
                roll.episode_len_sum += ep_steps;

                // Flush the episode row before resetting: the accumulator and
                // reward total still describe the episode that just ended.
                if telemetry_on {
                    if let Some(summary) = episode_stats.summary() {
                        if let Some(w) = tele.as_mut() {
                            w.record_episode(&EpisodeRecord {
                                episode: episode_id,
                                iteration: it,
                                steps: ep_steps,
                                duration_s: ep_steps as f64 * tcfg.env_dt,
                                reward_sum: episode_reward,
                                terminated: outcome.terminated,
                                truncated: outcome.truncated,
                                termination: episode_termination(
                                    env,
                                    outcome.terminated,
                                    outcome.truncated,
                                ),
                                env: summary,
                            })?;
                        }
                    }
                }

                if mission_mode {
                    if let Some(ctx) = env.mission_context() {
                        let returned = ctx.phase == flight_core::MissionPhase::Done;
                        mission_iter.captures += usize::from(ctx.captured);
                        mission_iter.returns += usize::from(returned);
                        mission_iter.successes += usize::from(ctx.captured && returned);
                    }
                }

                ep_steps = 0;
                episode_reward = 0.0;
                episode_stats = EnvStats::default();
                episode_id += 1;
                obs_vec = env.reset();
            } else {
                obs_vec = outcome.obs;
            }
        }

        let final_obs = final_obs.expect("rollout_steps > 0 guarantees one transition");

        // The trace describes the policy that acted, so it must run before
        // `agent.update` mutates the weights. It only feeds telemetry, so skip
        // it entirely when telemetry is off.
        let decision_trace =
            if telemetry_on && tcfg.decision_trace.enabled && !trace_samples.is_empty() {
                Some(trace_iteration(
                    agent.as_mut(),
                    &frozen,
                    &trace_samples,
                    tcfg.decision_trace.top_k,
                ))
            } else {
                None
            };

        // ---- 2. Values + GAE (on-policy only) ----
        // An off-policy algorithm builds its own targets from its replay
        // buffer; the host-side GAE would be meaningless for it.
        if !off_policy {
            let norm_batch = frozen.normalize_batch(&buffer.obs_flat());
            let values = agent.value_all(&norm_batch);
            let last_value = match buffer.last() {
                Some(last) if last.terminated => 0.0,
                Some(_) => agent.value_single(&frozen.normalize_f32(&final_obs)),
                None => 0.0,
            };
            let (advantages, returns) = compute_gae(
                &buffer.rewards(),
                &values,
                &buffer.terminated(),
                last_value,
                gamma,
                lambda,
            );

            // ---- 3. Update ----
            let batch = UpdateBatch {
                obs: norm_batch,
                actions: buffer.actions_flat(),
                old_log_probs: buffer.log_probs(),
                advantages,
                returns,
            };
            stats = agent.update(&batch);
        }

        // ---- 4. Refresh the statistics with the rollout we just collected ----
        // Every step of the rollout — not just the episode resets — is folded
        // into the running statistics. Observing only the resets gave the
        // normalizer one sample per episode for 35 mission channels.
        if !tcfg.freeze_normalizer {
            for chunk in buffer.obs_flat().chunks_exact(ncfg.obs_dim) {
                normalizer.observe_f32(chunk);
            }
        }

        // ---- 5. Eval + checkpoint + telemetry ----
        let iter_elapsed = run_start.elapsed().as_secs_f64();
        let since_last = last_iter_at.elapsed().as_secs_f64().max(1e-9);
        last_iter_at = std::time::Instant::now();
        let steps_per_s = tcfg.rollout_steps as f64 / since_last;

        let mut iter_eval: Option<&EvalMetrics> = None;
        if force_eval || (tcfg.eval_every > 0 && it % tcfg.eval_every == 0) {
            last_eval = Some(evaluate(
                agent.as_ref(),
                env,
                &frozen,
                tcfg.eval_episodes,
                // Score with the mission's own episode budget. The trainer's
                // 2000-step default is ~67 s and cannot fit the exam legs.
                mission.map(|m| m.max_steps).unwrap_or(tcfg.env_max_steps),
            ));
            if let Some(ev) = last_eval.as_ref() {
                println!(
                    "[rl_agent] eval       alt_err {:.1} m  spd_err {:.1} m/s  reward {:.1}  crashes {}/{}",
                    ev.alt_err, ev.spd_err, ev.total_reward, ev.crashes, ev.episodes,
                );
            }
            iter_eval = last_eval.as_ref();
        }

        let mut saved = false;
        if force_save
            || (tcfg.save_every > 0 && (it % tcfg.save_every == 0 || it == tcfg.iterations - 1))
        {
            if let Some(card) = trained_card.as_mut() {
                card.trained_steps = total_steps;
            }
            let checkpoint_meta = CheckpointMeta {
                mission,
                expert: trained_card.as_ref(),
                reward,
                specialization,
            };
            save_checkpoint(
                agent.as_ref(),
                &normalizer,
                tcfg,
                ncfg,
                &tcfg.checkpoint_dir,
                &checkpoint_meta,
            )?;
            saved = true;
        }

        if let Some(w) = tele.as_mut() {
            // Report stream loss alongside the metrics rather than on a
            // separate channel: a viewer reading `metrics.jsonl` already has
            // everything it needs to know whether it missed something.
            let stream = obs.frames.stats().map(|s| {
                let (frames, dropped, episodes) = s.load();
                crate::telemetry::StreamRecord {
                    frames,
                    dropped,
                    episodes,
                }
            });
            let completed = roll.completed_episodes.max(1) as f64;
            let (mission_captures, mission_returns, mission_successes, mean_phase_steps) =
                if mission_mode {
                    (
                        Some(mission_iter.captures),
                        Some(mission_iter.returns),
                        Some(mission_iter.successes),
                        Some([
                            mission_iter.phase_steps[0] as f64 / completed,
                            mission_iter.phase_steps[1] as f64 / completed,
                            mission_iter.phase_steps[2] as f64 / completed,
                        ]),
                    )
                } else {
                    (None, None, None, None)
                };

            // ---- Post-rollout: conformance summary ----
            // The decision trace was computed before the update (it explains
            // the policy that acted); only the rule summary is built here.
            let conformance = if let Some(ref g) = guidelines {
                let rules_checked = g.rules.len() as u32;
                let mut violations_per_rule_vec: Vec<(String, u32)> =
                    violations_per_rule.into_iter().collect();
                violations_per_rule_vec.sort_by_key(|a| std::cmp::Reverse(a.1)); // sort by count desc
                                                                                 // Cap violating_steps at 64
                let mut violating_steps_vec = violations;
                violating_steps_vec.truncate(64);
                // The rule catalog travels with the counts so a viewer can
                // explain a violation without the trainer's guidelines file.
                let rules = g
                    .rules
                    .iter()
                    .map(|r| crate::telemetry::RuleMeta {
                        id: r.id.clone(),
                        severity: format!("{:?}", r.severity).to_lowercase(),
                        description: r.description.clone(),
                    })
                    .collect();
                Some(crate::telemetry::ConformanceSummary {
                    rules_checked,
                    violations_per_rule: violations_per_rule_vec,
                    violating_steps: violating_steps_vec,
                    rules,
                })
            } else {
                None
            };

            w.record(&IterationRecord {
                iteration: it,
                elapsed_s: iter_elapsed,
                steps_per_s,
                policy_loss: stats.policy_loss,
                value_loss: stats.value_loss,
                entropy: stats.entropy,
                advantage_mean: stats.advantage_mean,
                advantage_std: stats.advantage_std,
                mean_reward_per_step: roll.mean_reward_per_step(tcfg.rollout_steps),
                mean_episode_steps: roll.mean_episode_steps(),
                crash_rate: roll.crash_rate(),
                episodes_completed: roll.completed_episodes,
                eval: iter_eval,
                env: env_stats.summary(),
                checkpoint: saved,
                stream,
                mission_captures,
                mission_returns,
                mission_successes,
                mean_phase_steps,
                decision_trace,
                conformance,
            })?;
        }

        if tcfg.print_every > 0 && (it % tcfg.print_every == 0 || it == tcfg.iterations - 1) {
            println!(
                "[rl_agent] iter {:>4}/{}  policy {:.4}  value {:.4}  entropy {:.4}  \
                 adv {:.3}±{:.3}  rew/step {:.4}  crash {:>3.0}%  eps {:>2}  {:>7.1} sps",
                it + 1,
                tcfg.iterations,
                stats.policy_loss,
                stats.value_loss,
                stats.entropy,
                stats.advantage_mean,
                stats.advantage_std,
                roll.mean_reward_per_step(tcfg.rollout_steps),
                roll.crash_rate() * 100.0,
                roll.completed_episodes,
                steps_per_s,
            );
        }
    }

    if let Some(w) = tele.as_mut() {
        w.finish()?;
    }

    Ok(TrainingOutcome {
        algorithm: agent,
        normalizer,
        last_eval,
        run_dir: tele.as_ref().map(|w| w.run_dir().to_path_buf()),
    })
}

/// Run `episodes` deterministic episodes and aggregate metrics.
pub fn evaluate<B: AutodiffBackend<FloatElem = f32>>(
    agent: &dyn Algorithm<B>,
    env: &mut dyn EnvSpec,
    normalizer: &RunningNormalizer,
    episodes: usize,
    max_steps: usize,
) -> EvalMetrics {
    let mut m = EvalMetrics {
        episodes,
        ..Default::default()
    };
    if episodes == 0 {
        return m;
    }
    let target_alt = env.target_altitude();
    let target_spd = env.target_airspeed();

    for _ in 0..episodes {
        let mut obs = env.reset();
        let mut total_reward = 0.0f64;
        let mut steps = 0usize;
        let mut crashed = false;
        let mut alt_err = 0.0f64;
        let mut spd_err = 0.0f64;
        let mut done = false;

        while !done && steps < max_steps {
            let obs_f32: Vec<f32> = obs.iter().map(|&x| x as f32).collect();
            let action = agent.deterministic_action(&normalizer.normalize_f32(&obs_f32));
            let out = env.step(&action);
            total_reward += out.reward;
            if out.terminated {
                total_reward += env.terminal_penalty();
                crashed = true;
            }
            alt_err += (out.obs[10] - target_alt).abs();
            spd_err += (out.obs[11] - target_spd).abs();
            done = out.terminated || out.truncated;
            obs = out.obs;
            steps += 1;
        }

        m.alt_err += (alt_err / steps.max(1) as f64) as f32;
        m.spd_err += (spd_err / steps.max(1) as f64) as f32;
        m.total_reward += (total_reward / steps.max(1) as f64) as f32;
        m.mean_steps += steps as f32;
        m.crashes += usize::from(crashed);
    }

    let n = episodes as f32;
    m.alt_err /= n;
    m.spd_err /= n;
    m.total_reward /= n;
    m.mean_steps /= n;
    m
}
