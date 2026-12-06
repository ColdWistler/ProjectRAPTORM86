#![allow(unused_imports)]
use super::*;
use crate::algo::AlgoSpec;
use crate::backend::Cpu;
use crate::buffer::RolloutBuffer;
use crate::contracts::action_to_avionics;
use crate::mission_env::{MissionEnv, RewardProfile};
use crate::net::NetConfig;
use crate::normalize::RunningNormalizer;
use crate::ppo::PpoConfig;
use crate::telemetry::{EnvSummary, TelemetryConfig, WeatherSummary};
use crate::tracer::TraceConfig;
use crate::{ACTION_DIM, AVIONICS_OBS_DIM};
use burn::tensor::backend::Backend;
use flight_core::{MissionConfig, MissionPhase, MissionTermination, WeatherObservation};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn config_path() -> String {
    if Path::new("../aircraft.toml").exists() {
        "../aircraft.toml".to_string()
    } else {
        "aircraft.toml".to_string()
    }
}

fn trained() -> TrainingOutcome<Cpu> {
    let device = crate::backend::cpu_device();
    let tcfg = TrainerConfig {
        iterations: 2,
        rollout_steps: 64,
        env_max_steps: 300,
        env_dt: 0.05,
        imitate_episodes: 0,
        dagger_rounds: 0,
        freeze_normalizer: false,
        seed: 1234,
        save_every: 0,
        print_every: 0,
        eval_episodes: 1,
        eval_every: 1,
        checkpoint_dir: "checkpoints".to_string(),
        decision_trace: TraceConfig::default(),
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 32,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig {
            lr: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.0,
            max_grad_norm: 5.0,
            epochs: 1,
            minibatch_size: 32,
        },
    };
    run::<Cpu>(
        &tcfg,
        &crate::telemetry::TelemetryConfig::disabled(),
        &ncfg,
        &spec,
        &device,
        &config_path(),
    )
    .expect("run should succeed")
}

#[test]
fn training_run_produces_finite_results_and_eval() {
    let outcome = trained();
    assert!(outcome.normalizer.count > 0);
    // Rollouts + an eval episode must move the running stats.
    assert!(outcome.normalizer.mean.iter().all(|m| m.is_finite()));
    let ev = outcome
        .last_eval
        .expect("eval_every=1 must produce metrics");
    assert!(ev.alt_err.is_finite());
    assert!(ev.spd_err.is_finite());
    assert!(ev.total_reward.is_finite());
    assert_eq!(ev.episodes, 1);
}

#[test]
fn same_seed_reproduces_identical_training() {
    let a = trained();
    let b = trained();
    assert_eq!(
        a.normalizer.mean, b.normalizer.mean,
        "normalizer must match run-to-run"
    );
    let obs = vec![0.0f32; AVIONICS_OBS_DIM];
    // Deterministic actions on a fixed input must match exactly.
    let act_a = a.algorithm.deterministic_action(&obs);
    let act_b = b.algorithm.deterministic_action(&obs);
    assert_eq!(act_a, act_b, "same seed must reproduce the trained policy");
}

/// Read a frame out of a ring file at a logical index.
///
/// The ring only wraps once it is full, so for a short test run the logical
/// index is still the physical slot.
fn ring_frame(ring: &[u8], index: usize) -> crate::stream::Frame {
    let stride = crate::stream::FRAME_BYTES;
    let slot = index % crate::stream::RING_SLOTS;
    let off = slot * stride;
    crate::stream::Frame::decode(&ring[off..off + stride]).expect("frame decodes")
}

/// Unique temp dir per test.
///
/// Tests run concurrently in one process, so a dir keyed only on the pid would
/// be shared and every run would see the others' artifacts.
fn scratch(tag: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("rl_obs_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

/// Train a tiny run with live observation enabled, returning the run dir.
fn trained_with_observer(observer: &mut TrainObserver, tcfg: TrainerConfig) -> std::path::PathBuf {
    let device = crate::backend::cpu_device();
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig {
            lr: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.0,
            max_grad_norm: 5.0,
            epochs: 1,
            minibatch_size: 32,
        },
    };
    let root = scratch("ring");
    let _ = std::fs::remove_dir_all(&root);
    let tele = crate::telemetry::TelemetryConfig {
        run_root: root.to_str().unwrap().to_string(),
        name: Some("obs".into()),
    };
    let outcome = run_with_observer::<Cpu>(
        &tcfg,
        &tele,
        &ncfg,
        &spec,
        &device,
        &config_path(),
        None,
        observer,
    )
    .expect("run_with_observer should succeed");

    // Returned live: the caller inspects these artifacts, so the directory
    // must outlive this helper. The writer thread is still running, since
    // the observer is only borrowed — callers drop it before reading the
    // files so the buffered tail is flushed.
    outcome
        .run_dir
        .expect("telemetry was on, so a run dir exists")
}

fn tiny_tcfg() -> TrainerConfig {
    TrainerConfig {
        iterations: 2,
        rollout_steps: 48,
        env_max_steps: 60,
        env_dt: 0.05,
        imitate_episodes: 0,
        dagger_rounds: 0,
        freeze_normalizer: false,
        seed: 7,
        save_every: 0,
        print_every: 0,
        eval_episodes: 0,
        eval_every: 0,
        checkpoint_dir: std::env::temp_dir()
            .join("rl_obs_ckpt")
            .to_str()
            .unwrap()
            .to_string(),
        decision_trace: TraceConfig::default(),
    }
}

#[test]
fn observer_writes_the_normalized_obs_sidecar_for_every_frame() {
    let mut obs = TrainObserver::pending(true, false);
    let run_dir = trained_with_observer(&mut obs, tiny_tcfg());
    // Drop so the writer flushes the tail and the obs episode files.
    drop(obs);

    let obs_path = run_dir.join(crate::stream::OBS_FILE);
    let head_path = run_dir.join(crate::stream::OBS_HEAD_FILE);
    let bytes = std::fs::read(&obs_path).expect("obs.bin");
    assert_eq!(
        bytes.len(),
        crate::stream::RING_SLOTS * crate::stream::OBS_BYTES,
        "the obs ring must be the manifest's fixed size"
    );
    let head = u64::from_le_bytes(std::fs::read(&head_path).unwrap()[..8].try_into().unwrap());
    assert!(head > 0, "the writer never published obs records");

    let manifest: crate::stream::StreamManifest = serde_json::from_str(
        &std::fs::read_to_string(run_dir.join(crate::stream::STREAM_MANIFEST)).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest.obs_dim, AVIONICS_OBS_DIM);
    assert_eq!(manifest.obs_bytes_per_frame, crate::stream::OBS_BYTES);

    let episodes = run_dir.join(crate::stream::EPISODES_DIR);
    let mut obs_eps: Vec<_> = std::fs::read_dir(&episodes)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("f32"))
        .filter(|p| p.file_name().unwrap().to_string_lossy().contains(".obs."))
        .collect();
    obs_eps.sort();
    assert!(!obs_eps.is_empty(), "no per-episode obs file was written");
}

#[test]
fn observer_writes_a_frame_ring_the_trainer_actually_filled() {
    let mut obs = TrainObserver::pending(true, false);
    let run_dir = trained_with_observer(&mut obs, tiny_tcfg());

    // Drop the observer so the writer thread is joined and the ring's
    // buffered tail is flushed before anything reads the file.
    let (written, dropped, episodes) = obs.stream.as_ref().unwrap().counters();
    drop(obs);

    let ring_path = run_dir.join(crate::stream::FRAMES_FILE);
    assert!(
        ring_path.exists(),
        "no ring written to {}",
        run_dir.display()
    );

    // The ring is a fixed-size file regardless of how much was recorded.
    let ring = std::fs::read(&ring_path).unwrap();
    assert_eq!(
        ring.len(),
        crate::stream::RING_SLOTS * crate::stream::FRAME_BYTES,
        "ring should be preallocated to its full budget"
    );

    // The sink counted real frames — this is the assertion that would fail
    // if `bind` were never called or `streaming` stayed false in the loop.
    let steps = 2 * 48usize as u64;
    assert_eq!(
        written, steps,
        "trainer should publish one frame per env step"
    );
    assert_eq!(
        dropped, 0,
        "a 96-step run should never saturate an 8192-slot channel"
    );
    // Episodes span iteration boundaries, so 96 steps at a 60-step budget
    // completes exactly one: the first ends truncated at step 60, and the
    // second needs another 60 steps it does not have. This is the
    // documented behaviour ("episodes continue across the boundary").
    assert_eq!(episodes, 1, "96 steps at a 60-step budget ends one episode");

    // Decode the newest frame and check it carries real flight state.
    let f = ring_frame(&ring, written as usize - 1);
    assert_eq!(
        (f.iteration, f.step),
        (1, 47),
        "newest frame should be the last step of the last iteration"
    );
    assert!(
        f.altitude.is_finite() && f.altitude > 0.0,
        "alt {}",
        f.altitude
    );
    assert!(
        f.airspeed.is_finite() && f.airspeed > 10.0,
        "ias {}",
        f.airspeed
    );
    assert!(f.roll.is_finite() && f.pitch.is_finite());
    assert!((-1.5..1.5).contains(&f.pitch), "pitch {}", f.pitch);
    assert!(f.throttle >= 0.0 && f.throttle <= 1.0);
    assert_eq!(f.worker_id, 0, "serial rollout");

    // Within one episode, sim time must advance by exactly `env_dt` per step —
    // the check that would catch frames landing out of order, duplicated,
    // or written from the wrong step. It resets at each `reset()`, so the
    // assertion is per-episode rather than across the whole ring.
    let dt = tiny_tcfg().env_dt as f32;
    for i in 1..written as usize {
        let cur = ring_frame(&ring, i);
        let prev = ring_frame(&ring, i - 1);
        if cur.episode == prev.episode {
            assert!(
                (cur.sim_time - prev.sim_time - dt).abs() < 1e-3,
                "frame {i}: sim_time jumped {} -> {} (expected +{dt})",
                prev.sim_time,
                cur.sim_time
            );
        } else {
            assert!(
                cur.episode == prev.episode + 1,
                "frame {i}: episode went {} -> {}",
                prev.episode,
                cur.episode
            );
            assert!(
                cur.sim_time <= dt * 2.0,
                "frame {i}: new episode starts at sim_time {}",
                cur.sim_time
            );
        }
    }
}

#[test]
fn observer_episodes_directory_holds_replay_files() {
    // A budget of 40 over 2x48 steps ends exactly three episodes, all truncated,
    // so the replay files are fully deterministic to assert on.
    let mut tcfg = tiny_tcfg();
    tcfg.env_max_steps = 40;
    let mut obs = TrainObserver::pending(true, false);
    let run_dir = trained_with_observer(&mut obs, tcfg);
    drop(obs);

    let eps = run_dir.join(crate::stream::EPISODES_DIR);
    assert!(eps.is_dir(), "no episodes dir in {}", run_dir.display());
    let mut files: Vec<_> = std::fs::read_dir(&eps)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "f32"))
        // The obs sidecar writes `ep_<n>.obs.f32` alongside each frame file;
        // this test asserts on the frame replay only.
        .filter(|p| !p.file_name().unwrap().to_string_lossy().contains(".obs."))
        .collect();
    assert_eq!(
        files.len(),
        3,
        "one replay file per completed episode in {}",
        run_dir.display()
    );
    files.sort();

    // Each file is a whole number of frames, numbered from 0, and holds one
    // episode. 96 steps at a 40-step budget gives 2 complete episodes plus
    // a 16-step tail that is still in flight when the run ends — the writer
    // flushes that partial one on shutdown rather than discarding it.
    let stride = crate::stream::FRAME_BYTES;
    let mut lengths = Vec::new();
    for (i, f) in files.iter().enumerate() {
        let bytes = std::fs::read(f).unwrap();
        assert_eq!(
            bytes.len() % stride,
            0,
            "{} is not a whole number of frames",
            f.display()
        );
        let n = bytes.len() / stride;
        lengths.push(n);
        let first = crate::stream::Frame::decode(&bytes[..stride]).unwrap();
        assert_eq!(
            first.episode as usize,
            i,
            "episode numbering in {}",
            f.display()
        );
        assert!(
            n <= 40,
            "{} holds {} frames, past the 40-step budget",
            f.display(),
            n
        );
        // Complete episodes end on the frame the writer keys on; only the
        // final in-flight clip may lack it.
        let last = crate::stream::Frame::decode(&bytes[bytes.len() - stride..]).unwrap();
        assert_eq!(
            last.is_episode_end(),
            i < 2,
            "{} has the wrong episode-end flag",
            f.display()
        );
    }
    assert_eq!(lengths, vec![40, 40, 16], "unexpected episode lengths");
}

#[test]
fn series_ignores_non_finite_samples() {
    let mut s = Series::default();
    s.observe(f64::NAN);
    s.observe(f64::INFINITY);
    assert_eq!(s.count, 0, "non-finite samples must not be counted");
    assert_eq!(s.mean(), 0.0);

    s.observe(2.0);
    s.observe(4.0);
    assert_eq!(s.count, 2);
    assert!((s.mean() - 3.0).abs() < 1e-12);
    assert!((s.min() - 2.0).abs() < 1e-12);
    assert!((s.max() - 4.0).abs() < 1e-12);
}

#[test]
fn weather_stats_summarise_absolute_quantities() {
    let wx = WeatherObservation {
        wind: flight_core::nalgebra::Vector3::new(1.0, 2.0, 0.0),
        turbulence_level: 2,
        gust_rms: 3.0,
        rain_intensity: 0.5,
        visibility: 1000.0,
        shear_gradient: -0.02,
        updraft_strength: -1.5,
        precipitation: flight_core::PrecipitationType::Rain,
        severity: flight_core::WeatherSeverity::Moderate,
        wind_speed: 7.0,
        timestamp: 1.0,
    };
    let mut stats = WeatherStats::default();
    stats.observe(&wx);
    let s = stats.summary().expect("one sample is a summary");
    assert_eq!(s.samples, 1);
    assert!((s.wind_speed_mean - 7.0).abs() < 1e-12);
    assert!((s.gust_rms_max - 3.0).abs() < 1e-12);
    assert!((s.turbulence_mean - 2.0).abs() < 1e-12);
    assert!((s.severity_mean - 2.0).abs() < 1e-12);
    assert!((s.visibility_min - 1000.0).abs() < 1e-12);
    // Magnitudes, not signs: a downdraft and a negative shear both cost
    // control authority, so the summary reports |updraft| and |shear|.
    assert!((s.updraft_abs_mean - 1.5).abs() < 1e-12);
    assert!((s.shear_abs_mean - 0.02).abs() < 1e-12);
}

#[test]
fn env_telemetry_is_written_even_with_streaming_off() {
    // `--stream off` must not suppress the env block: it is training data,
    // not a live-view side effect.
    let mut obs = TrainObserver::pending(false, false);
    let run_dir = trained_with_observer(&mut obs, tiny_tcfg());
    drop(obs);

    let metrics = std::fs::read_to_string(run_dir.join("metrics.jsonl")).expect("metrics");
    let rows: Vec<serde_json::Value> = metrics
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("iteration json"))
        .collect();
    assert_eq!(rows.len(), 2, "two iterations were requested");
    for row in &rows {
        let env = row.get("env").expect("iteration carries an env block");
        assert_eq!(env["samples"], 48, "one sample per rollout step");
        assert!(env["alt_mean"].as_f64().unwrap() > 0.0);
        assert!(env["alt_min"].as_f64().unwrap() <= env["alt_max"].as_f64().unwrap());
        assert!(env["airspeed_mean"].as_f64().unwrap().is_finite());
        assert!(env["climb_mean"].as_f64().unwrap().is_finite());
        assert!(env["surface_effort_mean"].as_f64().unwrap() >= 0.0);
        // Default EnvConfig has no weather system, so the block is absent.
        assert!(env.get("weather").is_none());
    }

    // Episodes end on a crash or the step budget; which one is seed- and
    // policy-dependent, so assert the invariants rather than a fixed count.
    let episodes = std::fs::read_to_string(run_dir.join("episodes.jsonl")).expect("episodes");
    let rows: Vec<serde_json::Value> = episodes
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("episode json"))
        .collect();
    assert!(
        !rows.is_empty(),
        "at least one episode ended inside the run"
    );
    for (i, ep) in rows.iter().enumerate() {
        assert_eq!(ep["episode"], i as u64, "episodes are numbered in order");
        let steps = ep["steps"].as_u64().expect("steps");
        assert!((1..=60).contains(&steps), "steps {steps} outside budget");
        assert_eq!(
            ep["env"]["samples"], steps,
            "one env sample per episode step"
        );
        assert!(ep["reward_sum"].as_f64().unwrap().is_finite());
        let termination = ep["termination"].as_str().expect("termination");
        assert!(
            matches!(
                termination,
                "ground_impact"
                    | "gust_limit"
                    | "visibility_limit"
                    | "severe_exposure"
                    | "step_budget"
            ),
            "unexpected termination {termination}"
        );
        assert_eq!(
            ep["truncated"].as_bool().unwrap(),
            termination == "step_budget",
            "truncation and termination cause must agree"
        );
    }
}

#[test]
fn stop_command_ends_training_early() {
    // The run asks for 50 iterations but a `Stop` is queued before it
    // starts, so it must exit after the first boundary. Without this the
    // trainer would ignore the control channel entirely.
    let mut obs = TrainObserver::pending(false, true);
    let root = scratch("stop");

    let device = crate::backend::cpu_device();
    let tcfg = TrainerConfig {
        iterations: 50,
        // A long first rollout, so the watcher thread's `stop` is
        // guaranteed to be in the inbox before the first boundary is
        // polled. With a tiny rollout the run could finish iteration 0
        // before the thread ever wrote the file, which would make this
        // test a race rather than an assertion about the control channel.
        rollout_steps: 512,
        env_max_steps: 512,
        env_dt: 0.05,
        imitate_episodes: 0,
        dagger_rounds: 0,
        freeze_normalizer: false,
        seed: 3,
        save_every: 0,
        print_every: 0,
        eval_episodes: 0,
        eval_every: 0,
        checkpoint_dir: std::env::temp_dir()
            .join("rl_stop_ckpt")
            .to_str()
            .unwrap()
            .to_string(),
        decision_trace: TraceConfig::default(),
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 8,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig {
            lr: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.0,
            max_grad_norm: 5.0,
            epochs: 1,
            minibatch_size: 8,
        },
    };
    let tele = crate::telemetry::TelemetryConfig {
        run_root: root.to_str().unwrap().to_string(),
        name: Some("stop".into()),
    };
    // The run directory is created *inside* the trainer, and it is where the
    // inbox lives, so a client cannot queue a command until that directory
    // exists. That is the real protocol: a GUI discovers the new run dir
    // and drops commands into it. Spawn a thread that does exactly that,
    // standing in for the GUI.
    let watcher_root = root.clone();
    let queued = Arc::new(AtomicBool::new(false));
    let queued_flag = Arc::clone(&queued);
    let watcher = std::thread::spawn(move || {
        for _ in 0..40_000 {
            if let Ok(entries) = std::fs::read_dir(&watcher_root) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        // Wait until iteration 0 has actually been
                        // recorded before stopping. A stop that lands
                        // before the first write would exit with zero
                        // records, which proves the channel works but not
                        // that it can interrupt a run *in progress* — the
                        // thing a GUI's stop button needs to do.
                        let metrics = p.join("metrics.jsonl");
                        let started = std::fs::metadata(&metrics)
                            .map(|m| m.len() > 0)
                            .unwrap_or(false);
                        if !started {
                            continue;
                        }
                        let inbox = p.join(crate::stream::CONTROL_INBOX);
                        if std::fs::create_dir_all(&inbox).is_ok() {
                            let cmd = inbox.join("cmd_000000000001.json");
                            std::fs::write(&cmd, r#"{"seq":1,"op":"stop"}"#).unwrap();
                            queued_flag.store(true, Ordering::SeqCst);
                            return p;
                        }
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("run never started, so the stop command was never queued");
    });

    let run_dir = run_with_observer::<Cpu>(
        &tcfg,
        &tele,
        &ncfg,
        &spec,
        &device,
        &config_path(),
        None,
        &mut obs,
    )
    .expect("stopped run still returns Ok")
    .run_dir
    .expect("telemetry was on, so a run dir exists");
    watcher.join().expect("watcher thread");
    assert!(
        queued.load(Ordering::SeqCst),
        "the stop command was never written"
    );

    // The run must have stopped well short of 50 iterations. Exactly one
    // is not asserted: the boundary polls once per iteration, and whether
    // it sees the command on the first poll is a scheduling detail. What
    // matters is that it stopped at all, and did not run to completion.
    let metrics = std::fs::read_to_string(run_dir.join("metrics.jsonl")).unwrap();
    let lines = metrics.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(
        (1..50).contains(&lines),
        "expected an early stop, got {lines} iteration records"
    );

    // And the trainer must acknowledge what it acted on.
    let ack_dir = run_dir.join(crate::stream::CONTROL_OUTBOX);
    let ack: crate::stream::ControlAck =
        std::fs::read_to_string(ack_dir.join("ack_000000000001.json"))
            .map(|s| serde_json::from_str(&s).expect("ack is valid json"))
            .expect("a stop command must be acknowledged");
    assert_eq!(ack.seq, 1);
    assert!(ack.ok, "stop should be accepted: {ack:?}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn action_mapping_stays_inside_fc_limits() {
    let action = [0.999f32, -0.999, 0.999, -0.999];
    let av = action_to_avionics(&action);
    assert!(av.roll_cmd.abs() <= 0.6 + 1e-6);
    assert!(av.pitch_cmd.abs() <= 0.4 + 1e-6);
    assert!(av.yaw_rate_cmd.abs() <= 0.8 + 1e-6);
    assert!((0.0..=1.0).contains(&av.throttle));
}

#[test]
fn checkpoint_round_trip() {
    use crate::net::NetConfig;
    let device = crate::backend::cpu_device();
    let tcfg = TrainerConfig {
        iterations: 2,
        rollout_steps: 16,
        env_max_steps: 100,
        env_dt: 0.05,
        imitate_episodes: 0,
        dagger_rounds: 0,
        freeze_normalizer: false,
        seed: 99,
        save_every: 1,
        print_every: 0,
        eval_episodes: 0,
        eval_every: 0,
        checkpoint_dir: std::env::temp_dir()
            .join("rl_agent_cp")
            .to_str()
            .unwrap()
            .to_string(),
        decision_trace: TraceConfig::default(),
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig {
            minibatch_size: 16,
            epochs: 1,
            ..Default::default()
        },
    };
    run::<Cpu>(
        &tcfg,
        &crate::telemetry::TelemetryConfig::disabled(),
        &ncfg,
        &spec,
        &device,
        &config_path(),
    )
    .expect("run");

    let cp = load_checkpoint::<Cpu>(&tcfg.checkpoint_dir, &device, tcfg.seed).expect("load");
    assert_eq!(cp.algorithm.net_config().hidden, 16);
    assert_eq!(cp.algorithm.id(), crate::algo::ALGO_PPO);
    if let AlgoSpec::Ppo { config } = cp.algorithm.spec() {
        assert_eq!(config.minibatch_size, 16)
    }
    assert_eq!(cp.normalizer.dim, AVIONICS_OBS_DIM);

    let _ = std::fs::remove_dir_all(&tcfg.checkpoint_dir);
}

#[test]
fn loads_legacy_ppo_checkpoint_without_algo_json() {
    // Checkpoints written before the algorithm layer stored PPO config as
    // `ppo.json` and had no `algo.json`; they must still load.
    use crate::net::NetConfig;
    let device = crate::backend::cpu_device();
    let dir = std::env::temp_dir()
        .join("rl_agent_cp_legacy")
        .to_str()
        .unwrap()
        .to_string();
    let tcfg = TrainerConfig {
        iterations: 1,
        rollout_steps: 16,
        env_max_steps: 100,
        env_dt: 0.05,
        imitate_episodes: 0,
        dagger_rounds: 0,
        freeze_normalizer: false,
        seed: 7,
        save_every: 1,
        print_every: 0,
        eval_episodes: 0,
        eval_every: 0,
        checkpoint_dir: dir.clone(),
        decision_trace: TraceConfig::default(),
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig::default(),
    };
    run::<Cpu>(
        &tcfg,
        &crate::telemetry::TelemetryConfig::disabled(),
        &ncfg,
        &spec,
        &device,
        &config_path(),
    )
    .expect("run");

    // Rewrite the checkpoint as a legacy one: drop algo.json, add ppo.json.
    std::fs::remove_file(std::path::Path::new(&dir).join("algo.json")).expect("remove algo.json");
    let ppo_cfg = match spec {
        AlgoSpec::Ppo { config } => config,
        other => panic!("expected ppo, got {other:?}"),
    };
    std::fs::write(
        std::path::Path::new(&dir).join("ppo.json"),
        serde_json::to_string_pretty(&ppo_cfg).expect("serialize ppo.json"),
    )
    .expect("write ppo.json");

    let cp = load_checkpoint::<Cpu>(&dir, &device, tcfg.seed).expect("legacy load");
    assert_eq!(cp.algorithm.id(), crate::algo::ALGO_PPO);
    if let AlgoSpec::Ppo { config } = cp.algorithm.spec() {
        assert_eq!(config.minibatch_size, PpoConfig::default().minibatch_size)
    }
    let _ = std::fs::remove_dir_all(&dir);
}

use crate::algo::{Algorithm, ExplainOut, UpdateBatch, UpdateStats};
use std::sync::Mutex;

struct SpyAlgo {
    inner: Box<dyn Algorithm<Cpu>>,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Algorithm<Cpu> for SpyAlgo {
    fn id(&self) -> &'static str {
        self.inner.id()
    }
    fn net_config(&self) -> &NetConfig {
        self.inner.net_config()
    }
    fn spec(&self) -> AlgoSpec {
        self.inner.spec()
    }
    fn td_params(&self) -> (f32, f32) {
        self.inner.td_params()
    }
    fn act(&mut self, obs: &[f32]) -> (Vec<f32>, f32) {
        self.inner.act(obs)
    }
    fn deterministic_action(&self, obs: &[f32]) -> Vec<f32> {
        self.inner.deterministic_action(obs)
    }
    fn value_single(&self, obs: &[f32]) -> f32 {
        self.inner.value_single(obs)
    }
    fn value_all(&self, obs: &[f32]) -> Vec<f32> {
        self.inner.value_all(obs)
    }
    fn update(&mut self, batch: &UpdateBatch) -> UpdateStats {
        self.log.lock().unwrap().push("update");
        self.inner.update(batch)
    }
    fn imitate(&mut self, o: &[f32], t: &[f32], e: usize, m: usize) -> Option<f32> {
        self.inner.imitate(o, t, e, m)
    }
    fn is_off_policy(&self) -> bool {
        self.inner.is_off_policy()
    }
    fn observe_transition(&mut self, t: &crate::buffer::Transition) {
        self.inner.observe_transition(t)
    }
    fn gradient_steps_per_env_step(&self) -> f32 {
        self.inner.gradient_steps_per_env_step()
    }
    fn set_normalizer(&mut self, n: RunningNormalizer) {
        self.inner.set_normalizer(n)
    }
    fn save_weights(&self, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.save_weights(dir)
    }
    fn load_weights(
        &mut self,
        dir: &Path,
        device: &burn::backend::ndarray::NdArrayDevice,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.load_weights(dir, device)
    }
    fn explain_forward(
        &mut self,
        obs: burn::tensor::Tensor<Cpu, 2>,
        action: burn::tensor::Tensor<Cpu, 2>,
    ) -> ExplainOut<Cpu> {
        self.log.lock().unwrap().push("trace");
        self.inner.explain_forward(obs, action)
    }
    fn explain_dim_scalar(
        &mut self,
        obs: burn::tensor::Tensor<Cpu, 2>,
        dim: usize,
    ) -> burn::tensor::Tensor<Cpu, 1> {
        self.inner.explain_dim_scalar(obs, dim)
    }
    fn device(&self) -> &burn::backend::ndarray::NdArrayDevice {
        self.inner.device()
    }
}

#[test]
fn rollout_shorter_than_sample_steps_does_not_panic() {
    let device = crate::backend::cpu_device();
    let mut tcfg = tiny_tcfg();
    tcfg.iterations = 1;
    tcfg.rollout_steps = 4;
    tcfg.env_max_steps = 4;
    tcfg.decision_trace = TraceConfig {
        enabled: true,
        sample_steps: 5,
        top_k: 5,
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig::default(),
    };
    let mut env = AvionicsEnv::new(&config_path(), tcfg.env_dt, tcfg.env_max_steps).unwrap();
    run_with_env::<Cpu>(
        &tcfg,
        &crate::telemetry::TelemetryConfig::disabled(),
        &ncfg,
        &spec,
        &device,
        None,
        &mut env,
        None,
        None,
        None,
        None,
        None,
        None,
        &mut TrainObserver::disabled(),
    )
    .expect("a short rollout must not divide by zero");
}

#[test]
fn decision_trace_runs_before_the_update() {
    let device = crate::backend::cpu_device();
    let mut tcfg = tiny_tcfg();
    tcfg.iterations = 1;
    tcfg.rollout_steps = 32;
    tcfg.env_max_steps = 32;
    tcfg.decision_trace = TraceConfig {
        enabled: true,
        sample_steps: 3,
        top_k: 3,
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo {
        config: PpoConfig::default(),
    };
    let inner: Box<dyn Algorithm<Cpu>> = crate::algo::make_algorithm(&spec, &ncfg, 7, &device);
    let log = Arc::new(Mutex::new(Vec::new()));
    let spy: Box<dyn Algorithm<Cpu>> = Box::new(SpyAlgo {
        inner,
        log: log.clone(),
    });

    let root = scratch("order");
    let tele = crate::telemetry::TelemetryConfig {
        run_root: root.to_str().unwrap().to_string(),
        name: Some("order".into()),
    };
    let mut env = AvionicsEnv::new(&config_path(), tcfg.env_dt, tcfg.env_max_steps).unwrap();
    run_with_env::<Cpu>(
        &tcfg,
        &tele,
        &ncfg,
        &spec,
        &device,
        Some(spy),
        &mut env,
        None,
        None,
        None,
        None,
        None,
        None,
        &mut TrainObserver::disabled(),
    )
    .expect("spy run should succeed");

    let events = log.lock().unwrap();
    let trace = events
        .iter()
        .position(|e| *e == "trace")
        .expect("trace called");
    let update = events
        .iter()
        .position(|e| *e == "update")
        .expect("update called");
    assert!(
        trace < update,
        "trace must run before update, got {events:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
