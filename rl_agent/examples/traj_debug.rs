//! Temporary: log clone vs heuristic actions on one trajectory.

use flight_core::{MissionConfig, MissionScenario};
use rl_agent::backend::{cpu_device, Cpu};
use rl_agent::contracts::mission_observation;
use rl_agent::policy::{HeuristicPolicy, Policy, PolicyContext, RlPolicy};
use rl_agent::trainer::load_checkpoint;

fn scenario() -> MissionScenario {
    MissionScenario {
        id: "exam_000".into(),
        pickup_north: 1000.0,
        pickup_east: 0.0,
        pickup_altitude: 800.0,
        initial_phase: flight_core::MissionPhase::Outbound,
        initial_north: None,
        initial_east: None,
        initial_altitude: None,
        initial_airspeed: None,
        kind: flight_core::MissionKind::Skyhook,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cp = load_checkpoint::<Cpu>("/tmp/mission_dagger2", &cpu_device(), 42)?;
    let cfg = MissionConfig::default();
    let mut learned = RlPolicy::new(
        cp.algorithm,
        cp.normalizer,
        rl_agent::policy::ExpertCard {
            id: "bc".into(),
            model: rl_agent::policy::ModelKind::Ppo,
            specialization: rl_agent::policy::Specialization::Full,
            contract: rl_agent::contracts::MISSION_CONTRACT.into(),
            reward_profile: "balanced".into(),
            obs_mask: (0..rl_agent::contracts::MISSION_OBS_DIM).collect(),
            trained_steps: 0,
            seed: 42,
            git_commit: "x".into(),
            notes: "x".into(),
        },
    );

    let mut env = flight_core::MissionEnvironment::new("m_sweep_mini.toml", cfg.clone(), 7)?;
    let capture_speed = cfg.resolve_capture_speed(env.aircraft_config());
    let stall = flight_core::stall_speed(env.aircraft_config(), cfg.cruise_altitude);
    let mut heuristic = HeuristicPolicy::new(cfg.cruise_airspeed, capture_speed, stall);
    let r = env.reset_with_scenario(&scenario());
    let mut obs = mission_observation(&r.avionics, &r.features).to_vec();
    let mut features = r.features;
    learned.reset();
    heuristic.reset();
    println!("step | alt   spd  | clone roll pitch thr   | heur roll pitch thr    | brate crate");
    for step in 0..1200 {
        let ctx = PolicyContext {
            phase: env.phase(),
            step,
            captured: matches!(
                env.phase(),
                flight_core::MissionPhase::Return | flight_core::MissionPhase::Done
            ),
            features: Some(features),
            airport: false,
        };
        let obsf: Vec<f32> = obs.iter().map(|&v| v as f32).collect();
        let a = learned.deterministic_action(&obsf, &ctx);
        let h = heuristic.act(&obsf, &ctx);
        if step % 60 == 0 {
            println!(
                "{step:4} | {:5.0} {:5.1} | {:7.3} {:7.3} {:5.3} | {:7.3} {:7.3} {:5.3} | {:6.3} {:6.3}",
                obs[10], obs[11], a[0], a[1], a[3], h[0], h[1], h[3], obs[32], obs[33]
            );
        }
        let av = flight_core::AvionicsAction {
            roll_cmd: a[0] as f64,
            pitch_cmd: a[1] as f64,
            yaw_rate_cmd: a[2] as f64,
            throttle: (a[3] as f64).clamp(0.0, 1.0),
        };
        let out = env.step(av);
        obs = mission_observation(&out.avionics, &out.features).to_vec();
        features = out.features;
        if out.terminated || out.truncated {
            println!("ended at {step}: {:?}", out.termination);
            break;
        }
    }
    Ok(())
}
