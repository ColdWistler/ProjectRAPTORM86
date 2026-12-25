//! Temporary: log the cloned policy's approach to the pickup.

use flight_core::{MissionConfig, MissionScenario};
use rl_agent::backend::{cpu_device, Cpu};
use rl_agent::contracts::{mission_observation, MISSION_OBS_DIM, OBS_PICKUP_DISTANCE};
use rl_agent::policy::{HeuristicPolicy, Policy, PolicyContext, RlPolicy};
use rl_agent::trainer::load_checkpoint;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/m_bc_dag".into());
    let cp = load_checkpoint::<Cpu>(&path, &cpu_device(), 42)?;
    let mut policy = RlPolicy::new(
        cp.algorithm,
        cp.normalizer,
        rl_agent::policy::ExpertCard {
            id: "bc".into(),
            model: rl_agent::policy::ModelKind::Ppo,
            specialization: rl_agent::policy::Specialization::Full,
            contract: rl_agent::contracts::MISSION_CONTRACT.into(),
            reward_profile: "balanced".into(),
            obs_mask: (0..MISSION_OBS_DIM).collect(),
            trained_steps: 0,
            seed: 42,
            git_commit: "x".into(),
            notes: "x".into(),
        },
    );

    let cfg = MissionConfig::default();
    let mut env = flight_core::MissionEnvironment::new("m_sweep_mini.toml", cfg.clone(), 42)?;
    let capture_speed = cfg.resolve_capture_speed(env.aircraft_config());
    let stall = flight_core::stall_speed(env.aircraft_config(), cfg.cruise_altitude);
    let mut heuristic = HeuristicPolicy::new(cfg.cruise_airspeed, capture_speed, stall);
    let scenario = MissionScenario {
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
    };
    let r = env.reset_with_scenario(&scenario);
    let mut obs = mission_observation(&r.avionics, &r.features).to_vec();
    let mut features = r.features;
    policy.reset();
    heuristic.reset();
    println!("capture_speed {capture_speed:.2} stall {stall:.2}");
    println!("step | dist   spd  alt | phase | clone r/p/t        | heur r/p/t         | spd_err");
    for step in 0..4500 {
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
        let a = policy.deterministic_action(&obsf, &ctx);
        let h = heuristic.act(&obsf, &ctx);
        let dist = obs[OBS_PICKUP_DISTANCE] * 2500.0;
        if step % 100 == 0 || (dist < 120.0 && step % 20 == 0) {
            let airspeed = obs[11];
            let altitude = obs[10];
            let speed_err = obs[34];
            println!("{step:4} | {dist:6.1} {airspeed:5.1} {altitude:6.0} | {:?} | {:.3} {:.3} {:.3} | {:.3} {:.3} {:.3} | {speed_err:.3}",
                env.phase(), a[0], a[1], a[3], h[0], h[1], h[3]);
        }
        let av = flight_core::AvionicsAction {
            roll_cmd: a[0] as f64,
            pitch_cmd: a[1] as f64,
            yaw_rate_cmd: a[2] as f64,
            throttle: a[3] as f64,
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
