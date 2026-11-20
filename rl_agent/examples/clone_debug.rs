//! Temporary: check the checkpoint's raw actor mean on demo observations.

use std::path::Path;

use burn::prelude::*;
use burn::record::{BinFileRecorder, FullPrecisionSettings};
use flight_core::MissionConfig;
use rl_agent::backend::{cpu_device, Cpu};
use rl_agent::contracts::MISSION_OBS_DIM;
use rl_agent::imitate::collect_heuristic_demos;
use rl_agent::mission_env::{MissionEnv, RewardProfile};
use rl_agent::net::{ActorCritic, NetConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = Path::new("/tmp/mission_dagger2");
    let net_cfg: NetConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("net.json"))?)?;
    let device = cpu_device();
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    let mut net = ActorCritic::<Cpu>::new(&device, &net_cfg, 42);
    net = net.load_file(dir.join("net"), &recorder, &device)?;
    let norm: rl_agent::normalize::RunningNormalizer =
        serde_json::from_str(&std::fs::read_to_string(dir.join("normalizer.json"))?)?;
    println!("normalizer count {} dim {}", norm.count, norm.dim);

    let mut env = MissionEnv::new(
        "m_sweep_mini.toml",
        MissionConfig::default(),
        RewardProfile::balanced(),
        7,
    )?;
    let batch = collect_heuristic_demos(&mut env, 1, 4500);
    let obs_norm = norm.normalize_batch(&batch.obs);
    let mut err = [0.0f64; 4];
    let n = batch.samples();
    for (ob, target) in obs_norm
        .chunks_exact(MISSION_OBS_DIM)
        .zip(batch.actions.chunks_exact(4))
    {
        let x = Tensor::<Cpu, 1>::from_floats(ob, &device).reshape([1, MISSION_OBS_DIM]);
        let mu: Vec<f32> = net.mean(x).into_data().to_vec::<f32>()?;
        for d in 0..4 {
            err[d] += (mu[d] as f64 - target[d] as f64).powi(2);
        }
    }
    for d in 0..4 {
        println!("channel {d} raw-mu rmse {:.4}", (err[d] / n as f64).sqrt());
    }
    Ok(())
}
