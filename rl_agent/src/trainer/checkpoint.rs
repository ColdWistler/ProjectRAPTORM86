#![allow(unused_imports)]
use crate::algo::{make_algorithm, AlgoSpec, Algorithm};
use crate::net::NetConfig;
use crate::normalize::RunningNormalizer;
use crate::ppo::PpoConfig;
use burn::tensor::backend::AutodiffBackend;
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::env::{EnvSpec, TrainerConfig};
use super::stats::EvalMetrics;

/// Optional metadata persisted beside the weights so an evaluator can
/// reconstruct contract, reward profile, and specialization without guessing.
///
/// Every field is optional so an avionics run can keep writing only the four
/// 0.2.0 files; mission runs populate all of them.
pub struct CheckpointMeta<'a> {
    pub mission: Option<&'a crate::contracts::MissionSummary>,
    pub expert: Option<&'a crate::policy::ExpertCard>,
    pub reward: Option<&'a crate::mission_env::RewardProfile>,
    pub specialization: Option<&'a str>,
}

/// Save the model weights (bin) plus JSON configs and normalizer.
///
/// The algorithm id + hyper-parameters are persisted as `algo.json`; the
/// network architecture as `net.json`; weights as `net.bin` (via the
/// algorithm's own recorder). Mission runs additionally write `mission.json`,
/// `expert.json`, and `reward.json` when present in `meta`; `specialization`
/// rides in `expert.json`.
pub fn save_checkpoint<B: AutodiffBackend<FloatElem = f32>>(
    agent: &dyn Algorithm<B>,
    normalizer: &RunningNormalizer,
    tcfg: &TrainerConfig,
    ncfg: &NetConfig,
    dir: &str,
    meta: &CheckpointMeta<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    agent.save_weights(Path::new(dir))?;
    write_json(
        Path::new(dir).join("net.json"),
        &serde_json::to_string_pretty(ncfg)?,
    )?;
    write_json(Path::new(dir).join("algo.json"), &agent.spec().to_json()?)?;
    write_json(
        Path::new(dir).join("trainer.json"),
        &serde_json::to_string_pretty(tcfg)?,
    )?;
    write_json(
        Path::new(dir).join("normalizer.json"),
        &serde_json::to_string_pretty(normalizer)?,
    )?;
    if let Some(mission) = meta.mission {
        write_json(
            Path::new(dir).join("mission.json"),
            &serde_json::to_string_pretty(mission)?,
        )?;
    }
    if let Some(expert) = meta.expert {
        write_json(
            Path::new(dir).join("expert.json"),
            &serde_json::to_string_pretty(expert)?,
        )?;
    }
    if let Some(reward) = meta.reward {
        write_json(
            Path::new(dir).join("reward.json"),
            &serde_json::to_string_pretty(reward)?,
        )?;
    }
    Ok(())
}

fn write_json(path: std::path::PathBuf, contents: &str) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write(path, contents)?;
    Ok(())
}

/// Loaded checkpoint: the trained algorithm plus the stats needed to run it.
pub struct Checkpoint<B: AutodiffBackend<FloatElem = f32>> {
    /// Trained algorithm (weights on `device`), algorithm-agnostic.
    pub algorithm: Box<dyn Algorithm<B>>,
    /// Normalizer stats to apply before feeding observations to the net.
    pub normalizer: RunningNormalizer,
}

/// Load a checkpoint from `dir`. Optimizer state is not stored in v1 and is
/// rebuilt fresh from the algorithm config by the factory.
///
/// Checkpoints written by v0.1 trainers (before the algorithm layer) used
/// `ppo.json` instead of `algo.json`; those are still loadable.
pub fn load_checkpoint<B: AutodiffBackend<FloatElem = f32>>(
    dir: &str,
    device: &B::Device,
    seed: u64,
) -> Result<Checkpoint<B>, Box<dyn std::error::Error>> {
    let net_cfg: NetConfig =
        serde_json::from_str(&std::fs::read_to_string(Path::new(dir).join("net.json"))?)?;
    let spec: AlgoSpec = {
        let algo_path = Path::new(dir).join("algo.json");
        if algo_path.exists() {
            AlgoSpec::from_json(&std::fs::read_to_string(algo_path)?)?
        } else {
            // Legacy < 0.2 checkpoints: PPO only.
            let ppo_cfg: PpoConfig =
                serde_json::from_str(&std::fs::read_to_string(Path::new(dir).join("ppo.json"))?)?;
            AlgoSpec::Ppo { config: ppo_cfg }
        }
    };
    let normalizer: RunningNormalizer = serde_json::from_str(&std::fs::read_to_string(
        Path::new(dir).join("normalizer.json"),
    )?)?;
    let mut algorithm = make_algorithm(&spec, &net_cfg, seed, device);
    algorithm.load_weights(Path::new(dir), device)?;
    Ok(Checkpoint {
        algorithm,
        normalizer,
    })
}
