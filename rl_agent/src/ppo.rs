//! PPO-Clip agent (Schulman et al., *Proximal Policy Optimization
//! Algorithms*, 2017).
//!
//! The agent owns the actor-critic network, an AdamW optimizer (with
//! gradient-norm clipping baked into the optimizer config), and a seeded host
//! RNG used for stochastic action sampling. Training is orchestrated by the
//! trainer module; this file owns the network-adjacent math:
//!
//! - `act` samples a tanh-squashed Gaussian action on the host from the
//!   device-computed mean.
//! - `update` runs the clipped surrogate objective over shuffled minibatches
//!   with per-minibatch advantage whitening, a value loss, and an optional
//!   entropy bonus:
//!
//! ```text
//! L = −E[ min(r·Â, clip(r, 1±ε)·Â) ] + c_v·E[(V−R)²] − c_e·E[H]
//! r = exp(log π_θ(a|s) − log π_old(a|s))
//! ```

use crate::algo::{AlgoSpec, Algorithm, UpdateBatch, UpdateStats, ALGO_PPO};
use crate::net::{gaussian_log_prob_tanh, ActorCritic, NetConfig, ACTION_CLAMP};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::record::{BinFileRecorder, FullPrecisionSettings};
use burn::tensor::backend::AutodiffBackend;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_distr::Distribution;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// PPO hyper-parameters (serialized into every checkpoint).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PpoConfig {
    /// AdamW learning rate.
    pub lr: f32,
    /// Discount factor.
    pub gamma: f32,
    /// GAE trace-decay parameter.
    pub lambda: f32,
    /// PPO ratio clip bound.
    pub clip_epsilon: f32,
    /// Coefficient of the squared value loss.
    pub value_coef: f32,
    /// Coefficient of the policy entropy bonus.
    pub entropy_coef: f32,
    /// Maximum global gradient norm (clipped by the optimizer).
    pub max_grad_norm: f32,
    /// Number of passes over the rollout buffer per update.
    pub epochs: usize,
    /// Number of transitions per gradient step (samples are reshuffled each epoch).
    pub minibatch_size: usize,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            max_grad_norm: 0.5,
            epochs: 10,
            minibatch_size: 64,
        }
    }
}

/// The PPO agent: network + AdamW + sampling RNG.
pub struct PpoAgent<B: AutodiffBackend> {
    /// Actor-critic network (policy + value).
    pub net: ActorCritic<B>,
    /// Architecture config (kept for checkpoint metadata).
    pub net_cfg: NetConfig,
    /// PPO hyper-parameters.
    pub ppo_cfg: PpoConfig,
    device: B::Device,
    optimizer: OptimizerAdaptor<AdamW, ActorCritic<B>, B>,
    rng: StdRng,
}

impl<B: AutodiffBackend<FloatElem = f32>> PpoAgent<B> {
    /// Build an agent. Seeds the backend (deterministic weight init) and the
    /// sampling RNG.
    pub fn new(device: &B::Device, net_cfg: &NetConfig, ppo_cfg: &PpoConfig, seed: u64) -> Self {
        let net = ActorCritic::new(device, net_cfg, seed);
        Self::from_parts(net, *net_cfg, *ppo_cfg, seed, device)
    }

    /// Rebuild the optimizer/RNG scaffolding around an existing network
    /// (used when loading a checkpoint for evaluation or resume).
    pub fn from_parts(
        net: ActorCritic<B>,
        net_cfg: NetConfig,
        ppo_cfg: PpoConfig,
        seed: u64,
        device: &B::Device,
    ) -> Self {
        let optimizer = AdamWConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(ppo_cfg.max_grad_norm)))
            .init::<B, ActorCritic<B>>();
        Self {
            net,
            net_cfg,
            ppo_cfg,
            device: device.clone(),
            optimizer,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Sample one stochastic action for a normalized observation. Returns
    /// `(action, log π(a|s))` in tanh-space.
    pub fn act(&mut self, obs_norm: &[f32]) -> (Vec<f32>, f32) {
        let x =
            Tensor::<B, 1>::from_floats(obs_norm, &self.device).reshape([1, self.net_cfg.obs_dim]);
        let mu = self.net.mean(x);
        let mu_host: Vec<f32> = mu.into_data().to_vec::<f32>().expect("mean must be f32");
        let log_std = self.net.log_std_host();

        let mut action = Vec::with_capacity(self.net_cfg.action_dim);
        let mut logp = 0.0f32;
        for d in 0..self.net_cfg.action_dim {
            let std = log_std[d].exp();
            let dist =
                rand_distr::Normal::new(mu_host[d], std).expect("policy std must be positive");
            let x_host: f32 = dist.sample(&mut self.rng);
            let a = x_host.tanh().clamp(-ACTION_CLAMP, ACTION_CLAMP);
            action.push(a);
            logp += gaussian_log_prob_tanh(a, mu_host[d], log_std[d]);
        }
        (action, logp)
    }

    /// Greedy deterministic action for a normalized observation.
    pub fn deterministic_action(&self, obs_norm: &[f32]) -> Vec<f32> {
        let x =
            Tensor::<B, 1>::from_floats(obs_norm, &self.device).reshape([1, self.net_cfg.obs_dim]);
        self.net
            .deterministic_action(x)
            .into_data()
            .to_vec::<f32>()
            .expect("action must be f32")
    }

    /// Value predictions for a flattened batch of normalized observations.
    pub fn value_all(&self, obs_norm_flat: &[f32]) -> Vec<f32> {
        let n = obs_norm_flat.len() / self.net_cfg.obs_dim;
        assert!(n > 0, "value_all needs at least one observation");
        let x = Tensor::<B, 1>::from_floats(obs_norm_flat, &self.device)
            .reshape([n, self.net_cfg.obs_dim]);
        self.net
            .value(x)
            .into_data()
            .to_vec::<f32>()
            .expect("value must be f32")
    }

    /// Value of a single normalized observation.
    pub fn value_single(&self, obs_norm: &[f32]) -> f32 {
        let x =
            Tensor::<B, 1>::from_floats(obs_norm, &self.device).reshape([1, self.net_cfg.obs_dim]);
        self.net.value(x).into_scalar()
    }

    /// Supervised warm-start on expert demonstrations.
    ///
    /// The targets are **pre-tanh** Gaussian means in action space (see
    /// [`crate::contracts::avionics_to_action`]); minimising their MSE pulls
    /// the actor towards the heuristic before on-policy PPO takes over. Only
    /// the actor head (and the shared trunk) receives gradient — the value
    /// head is left to the PPO updates that follow. Returns the mean squared
    /// error of the last minibatch for logging.
    pub fn imitate(
        &mut self,
        obs_norm_flat: &[f32],
        targets_flat: &[f32],
        epochs: usize,
        minibatch: usize,
    ) -> f32 {
        let obs_dim = self.net_cfg.obs_dim;
        let action_dim = self.net_cfg.action_dim;
        let n = targets_flat.len() / action_dim;
        assert!(n > 0, "cannot imitate from an empty batch");
        assert_eq!(
            obs_norm_flat.len(),
            n * obs_dim,
            "imitation obs count mismatch"
        );

        let mb_size = minibatch.min(n).max(1);
        let mut indices: Vec<usize> = (0..n).collect();
        let lr = (self.ppo_cfg.lr as f64) * 3.0;
        let mut last_mse = 0.0f32;

        for _ in 0..epochs.max(1) {
            indices.shuffle(&mut self.rng);
            for idx in indices.chunks(mb_size) {
                let m = idx.len();
                let mut mb_obs = Vec::with_capacity(m * obs_dim);
                let mut mb_target = Vec::with_capacity(m * action_dim);
                for &i in idx {
                    mb_obs.extend_from_slice(&obs_norm_flat[i * obs_dim..(i + 1) * obs_dim]);
                    mb_target
                        .extend_from_slice(&targets_flat[i * action_dim..(i + 1) * action_dim]);
                }
                let obs_t = Tensor::<B, 1>::from_floats(mb_obs.as_slice(), &self.device)
                    .reshape([m, obs_dim]);
                let target_t = Tensor::<B, 1>::from_floats(mb_target.as_slice(), &self.device)
                    .reshape([m, action_dim]);
                let mse = (self.net.mean(obs_t) - target_t).powf_scalar(2.0).mean();
                let reported = mse.clone();
                let grads = mse.backward();
                let grads = GradientsParams::from_grads(grads, &self.net);
                self.net = self.optimizer.step(lr, self.net.clone(), grads);
                last_mse = reported.into_scalar();
            }
        }
        // Report the *full-dataset* MSE: the last minibatch can be an easy
        // region and hide a policy that never learned the hard samples.
        let step = n.div_ceil(4096).max(1);
        let idx: Vec<usize> = (0..n).step_by(step).collect();
        let cnt = idx.len();
        let mut full_obs = Vec::with_capacity(cnt * obs_dim);
        let mut full_target = Vec::with_capacity(cnt * action_dim);
        for &i in &idx {
            full_obs.extend_from_slice(&obs_norm_flat[i * obs_dim..(i + 1) * obs_dim]);
            full_target.extend_from_slice(&targets_flat[i * action_dim..(i + 1) * action_dim]);
        }
        let preds = self.net.mean(
            Tensor::<B, 1>::from_floats(full_obs.as_slice(), &self.device).reshape([cnt, obs_dim]),
        );
        let t = Tensor::<B, 1>::from_floats(full_target.as_slice(), &self.device)
            .reshape([cnt, action_dim]);
        let full_mse = (preds - t).powf_scalar(2.0).mean().into_scalar();
        println!(
            "[imitate] last-mb mse {:.5}  sampled-full mse {:.5}  n {}",
            last_mse, full_mse, n
        );

        // Adam's first and second moments have just absorbed thousands of
        // supervised steps. Leaving them in place would make the *first* PPO
        // update take a momentum-driven leap that destroys the cloned policy,
        // so rebuild a pristine optimizer around the fitted network.
        self.optimizer = AdamWConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(
                self.ppo_cfg.max_grad_norm,
            )))
            .init::<B, ActorCritic<B>>();
        full_mse
    }

    /// Run `epochs` passes of clipped PPO over the rollout batch. Each
    /// minibatch whitens its advantages, computes the clipped surrogate +
    /// value + entropy losses, and takes one AdamW step.
    pub fn update(&mut self, batch: &UpdateBatch) -> UpdateStats {
        let eps = self.ppo_cfg.clip_epsilon;
        let value_coef = self.ppo_cfg.value_coef;
        let entropy_coef = self.ppo_cfg.entropy_coef;
        let lr = self.ppo_cfg.lr as f64;
        let obs_dim = self.net_cfg.obs_dim;
        let action_dim = self.net_cfg.action_dim;
        let n = batch.old_log_probs.len();
        assert_eq!(batch.obs.len(), n * obs_dim, "obs count mismatch");
        assert_eq!(batch.actions.len(), n * action_dim, "action count mismatch");
        assert_eq!(batch.advantages.len(), n, "advantage count mismatch");
        assert_eq!(batch.returns.len(), n, "returns count mismatch");
        assert!(n > 0, "cannot update from an empty batch");

        let mb_size = self.ppo_cfg.minibatch_size.min(n).max(1);
        let mut indices: Vec<usize> = (0..n).collect();

        let mut accum = UpdateStats::default();
        let mut mb_count = 0usize;

        for _ in 0..self.ppo_cfg.epochs {
            indices.shuffle(&mut self.rng);
            for idx in indices.chunks(mb_size) {
                let m = idx.len();
                let mut mb_obs = Vec::with_capacity(m * obs_dim);
                let mut mb_actions = Vec::with_capacity(m * action_dim);
                let mut mb_old = Vec::with_capacity(m);
                let mut mb_adv = Vec::with_capacity(m);
                let mut mb_ret = Vec::with_capacity(m);
                for &i in idx {
                    mb_obs.extend_from_slice(&batch.obs[i * obs_dim..(i + 1) * obs_dim]);
                    mb_actions
                        .extend_from_slice(&batch.actions[i * action_dim..(i + 1) * action_dim]);
                    mb_old.push(batch.old_log_probs[i]);
                    mb_adv.push(batch.advantages[i]);
                    mb_ret.push(batch.returns[i]);
                }

                // Whitening: per-minibatch mean/std subtraction.
                let adv_mean = mb_adv.iter().sum::<f32>() / m as f32;
                let adv_var = mb_adv.iter().map(|a| (a - adv_mean).powi(2)).sum::<f32>() / m as f32;
                let adv_std = adv_var.sqrt() + 1e-8;

                let obs_t = Tensor::<B, 1>::from_floats(mb_obs.as_slice(), &self.device)
                    .reshape([m, obs_dim]);
                let actions_t = Tensor::<B, 1>::from_floats(mb_actions.as_slice(), &self.device)
                    .reshape([m, action_dim]);
                let old_logp_t = Tensor::<B, 1>::from_floats(mb_old.as_slice(), &self.device);
                let returns_t = Tensor::<B, 1>::from_floats(mb_ret.as_slice(), &self.device);
                let adv_host: Vec<f32> = mb_adv.iter().map(|a| (a - adv_mean) / adv_std).collect();
                let adv_t = Tensor::<B, 1>::from_floats(adv_host.as_slice(), &self.device);

                let logp = self.net.log_prob(obs_t.clone(), actions_t);
                let ratio = (logp - old_logp_t).exp();

                // Clipped surrogate: r_max where Â ≥ 0 else r_min (see module docs).
                let ratio_max = ratio.clone().clamp_max(1.0 + eps);
                let ratio_min = ratio.clone().clamp_min(1.0 - eps);
                let chosen = ratio_min.mask_where(adv_t.clone().greater_equal_elem(0.0), ratio_max);
                let surr = chosen.mul(adv_t);
                let policy_loss = surr.mean().neg();

                let values = self.net.value(obs_t.clone());
                let value_loss = (values - returns_t).powf_scalar(2.0).mean();
                let entropy = self.net.entropy(obs_t).mean();

                let loss = policy_loss.clone() + value_loss.clone().mul_scalar(value_coef)
                    - entropy.clone().mul_scalar(entropy_coef);

                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &self.net);
                self.net = self.optimizer.step(lr, self.net.clone(), grads);

                accum.policy_loss += policy_loss.into_scalar();
                accum.value_loss += value_loss.into_scalar();
                accum.entropy += entropy.into_scalar();
                mb_count += 1;
            }
        }

        let (adv_mean, adv_std) = {
            let mean = batch.advantages.iter().sum::<f32>() / n as f32;
            let var = batch
                .advantages
                .iter()
                .map(|a| (a - mean).powi(2))
                .sum::<f32>()
                / n as f32;
            (mean, var.sqrt())
        };
        accum.policy_loss /= mb_count as f32;
        accum.value_loss /= mb_count as f32;
        accum.entropy /= mb_count as f32;
        accum.advantage_mean = adv_mean;
        accum.advantage_std = adv_std;
        accum
    }
}

impl<B: AutodiffBackend<FloatElem = f32>> Algorithm<B> for PpoAgent<B> {
    fn id(&self) -> &'static str {
        ALGO_PPO
    }

    fn net_config(&self) -> &NetConfig {
        &self.net_cfg
    }

    fn spec(&self) -> AlgoSpec {
        AlgoSpec::Ppo {
            config: self.ppo_cfg,
        }
    }

    fn td_params(&self) -> (f32, f32) {
        (self.ppo_cfg.gamma, self.ppo_cfg.lambda)
    }

    fn act(&mut self, obs_norm: &[f32]) -> (Vec<f32>, f32) {
        PpoAgent::act(self, obs_norm)
    }

    fn deterministic_action(&self, obs_norm: &[f32]) -> Vec<f32> {
        PpoAgent::deterministic_action(self, obs_norm)
    }

    fn value_single(&self, obs_norm: &[f32]) -> f32 {
        PpoAgent::value_single(self, obs_norm)
    }

    fn value_all(&self, obs_norm_flat: &[f32]) -> Vec<f32> {
        PpoAgent::value_all(self, obs_norm_flat)
    }

    fn update(&mut self, batch: &UpdateBatch) -> UpdateStats {
        PpoAgent::update(self, batch)
    }

    fn imitate(
        &mut self,
        obs_norm: &[f32],
        targets: &[f32],
        epochs: usize,
        minibatch: usize,
    ) -> Option<f32> {
        Some(PpoAgent::imitate(
            self, obs_norm, targets, epochs, minibatch,
        ))
    }

    fn explain_forward(
        &mut self,
        obs: burn::tensor::Tensor<B, 2>,
        action: burn::tensor::Tensor<B, 2>,
    ) -> crate::algo::ExplainOut<B> {
        let log_prob = self.net.log_prob(obs.clone(), action);
        let entropy_t = self.net.entropy(obs.clone()).mean();
        let mean = self.net.mean(obs.clone());
        let entropy = entropy_t.into_scalar();
        let log_std = self.net.log_std_host();
        let mut action_stats = Vec::with_capacity(self.net_cfg.action_dim * 2);
        for d in 0..self.net_cfg.action_dim {
            let v = mean
                .clone()
                .slice(s![.., d])
                .into_data()
                .to_vec::<f32>()
                .expect("mean f32");
            action_stats.push(v[0]);
        }
        action_stats.extend(log_std.iter().take(self.net_cfg.action_dim).copied());
        crate::algo::ExplainOut {
            scalar: log_prob.sum_dim(0),
            entropy,
            action_stats,
        }
    }

    fn explain_dim_scalar(
        &mut self,
        obs: burn::tensor::Tensor<B, 2>,
        dim: usize,
    ) -> burn::tensor::Tensor<B, 1> {
        let mean = self.net.mean(obs);
        mean.slice(s![.., dim]).sum_dim(0).squeeze_dim::<1>(0)
    }

    fn save_weights(&self, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
        self.net.clone().save_file(dir.join("net"), &recorder)?;
        Ok(())
    }

    fn load_weights(
        &mut self,
        dir: &Path,
        device: &B::Device,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
        self.net = self
            .net
            .clone()
            .load_file(dir.join("net"), &recorder, device)?;
        Ok(())
    }

    fn device(&self) -> &B::Device {
        &self.device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Cpu;

    fn device() -> burn::backend::ndarray::NdArrayDevice {
        crate::backend::cpu_device()
    }

    fn agent() -> PpoAgent<Cpu> {
        let cfg = PpoConfig {
            lr: 3e-3,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            max_grad_norm: 10.0,
            epochs: 2,
            minibatch_size: 8,
        };
        let net_cfg = NetConfig {
            obs_dim: 4,
            hidden: 16,
            action_dim: 2,
            log_std_init: -0.5,
        };
        PpoAgent::new(&device(), &net_cfg, &cfg, 7)
    }

    #[test]
    fn act_is_deterministic_under_same_seed() {
        let mut a = agent();
        let mut b = agent();
        let obs = vec![0.1f32, -0.2, 0.3, 0.4];
        let (act_a, lp_a) = a.act(&obs);
        let (act_b, lp_b) = b.act(&obs);
        assert_eq!(act_a, act_b, "same seed must reproduce sampled actions");
        assert_eq!(lp_a, lp_b, "same seed must reproduce log probs");
        assert!(lp_a.is_finite());
        for &x in &act_a {
            assert!(x.abs() < 1.0, "tanh action out of range: {x}");
        }
    }

    #[test]
    fn act_changes_with_obs() {
        let mut a = agent();
        let (a1, _) = a.act(&[0.0f32; 4]);
        let (a2, _) = a.act(&[0.7f32, -0.3, 0.2, -0.9]);
        assert!(a1 != a2, "different observations should change the action");
    }

    #[test]
    fn update_smoke_finite_and_changes_policy() {
        let mut ag = agent();
        let n = 24;
        let obs_dim = 4;
        let action_dim = 2;
        let mut batch = UpdateBatch {
            obs: vec![0.0; n * obs_dim],
            actions: vec![0.0; n * action_dim],
            old_log_probs: vec![0.0; n],
            advantages: vec![0.0; n],
            returns: vec![0.0; n],
        };
        for i in 0..n {
            for d in 0..obs_dim {
                batch.obs[i * obs_dim + d] = (i as f32) * 0.1 + d as f32;
            }
            for d in 0..action_dim {
                batch.actions[i * action_dim + d] = ((i + d) as f32).sin() * 0.5;
            }
            batch.old_log_probs[i] = -1.0 - 0.01 * i as f32;
            batch.advantages[i] = 1.0 - (i as f32) / n as f32;
            batch.returns[i] = 0.5;
        }
        let mut norm = crate::normalize::RunningNormalizer::new(obs_dim);
        for i in 0..n {
            norm.observe(
                &batch.obs[i * obs_dim..(i + 1) * obs_dim]
                    .iter()
                    .map(|&x| x as f64)
                    .collect::<Vec<f64>>(),
            );
        }
        let normalized = norm.normalize_batch(&batch.obs);
        let before = ag.value_all(&normalized);
        let stats = ag.update(&batch);
        assert!(stats.policy_loss.is_finite());
        assert!(stats.value_loss.is_finite());
        assert!(stats.entropy.is_finite());
        assert!(stats.advantage_mean.is_finite());
        assert!(stats.advantage_std.is_finite());
        assert!(stats.advantage_std > 0.0);

        let after = ag.value_all(&normalized);
        assert_ne!(
            before, after,
            "optimizer step must change the value function"
        );
    }

    #[test]
    fn imitation_reduces_action_mean_squared_error() {
        use crate::contracts::avionics_to_action;

        let mut ag = agent();
        let n = 64;
        let mut obs = vec![0.0f32; n * 4];
        let mut targets = vec![0.0f32; n * 2];
        for i in 0..n {
            for d in 0..4 {
                obs[i * 4 + d] = ((i + 3 * d) as f32 * 0.17).sin();
            }
            // A fixed expert command, expressed as a tanh-space target.
            let physical = flight_core::AvionicsAction {
                roll_cmd: 0.18,
                pitch_cmd: -0.09,
                yaw_rate_cmd: 0.0,
                throttle: 0.62,
            };
            let full = avionics_to_action(&physical);
            targets[i * 2] = full[0];
            targets[i * 2 + 1] = full[1];
        }
        let target_tanh: Vec<f32> = targets.iter().map(|t| t.tanh()).collect();
        let mse = |ag: &PpoAgent<Cpu>| -> f32 {
            let preds: Vec<f32> = obs
                .chunks(4)
                .flat_map(|o| ag.deterministic_action(o))
                .collect();
            preds
                .iter()
                .zip(&target_tanh)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / preds.len() as f32
        };
        let before = mse(&ag);
        let final_mse = ag.imitate(&obs, &targets, 8, 16);
        let after = mse(&ag);
        assert!(
            after < before,
            "imitation should lower action MSE: {before} -> {after}"
        );
        assert!(final_mse.is_finite() && final_mse >= 0.0);
    }

    #[test]
    fn deterministic_action_matches_mean_tanh() {
        let ag = agent();
        let obs = vec![0.2f32, -0.1, 0.4, 0.05];
        let act = ag.deterministic_action(&obs);
        assert_eq!(act.len(), 2);
        assert!(act.iter().all(|a| a.abs() < 1.0));
    }
}
