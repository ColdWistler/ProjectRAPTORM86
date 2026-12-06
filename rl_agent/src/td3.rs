//! Twin Delayed Deep Deterministic Policy Gradient (TD3) — off-policy twin-critic
//! with target noise smoothing, delayed actor updates, deterministic tanh actor,
//! and uniform replay.
use crate::algo::{AlgoSpec, Algorithm, UpdateBatch, UpdateStats, ALGO_TD3};
use crate::buffer::Transition;
use crate::net::{polyak_linear, NetConfig};
use crate::normalize::RunningNormalizer;
use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::record::{BinFileRecorder, FullPrecisionSettings};
use burn::tensor::backend::AutodiffBackend;
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rand_distr::Distribution;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const ACTION_CLAMP: f32 = 0.999_999;

/// Default Polyak coefficient for the target networks.
fn default_tau() -> f32 {
    0.005
}

/// TD3 hyper-parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Td3Config {
    pub gamma: f32,
    pub hidden: usize,
    pub buffer_capacity: usize,
    pub batch_size: usize,
    pub max_grad_norm: f32,
    pub lr: f32,
    /// Policy update delay: actor updated every `policy_delay` critic updates.
    pub policy_delay: usize,
    /// Standard deviation of target noise for policy smoothing.
    pub action_noise_std: f32,
    /// Target noise clip = `noise_clip * action_noise_std` (brief: 3.0 * std).
    pub noise_clip: f32,
    /// Polyak coefficient for the target networks.
    #[serde(default = "default_tau")]
    pub tau: f32,
}

impl Default for Td3Config {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            hidden: 256,
            buffer_capacity: 8192,
            batch_size: 64,
            max_grad_norm: 0.5,
            lr: 3e-4,
            policy_delay: 2,
            action_noise_std: 0.2,
            noise_clip: 3.0,
            tau: default_tau(),
        }
    }
}

/// Replay item (same shape as SAC).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplayItem {
    obs: Vec<f32>,
    action: Vec<f32>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    next_obs: Vec<f32>,
}

/// Uniform replay buffer (same approach as SAC / D3QN).
pub struct UniformReplay {
    capacity: usize,
    count: usize,
    items: Vec<Option<ReplayItem>>,
}

impl UniformReplay {
    fn new(cap: usize) -> Self {
        Self {
            capacity: cap,
            count: 0,
            items: vec![None; cap],
        }
    }
    fn len(&self) -> usize {
        self.items.iter().filter(|o| o.is_some()).count()
    }
    fn push(&mut self, item: ReplayItem) {
        let idx = self.count % self.capacity;
        self.items[idx] = Some(item);
        self.count += 1;
    }
    fn sample(&mut self, n: usize, rng: &mut StdRng) -> Vec<ReplayItem> {
        let filled: Vec<usize> = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_some())
            .map(|(i, _)| i)
            .collect();
        if filled.is_empty() {
            return Vec::new();
        }
        let n = n.min(filled.len());
        let mut out = Vec::with_capacity(n);
        let mut chosen = filled.clone();
        for _ in 0..n {
            let idx = rng.gen_range(0..chosen.len());
            let item_idx = chosen.remove(idx);
            if let Some(ref item) = self.items[item_idx % self.capacity] {
                out.push(item.clone());
            }
        }
        out
    }
}

/// Deterministic actor network: MLP trunk → tanh-squashed mean.
#[derive(Module, Debug)]
pub struct ActorNet<B: Backend> {
    trunk: Linear<B>,
    mean_head: Linear<B>,
    device: B::Device,
    obs_dim: usize,
    act_dim: usize,
}

impl<B: Backend> ActorNet<B> {
    pub fn new(device: &B::Device, obs_dim: usize, act_dim: usize, hidden: usize) -> Self {
        let trunk = LinearConfig::new(obs_dim, hidden)
            .with_bias(true)
            .init(device);
        let mean_head = LinearConfig::new(hidden, act_dim)
            .with_bias(true)
            .init(device);
        Self {
            trunk,
            mean_head,
            device: device.clone(),
            obs_dim,
            act_dim,
        }
    }
    /// Forward pass: tanh(squash(mean)) bounded inside (-1, 1).
    pub fn forward(&self, obs: Tensor<B, 2>) -> Tensor<B, 2> {
        let h = self.trunk.forward(obs);
        let h = h.tanh();
        let mean = self.mean_head.forward(h);
        mean.tanh()
    }
}

/// Twin Q-critic: concatenated (obs + action) → scalar Q.
#[derive(Module, Debug)]
pub struct CriticNet<B: Backend> {
    trunk: Linear<B>,
    fc2: Linear<B>,
    q_head: Linear<B>,
    device: B::Device,
    obs_dim: usize,
    act_dim: usize,
}

impl<B: Backend> CriticNet<B> {
    pub fn new(device: &B::Device, obs_dim: usize, act_dim: usize, hidden: usize) -> Self {
        let trunk = LinearConfig::new(obs_dim + act_dim, hidden)
            .with_bias(true)
            .init(device);
        let fc2 = LinearConfig::new(hidden, hidden)
            .with_bias(true)
            .init(device);
        let q_head = LinearConfig::new(hidden, 1).with_bias(true).init(device);
        Self {
            trunk,
            fc2,
            q_head,
            device: device.clone(),
            obs_dim,
            act_dim,
        }
    }
    pub fn forward(&self, obs_act: Tensor<B, 2>) -> Tensor<B, 1> {
        let h = self.trunk.forward(obs_act);
        let h = h.tanh();
        let h = self.fc2.forward(h);
        let h = h.tanh();
        let qv = self.q_head.forward(h);
        qv.squeeze_dim::<1>(1)
    }
}

/// Polyak-average a critic network towards the online critic.
fn polyak_critic<B: Backend>(
    target: &CriticNet<B>,
    online: &CriticNet<B>,
    tau: f32,
) -> CriticNet<B> {
    CriticNet {
        trunk: polyak_linear(&target.trunk, &online.trunk, tau),
        fc2: polyak_linear(&target.fc2, &online.fc2, tau),
        q_head: polyak_linear(&target.q_head, &online.q_head, tau),
        device: target.device.clone(),
        obs_dim: target.obs_dim,
        act_dim: target.act_dim,
    }
}

/// Polyak-average an actor network towards the online actor.
fn polyak_actor<B: Backend>(target: &ActorNet<B>, online: &ActorNet<B>, tau: f32) -> ActorNet<B> {
    ActorNet {
        trunk: polyak_linear(&target.trunk, &online.trunk, tau),
        mean_head: polyak_linear(&target.mean_head, &online.mean_head, tau),
        device: target.device.clone(),
        obs_dim: target.obs_dim,
        act_dim: target.act_dim,
    }
}

pub struct Td3Agent<B: AutodiffBackend<FloatElem = f32>> {
    pub actor: ActorNet<B>,
    pub actor_target: ActorNet<B>,
    pub q1: CriticNet<B>,
    pub q2: CriticNet<B>,
    pub q1_target: CriticNet<B>,
    pub q2_target: CriticNet<B>,
    pub cfg: Td3Config,
    pub device: B::Device,
    pub actor_opt: burn::optim::adaptor::OptimizerAdaptor<AdamW, ActorNet<B>, B>,
    pub critic_opt: burn::optim::adaptor::OptimizerAdaptor<AdamW, CriticNet<B>, B>,
    pub replay: UniformReplay,
    pub rng: StdRng,
    pub net_cfg: NetConfig,
    /// Step counter for delayed policy updates.
    update_counter: usize,
    /// Trainer-owned observation statistics (the replay stores raw values).
    pub normalizer: RunningNormalizer,
}

impl<B: AutodiffBackend<FloatElem = f32>> Td3Agent<B> {
    pub fn new(device: &B::Device, net_cfg: &NetConfig, cfg: &Td3Config, seed: u64) -> Self {
        // Seed the backend and materialize every parameter under one lock:
        // burn's ndarray backend shares one process-wide RNG and initializes
        // `Linear` weights lazily, so an unlocked build is neither
        // reproducible nor safe to clone.
        let (actor, q1, q2) = {
            let _guard = crate::net::init_lock();
            B::seed(device, seed);
            let actor = ActorNet::new(device, net_cfg.obs_dim, net_cfg.action_dim, cfg.hidden);
            let q1 = CriticNet::new(device, net_cfg.obs_dim, net_cfg.action_dim, cfg.hidden);
            let q2 = CriticNet::new(device, net_cfg.obs_dim, net_cfg.action_dim, cfg.hidden);
            crate::net::materialize(&actor);
            crate::net::materialize(&q1);
            crate::net::materialize(&q2);
            (actor, q1, q2)
        };
        // The target networks are *exact copies* of the online networks.
        // Building them from scratch gives the target an unrelated random
        // policy, which makes every bootstrap term meaningless.
        let actor_target = polyak_actor(&actor, &actor, 1.0);
        let q1_target = polyak_critic(&q1, &q1, 1.0);
        let q2_target = polyak_critic(&q2, &q2, 1.0);
        let actor_opt = AdamWConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(cfg.max_grad_norm)))
            .init::<B, ActorNet<B>>();
        let critic_opt = AdamWConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(cfg.max_grad_norm)))
            .init::<B, CriticNet<B>>();
        Self {
            actor,
            actor_target,
            q1,
            q2,
            q1_target,
            q2_target,
            cfg: *cfg,
            device: device.clone(),
            actor_opt,
            critic_opt,
            replay: UniformReplay::new(cfg.buffer_capacity),
            rng: StdRng::seed_from_u64(seed),
            net_cfg: *net_cfg,
            update_counter: 0,
            normalizer: RunningNormalizer::new(net_cfg.obs_dim),
        }
    }

    /// Deterministic greedy action (tanh-squashed).
    pub fn deterministic_action(&self, obs_norm: &[f32]) -> Vec<f32> {
        let obs_t =
            Tensor::<B, 1>::from_floats(obs_norm, &self.device).reshape([1, self.net_cfg.obs_dim]);
        let a_t = self.actor.forward(obs_t);
        let v: Vec<f32> = a_t.into_data().to_vec::<f32>().expect("actor f32");
        v.into_iter()
            .map(|a| a.clamp(-ACTION_CLAMP, ACTION_CLAMP))
            .collect()
    }

    /// Stochastic exploration action: deterministic mean + Gaussian noise, tanh-clamped.
    pub fn act(&mut self, obs_norm: &[f32]) -> (Vec<f32>, f32) {
        let obs_t =
            Tensor::<B, 1>::from_floats(obs_norm, &self.device).reshape([1, self.net_cfg.obs_dim]);
        let mean_t = self.actor.forward(obs_t);
        let mean_v: Vec<f32> = mean_t.into_data().to_vec::<f32>().expect("actor mean f32");
        let mut action = Vec::with_capacity(self.net_cfg.action_dim);
        for &mean in &mean_v {
            let noise: f32 = rand_distr::StandardNormal.sample(&mut self.rng);
            let raw = mean + self.cfg.action_noise_std * noise;
            action.push(raw.tanh().clamp(-ACTION_CLAMP, ACTION_CLAMP));
        }
        // Log-prob is not needed for deterministic actor with exploration; return 0.0.
        (action, 0.0f32)
    }

    pub fn value_single(&self, obs_norm: &[f32]) -> f32 {
        let obs = obs_norm.to_vec();
        let zeros = vec![0.0f32; self.net_cfg.action_dim];
        let mut flat = Vec::with_capacity(self.net_cfg.obs_dim + self.net_cfg.action_dim);
        flat.extend_from_slice(&obs);
        flat.extend_from_slice(&zeros);
        let t = Tensor::<B, 1>::from_floats(flat.as_slice(), &self.device)
            .reshape([1, self.net_cfg.obs_dim + self.net_cfg.action_dim]);
        let q1 = self.q1.forward(t.clone());
        let q2 = self.q2.forward(t);
        let q1_v = q1.into_scalar();
        let q2_v = q2.into_scalar();
        q1_v.min(q2_v)
    }

    pub fn value_all(&self, obs_norm_flat: &[f32]) -> Vec<f32> {
        let n = obs_norm_flat.len() / self.net_cfg.obs_dim;
        let mut flat = Vec::with_capacity(n * (self.net_cfg.obs_dim + self.net_cfg.action_dim));
        for i in 0..n {
            flat.extend_from_slice(
                &obs_norm_flat[i * self.net_cfg.obs_dim..(i + 1) * self.net_cfg.obs_dim],
            );
            flat.extend(std::iter::repeat_n(0.0f32, self.net_cfg.action_dim));
        }
        let t = Tensor::<B, 1>::from_floats(flat.as_slice(), &self.device)
            .reshape([n, self.net_cfg.obs_dim + self.net_cfg.action_dim]);
        let q1 = self
            .q1
            .forward(t.clone())
            .into_data()
            .to_vec::<f32>()
            .expect("q f32");
        let q2 = self
            .q2
            .forward(t)
            .into_data()
            .to_vec::<f32>()
            .expect("q f32");
        q1.iter()
            .zip(q2.iter())
            .map(|(a, b)| (*a).min(*b))
            .collect()
    }

    pub fn replay_push(&mut self, item: ReplayItem) {
        self.replay.push(item);
    }

    pub fn replay_sample(&mut self, n: usize) -> Vec<ReplayItem> {
        self.replay.sample(n, &mut self.rng)
    }

    /// Number of transitions currently held in the replay buffer.
    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    /// Polyak-average the target networks towards the online networks.
    fn polyak_targets(&mut self) {
        let tau = self.cfg.tau;
        self.q1_target = polyak_critic(&self.q1_target, &self.q1, tau);
        self.q2_target = polyak_critic(&self.q2_target, &self.q2, tau);
        self.actor_target = polyak_actor(&self.actor_target, &self.actor, tau);
    }

    /// One TD3 gradient step.
    ///
    /// The on-policy `UpdateBatch` is **ignored**: TD3 is off-policy and
    /// builds its own targets from its replay buffer (spec §9.4).
    pub fn update(&mut self, _batch: &UpdateBatch) -> UpdateStats {
        self.update_counter += 1;
        let n = self.cfg.batch_size.min(self.replay.len()).max(1);
        let replay_batch = self.replay_sample(n);
        if replay_batch.is_empty() {
            return UpdateStats::default();
        }
        let m = replay_batch.len();
        let obs_dim = self.net_cfg.obs_dim;
        let act_dim = self.net_cfg.action_dim;

        // ---- Gather the batch, then scale it with one set of statistics ----
        let mut obs_raw = Vec::with_capacity(m * obs_dim);
        let mut next_obs_raw = Vec::with_capacity(m * obs_dim);
        let mut act_flat = Vec::with_capacity(m * act_dim);
        let mut rewards = Vec::with_capacity(m);
        let mut alive = Vec::with_capacity(m);
        for item in &replay_batch {
            obs_raw.extend_from_slice(&item.obs);
            next_obs_raw.extend_from_slice(&item.next_obs);
            act_flat.extend_from_slice(&item.action);
            rewards.push(item.reward);
            // Only a *termination* ends the episode for bootstrapping purposes.
            // A truncation (step budget) still has a valid next state.
            alive.push(if item.terminated { 0.0 } else { 1.0 });
        }
        let obs = self.normalizer.normalize_batch(&obs_raw);
        let next_obs = self.normalizer.normalize_batch(&next_obs_raw);

        let obs_t = Tensor::<B, 1>::from_floats(obs.as_slice(), &self.device).reshape([m, obs_dim]);
        let next_obs_t =
            Tensor::<B, 1>::from_floats(next_obs.as_slice(), &self.device).reshape([m, obs_dim]);
        let act_t =
            Tensor::<B, 1>::from_floats(act_flat.as_slice(), &self.device).reshape([m, act_dim]);
        let rewards_t = Tensor::<B, 1>::from_floats(rewards.as_slice(), &self.device);
        let alive_t = Tensor::<B, 1>::from_floats(alive.as_slice(), &self.device);

        // ---- Critic target with target-policy smoothing ----
        // `a' = clamp(μ_target(s') + ε, ±c)` with `ε ~ N(0, action_noise_std)`
        // clipped to `±noise_clip·action_noise_std`. The smoothing breaks the
        // correlation between the critic's error and the actor's next action.
        let noise_bound = self.cfg.noise_clip * self.cfg.action_noise_std;
        let a_target = self.actor_target.forward(next_obs_t.clone());
        let mut a_next_v = a_target
            .into_data()
            .to_vec::<f32>()
            .expect("actor target f32");
        for i in 0..m {
            for d in 0..act_dim {
                let noise: f32 = rand_distr::Normal::new(0.0, self.cfg.action_noise_std as f64)
                    .expect("valid noise std")
                    .sample(&mut self.rng) as f32;
                let clipped = noise.clamp(-noise_bound, noise_bound);
                let idx = i * act_dim + d;
                a_next_v[idx] = (a_next_v[idx] + clipped).clamp(-ACTION_CLAMP, ACTION_CLAMP);
            }
        }
        let a_next_t =
            Tensor::<B, 1>::from_floats(a_next_v.as_slice(), &self.device).reshape([m, act_dim]);

        let next_input = Tensor::cat(vec![next_obs_t.clone(), a_next_t], 1);
        let q1_next = self.q1_target.forward(next_input.clone());
        let q2_next = self.q2_target.forward(next_input);
        let min_q_next = q1_next.min_pair(q2_next);
        let targets = rewards_t.add(min_q_next.mul_scalar(self.cfg.gamma).mul(alive_t));

        // ---- Critic updates ----
        let q_input = Tensor::cat(vec![obs_t.clone(), act_t], 1);
        let preds1 = self.q1.forward(q_input.clone());
        let loss1 = (preds1 - targets.clone()).powf_scalar(2.0).mean();
        let grads1 = loss1.backward();
        let grads1_params = GradientsParams::from_grads(grads1, &self.q1);
        self.q1 = self
            .critic_opt
            .step(self.cfg.lr as f64, self.q1.clone(), grads1_params);

        let preds2 = self.q2.forward(q_input.clone());
        let loss2 = (preds2 - targets.clone()).powf_scalar(2.0).mean();
        let grads2 = loss2.backward();
        let grads2_params = GradientsParams::from_grads(grads2, &self.q2);
        self.q2 = self
            .critic_opt
            .step(self.cfg.lr as f64, self.q2.clone(), grads2_params);

        // ---- Delayed actor update ----
        // The actor's action must stay attached to the graph: the policy
        // gradient is `∂Q/∂a · ∂a/∂θ`, so a host round-trip would freeze
        // the actor forever.

        let policy_loss_scalar: f32 = if self.update_counter.is_multiple_of(self.cfg.policy_delay) {
            let a_pred = self.actor.forward(obs_t.clone());
            let pi_input = Tensor::cat(vec![obs_t.clone(), a_pred], 1);
            // TD3 convention: the actor is updated through Q1 only.
            let q1_pi = self.q1.forward(pi_input);
            let actor_loss = q1_pi.mul_scalar(-1.0).mean();
            let grads_a = actor_loss.backward();
            let grads_a_params = GradientsParams::from_grads(grads_a, &self.actor);
            self.actor =
                self.actor_opt
                    .step(self.cfg.lr as f64, self.actor.clone(), grads_a_params);
            actor_loss
                .into_data()
                .to_vec::<f32>()
                .expect("actor loss f32")[0]
        } else {
            0.0 // no actor update this step
        };

        // ---- Target networks ----
        self.polyak_targets();

        let critic_loss = (loss1.into_data().to_vec::<f32>().expect("f32")[0]
            + loss2.into_data().to_vec::<f32>().expect("f32")[0])
            / 2.0;

        UpdateStats {
            policy_loss: policy_loss_scalar,
            value_loss: critic_loss,
            entropy: 0.0,
            advantage_mean: 0.0,
            advantage_std: 0.0,
        }
    }

    pub fn save_weights(&self, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
        self.actor.clone().save_file(dir.join("actor"), &recorder)?;
        self.actor_target
            .clone()
            .save_file(dir.join("actor_target"), &recorder)?;
        self.q1.clone().save_file(dir.join("q1"), &recorder)?;
        self.q2.clone().save_file(dir.join("q2"), &recorder)?;
        self.q1_target
            .clone()
            .save_file(dir.join("q1_target"), &recorder)?;
        self.q2_target
            .clone()
            .save_file(dir.join("q2_target"), &recorder)?;
        Ok(())
    }

    pub fn load_weights(
        &mut self,
        dir: &Path,
        device: &B::Device,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
        self.actor = self
            .actor
            .clone()
            .load_file(dir.join("actor"), &recorder, device)?;
        self.actor_target =
            self.actor_target
                .clone()
                .load_file(dir.join("actor_target"), &recorder, device)?;
        self.q1 = self
            .q1
            .clone()
            .load_file(dir.join("q1"), &recorder, device)?;
        self.q2 = self
            .q2
            .clone()
            .load_file(dir.join("q2"), &recorder, device)?;
        self.q1_target =
            self.q1_target
                .clone()
                .load_file(dir.join("q1_target"), &recorder, device)?;
        self.q2_target =
            self.q2_target
                .clone()
                .load_file(dir.join("q2_target"), &recorder, device)?;
        Ok(())
    }
}

impl<B: AutodiffBackend<FloatElem = f32>> Algorithm<B> for Td3Agent<B> {
    fn id(&self) -> &'static str {
        ALGO_TD3
    }
    fn net_config(&self) -> &NetConfig {
        &self.net_cfg
    }
    fn spec(&self) -> AlgoSpec {
        AlgoSpec::Td3 { config: self.cfg }
    }
    fn td_params(&self) -> (f32, f32) {
        (self.cfg.gamma, 0.95)
    }
    fn act(&mut self, obs_norm: &[f32]) -> (Vec<f32>, f32) {
        self.act(obs_norm)
    }
    fn deterministic_action(&self, obs_norm: &[f32]) -> Vec<f32> {
        self.deterministic_action(obs_norm)
    }
    fn value_single(&self, obs_norm: &[f32]) -> f32 {
        self.value_single(obs_norm)
    }
    fn value_all(&self, obs_norm_flat: &[f32]) -> Vec<f32> {
        self.value_all(obs_norm_flat)
    }
    fn update(&mut self, batch: &UpdateBatch) -> UpdateStats {
        self.update(batch)
    }
    fn is_off_policy(&self) -> bool {
        true
    }
    fn observe_transition(&mut self, transition: &Transition) {
        self.replay_push(ReplayItem {
            obs: transition.obs.clone(),
            action: transition.action.clone(),
            reward: transition.reward,
            terminated: transition.terminated,
            truncated: transition.truncated,
            next_obs: transition.next_obs.clone(),
        });
    }
    fn gradient_steps_per_env_step(&self) -> f32 {
        1.0
    }
    fn set_normalizer(&mut self, normalizer: RunningNormalizer) {
        self.normalizer = normalizer;
    }

    fn explain_forward(
        &mut self,
        obs: burn::tensor::Tensor<B, 2>,
        _action: burn::tensor::Tensor<B, 2>,
    ) -> crate::algo::ExplainOut<B> {
        let mean = self.actor.forward(obs);
        let entropy = 0.0f32;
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
        action_stats.extend(std::iter::repeat_n(0.0f32, self.net_cfg.action_dim));
        // scalar = sum of means (deterministic actor)
        let scalar = mean.sum_dim(1).squeeze_dim::<1>(1);
        crate::algo::ExplainOut {
            scalar,
            entropy,
            action_stats,
        }
    }

    fn explain_dim_scalar(
        &mut self,
        obs: burn::tensor::Tensor<B, 2>,
        dim: usize,
    ) -> burn::tensor::Tensor<B, 1> {
        let mean = self.actor.forward(obs);
        mean.slice(s![.., dim]).sum_dim(0).squeeze_dim::<1>(0)
    }

    fn save_weights(&self, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
        self.save_weights(dir)
    }
    fn load_weights(
        &mut self,
        dir: &Path,
        device: &B::Device,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.load_weights(dir, device)
    }

    fn device(&self) -> &B::Device {
        &self.device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algo::{make_algorithm, AlgoSpec, ALGO_TD3};
    use crate::backend::{cpu_device, Cpu};
    use crate::buffer::Transition;
    use crate::net::NetConfig;

    fn agent() -> Td3Agent<Cpu> {
        let device = cpu_device();
        let ncfg = NetConfig {
            obs_dim: 4,
            hidden: 16,
            action_dim: 4,
            log_std_init: -0.5,
        };
        Td3Agent::new(&device, &ncfg, &Td3Config::default(), 1)
    }

    #[test]
    fn td3_act_bounded_continuous() {
        let mut a = agent();
        let (action, lp) = a.act(&[0.1, -0.2, 0.3, 0.4]);
        assert_eq!(action.len(), 4);
        assert!(lp.is_finite());
        for &x in &action {
            assert!(x.abs() <= 1.0, "action out of tanh bound: {x}");
        }
    }

    #[test]
    fn td3_deterministic_action_bounded() {
        let a = agent();
        let action = a.deterministic_action(&[0.1, -0.2, 0.3, 0.4]);
        assert_eq!(action.len(), 4);
        for &x in &action {
            assert!(
                x.abs() <= 1.0,
                "deterministic action out of tanh bound: {x}"
            );
        }
    }

    #[test]
    fn replay_sample_uniform_continuous() {
        let mut a = agent();
        let item = ReplayItem {
            obs: vec![0.1; 4],
            action: vec![0.2, -0.3, 0.1, 0.4],
            reward: 1.0,
            terminated: false,
            truncated: false,
            next_obs: vec![0.1; 4],
        };
        for _ in 0..100 {
            a.replay_push(item.clone());
        }
        let samples = a.replay_sample(2);
        assert!(!samples.is_empty());
        for s in &samples {
            assert_eq!(s.action.len(), 4, "continuous action must be 4-dim f32");
        }
    }

    #[test]
    fn algo_spec_from_id_td3() {
        let spec = AlgoSpec::from_id(ALGO_TD3).expect("td3 id");
        assert_eq!(spec.id(), ALGO_TD3);
    }

    #[test]
    fn factory_builds_td3_and_acts() {
        let device = cpu_device();
        let ncfg = NetConfig {
            obs_dim: 4,
            hidden: 16,
            action_dim: 4,
            log_std_init: -0.5,
        };
        let mut algo: Box<dyn Algorithm<Cpu>> = make_algorithm(
            &AlgoSpec::Td3 {
                config: Td3Config::default(),
            },
            &ncfg,
            1,
            &device,
        );
        assert_eq!(algo.id(), ALGO_TD3);
        let (action, logp) = algo.act(&[0.1, -0.2, 0.3, 0.4]);
        assert_eq!(action.len(), 4);
        assert!(logp.is_finite());
        assert!(action.iter().all(|a| a.abs() < 1.0));
    }

    // ------------------------------------------------------------------
    // Behavioural acceptance tests (spec §9.4).
    // ------------------------------------------------------------------

    fn param_vec(p: &burn::module::Param<burn::tensor::Tensor<Cpu, 2>>) -> Vec<f32> {
        p.val().into_data().to_vec::<f32>().expect("f32")
    }

    fn max_delta(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn fill_replay(a: &mut Td3Agent<Cpu>, n: usize) {
        for i in 0..n {
            let t = i as f32 / n as f32;
            a.replay_push(ReplayItem {
                obs: vec![t, t * 0.5, -t, 1.0 - t],
                action: vec![0.2 * t, -0.3, 0.1 * t, 0.4],
                reward: (i % 7) as f32 - 3.0,
                terminated: false,
                truncated: false,
                next_obs: vec![t + 0.01, t * 0.5, -t, 1.0 - t],
            });
        }
    }

    fn empty_batch() -> UpdateBatch {
        UpdateBatch {
            obs: vec![],
            actions: vec![],
            old_log_probs: vec![],
            advantages: vec![],
            returns: vec![],
        }
    }

    #[test]
    fn td3_target_actor_starts_as_an_exact_copy_of_the_online_actor() {
        let a = agent();
        assert_eq!(
            param_vec(&a.actor.mean_head.weight),
            param_vec(&a.actor_target.mean_head.weight),
            "TD3 target actor must start as an exact copy of the online actor"
        );
        assert_eq!(
            param_vec(&a.q1.trunk.weight),
            param_vec(&a.q1_target.trunk.weight),
            "TD3 target critic must start as an exact copy of the online critic"
        );
    }

    #[test]
    fn td3_actor_trains_on_the_delayed_update() {
        let mut a = agent();
        fill_replay(&mut a, 64);

        let actor_before = param_vec(&a.actor.mean_head.weight);
        let critic_before = param_vec(&a.q1.trunk.weight);

        a.update(&empty_batch()); // policy_delay = 2 -> critic only
        a.update(&empty_batch()); // policy_delay reached -> critic + actor

        let actor_after = param_vec(&a.actor.mean_head.weight);
        let critic_after = param_vec(&a.q1.trunk.weight);

        assert!(
            max_delta(&critic_before, &critic_after) > 0.0,
            "TD3 critic did not train"
        );
        assert!(
            max_delta(&actor_before, &actor_after) > 0.0,
            "TD3 actor did not train (gradient was severed)"
        );
    }

    #[test]
    fn td3_target_nets_are_polyak_averaged_not_hard_synced() {
        let mut a = agent();
        fill_replay(&mut a, 64);

        let target_before = param_vec(&a.q1_target.trunk.weight);
        a.update(&empty_batch());
        a.update(&empty_batch());
        let target_after = param_vec(&a.q1_target.trunk.weight);
        let online_after = param_vec(&a.q1.trunk.weight);

        assert_ne!(target_before, target_after, "TD3 target critic never moved");
        assert_ne!(
            online_after, target_after,
            "TD3 target critic was hard-synced; spec requires Polyak averaging with tau"
        );
    }

    #[test]
    fn td3_exploration_noise_uses_the_configured_std() {
        let mut a = agent();
        // A zero exploration noise makes `act` deterministic.
        a.cfg.action_noise_std = 0.0;
        let (a1, _) = a.act(&[0.1, -0.2, 0.3, 0.4]);
        let (a2, _) = a.act(&[0.1, -0.2, 0.3, 0.4]);
        assert_eq!(a1, a2, "TD3 exploration noise ignored action_noise_std");
    }

    #[test]
    fn td3_collects_transitions_through_the_algorithm_trait() {
        let mut a = agent();
        assert!(a.is_off_policy());
        assert!(a.gradient_steps_per_env_step() > 0.0);
        let t = Transition {
            obs: vec![0.1; 4],
            action: vec![0.2; 4],
            log_prob: 0.0,
            reward: 1.0,
            terminated: false,
            truncated: false,
            next_obs: vec![0.3; 4],
        };
        Algorithm::observe_transition(&mut a, &t);
        assert_eq!(
            a.replay_len(),
            1,
            "TD3 replay did not receive the transition"
        );
    }
}
