//! Gradient×Input decision tracer for training rollouts.
//!
//! Collects a small set of rollout samples, runs them through the autodiff
//! model to compute `grad × input` attributions, and returns the top-k
//! salient features per sample. This powers the `decision_trace` field in
//! `metrics.jsonl` (telemetry v2).

use crate::algo::{Algorithm, ExplainOut};
use crate::normalize::RunningNormalizer;
use crate::telemetry::DecisionTrace;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::Tensor;

/// A single rollout sample saved for tracing.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Step index within the rollout (0-based).
    pub step: u32,
    /// Episode this step belongs to.
    pub episode: u32,
    /// Step index within the episode (0-based).
    ///
    /// Distinct from [`Sample::step`], which is the rollout-global index: an
    /// episode that starts partway through a rollout makes the two differ.
    pub episode_step: u32,
    /// Raw observation as seen by the policy (pre-normalization).
    pub obs_raw: Vec<f32>,
    /// Action taken by the policy (tanh-space).
    pub action: Vec<f32>,
}

/// Configuration for the decision tracer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TraceConfig {
    /// Whether to enable tracing.
    pub enabled: bool,
    /// Number of steps to sample per rollout (spread evenly).
    pub sample_steps: usize,
    /// Number of top salient features to keep per sample.
    pub top_k: usize,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sample_steps: 5,
            top_k: 5,
        }
    }
}

/// Indices of the rollout steps to trace.
///
/// Exactly `min(sample_steps, rollout_steps)` indices, evenly spread with
/// integer arithmetic and no divisor smaller than 1. The old
/// `step % (rollout / samples)` form panicked whenever `rollout < samples`.
pub fn trace_sample_indices(rollout_steps: usize, sample_steps: usize) -> Vec<usize> {
    let n = sample_steps.min(rollout_steps);
    if n == 0 {
        return Vec::new();
    }
    (0..n).map(|k| k * rollout_steps / n).collect()
}

/// Trace one iteration's decision process by sampling rollout steps.
///
/// For each sample: normalize obs, run `agent.explain_forward`, compute
/// gradient×input, pick top-k by absolute value. Returns a `DecisionTrace`
/// ready to be written to `metrics.jsonl`.
pub fn trace_iteration<B: AutodiffBackend<FloatElem = f32>>(
    agent: &mut dyn Algorithm<B>,
    normalizer: &RunningNormalizer,
    samples: &[Sample],
    top_k: usize,
) -> DecisionTrace {
    let device = agent.device().clone();

    let mut sample_steps = Vec::with_capacity(samples.len());
    let mut sample_episodes = Vec::with_capacity(samples.len());
    let mut sample_episode_steps = Vec::with_capacity(samples.len());
    let mut topk_features = Vec::with_capacity(samples.len());
    let mut entropy_per_step = Vec::with_capacity(samples.len());
    let mut action_stats = Vec::with_capacity(samples.len());

    for sample in samples {
        sample_steps.push(sample.step);
        sample_episodes.push(sample.episode);
        sample_episode_steps.push(sample.episode_step);

        // Normalize the raw observation (what the policy actually saw)
        let normalized = normalizer.normalize_f32(&sample.obs_raw);
        let obs_dim = normalized.len();

        // Build tensors on the agent's device
        let obs_t = Tensor::<B, 1>::from_floats(normalized.as_slice(), &device)
            .reshape([1, obs_dim])
            .require_grad();
        let action_t = Tensor::<B, 1>::from_floats(sample.action.as_slice(), &device)
            .reshape([1, sample.action.len()]);

        // Forward pass with attribution
        let out: ExplainOut<B> = agent.explain_forward(obs_t.clone(), action_t);

        // Backward to get gradients
        let grads = out.scalar.backward();
        let g = obs_t.grad(&grads).expect("grad must exist");
        let grad_vec: Vec<f32> = g.into_data().to_vec::<f32>().expect("grad f32");

        // Attribution = grad * input (normalized)
        let mut attr: Vec<(usize, f32)> = grad_vec
            .into_iter()
            .zip(normalized)
            .map(|(grad, inp)| grad * inp)
            .enumerate()
            .collect();

        // Sort by absolute value descending. `unwrap_or(Equal)` keeps a NaN
        // attribution (diverged policy) from panicking the trainer — the
        // sorted order for one NaN pair is undefined, but the run continues
        // and the non-finite value is visible in the trace.
        attr.sort_by(|a, b| {
            b.1.abs()
                .partial_cmp(&a.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Keep top-k
        if attr.len() > top_k {
            attr.truncate(top_k);
        }
        topk_features.push(attr);

        entropy_per_step.push(out.entropy);
        action_stats.push(out.action_stats);
    }

    DecisionTrace {
        sample_steps,
        sample_episodes,
        sample_episode_steps,
        topk_features,
        entropy_per_step,
        action_stats,
        method: "grad_input".to_string(),
        obs_dim: samples.first().map(|s| s.obs_raw.len()).unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algo::{make_algorithm, AlgoSpec};
    use crate::backend::Cpu;
    use crate::net::NetConfig;
    use crate::normalize::RunningNormalizer;
    use crate::ppo::PpoConfig;

    fn make_test_agent() -> Box<dyn Algorithm<Cpu>> {
        let device = crate::backend::cpu_device();
        let net_cfg = NetConfig {
            obs_dim: 19,
            hidden: 16,
            action_dim: 4,
            log_std_init: -0.5,
        };
        make_algorithm(
            &AlgoSpec::Ppo {
                config: PpoConfig::default(),
            },
            &net_cfg,
            42,
            &device,
        )
    }

    #[test]
    fn trace_iteration_returns_topk_salient_features() {
        let mut agent = make_test_agent();
        let normalizer = RunningNormalizer::new(19);

        // Create samples where channel 5 dominates
        let mut samples = Vec::new();
        for i in 0..3u32 {
            let mut obs = vec![0.1f32; 19];
            obs[5] = 10.0 + i as f32; // Make channel 5 stand out
            samples.push(Sample {
                step: i * 500,
                episode: i,
                // Deliberately different from `step`: an episode that starts
                // partway through a rollout makes the two diverge, and the
                // trace must report the episode-relative one.
                episode_step: 3 + i,
                obs_raw: obs,
                action: vec![0.0, 0.0, 0.0, 0.0],
            });
        }

        let trace = trace_iteration(agent.as_mut(), &normalizer, &samples, 5);

        assert_eq!(trace.sample_steps.len(), 3);
        assert_eq!(trace.topk_features.len(), 3);
        assert_eq!(trace.topk_features[0].len(), 5);

        // Top feature should be index 5 (highest attribution due to extreme value)
        assert_eq!(trace.topk_features[0][0].0, 5);

        // Sorted by absolute value descending
        assert!(trace.topk_features[0]
            .windows(2)
            .all(|w| w[0].1.abs() >= w[1].1.abs()));
        assert_eq!(trace.method, "grad_input");
        assert_eq!(trace.obs_dim, 19);
        assert!(trace.entropy_per_step.iter().all(|e| e.is_finite()));
        assert!(trace.action_stats.iter().all(|v| !v.is_empty()));
        // The episode key and the episode-relative step must both survive the
        // round trip, and the latter must not silently collapse to the
        // rollout step (they are equal only by coincidence).
        assert_eq!(trace.sample_episodes, vec![0, 1, 2]);
        assert_eq!(trace.sample_episode_steps, vec![3, 4, 5]);
        assert_ne!(trace.sample_steps, trace.sample_episode_steps);
    }

    #[test]
    fn trace_respects_top_k() {
        let mut agent = make_test_agent();
        let normalizer = RunningNormalizer::new(19);

        let samples = vec![Sample {
            step: 0,
            episode: 0,
            episode_step: 0,
            obs_raw: vec![0.1; 19],
            action: vec![0.0, 0.0, 0.0, 0.0],
        }];

        let trace = trace_iteration(agent.as_mut(), &normalizer, &samples, 2);
        assert_eq!(trace.topk_features[0].len(), 2);
    }

    #[test]
    fn sample_indices_are_exact_count_and_in_range() {
        assert_eq!(trace_sample_indices(2048, 5).len(), 5);
        assert_eq!(trace_sample_indices(4, 5), vec![0, 1, 2, 3]);
        assert_eq!(trace_sample_indices(32, 1), vec![0]);
        assert!(trace_sample_indices(0, 5).is_empty());
        for (rollout, samples) in [(2048, 5), (64, 5), (7, 3), (4, 5)] {
            let idx = trace_sample_indices(rollout, samples);
            assert_eq!(idx.len(), samples.min(rollout));
            assert!(idx.iter().all(|&i| i < rollout));
            assert!(idx.windows(2).all(|w| w[0] < w[1]));
        }
    }
}
