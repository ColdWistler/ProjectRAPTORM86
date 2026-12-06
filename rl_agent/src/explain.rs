//! Explainability engine for RL policies.
//!
//! This module provides heavy-weight attribution methods (Integrated Gradients,
//! saliency, counterfactuals) that run on-demand from a trained checkpoint.
//! It is gated behind the `explain` cargo feature to keep the main rl_agent
//   binary lean (no Burn autodiff in release builds without the feature).

#[cfg(feature = "explain")]
mod imp {
    use crate::algo::{Algorithm, ExplainOut};
    use crate::contracts::feature_names_for;
    use crate::normalize::RunningNormalizer;
    use crate::trainer::load_checkpoint;
    use burn::tensor::backend::AutodiffBackend;
    use burn::tensor::Tensor;
    use std::path::Path;

    /// Explainability engine that loads a checkpoint and computes attributions.
    pub struct Engine<B: AutodiffBackend<FloatElem = f32>> {
        pub agent: Box<dyn Algorithm<B>>,
        pub normalizer: RunningNormalizer,
        pub feature_names: Vec<String>,
        pub obs_dim: usize,
    }

    impl<B: AutodiffBackend<FloatElem = f32>> std::fmt::Debug for Engine<B> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Engine")
                .field("feature_names", &self.feature_names)
                .field("obs_dim", &self.obs_dim)
                .finish()
        }
    }

    impl<B: AutodiffBackend<FloatElem = f32>> Engine<B> {
        /// Loads net.json + normalizer.json + weights from a checkpoint dir.
        /// Errors when files are missing (naming each one).
        pub fn load(
            checkpoint_dir: &Path,
            device: &B::Device,
            seed: u64,
        ) -> Result<Self, Box<dyn std::error::Error>> {
            let net_path = checkpoint_dir.join("net.json");
            let normalizer_path = checkpoint_dir.join("normalizer.json");

            if !net_path.exists() {
                return Err(format!("missing {}", net_path.display()).into());
            }
            if !normalizer_path.exists() {
                return Err(format!("missing {}", normalizer_path.display()).into());
            }

            let net_cfg: crate::net::NetConfig =
                serde_json::from_str(&std::fs::read_to_string(&net_path)?)?;

            // Validate the observation width before spending time on the
            // normalizer or weights: an unsupported width means every
            // attribution this engine returns would be meaningless, and the
            // reported error should be about that, not a downstream parse.
            let feature_names = match net_cfg.obs_dim {
                crate::contracts::AVIONICS_CHANNELS | crate::contracts::MISSION_OBS_DIM => {
                    feature_names_for(net_cfg.obs_dim)
                }
                other => {
                    return Err(format!(
                        "checkpoint observation width {other} is not 19 (avionics) or 35 (mission)"
                    )
                    .into())
                }
            };

            let normalizer: RunningNormalizer =
                serde_json::from_str(&std::fs::read_to_string(&normalizer_path)?)?;

            let checkpoint = load_checkpoint(checkpoint_dir.to_str().unwrap(), device, seed)?;
            let agent = checkpoint.algorithm;

            Ok(Self {
                agent,
                normalizer,
                feature_names,
                obs_dim: net_cfg.obs_dim,
            })
        }

        /// Reject an observation vector whose width does not match this engine.
        ///
        /// Silently truncating or zero-padding would attribute a value the
        /// policy never saw, so the caller gets the offending length instead.
        fn check_dim(&self, len: usize) -> Result<(), String> {
            if len != self.obs_dim {
                return Err(format!(
                    "observation has {len} values, engine expects {}",
                    self.obs_dim
                ));
            }
            Ok(())
        }

        /// Reject an action dimension the policy does not have.
        fn check_action_dim(&self, dim: usize) -> Result<(), String> {
            let action_dim = self.agent.net_config().action_dim;
            if dim >= action_dim {
                return Err(format!(
                    "action dimension {dim} out of range 0..{action_dim}"
                ));
            }
            Ok(())
        }

        /// grad×input of action dimension `dim`'s policy mean, w.r.t. the
        /// normalized observation. For PPO/A2C/SAC/TD3 the target is
        /// `μ_dim(obs)`; for D3QN it is `Q(s, argmax Q)`. A fixed action is
        /// not passed into `explain_forward` because `log π(μ|s)` is constant
        /// in the observation for a Gaussian policy, making its gradient zero.
        /// Returns len == obs_dim, signed.
        pub fn saliency(&mut self, obs_raw: &[f32], dim: usize) -> Result<Vec<f32>, String> {
            let normalized = self.normalizer.normalize_f32(obs_raw);
            self.normalized_saliency(&normalized, dim)
        }

        /// [`Engine::saliency`] for an observation already in normalized space.
        ///
        /// This is what the dashboard calls: `obs.bin` stores the vector the
        /// policy consumed, so normalizing again would double-clamp it.
        pub fn normalized_saliency(
            &mut self,
            obs_norm: &[f32],
            dim: usize,
        ) -> Result<Vec<f32>, String> {
            self.check_dim(obs_norm.len())?;
            self.check_action_dim(dim)?;
            let obs_dim = obs_norm.len();

            let obs_t = Tensor::<B, 1>::from_floats(obs_norm, self.agent.device())
                .reshape([1, obs_dim])
                .require_grad();

            let scalar = self.agent.explain_dim_scalar(obs_t.clone(), dim);

            let grads = scalar.backward();
            let g = obs_t.grad(&grads).expect("grad must exist");
            let grad_vec: Vec<f32> = g.into_data().to_vec::<f32>().expect("grad f32");

            // Attribution = grad * input (normalized)
            Ok(grad_vec
                .into_iter()
                .zip(obs_norm)
                .map(|(grad, inp)| grad * inp)
                .collect())
        }

        /// Integrated Gradients for action dimension `dim`.
        /// `baseline_raw` in raw units; internally normalized.
        pub fn integrated_gradients(
            &mut self,
            obs_raw: &[f32],
            dim: usize,
            steps: usize,
            baseline_raw: &[f32],
        ) -> Result<Vec<f32>, String> {
            let base = self.normalizer.normalize_f32(baseline_raw);
            let obsn = self.normalizer.normalize_f32(obs_raw);
            self.normalized_ig(&obsn, dim, steps, &base)
        }

        /// [`Engine::integrated_gradients`] for observations already in
        /// normalized space.
        pub fn normalized_ig(
            &mut self,
            obs_norm: &[f32],
            dim: usize,
            steps: usize,
            baseline_norm: &[f32],
        ) -> Result<Vec<f32>, String> {
            self.check_dim(obs_norm.len())?;
            self.check_dim(baseline_norm.len())?;
            self.check_action_dim(dim)?;
            if steps == 0 {
                return Err("integrated gradients needs at least one step".to_string());
            }
            let obs_dim = obs_norm.len();
            let mut acc = vec![0.0f32; obs_dim];

            for k in 1..=steps {
                let a = k as f32 / steps as f32;
                let x: Vec<f32> = baseline_norm
                    .iter()
                    .zip(obs_norm)
                    .map(|(b, o)| b + a * (o - b))
                    .collect();
                let xt = Tensor::<B, 1>::from_floats(x.as_slice(), self.agent.device())
                    .reshape([1, obs_dim])
                    .require_grad();

                let f = self.agent.explain_dim_scalar(xt.clone(), dim);
                let grads = f.backward();
                let g = xt.grad(&grads).expect("grad must exist");
                let grad_vec: Vec<f32> = g.into_data().to_vec::<f32>().expect("grad f32");

                for i in 0..obs_dim {
                    acc[i] += grad_vec[i];
                }
            }

            // attr_i = (obs_i - base_i) * mean(grad_i)
            let steps_f = steps as f32;
            for i in 0..obs_dim {
                acc[i] = (obs_norm[i] - baseline_norm[i]) * (acc[i] / steps_f);
            }
            Ok(acc)
        }

        /// Policy mean μ(action_dim) after applying raw-unit patches to the raw obs.
        ///
        /// An out-of-range patch index is an error: applying nothing and
        /// reporting a mean the run never considered is exactly the silent
        /// no-op this project forbids.
        pub fn counterfactual(
            &mut self,
            obs_raw: &[f32],
            patches: &[(usize, f64)],
        ) -> Result<Vec<f32>, String> {
            let mut patched = obs_raw.to_vec();
            for (idx, val) in patches {
                if *idx >= patched.len() {
                    return Err(format!(
                        "patch index {idx} out of range 0..{}",
                        patched.len()
                    ));
                }
                patched[*idx] = *val as f32;
            }
            let normalized = self.normalizer.normalize_f32(&patched);
            self.normalized_counterfactual(&normalized, &[])
        }

        /// [`Engine::counterfactual`] for observations already in normalized
        /// space; patches are in normalized units.
        pub fn normalized_counterfactual(
            &mut self,
            obs_norm: &[f32],
            patches: &[(usize, f32)],
        ) -> Result<Vec<f32>, String> {
            self.check_dim(obs_norm.len())?;
            let mut patched = obs_norm.to_vec();
            for (idx, val) in patches {
                if *idx >= patched.len() {
                    return Err(format!(
                        "patch index {idx} out of range 0..{}",
                        patched.len()
                    ));
                }
                patched[*idx] = *val;
            }

            let obs_t = Tensor::<B, 1>::from_floats(patched.as_slice(), self.agent.device())
                .reshape([1, patched.len()]);

            let action_arr: [f32; 4] = [0.0; 4];
            let action_t = Tensor::<B, 1>::from_floats(action_arr.as_slice(), self.agent.device())
                .reshape([1, 4]);

            let out: ExplainOut<B> = self.agent.explain_forward(obs_t, action_t);
            Ok(out.action_stats[..4].to_vec())
        }
    }
}

#[cfg(feature = "explain")]
pub use imp::*;

#[cfg(not(feature = "explain"))]
/// Stub when `explain` feature is disabled.
pub struct Engine;

#[cfg(not(feature = "explain"))]
impl Engine {
    pub fn load<B: AutodiffBackend<FloatElem = f32>>(
        _checkpoint_dir: &Path,
        _device: &B::Device,
        _seed: u64,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Err("explain feature not enabled".into())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "explain")]
    use super::*;
    #[cfg(feature = "explain")]
    use crate::algo::{make_algorithm, AlgoSpec};
    #[cfg(feature = "explain")]
    use crate::backend::Cpu;
    #[cfg(feature = "explain")]
    use crate::net::NetConfig;
    #[cfg(feature = "explain")]
    use crate::ppo::PpoConfig;
    #[cfg(feature = "explain")]
    use burn::tensor::Tensor;

    #[cfg(feature = "explain")]
    fn make_test_agent() -> Box<dyn crate::algo::Algorithm<Cpu>> {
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
    #[cfg(feature = "explain")]
    fn load_errors_name_missing_files() {
        let temp_dir = std::env::temp_dir().join(format!("explain_load_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();

        let device = crate::backend::cpu_device();
        let err = Engine::<Cpu>::load(&temp_dir, &device, 42).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("net.json") || msg.contains("normalizer.json"),
            "error names missing file: {msg}"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[cfg(feature = "explain")]
    fn dim_value(
        agent: &mut dyn crate::algo::Algorithm<Cpu>,
        normalizer: &crate::normalize::RunningNormalizer,
        obs_raw: &[f32],
        dim: usize,
    ) -> f32 {
        let n = normalizer.normalize_f32(obs_raw);
        let device = crate::backend::cpu_device();
        let t = Tensor::<Cpu, 1>::from_floats(n.as_slice(), &device).reshape([1, n.len()]);
        agent.explain_dim_scalar(t, dim).into_scalar()
    }

    #[test]
    #[cfg(feature = "explain")]
    fn saliency_matches_finite_difference_on_one_channel() {
        let device = crate::backend::cpu_device();
        let net_cfg = NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        let spec = AlgoSpec::Ppo {
            config: PpoConfig::default(),
        };
        let agent = make_algorithm(&spec, &net_cfg, 42, &device);
        let normalizer = crate::normalize::RunningNormalizer::new(19);
        let mut engine = Engine {
            agent,
            normalizer: normalizer.clone(),
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };

        let dim = 1usize;
        let obs = vec![0.1f32; 19];
        let analytic = engine.saliency(&obs, dim).unwrap();
        let normalized = normalizer.normalize_f32(&obs);
        let h = 1e-2f32;

        for i in 0..obs.len() {
            let mut plus = obs.clone();
            let mut minus = obs.clone();
            plus[i] += h;
            minus[i] -= h;
            let f_plus = dim_value(engine.agent.as_mut(), &normalizer, &plus, dim);
            let f_minus = dim_value(engine.agent.as_mut(), &normalizer, &minus, dim);
            let numeric = ((f_plus - f_minus) / (2.0 * h)) * normalized[i];
            assert!(
                (analytic[i] - numeric).abs() <= 1e-2 * (1.0 + numeric.abs()),
                "channel {i}: analytic {} vs numeric {}",
                analytic[i],
                numeric
            );
        }
    }

    #[test]
    #[cfg(feature = "explain")]
    fn integrated_gradients_satisfies_completeness() {
        let device = crate::backend::cpu_device();
        let net_cfg = NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        let spec = AlgoSpec::Ppo {
            config: PpoConfig::default(),
        };
        let agent = make_algorithm(&spec, &net_cfg, 42, &device);
        let normalizer = crate::normalize::RunningNormalizer::new(19);
        let mut engine = Engine {
            agent,
            normalizer: normalizer.clone(),
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };

        let dim = 1usize;
        let obs = vec![0.1f32; 19];
        let baseline = vec![0.0f32; 19];
        let attr = engine
            .integrated_gradients(&obs, dim, 64, &baseline)
            .unwrap();
        let sum: f32 = attr.iter().sum();
        let f_obs = dim_value(engine.agent.as_mut(), &normalizer, &obs, dim);
        let f_base = dim_value(engine.agent.as_mut(), &normalizer, &baseline, dim);
        let delta = f_obs - f_base;
        assert!(
            (sum - delta).abs() <= 1e-2 * (1.0 + delta.abs()),
            "IG sum {sum} vs F(obs)-F(base) {delta}"
        );
    }

    #[test]
    #[cfg(feature = "explain")]
    fn counterfactual_patches_in_raw_units() {
        let agent = make_test_agent();
        let normalizer = crate::normalize::RunningNormalizer::new(19);
        let mut engine = Engine {
            agent,
            normalizer,
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let obs = vec![0.1f32; 19];
        let baseline = engine.counterfactual(&obs, &[]).unwrap();
        let patched = engine
            .counterfactual(&obs, &[(crate::contracts::OBS_BARO_ALTITUDE, 1000.0)])
            .unwrap();
        assert_eq!(patched.len(), 4);
        assert!(patched.iter().all(|v| v.is_finite()));
        let l1: f32 = baseline
            .iter()
            .zip(&patched)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(l1 > 1e-6, "a 1000 m patch must move the policy mean");
    }

    #[test]
    #[cfg(feature = "explain")]
    fn load_rejects_an_unknown_observation_width() {
        let dir = std::env::temp_dir().join(format!("explain_dim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("net.json"),
            r#"{"obs_dim":7,"hidden":8,"action_dim":4,"log_std_init":-0.5}"#,
        )
        .unwrap();
        std::fs::write(dir.join("normalizer.json"), "{}").unwrap();
        let device = crate::backend::cpu_device();
        let err = Engine::<Cpu>::load(&dir, &device, 42)
            .unwrap_err()
            .to_string();
        assert!(err.contains("7"), "error names the bad dim: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(feature = "explain")]
    fn normalized_apis_do_not_double_normalize() {
        let agent = make_test_agent();
        let mut normalizer = crate::normalize::RunningNormalizer::new(19);
        for i in 0..100 {
            normalizer.observe_f32(&[i as f32 / 10.0; 19]);
        }
        let mut engine = Engine {
            agent,
            normalizer,
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let raw = vec![0.1f32; 19];
        let norm = engine.normalizer.normalize_f32(&raw);
        let a = engine.saliency(&raw, 1).unwrap();
        let b = engine.normalized_saliency(&norm, 1).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    #[cfg(feature = "explain")]
    fn out_of_range_counterfactual_patch_errors() {
        let agent = make_test_agent();
        let mut engine = Engine {
            agent,
            normalizer: crate::normalize::RunningNormalizer::new(19),
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let err = engine
            .normalized_counterfactual(&[0.0; 19], &[(99, 1.0)])
            .unwrap_err();
        assert!(err.contains("99"), "{err}");

        // Wrong observation widths must be reported, not silently truncated.
        let err = engine.normalized_saliency(&[0.0; 3], 0).unwrap_err();
        assert!(err.contains("3"), "{err}");

        // Baseline and observation must agree on width.
        let err = engine
            .normalized_ig(&[0.0; 19], 0, 2, &[0.0; 3])
            .unwrap_err();
        assert!(err.contains("3"), "{err}");
    }

    #[test]
    #[cfg(feature = "explain")]
    fn normalized_ig_matches_the_raw_units_round_trip() {
        let agent = make_test_agent();
        let mut normalizer = crate::normalize::RunningNormalizer::new(19);
        for i in 0..50 {
            normalizer.observe_f32(&[i as f32 / 20.0; 19]);
        }
        let mut engine = Engine {
            agent,
            normalizer: normalizer.clone(),
            feature_names: crate::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let raw = vec![0.1f32; 19];
        let baseline = vec![0.02f32; 19];
        let a = engine.integrated_gradients(&raw, 1, 8, &baseline).unwrap();
        let b = engine
            .normalized_ig(
                &normalizer.normalize_f32(&raw),
                1,
                8,
                &normalizer.normalize_f32(&baseline),
            )
            .unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-6, "{x} vs {y}");
        }
    }
}
