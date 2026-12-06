//! Every algorithm must produce a finite, differentiable explain target.
use rl_agent::{
    algo::AlgoSpec,
    backend::{cpu_device, Cpu},
    net::NetConfig,
};

fn make_agent(
    algo_id: &str,
    device: &burn::backend::ndarray::NdArrayDevice,
) -> Box<dyn rl_agent::algo::Algorithm<Cpu>> {
    let net_cfg = NetConfig {
        obs_dim: 19,
        hidden: 16,
        action_dim: 4,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::from_id(algo_id).unwrap();
    rl_agent::algo::make_algorithm(&spec, &net_cfg, 42, device)
}

#[test]
fn explain_forward_is_finite_and_differentiable_for_all_algos() {
    let device = cpu_device();

    for algo_id in ["ppo", "a2c", "sac", "td3", "d3qn"] {
        let mut agent = make_agent(algo_id, &device);

        // obs_t: [1, 19] with require_grad
        let obs_data = vec![0.1f32; 19];
        let obs_t = burn::tensor::Tensor::<Cpu, 1>::from_floats(obs_data.as_slice(), &device)
            .reshape([1, 19])
            .require_grad();

        // action_t: [1, 4]
        let action_data = vec![0.0f32; 4];
        let action_t = burn::tensor::Tensor::<Cpu, 1>::from_floats(action_data.as_slice(), &device)
            .reshape([1, 4]);

        // Test explain_forward
        let out = agent.explain_forward(obs_t.clone(), action_t);

        // Check scalar is differentiable
        let grads = out.scalar.backward();
        let g = obs_t.grad(&grads).expect("grad must exist");
        let gv: Vec<f32> = g.into_data().to_vec::<f32>().expect("grad f32");

        assert_eq!(gv.len(), 19, "{algo_id}: grad len must be obs_dim");
        assert!(
            gv.iter().all(|v| v.is_finite()),
            "{algo_id}: grad not finite: {:?}",
            gv
        );
        assert!(out.entropy.is_finite(), "{algo_id}: entropy not finite");
        assert!(
            !out.action_stats.is_empty(),
            "{algo_id}: action_stats empty"
        );

        // Test explain_dim_scalar
        let obs_t2 = burn::tensor::Tensor::<Cpu, 1>::from_floats(obs_data.as_slice(), &device)
            .reshape([1, 19]);
        let d = agent.explain_dim_scalar(obs_t2, 1);
        assert!(
            d.into_scalar().is_finite(),
            "{algo_id}: explain_dim_scalar not finite"
        );
    }
}
