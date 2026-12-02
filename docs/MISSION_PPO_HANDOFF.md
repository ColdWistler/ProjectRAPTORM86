# Mission PPO — handoff (2026-11-20)

> **Historical status (2026-12-01):** This handoff records the state on
> 2026-11-20. The observation contract is now 35 channels, and `--algo`
> exposes `ppo`, `a2c`, `d3qn`, `sac`, and `td3` (`heuristic`/`hybrid` are
> eval-only). The double-tanh item, commands, and checkpoint examples below
> are historical notes; verify them against the current code and
> `docs/rl_agent_guide.md` before acting on them.

## Status

All diagnostic/reward/config/imitation work is committed on `main`. **No working
mission PPO checkpoint exists yet.** The root cause of the cloning failure was
found in the last session but deliberately NOT fixed before this handoff — see
"Critical bug" below. That fix is the first thing to do after resuming.

Run commands from the repository root. Always include `--mission mission` and
`--config m_sweep_mini.toml`; `--mode eval` is an avionics probe, only
`--mode eval-suite` scores the mission exam.

## Critical bug: double-tanh in the action mapping

**This is why every behaviour-cloned / DAgger policy fails to capture.**

- `rl_agent/src/contracts.rs::action_to_avionics(a)` applies `tanh(a[i])`
  **before** scaling. It therefore expects a **pre-tanh** value `u` and computes
  `physical = scale * tanh(u)`.
- `rl_agent/src/contracts.rs::avionics_to_action(physical)` returns
  `atanh(physical / scale)` — the correct **pre-tanh** supervised target `u`.
- `rl_agent/src/ppo.rs::act()` samples `x ~ N(μ, σ)` and returns
  `a = tanh(x)` — a **tanh-space** action in `[-1, 1]`.
- `rl_agent/src/ppo.rs::deterministic_action()` returns `tanh(μ)` — also
  **tanh-space**.
- `rl_agent/src/policy.rs::RlPolicy` (and the trainer rollout, and
  `MissionEnv::step_physical`) pass that tanh-space `a` straight into
  `action_to_avionics`, which tanh's it **again**.

Effective applied command: `physical = scale * tanh(tanh(u))`.

Because `tanh(1) = 0.762`, the reachable physical range collapses to
`[-0.762·scale, +0.762·scale]` for roll/pitch/yaw and `[0.119, 0.881]` for
throttle. Observed evidence on `exam_000` with the `/tmp/m_bc_dag` clone:

- pitch saturates at `0.304` rad when the heuristic commands `0.400` rad
  (`0.4 × tanh(tanh(3)) = 0.305`);
- throttle never drops below `0.120` when the heuristic commands `0.000`
  (`0.5 × (tanh(tanh(-3)) + 1) = 0.119`);
- airspeed plateaus at ~14.5 m/s, just above `capture_speed = 11.43` m/s;
- 1 capture attempt per scenario, 0 captures, `min_capture_speed ≈ 14.5`.

MSE on demos is 0.0004 — the network learns the right `μ`; inference applies
the wrong mapping. This is not a compounding-error or capacity problem.

### Recommended fix (minimal, keeps PPO log-prob correct)

`net.log_prob(obs, a)` and `gaussian_log_prob_tanh` both expect `a` in
**tanh-space** (they apply `atanh` internally), so do NOT change `act()`:
changing it to return pre-tanh values would break the PPO ratio. Instead change
`action_to_avionics` to **linear scaling** of its tanh-space input:

```rust
pub fn action_to_avionics(action: &[f32]) -> flight_core::AvionicsAction {
    flight_core::AvionicsAction {
        roll_cmd:       action[0] as f64 * 0.6,
        pitch_cmd:      action[1] as f64 * 0.4,
        yaw_rate_cmd:   action[2] as f64 * 0.8,
        throttle:       0.5 * (action[3] as f64 + 1.0),
    }
}
```

Then after `tanh(μ)` in inference the physical command is
`scale * tanh(μ)`, exactly the inverse of `avionics_to_action`. Update the two
tests in `rl_agent/src/contracts.rs`:

- `physical_action_inverts_the_tanh_mapping`: apply `.tanh()` to the
  `avionics_to_action` output before calling `action_to_avionics`.
- `action_mapping_uses_the_documented_scales`: `[1,1,1,1]` now maps to
  full scale (`0.6 / 0.4 / 0.8 / 1.0`), not `scale * tanh(1)`.

This also fixes from-scratch PPO: its `travel_speed` shaping targets
`2.5 × capture_speed ≈ 28.6 m/s`, which was unreachable under the compressed
mapping.

**Compatibility note:** the legacy 19-channel root `checkpoints/net.bin` was
trained under the old mapping; its inference behaviour changes with this fix.
Its weights are untouched. Re-baseline it if anyone still uses it.

## What is already done (committed)

- Reward semantics: one-shot `captured`/`returned`, gated `progress_outbound`,
  `progress_inbound`, phase-specific altitude/speed setpoints, capture dwell.
- Config plumbing: mission `max_steps = 4500`, `--env-dt` reaches physics, eval
  budget uses the mission limit, eval-suite rejects 19-channel checkpoints,
  finite-reward guard.
- Observation contract: `MISSION_FEATURE_DIM` 13 → 16,
  `MISSION_OBS_DIM` 32 → 35. Added `bearing_rate_norm`, `climb_rate_norm`
  (make the heuristic's damping memory observable) and
  `speed_target_error_norm` (phase-aware speed error).
- Imitation (`rl_agent/src/imitate.rs`, `PpoAgent::imitate`): demo collection,
  target clipping to ±3, 24 epochs, honest full-dataset MSE, optimizer reset.
- DAgger (`collect_on_policy_demos`, `--dagger-rounds N`): student rollouts
  labelled by the heuristic, merged into the clone batch.
- `--freeze-normalizer on|off`: keeps the clone-era observation statistics
  fixed during PPO fine-tuning.
- Debug flags removed from the hot path except the `[imitate]` MSE line.
- Docs: `docs/rl_agent_guide.md`, `docs/rl_mission_guide.md`, `CHANGELOG.md`.

## Baseline evidence

- Heuristic (clean, pre-fix mapping): 23.3% success (7/30), 96.7% capture,
  0% crash, 76.7% timeout. Most failures are return-leg timeouts.
- BC + 3 DAgger rounds (8 demos each, 143,726 samples, MSE 0.00037) on the
  current code: 0% capture, `mean_outbound_track_error ≈ 148 m`,
  `mean_min_capture_speed ≈ 14.54 m/s` — consistent with the double-tanh
  saturation, not with a broken reward.

## Remaining work (in order)

1. **Fix the double-tanh mapping** as described above. Add a regression test
   that asserts a pre-tanh target round-trips to the commanded physical value
   through `deterministic_action` + `action_to_avionics`.
2. Re-run BC: `cargo run -p rl_agent --release -- --mode train --mission mission
   --algo ppo --config m_sweep_mini.toml --backend cpu --env-max-steps 4500
   --iterations 1 --rollout 128 --epochs 0 --hidden 128 --entropy-coef 0.0
   --log-std-init -3.0 --seed 42 --reward-profile balanced
   --imitate-episodes 8 --dagger-rounds 3 --checkpoint /tmp/m_bc_fixed
   --run-dir /tmp/m_bc_fixed_runs --save-every 1 --eval-every 0 --telemetry off`
   Then eval on `/tmp/s_0.json` (regenerate with the `ScenarioFile`
   `{"scenario": [...]}` shape). Require non-zero capture before step 3.
3. Fine-tune PPO from the warm start with a frozen normalizer:
   `--imitate-episodes 8 --dagger-rounds 3 --freeze-normalizer on`,
   `iterations 150`, `rollout 2048`, `epochs 10`, `minibatch 64`,
   `lr 1e-4`, `entropy-coef 0.01`, `log-std-init -3.0`,
   `--reward-profile balanced`, checkpoint `checkpoints/mission_ppo`.
   The reward already lets transit legs fly fast, which is what the heuristic
   lacked on the return leg.
4. Evaluate all 30 scenarios; report success/capture/return/crash rates against
   the baseline above.
5. Delete the temporary examples (`clone_debug.rs`, `traj_debug.rs`,
   `approach_debug.rs`), remove the `[imitate]` debug `println!` in
   `PpoAgent::imitate`, run `cargo test -p flight_core -p rl_agent` (CLI
   integration tests take ~10 min), and mark Tasks 5–6 in
   `.superpowers/sdd/mission-ppo/progress.md` done only after the metrics pass.

## Gotchas

- `--mission mission` must be explicit everywhere.
- Scenario files must be `{"scenario": [ ... ]}` or a bare `[...]` of full
  `MissionScenario` objects; each needs `id`, `pickup_north/east/altitude`.
- Full 30-scenario learned-policy eval is slow; score in 5-scenario chunks.
- `/tmp` is wiped on reboot/reinstall — regenerate scenarios and checkpoints.
- Root `checkpoints/net.bin` is the old 19-channel avionics PPO. Only
  `checkpoints/mission_ppo/` should hold the mission model.
