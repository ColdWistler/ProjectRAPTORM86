# RL Decision Tracing & Explainability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Trace why RL policies take actions (per-iteration salient features + on-demand IG/SHAP), check authored conformance guidelines per step, and expose it all in a new rl_dash Explain tab with exportable reports.

**Architecture:** Lightweight `DecisionTrace` + `ConformanceSummary` ride in `metrics.jsonl` (telemetry v2); the exact normalized observations the policy consumed go to a new `obs.bin` sidecar (stream v3) keyed by `(episode, step)`. Heavy attribution (Integrated Gradients, saliency, counterfactuals) lives in `rl_agent` behind a cargo feature and loads existing checkpoints; `rl_dash` gains a workspace dependency on `rl_agent` and renders results. Conformance rules (TOML) evaluate against `stream::Frame` fields, so they work live *and* retroactively on every existing run.

**Tech Stack:** Rust 2021, Burn 0.21 (already pinned), `toml = "0.8"` (already in rl_agent), egui/eframe 0.35 (rl_dash). No new external dependencies.

**Spec:** `/home/soggygenus/.opencode/plan/2026-12-04-rl-decision-tracing-design.md` (Rev 2). At execution start, copy both spec and this plan into `docs/superpowers/specs/` and `docs/superpowers/plans/` of the repo and commit them (Task 1 includes this).

## Global Constraints

- Burn is pinned at `0.21.0` — use its `Tensor::require_grad()`, `loss.backward() -> Gradients`, `input.grad(&grads)` API exactly as `rl_agent/src/ppo.rs:330` already does. No burn version changes.
- No new external dependencies anywhere. `toml = "0.8"` and `serde` already exist in rl_agent.
- Wire contracts: `TELEMETRY_SCHEMA` becomes `"rl_agent.telemetry.v2"`; `STREAM_SCHEMA` becomes `"rl_agent.stream.v3"`. `frames.bin` v2 layout (160 B, `FRAME_BYTES`, 41 fields) must not change.
- New `IterationRecord` fields are `Option` + `#[serde(skip_serializing_if = "Option::is_none")]` — with tracing disabled, `metrics.jsonl` lines must be byte-identical to v1 output.
- CI (`.github/workflows/ci.yml`) runs fmt, clippy (`-D warnings`), and workspace tests — every task ends with `cargo fmt`, `cargo clippy --workspace -- -D warnings`, and the task's tests green.
- Commit style: conventional commits (`feat:`, `test:`, `chore:`), one commit per task.
- The engine's checkpoint input is a *checkpoint directory* (`net.json` + `normalizer.json` + weight bins), default `checkpoints/` — NOT the run directory. Runs should be trained with `--checkpoint-dir runs/<id>/ckpt` for per-run attribution; the Explain tab exposes a directory picker.

## Review Focus

The five failure modes most likely to bite a user, each pinned by a test in its owning task:

1. **Silent schema drift**: a consumer (Godot panel, old rl_dash) must never break on v2/v3 files → Task 2/9 tests parse v1-shaped JSON with the new reader.
2. **frames/obs misalignment under drops**: the obs channel is lossy like the frame channel, so consumers must join on `(episode, step)` keys, never positional index → Task 7 test drops records and still joins.
3. **Raw vs normalized units confusion**: `obs.bin` stores *normalized* observations; Engine counterfactual patches are in *raw* units and are normalized internally → Task 8 counterfactual test asserts raw-unit patching.
4. **A guidelines rule that references a metric the Frame doesn't have** must fail at startup with the rule id named, not silently skip → Task 3 test.
5. **Heavy attribution offered for runs that lack obs sidecars** must be refused with a clear message, not produce garbage → Task 8 `Engine::load` validates and errors when required inputs are missing; Task 10 UI disables Compute with a hint.

---

### Task 0: Import spec + plan into the repo

**Files:**
- Create: `docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md`
- Create: `docs/superpowers/plans/2026-12-04-rl-decision-tracing.md`

- [ ] **Step 1:** Copy the spec from `/home/soggygenus/.opencode/plan/2026-12-04-rl-decision-tracing-design.md` and this plan file into the repo paths above (git mv semantics: plain copy).
- [ ] **Step 2: Commit**

```bash
git add docs/superpowers
git commit -m "docs: add decision tracing spec and implementation plan"
```

---

### Task 1: Feature name tables in contracts.rs

**Files:**
- Modify: `rl_agent/src/contracts.rs` (append after the `OBS_*` constants, ~line 35)
- Test: in-file `#[cfg(test)] mod tests` (module already exists in contracts.rs)

**Interfaces:**
- Produces: `pub const AVIONICS_FEATURE_NAMES: [&str; 19]`, `pub const MISSION_FEATURE_NAMES: [&str; 16]`, `pub fn feature_names_for(obs_dim: usize) -> Vec<String>` — consumed by Tasks 6 (manifest) and 8 (Engine).

- [ ] **Step 1: Write the failing test** (in contracts.rs tests module)

```rust
#[test]
fn feature_name_tables_match_contract_dims() {
    assert_eq!(AVIONICS_FEATURE_NAMES.len(), AVIONICS_CHANNELS);
    assert_eq!(MISSION_FEATURE_NAMES.len(), MISSION_FEATURE_DIM);
    assert_eq!(AVIONICS_FEATURE_NAMES[10], "baro_altitude");
    assert_eq!(AVIONICS_FEATURE_NAMES[11], "airspeed_indicated");
    assert_eq!(MISSION_FEATURE_NAMES[0], "pickup_distance");
    let names = feature_names_for(MISSION_OBS_DIM);
    assert_eq!(names.len(), MISSION_OBS_DIM);
    assert_eq!(names[19], "pickup_distance");
}
```

- [ ] **Step 2: Run test to verify it fails** — `cargo test -p rl_agent --lib contracts::tests::feature_name_tables` → FAIL (not defined).
- [ ] **Step 3: Implement.** `MISSION_FEATURE_NAMES` entries, in index order 19–34, are exactly: `pickup_distance, pickup_bearing_sin, pickup_bearing_cos, pickup_altitude_error, home_distance, home_bearing_sin, home_bearing_cos, phase, speed_margin, time_remaining, capture_dwell, horizontal_offset, vertical_offset, bearing_rate, climb_rate, speed_target_error`. For `AVIONICS_FEATURE_NAMES`: read the `AvionicsObservation` struct in `flight_core/src/env/avionics.rs` and write one snake_case name per channel **in field order**; indices 10/11 must be `baro_altitude`/`airspeed_indicated` (the existing `OBS_*` constants pin them). `feature_names_for` returns the 19-table for `obs_dim <= 19`-shaped avionics runs and the concatenation for `MISSION_OBS_DIM`; any other length → `panic!("unknown obs_dim {obs_dim}")` (contract is versioned; unknown means a bug).
- [ ] **Step 4: Run test to verify it passes** — same command → PASS.
- [ ] **Step 5: Commit** — `feat: add observation feature name tables to contracts`

---

### Task 2: Telemetry v2 types

**Files:**
- Modify: `rl_agent/src/telemetry.rs` (schema const line 42; `IterationRecord` ~line 140; `RunMeta` line 85; `Manifest` line 112)

**Interfaces:**
- Produces: `pub struct DecisionTrace`, `pub struct ConformanceSummary` (serde Serialize+Deserialize), `IterationRecord.decision_trace: Option<DecisionTrace>`, `IterationRecord.conformance: Option<ConformanceSummary>`, `RunMeta.feature_names: Vec<String>`, `Manifest.feature_names: Vec<String>` — consumed by Tasks 5, 6, 9.

- [ ] **Step 1: Write the failing tests** (in telemetry.rs tests module, alongside `mission_records_carry_capture_counters`)

```rust
#[test]
fn trace_and_conformance_omit_keys_when_none() {
    let rec = minimal_record(None, None, None, None); // existing helper
    let json = serde_json::to_value(&rec).unwrap();
    assert!(json.get("decision_trace").is_none());
    assert!(json.get("conformance").is_none());
}

#[test]
fn telemetry_schema_is_v2() {
    assert_eq!(TELEMETRY_SCHEMA, "rl_agent.telemetry.v2");
}

#[test]
fn manifest_writes_feature_names() {
    // build a writer like manifest_records_mission_metadata does, with
    // RunMeta { feature_names: vec!["a".into(), "b".into()], .. }
    // assert json["feature_names"] == ["a", "b"]
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_agent --lib telemetry::tests` → FAIL.
- [ ] **Step 3: Implement.** Types exactly:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionTrace {
    pub sample_steps: Vec<u32>,
    /// Per sampled step: (feature_index, |grad×input|) sorted descending.
    pub topk_features: Vec<Vec<(usize, f32)>>,
    pub entropy_per_step: Vec<f32>,
    /// Per sampled step: Gaussian [μ(4), σ(4)], or D3QN Q-values.
    pub action_stats: Vec<Vec<f32>>,
    pub method: String,
    pub obs_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformanceSummary {
    pub rules_checked: u32,
    /// (rule_id, violations this rollout), only rules with violations > 0.
    pub violations_per_rule: Vec<(String, u32)>,
    /// First 64 offending (step, rule_id) pairs.
    pub violating_steps: Vec<(u32, String)>,
}
```

Bump `TELEMETRY_SCHEMA` to `"rl_agent.telemetry.v2"`. Add both `Option` fields to `IterationRecord` with `skip_serializing_if = "Option::is_none"`. Add `feature_names: Vec<String>` to `RunMeta` and `Manifest` (always written). Update every `RunMeta`/`IterationRecord` construction site: the two tests in this file, `minimal_record` helper, and `rl_agent/src/trainer/run.rs` (the `IterationRecord { ... }` at line 666 and `RunMeta { ... }` construction) — pass `decision_trace: None, conformance: None, feature_names: Vec::new()` for now (Task 6 fills them).
- [ ] **Step 4: Run tests to verify they pass** — `cargo test -p rl_agent --lib telemetry::tests` and `cargo test -p rl_agent` → PASS.
- [ ] **Step 5: Commit** — `feat: telemetry v2 decision trace and conformance types`

---

### Task 3: Guidelines parser + evaluator

**Files:**
- Create: `rl_agent/src/guidelines.rs` (add `pub mod guidelines;` to `rl_agent/src/lib.rs`)
- Create: `rl_agent/guidelines/default.toml`
- Test: in-file tests module

**Interfaces:**
- Produces: `pub struct Guidelines { pub rules: Vec<Rule> }`, `pub struct Rule { pub id: String, pub severity: Severity, pub description: String, pub all: Vec<Condition>, pub any: Vec<Condition> }`, `pub enum Severity { Info, Warning, Critical }`, `pub struct Condition { pub metric: String, pub op: CmpOp, pub value: f64 }`, `pub enum CmpOp { Less, Greater, AbsLess, AbsGreater }`, `pub fn load_guidelines(path: &Path) -> Result<Guidelines, Box<dyn Error>>`, `impl Guidelines { pub fn evaluate(&self, frame: &crate::stream::Frame) -> Vec<&Rule> }` — consumed by Task 6.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn parses_valid_rule_file() {
    let dir = std::env::temp_dir().join(format!("gl_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("g.toml");
    std::fs::write(&p, r#"
[[rule]]
id = "bank-near-terrain"
severity = "critical"
description = "No steep bank below 100 m AGL"
[rule.condition]
all = [
  { metric = "agl", op = "less", value = 100.0 },
  { metric = "roll", op = "abs_greater", value = 0.5236 },
]
"#).unwrap();
    let g = load_guidelines(&p).unwrap();
    assert_eq!(g.rules.len(), 1);
    assert_eq!(g.rules[0].all.len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unknown_metric_fails_at_load() {
    // same TOML but metric = "mach_number" → load_guidelines must Err naming the metric
}

#[test]
fn evaluate_flags_violations_with_abs_ops() {
    // rule: agl < 100 AND abs(roll) > 0.5236
    // frame A: agl 50, roll 0.7  → violated (1 rule)
    // frame B: agl 500, roll 0.7 → not violated
    // frame C: agl 50, roll 0.2  → not violated
}

#[test]
fn any_conditions_or_semantics() {
    // rule with any = [roll > 0.5, pitch > 0.5]: frame with only pitch = 0.7 violates
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_agent --lib guidelines` → FAIL (module missing).
- [ ] **Step 3: Implement.** Derive `Deserialize` on `Rule`/`Condition` with `#[serde(rename_all = "snake_case")]` on `CmpOp`/`Severity`; `load_guidelines` reads TOML via `toml::from_str::<Guidelines>` then **validates every condition metric against the whitelist** — on failure, `Err` containing the rule id and metric name. Whitelist = these `stream::Frame` fields exactly: `sim_time, north, east, altitude, agl, airspeed, alpha, beta, roll, pitch, yaw, p, q, r, throttle, elevator_deg, aileron_deg, rudder_deg, g_load, phase, reward, baro_altitude, airspeed_indicated`. `evaluate` returns rules where all `all` conditions hold AND at least one `any` condition holds (empty `any` = no extra constraint; rule with neither `all` nor `any` = parse error at load). `metric_value` is a `match` on the field names above returning `f64`. `roll`/`pitch` etc. map to `frame.roll as f64` — note `Frame` stores `f32`.
- [ ] **Step 4: Write `rl_agent/guidelines/default.toml`** with two starter rules: `bank-near-terrain` (as in the test) and `stall-margin` (`id = "stall-margin"`, `severity = "warning"`, condition `all = [{ metric = "alpha", op = "greater", value = 0.26 }]`, description "AoA above 15°").
- [ ] **Step 5: Run tests to verify they pass** — `cargo test -p rl_agent --lib guidelines` → PASS.
- [ ] **Step 6: Commit** — `feat: TOML conformance guidelines parser and frame evaluator`

---

### Task 4: `explain_forward` / `explain_dim_scalar` on the Algorithm trait

**Files:**
- Modify: `rl_agent/src/algo.rs` (trait at line 179) and the five impls: `ppo.rs`, `a2c.rs`, `sac.rs`, `td3.rs`, `d3qn.rs`

**Interfaces:**
- Produces (on `pub trait Algorithm<B: AutodiffBackend>`, both **required** — no default):

```rust
/// Everything the decision tracer needs from one forward pass.
struct ExplainOut<B: Backend> {
    /// Differentiable scalar attribution target.
    pub scalar: Tensor<B, 1>,
    /// Policy entropy (host scalar); 0.0 for algos without a cheap form in v1.
    pub entropy: f32,
    /// Gaussian: [μ(4), σ(4)]; D3QN: Q-values per discrete action.
    pub action_stats: Vec<f32>,
}
fn explain_forward(&mut self, obs: Tensor<B, 2>, action: Tensor<B, 2>) -> ExplainOut<B>;
/// Differentiable scalar for one action dimension (IG target).
fn explain_dim_scalar(&mut self, obs: Tensor<B, 2>, dim: usize) -> Tensor<B, 1>;
```

Per-algo behavior (pinned by the spec §5.4 table):

| Algo | `scalar` | `entropy` | `action_stats` | `explain_dim_scalar` |
|---|---|---|---|---|
| PPO | `self.net.log_prob(obs, action)` summed over batch dim | `self.net.entropy(obs).mean().into_scalar()` | μ from `self.net.mean(obs)` + σ from `self.net.log_std_host()` | `self.net.mean(obs)` select column `dim`, sum |
| A2C | same as PPO | same | same | same |
| SAC | `Σ μ_i(obs)` (deterministic actor mean) | `0.0` | μ(4), σ(4) from actor | μ_dim |
| TD3 | `Σ μ_i(obs)` | `0.0` | μ(4), σ(4) | μ_dim |
| D3QN | `Q(s, argmax_a Q(s,a))` | `0.0` | Q-values (host) | Q(s, argmax) |

Each impl has access to its own nets; PPO/A2C own `ActorCritic<B>` (`net.rs:132`, methods `mean`, `log_prob`, `entropy`, `log_std_host`); SAC/TD3 own their actor; D3QN owns its Q-net. Keep each body ≤ ~15 lines using existing net methods; do not refactor the algos.

- [ ] **Step 1: Write the failing test** (new `rl_agent/tests/explain_forward.rs`)

```rust
//! Every algorithm must produce a finite, differentiable explain target.
use rl_agent::algo::AlgoSpec;
// helper: build each algo via rl_agent's public constructor path with
// NetConfig { obs_dim: 19, hidden: 16, action_dim: 4, log_std_init: -0.5 },
// CPU backend (mirror how tests/algo_training_cli.rs builds them).

#[test]
fn explain_forward_is_finite_and_differentiable_for_all_algos() {
    for algo_id in ["ppo", "a2c", "sac", "td3", "d3qn"] {
        // build agent, obs_t [1,19].require_grad(), action_t [1,4]
        let out = agent.explain_forward(obs_t.clone(), action_t);
        let grads = out.scalar.backward();
        let g = obs_t.grad(&grads);
        let gv: Vec<f32> = g.into_data().to_vec().iter().map(|v| *v).collect();
        assert_eq!(gv.len(), 19, "{algo_id}");
        assert!(gv.iter().all(|v| v.is_finite()), "{algo_id} grad not finite");
        assert!(out.entropy.is_finite());
        assert!(!out.action_stats.is_empty());
        let d = agent.explain_dim_scalar(obs_t2, 1);
        assert!(d.into_scalar().is_finite(), "{algo_id}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails** — `cargo test -p rl_agent --test explain_forward` → FAIL (methods missing).
- [ ] **Step 3: Implement** both methods in the trait (no default bodies) and the five impls per the table. Follow `ppo.rs:330` for the backward plumbing style; use `Tensor::sum_dim(0)` / `select` per Burn 0.21 API as used elsewhere in the crate.
- [ ] **Step 4: Run test to verify it passes** — same command → PASS.
- [ ] **Step 5: Commit** — `feat: explain_forward attribution targets on Algorithm trait`

---

### Task 5: tracer.rs — per-iteration decision trace

**Files:**
- Create: `rl_agent/src/tracer.rs` (add `pub mod tracer;` to lib.rs)
- Modify: `rl_agent/src/trainer/env.rs:189` (`TrainerConfig` + its `Default` at line 229)
- Test: in-file tests

**Interfaces:**
- Consumes: `Algorithm::explain_forward` (Task 4), `RunningNormalizer::normalize_f32` (`normalize.rs:95`).
- Produces: `pub struct Sample { pub step: u32, pub obs_raw: Vec<f32>, pub action: Vec<f32> }`, `pub fn trace_iteration<B: AutodiffBackend<FloatElem = f32>>(agent: &mut dyn Algorithm<B>, normalizer: &RunningNormalizer, samples: &[Sample], top_k: usize) -> crate::telemetry::DecisionTrace`; `TrainerConfig.decision_trace: TraceConfig` where `pub struct TraceConfig { pub enabled: bool, pub sample_steps: usize, pub top_k: usize }` (Default: `true, 5, 5`). Consumed by Task 6.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn trace_iteration_returns_topk_salient_features() {
    // Build a PPO agent + normalizer as in Task 4's test helper.
    // Craft 3 samples where one obs channel dominates (e.g. set channel 5 to
    // an extreme value) — the top-1 entry for that sample must be index 5.
    let trace = trace_iteration(&mut agent, &normalizer, &samples, 5);
    assert_eq!(trace.sample_steps.len(), 3);
    assert_eq!(trace.topk_features.len(), 3);
    assert_eq!(trace.topk_features[0].len(), 5);
    assert!(trace.topk_features[0].windows(2).all(|w| w[0].1.abs() >= w[1].1.abs()), "sorted desc");
    assert_eq!(trace.method, "grad_input");
    assert_eq!(trace.obs_dim, 19);
    assert!(trace.entropy_per_step.iter().all(|e| e.is_finite()));
}
```

- [ ] **Step 2: Run test to verify it fails** — `cargo test -p rl_agent --lib tracer` → FAIL.
- [ ] **Step 3: Implement.** Per sample: normalize (`normalizer.normalize_f32(&sample.obs_raw)`); build `Tensor::<B,2>::from_data([normalized], &device)` with `.require_grad()`; action tensor likewise; call `agent.explain_forward(...)`; `let grads = out.scalar.backward(); let g = obs_t.grad(&grads);` → `Vec<f32>` of len obs_dim; attribution = `grad[i] * normalized[i]`; pick top-k by `|attr|` descending → `Vec<(usize, f32)>` (keep signed value, sort key is abs). Fill `entropy_per_step`/`action_stats` from `out`. `sample_steps` echoes `samples[i].step`.
- [ ] **Step 4: Add `TraceConfig` to `TrainerConfig`** with `#[serde(default)]` so old `trainer.json` files still parse; extend `Default` with `TraceConfig { enabled: true, sample_steps: 5, top_k: 5 }`.
- [ ] **Step 5: Run tests to verify they pass** — `cargo test -p rl_agent --lib tracer` and `cargo test -p rl_agent` → PASS (old checkpoints/JSON round-trips still green proves serde compat).
- [ ] **Step 6: Commit** — `feat: gradient-input decision tracer for training rollouts`

---

### Task 6: Trainer wiring — trace + conformance into the rollout

**Files:**
- Modify: `rl_agent/src/trainer/run.rs` (rollout loop line 415; `IterationRecord` construction line 666; `RunMeta` construction)
- Modify: `rl_agent/src/main.rs` (CLI flags)

**Interfaces:**
- Consumes: Tasks 1, 2, 3, 5.
- Produces: v2 `metrics.jsonl` lines carrying `decision_trace` and `conformance`; `run.json` carrying `feature_names`; CLI flags `--no-trace`, `--trace-samples <N>`, `--trace-top-k <K>`, `--guidelines <path>` (default: `guidelines/default.toml` when it exists, else disabled).

- [ ] **Step 1: Write the failing integration test** (new `rl_agent/tests/trace_cli.rs`, modeled on `tests/algo_training_cli.rs`)

```rust
//! A tiny run with tracing + guidelines must emit v2 keys in metrics.jsonl.
#[test]
fn training_run_emits_trace_and_conformance() {
    // 1. write a guidelines TOML into a temp dir with one rule that WILL
    //    fire (e.g. airspeed less 1.0 always true mid-flight)
    // 2. run the trainer in-process (same entry point the CLI test uses)
    //    with iterations 1, rollout 32, TraceConfig enabled, guidelines path set
    // 3. read runs/<id>/metrics.jsonl first line:
    let line: serde_json::Value = ...;
    assert!(line["decision_trace"]["sample_steps"].as_array().unwrap().len() >= 1);
    assert_eq!(line["decision_trace"]["method"], "grad_input");
    assert!(line["conformance"]["violations_per_rule"].as_array().unwrap().len() >= 1);
    let manifest: serde_json::Value = run.json...;
    assert_eq!(manifest["feature_names"].as_array().unwrap().len(), 19);
}

#[test]
fn no_trace_flag_keeps_v1_shape() {
    // same run with TraceConfig { enabled: false } →
    // metrics line has NO decision_trace / conformance keys (byte-level:
    // assert !line.to_string().contains("decision_trace"))
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_agent --test trace_cli` → FAIL.
- [ ] **Step 3: Implement in run.rs.** (a) In `run_with_env`, hoist the `Frame::from_flight` construction out to run under `if streaming || telemetry_on` (today it's nested under `if streaming`, ~line 436): build `frame` once, then `if streaming { obs.frames.push(frame.clone()) }`, and when `guidelines.is_some()` evaluate `guidelines.evaluate(&frame)` accumulating `violations: Vec<(u32, String)>` and per-rule counts. `Frame` is `Copy`-sized (160 B) — `clone()` is free. (b) Collect trace samples during the rollout: when `tcfg.decision_trace.enabled`, push `Sample { step, obs_raw: obs_f32.clone(), action: action.clone() }` at steps `0, rollout/5, 2·rollout/5, ...` (stride = `rollout_steps / sample_steps.max(1)`, last sample = `rollout_steps - 1`). (c) After the rollout (before the update, model state is consistent): `let decision_trace = tcfg.decision_trace.enabled.then(|| tracer::trace_iteration(agent, &frozen, &samples, tcfg.decision_trace.top_k))`. (d) Build `ConformanceSummary` from the accumulators (`rules_checked` = rule count, cap `violating_steps` at 64). (e) Set both `Option` fields on the `IterationRecord` at line 666; set `RunMeta.feature_names = feature_names_for(obs_dim)`.
- [ ] **Step 4: Implement CLI flags in main.rs** — `--no-trace` sets `enabled = false`; `--trace-samples`/`--trace-top-k` override; `--guidelines <path>` loads via `load_guidelines` (missing file when explicitly passed = hard error naming the path; default path absent = silently disabled). Thread the `Guidelines` into `run_with_env` via the existing env/observer parameter struct (follow how `FrameSink` reaches the loop — extend that struct, do not add globals).
- [ ] **Step 5: Run tests to verify they pass** — `cargo test -p rl_agent` → PASS (all pre-existing CLI tests green = no regression on v1 shape).
- [ ] **Step 6: Commit** — `feat: emit decision trace and conformance summaries in training telemetry`

---

### Task 7: Stream v3 — observation sidecar

**Files:**
- Modify: `rl_agent/src/stream.rs` (schema const line 66, `FrameStream::start` line 651, `manifest()` line 525, `StreamManifest` line 446, writer loop line 723)
- Modify: `rl_agent/src/trainer/observer.rs` (line 21: observer carries the new sink too) and the `FrameStream::start` call site in `run.rs`

**Interfaces:**
- Produces: `#[repr(C)] pub struct ObsRecord { pub episode: u32, pub step: u32, pub values: [f32; crate::contracts::MISSION_OBS_DIM] }` (148 B), `pub const OBS_BYTES: usize` (= `size_of::<ObsRecord>()`), `pub struct ObsSink` (same `try_send`/`StreamStats` pattern as `FrameSink`), `FrameStream::start(run_dir) -> Option<(FrameSink, ObsSink, FrameStream)>` (signature change), `read_obs_head(path) -> Option<u64>`, files `obs.bin` / `obs_head.bin` / `episodes/ep_%06.obs.f32`; `StreamManifest` gains `obs_dim: usize, obs_record_bytes: usize, obs_ring_slots: usize`. Consumers join frames↔obs on `(episode, step)`.

- [ ] **Step 1: Write the failing tests** (stream.rs tests module)

```rust
#[test]
fn obs_record_layout_is_packed() {
    assert_eq!(std::mem::size_of::<ObsRecord>(), 8 + 4 * crate::contracts::MISSION_OBS_DIM);
    assert_eq!(OBS_BYTES, std::mem::size_of::<ObsRecord>());
}

#[test]
fn obs_sidecar_rings_wraps_and_joins_by_key() {
    // start a FrameStream, push 3 frames + 3 obs records for episode 0,
    // then 2 frames + 2 obs for episode 1 with an episode-end flag
    // → obs.bin exists with 5 records; episodes/ep_000000.obs.f32 has 3
    // → read back: values round-trip; join frames.bin records to obs records
    //   by (episode, step) and assert airspeed of frame == 1.5 * obs marker
    // → drop one obs record mid-stream (simulate by pushing only 4) and
    //   assert the join simply skips the missing key, positionally intact
}

#[test]
fn stream_manifest_is_v3_with_obs_fields() {
    let m = manifest();
    assert_eq!(m.schema, "rl_agent.stream.v3");
    assert_eq!(m.obs_dim, crate::contracts::MISSION_OBS_DIM);
    assert_eq!(m.obs_record_bytes, OBS_BYTES);
    assert_eq!(m.obs_ring_slots, RING_SLOTS);
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_agent --lib stream::tests` → FAIL.
- [ ] **Step 3: Implement.** Mirror the frame machinery: second bounded channel + writer thread inside `FrameStream::start`; `ObsSink::push` = `try_send`, never allocates (inline 35-f32 array); obs writer loop maintains its own `BufWriter` ring at `obs.bin` (same `RING_SLOTS`), `obs_head.bin` (le u64, published after flush), and per-episode files keyed on `episode` change / end flag — **reuse `is_episode_end` semantics by reading the sibling frame stream's episode boundary**: simplest correct approach is to buffer obs records in the *frame* writer thread (same thread handles both channels: `recv` on frames, `try_recv` drain on obs between frames, so ordering and episode boundaries stay in one place). Episode obs files serialize `ObsRecord` raw (`bytemuck`-free: same `slice::from_raw_parts` pattern the frame writer already uses). Bump `STREAM_SCHEMA` to `"rl_agent.stream.v3"`; extend `StreamManifest` + `manifest()`.
- [ ] **Step 4: Update the call site** — `run.rs` destructures the 3-tuple; the observer struct (observer.rs:21) gains `obs: crate::stream::ObsSink` (with `disabled()` variant). In the rollout, after `obs.frames.push(frame)`, push `ObsRecord { episode: episode_id, step: step as u32, values: <copy `norm` into the array, zero-fill tail> }` — **`norm` is the post-normalization vector the policy consumed; that is what gets stored**.
- [ ] **Step 5: Run tests to verify they pass** — `cargo test -p rl_agent --lib stream` and `cargo test -p rl_agent` → PASS (Godot-panel tests in the repo that read stream v2 manifests must still pass — they ignore unknown manifest keys).
- [ ] **Step 6: Commit** — `feat: stream v3 observation sidecar keyed by episode and step`

---

### Task 8: explain feature — Engine (saliency, IG, counterfactual)

**Files:**
- Create: `rl_agent/src/explain/mod.rs`; add to `rl_agent/Cargo.toml`: `[features] explain = []` and gate the module (`#[cfg(feature = "explain")] pub mod explain;` in lib.rs)
- Test: `rl_agent/tests/explain_engine.rs` (run with `--features explain`)

**Interfaces:**
- Consumes: `load_checkpoint` (`trainer/checkpoint.rs:94`), `Algorithm::explain_forward`/`explain_dim_scalar` (Task 4), `feature_names_for` (Task 1).
- Produces (all under `rl_agent::explain`):

```rust
pub struct Engine<B: AutodiffBackend<FloatElem = f32>> {
    agent: Box<dyn Algorithm<B>>,
    normalizer: RunningNormalizer,
    pub feature_names: Vec<String>,
    pub obs_dim: usize,
}
impl<B: AutodiffBackend<FloatElem = f32>> Engine<B> {
    /// Loads net.json + normalizer.json + weights from a checkpoint dir.
    /// Errors when files are missing (naming each one).
    pub fn load(checkpoint_dir: &Path, device: &B::Device, seed: u64)
        -> Result<Self, Box<dyn std::error::Error>>;
    /// grad×input of the taken-action target, w.r.t. the normalized obs.
    /// Returns len == obs_dim, signed.
    pub fn saliency(&mut self, obs_raw: &[f32]) -> Vec<f32>;
    /// Integrated Gradients for action dimension `dim`.
    /// `baseline_raw` in raw units; internally normalized.
    pub fn integrated_gradients(&mut self, obs_raw: &[f32], dim: usize,
        steps: usize, baseline_raw: &[f32]) -> Vec<f32>;
    /// Policy mean μ(4) after applying raw-unit patches to the raw obs.
    pub fn counterfactual(&mut self, obs_raw: &[f32], patches: &[(usize, f64)]) -> Vec<f32>;
}
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn load_errors_name_missing_files() {
    // empty temp dir → Err containing "net.json"
}

#[test]
fn saliency_matches_finite_difference_on_one_channel() {
    // tiny PPO net (hidden 8); perturb channel i by h=1e-3, compare
    // (F(obs+h)-F(obs-h))/2h direction vs saliency sign/magnitude per channel:
    // assert |analytic_i - numeric_i| < 1e-2 * (1.0 + |numeric_i|)
    // (F = explain_forward scalar on the deterministic action)
}

#[test]
fn integrated_gradients_satisfies_completeness() {
    // IG attribution sum ≈ F(obs) - F(baseline) for the dim target:
    // |Σattr - (F_obs - F_base)| < 1e-2 * (1 + |F_obs - F_base|), steps = 64
}

#[test]
fn counterfactual_patches_in_raw_units() {
    // patch channel OBS_BARO_ALTITUDE (10) to a very different altitude →
    // μ changes vs baseline μ; assert returned vec len == 4 and differs
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_agent --features explain --test explain_engine` → FAIL.
- [ ] **Step 3: Implement.** `load` reads `net.json` (for `obs_dim` + `feature_names_for`), `normalizer.json`, then `load_checkpoint(dir, device, seed)` for the algorithm. `saliency` mirrors `tracer::trace_iteration`'s inner loop for one sample (normalize → require_grad → `explain_forward` with the policy's own deterministic action from `action_stats` μ → backward → grad×input). `integrated_gradients` — the one algorithm body the plan pins:

```rust
// All tensors in normalized space; F = explain_dim_scalar(obs, dim).
let base = normalizer.normalize_f32(baseline_raw);
let obsn = normalizer.normalize_f32(obs_raw);
let mut acc = vec![0.0f32; obs_dim];
for k in 1..=steps {
    let a = k as f32 / steps as f32;
    let x: Vec<f32> = base.iter().zip(&obsn).map(|(b, o)| b + a * (o - b)).collect();
    let xt = tensor(x).require_grad();
    let f = agent.explain_dim_scalar(xt.clone(), dim);
    let grads = f.backward();
    let g = xt.grad(&grads);
    for i in 0..obs_dim { acc[i] += g[i]; }
}
// attr_i = (obs_i - base_i) * mean(grad_i)
let steps_f = steps as f32;
for i in 0..obs_dim { acc[i] = (obsn[i] - base[i]) * (acc[i] / steps_f); }
```

`counterfactual` clones the raw obs, applies patches, normalizes, forward, returns μ (from `action_stats` slice `..4`). Normalize **inside** the engine everywhere; public APIs take raw units only.
- [ ] **Step 4: Run tests to verify they pass** — same command → PASS.
- [ ] **Step 5: Commit** — `feat: explain engine with saliency, integrated gradients, counterfactuals`

---

### Task 9: rl_dash model parsing for v2/v3

**Files:**
- Modify: `rl_dash/src/model.rs` (mirror structs near `MetricsRecord` line 73; `RunManifest` line 26)
- Test: in-file tests (pattern: `main.rs:578` uses inline JSON samples; put new samples in model.rs tests)

**Interfaces:**
- Produces: `DecisionTrace`/`ConformanceSummary` mirrors (serde Deserialize, all fields `Option`/`#[serde(default)]`), `MetricsRecord.decision_trace: Option<DecisionTrace>`, `MetricsRecord.conformance: Option<ConformanceSummary>`, `RunManifest.feature_names: Option<Vec<String>>`, `impl RunModel { pub fn feature_names(&self) -> Vec<String> /* fallback: generic f0..fn */ }`, `impl RunModel { pub fn violations_trend(&self, rule_id: &str) -> Vec<[f64; 2]> }` (x = iteration, y = count) — consumed by Task 10/11.

- [ ] **Step 1: Write the failing tests** (in model.rs)

```rust
#[test]
fn v2_record_with_trace_and_conformance_parses() {
    // JSON line: {"iteration":3, "decision_trace":{"sample_steps":[0,16],
    //  "topk_features":[[[5,0.42]],[[3,0.31]]], "entropy_per_step":[1.2,1.1],
    //  "action_stats":[[0,0,0,0,0.1,0.1,0.1,0.1]], "method":"grad_input",
    //  "obs_dim":19}, "conformance":{"rules_checked":2,
    //  "violations_per_rule":[["bank-near-terrain",7]],
    //  "violating_steps":[[3,"bank-near-terrain"]]}}
    // → rec.decision_trace.unwrap().topk_features[0][0].0 == 5
    // → violations_trend("bank-near-terrain") == [[3.0, 7.0]]
}

#[test]
fn v1_record_without_new_keys_still_parses() {
    // reuse the existing SAMPLE json from main.rs:258 → all new fields None
}

#[test]
fn manifest_feature_names_fall_back_to_generic() {
    // manifest without feature_names → feature_names() returns ["f0", ..., "f18"]
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_dash --lib model` → FAIL.
- [ ] **Step 3: Implement** the mirrors + accessors. All mirror fields `Option` so unknown/missing keys never fail parsing (existing pattern, model.rs:21-23 comment).
- [ ] **Step 4: Run tests to verify they pass** — `cargo test -p rl_dash` → PASS.
- [ ] **Step 5: Commit** — `feat: parse decision trace and conformance telemetry in dashboard model`

---

### Task 10: rl_dash Explain tab v1

**Files:**
- Modify: `rl_dash/Cargo.toml` (add `rl_agent = { path = "../rl_agent", features = ["explain"] }`)
- Modify: `rl_dash/src/model.rs:273` (`DetailTab` enum) and `rl_dash/src/app.rs:583-589` (tab buttons)
- Create: `rl_dash/src/explain/mod.rs` (add `pub mod explain;` to main.rs)

**Interfaces:**
- Consumes: Task 8 (`rl_agent::explain::Engine`), Task 9 (model accessors), existing `flight/reader.rs` for episode frames.
- Produces: `DetailTab::Explain` variant; `pub struct ExplainTab { ... }` with `pub fn new() -> Self`, `pub fn ui(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>, frames: &[<the dashboard frame type from rl_dash/src/flight/reader.rs>])`, `pub fn poll_results(&mut self)` — called from app.rs like the other tabs.

- [ ] **Step 1: Write the failing test** (rl_dash/explain/mod.rs tests)

```rust
#[test]
fn explain_tab_renders_with_and_without_data() {
    // headless egui test harness pattern used by existing rl_dash tests
    // (see main.rs render tests): construct app with Explain active,
    // one run loaded with a v2 record, assert no panic and that the
    // Quick Rationale text contains "Top features" when a trace exists,
    // and a "no decision trace in this run" hint for a v1-only run.
}
```

- [ ] **Step 2: Run test to verify it fails** — `cargo test -p rl_dash explain` → FAIL.
- [ ] **Step 3: Implement the tab.** Panels, top-to-bottom (spec §5.5): (a) **Inputs row**: checkpoint-dir text field (default `"checkpoints"`), episode selector, action-dim selector (Roll/Pitch/Yaw/Throttle), Compute button. (b) **Quick Rationale**: from the selected iteration's `decision_trace` — renders top features with names from `RunModel::feature_names()` and signed attributions; instant, no engine. (c) **Attribution Heatmap**: egui grid (follow the existing heatmap rendering in `panels_charts.rs`) obs × 4 action dims; Compute spawns a **background `std::thread`** (device: the CPU autodiff backend re-exported by `rl_agent::backend`) that builds the `Engine` and runs `integrated_gradients` for each dim; results flow back via `std::sync::mpsc` polled in `poll_results`; while running show a spinner; on missing obs sidecar / engine load failure show the error string and disable Compute (Review Focus #5). (d) **Counterfactual**: preset buttons (Zero wind channel, Zero AoA, Nominal) + per-channel drag edits on the current frame's obs; before/after μ side by side. (e) **Violations**: `violations_trend` line per rule id (egui_plot) + the latest `violating_steps` list; clicking a step selects it in the 3D Flight tab (reuse the existing frame-selection mechanism in `flight/tab.rs`). **Retroactive fallback** (spec G3): when the run's telemetry has no `conformance` block (pre-v2 runs), load rules with `rl_agent::guidelines::load_guidelines` and evaluate them over the loaded episode frames (the dashboard's frame type from `rl_dash/src/flight/reader.rs`), charting per-episode violation counts; add a second test covering this fallback path.
- [ ] **Step 4: Wire it** — `DetailTab::Explain` variant, `ui.selectable_value(&mut self.detail_tab, DetailTab::Explain, "Explain")` in app.rs, construct/`poll_results` alongside the other tabs.
- [ ] **Step 5: Run tests to verify they pass** — `cargo test -p rl_dash` → PASS.
- [ ] **Step 6: Commit** — `feat: Explain tab with rationale, attribution heatmap, counterfactuals, violations`

---

### Task 11: Narrative + export + final pass

**Files:**
- Create: `rl_dash/src/explain/narrative.rs`, `rl_dash/src/explain/export.rs`
- Modify: `CHANGELOG.md` (v0.2.1 unreleased section or top)
- Test: in-file tests

**Interfaces:**
- Consumes: Task 9 data, Task 10 cached attribution results, `flight::Frame` slices.
- Produces: `pub struct EpisodeReport { pub markdown: String }`, `pub fn build_episode_report(title: &str, frames: &[<dashboard frame type>], feature_names: &[String], trace: Option<&DecisionTrace>, violations: &[(u32, String)], attributions: &[(u32, Vec<f32>)]) -> EpisodeReport`; `pub fn to_html(md: &str, title: &str) -> String`; `pub fn svg_bars(values: &[f32], labels: &[String]) -> String` — consumed by the Export buttons in the Explain tab (Task 10 UI: `Export Markdown` / `Export HTML` via `rfd`-free `std::fs` write to a path chosen with an egui text field, default `runs/<run_id>/decision-audit-ep<N>.md`).

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn report_has_all_sections_and_real_numbers() {
    // 3 synthetic frames + a trace with topk + violations:
    // md contains "## Overview", "## Key Decision Points", "## Conformance",
    // "## Anomalies"; the Overview line contains the step count (3);
    // a decision-point row contains a feature name (not an index).
}

#[test]
fn html_export_contains_tables_and_svg() {
    // to_html on the report: contains "<h2>", "<table>", "<svg"
}

#[test]
fn anomaly_detection_flags_entropy_spikes() {
    // trace with one entropy value 3× the others → Anomalies section names that step
}
```

- [ ] **Step 2: Run tests to verify they fail** — `cargo test -p rl_dash explain::narrative explain::export` → FAIL.
- [ ] **Step 3: Implement** per spec §5.6: Overview (steps, duration = last `sim_time`, outcome from episode-end flags, phase step counts), Key Decision Points (top-5 steps by `|attribution|` × `|reward delta|` from consecutive frames, table with step / phase / action / top-3 drivers **by name** / one-line template rationale, e.g. `"reduced pitch while AoA {aoa:.2} exceeded {thr:.2}"` — templates keyed on the top feature name, stored in a small static map in narrative.rs), Conformance (violations table; if none, "no guideline violations in this episode"), Anomalies (steps with `entropy > 2 × mean` or `|action_i - mean_i| > 3σ`), vs-baseline line only when a heuristic eval exists (omit otherwise). `to_html`: hand-rolled converter for `#`-headings, pipe tables, `-` lists, paragraphs (no dep); embeds `svg_bars` for the first attribution set. Export buttons write via `std::fs::write` and show the written path in a status label.
- [ ] **Step 4: Full pass** — `cargo fmt --all`, `cargo clippy --workspace -- -D warnings`, `cargo test --workspace --no-fail-fast` → all green. Add a CHANGELOG entry under a new `## [Unreleased]` heading: one line for telemetry v2, stream v3, guidelines, explain engine, Explain tab, exports.
- [ ] **Step 5: Commit** — `feat: episode decision-audit narrative and markdown/html export`

---

## Execution Notes

- Tasks 2–7 must run in order (types flow downstream). Task 8 depends on 1+4; Tasks 9–11 depend on 2+6 and are independent of 7/8 until Task 10 wires the engine.
- Recommended training invocation for verifying with real data: `cargo run -p rl_agent --release -- --mode train --algo ppo --backend cpu --iterations 3 --rollout 128 --checkpoint-dir runs/<id>/ckpt` then `cargo run -p rl_dash --release`.
- Post-v1 (explicitly out of scope here, per spec §6 Phase 6): KernelSHAP, CART surrogate rules, PDF export, env re-simulation for pre-v3 runs.
