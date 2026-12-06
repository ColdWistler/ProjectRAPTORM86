# RL Decision Tracing — Review Remediation Plan (#36–#46)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax. **One task = one commit.** Every task starts with a failing test, ends with the verification gates below green, and does not touch a later task's files beyond what is listed.

**Goal:** Close GitHub issues #36–#46 on `feature/rl-decision-tracing` under **Option A (finish the feature)**: make stream v3 backward-compatible, write the obs sidecar, stop the trainer crashing, make attribution numerically correct and covered by CI, finish the Explain tab and export, and make the CHANGELOG honest.

**Architecture:** Telemetry v2 (`decision_trace` + `conformance`) stays in `metrics.jsonl`; the post-normalization observation vector goes to `obs.bin` / `episodes/ep_*.obs.f32` (stream v3, frame layout unchanged). Attribution math stays in `rl_agent` behind `#[cfg(feature = "explain")]`; `rl_dash` gains a path dependency on `rl_agent` with that feature and only renders results. `rl_dash` readers accept both `rl_agent.stream.v2` and `v3` because the 160-byte frame layout is identical.

**Tech stack:** Rust 2021, Burn 0.21, egui/eframe 0.35, `toml`/`serde` already present. No new external crates.

**Source of truth:**
- Spec: `docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md`
- Original plan: `docs/superpowers/plans/2026-12-04-rl-decision-tracing-plan.md`
- Review findings: GitHub issues #36–#46 (bodies are the acceptance criteria)
- SDD ledger / rulings: `.superpowers/sdd/2026-12-04-rl-decision-tracing-plan-plans/progress.md` (R1: restore `rl_agent` dep when the tab is wired)

**Branch:** `feature/rl-decision-tracing`. Do not push or open a PR unless the user asks.

---

## Global Constraints

- **No new external dependencies.** `rl_agent = { path = "../rl_agent", features = ["explain"] }` in `rl_dash/Cargo.toml` is the only dependency change (ruling R1).
- **Frame layout is frozen:** `FRAME_BYTES == 160`, 41 fields, offsets unchanged. Only the manifest schema string and obs sidecar are versioned.
- **Telemetry additions are additive:** `Option` + `#[serde(skip_serializing_if = "Option::is_none")]` / `#[serde(default)]`. A run with tracing and guidelines disabled must keep v1-shaped `metrics.jsonl` (no `decision_trace`, no `conformance`).
- **Raw vs normalized units:** `obs.bin` stores *normalized* observations. The Engine's public raw-unit APIs keep normalizing internally; the dashboard-facing APIs take normalized vectors because that is what is on disk.
- **Join by key, never index:** obs records are joined to frames on `(episode, step)`.
- **No silent no-ops:** if heavy attribution is unavailable (no obs sidecar / no checkpoint), the UI says why; if a counterfactual patch index is out of range, it errors.
- **Commit style:** Conventional Commits, one task per commit. Do **not** update `CHANGELOG.md` until Task 12 (#41).

### Verification gates (run after every task)

```bash
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo test -p rl_agent -q
cargo test -p rl_agent --features explain -q
cargo test -p rl_dash -q
```

If a task changes only docs, `cargo fmt --all --check` is enough.

### Task index (dependency order)

| # | Issue | Commit intent | Depends on |
|---|-------|---------------|------------|
| 1 | #36 | Readers accept stream v2 **and** v3 | — |
| 2 | #39 | Trace stride never divides by zero; trace runs before the update | 1 |
| 3 | #44 | `--no-trace` / `--trace-samples` / `--trace-top-k`; guidelines disable/error paths | 2 |
| 4 | #40 | Correct saliency target, real numeric tests, e2e trace test, CI builds `explain` | 3 |
| 5 | #37 + #45(M4) | Obs sidecar actually written; drain per frame; manifest names the real obs dim/stride | 4 |
| 6 | #42 | HTML export escapes correctly and closes tables | 5 |
| 7 | #43 | Narrative tests, bounded indices, deterministic rows, episode-keyed frames | 6 |
| 8 | #38a | Engine normalized-space APIs + explicit errors | 7 |
| 9 | #38b | `rl_dash` obs sidecar reader | 8 |
| 10 | #38c | Explain tab: run resolution, Quick Rationale, violations, export | 9 |
| 11 | #38d | Explain tab: background heatmap + counterfactual + dead-code cleanup | 10 |
| 12 | #45 | Remaining minors: spec/contract drift, rule catalog, docs | 11 |
| 13 | #41 | Honest CHANGELOG + spec/plan close-out + final whole-branch review | 12 |

---

## Task 1 — Stream v2/v3 reader compatibility (#36)

**Why:** the writer emits `rl_agent.stream.v3`, but `rl_dash/src/flight/wire.rs` and `godot/scripts/rl_frame_reader.gd` require the exact string `rl_agent.stream.v2`. The 160-byte layout did not change, so rejecting v3 blacks out every new run in the Flight tab and Godot panel.

**Files:**
- Modify: `rl_dash/src/flight/wire.rs` (const `EXPECTED_SCHEMA`, `validate_manifest`)
- Modify: `godot/scripts/rl_frame_reader.gd` (const `EXPECTED_SCHEMA`, `attach`)
- Create: `rl_agent/tests/stream_schema_contract.rs`

**Interfaces:**
- Produces: `rl_dash::flight::wire::SUPPORTED_SCHEMAS: &[&str]` (`["rl_agent.stream.v2", "rl_agent.stream.v3"]`)
- Keeps: `EXPECTED_SCHEMA` as a deprecated alias for the newest schema **only** if other code references it; otherwise replace all uses.

- [ ] **Step 1: Write the failing reader test** in `rl_dash/src/flight/wire.rs`'s existing `mod tests`:

```rust
#[test]
fn accepts_both_v2_and_v3_manifests() {
    let base = Manifest {
        schema: String::new(),
        frame_bytes: FRAME_BYTES,
        ring_slots: RING_SLOTS,
        field_offsets: FIELD_OFFSETS.to_vec(),
    };
    for schema in ["rl_agent.stream.v2", "rl_agent.stream.v3"] {
        let m = Manifest { schema: schema.into(), ..base.clone() };
        validate_manifest(&m).unwrap_or_else(|e| panic!("{schema} rejected: {e}"));
    }
    let unknown = Manifest { schema: "rl_agent.stream.v9".into(), ..base.clone() };
    let err = validate_manifest(&unknown).unwrap_err();
    assert!(err.contains("v9") && err.contains("v2") && err.contains("v3"), "{err}");
}
```

`Manifest` currently has no `Clone`; add `#[derive(Clone)]` if needed, or construct the struct twice. Do not add a `Default`.

- [ ] **Step 2: Run it and watch it fail:**

```bash
cargo test -p rl_dash --lib flight::wire::tests::accepts_both_v2_and_v3_manifests
```

- [ ] **Step 3: Implement.** In `wire.rs`:

```rust
/// Schemas this reader understands. The 160-byte frame layout is identical
/// in v2 and v3; v3 only adds the observation sidecar.
pub const SUPPORTED_SCHEMAS: &[&str] = &["rl_agent.stream.v2", "rl_agent.stream.v3"];

pub fn validate_manifest(m: &Manifest) -> Result<(), String> {
    if !SUPPORTED_SCHEMAS.contains(&m.schema.as_str()) {
        return Err(format!(
            "stream schema is {} but this viewer reads {}",
            m.schema,
            SUPPORTED_SCHEMAS.join(" or ")
        ));
    }
    // ...rest unchanged...
}
```

Update the module doc comment: it no longer says "cannot depend on rl_agent" as a hard rule for the schema; keep the mirrored table.

In `godot/scripts/rl_frame_reader.gd`:

```gdscript
## Schemas this reader understands. v3 adds only the observation sidecar;
## the 160-byte frame layout below is identical to v2.
const SUPPORTED_SCHEMAS := ["rl_agent.stream.v2", "rl_agent.stream.v3"]
```

Replace the exact-match check with:

```gdscript
if not SUPPORTED_SCHEMAS.has(schema):
    error = "layout %s, this viewer reads %s" % [schema, ", ".join(SUPPORTED_SCHEMAS)]
    return false
```

- [ ] **Step 4: Add the cross-crate drift guard.** Create `rl_agent/tests/stream_schema_contract.rs`:

```rust
//! Guards the one contract the Rust writer, the Rust reader, and the Godot
//! reader all duplicate: the stream schema string.
//!
//! `rl_dash` and the Godot script deliberately mirror the layout instead of
//! depending on `rl_agent` internally, so a source-level assertion is the only
//! way to catch a one-sided bump.

#[test]
fn every_reader_lists_the_writer_schema() {
    let writer = rl_agent::stream::STREAM_SCHEMA;
    assert_eq!(writer, "rl_agent.stream.v3");

    for (name, path) in [
        ("rl_dash", "../rl_dash/src/flight/wire.rs"),
        ("godot", "../godot/scripts/rl_frame_reader.gd"),
    ] {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("{name}: cannot read {path}: {e}"));
        assert!(
            text.contains(writer),
            "{name} ({path}) does not list the writer schema {writer}"
        );
        assert!(
            text.contains("rl_agent.stream.v2"),
            "{name} ({path}) must keep accepting v2 runs"
        );
    }
}
```

Cargo runs integration tests with the crate directory as cwd (`rl_agent/`), hence the `../` paths.

- [ ] **Step 5: Verify.**

```bash
cargo test -p rl_dash --lib flight::wire
cargo test -p rl_agent --test stream_schema_contract
cargo fmt --all --check
```

- [ ] **Step 6: Commit.**

```bash
git add rl_dash/src/flight/wire.rs godot/scripts/rl_frame_reader.gd rl_agent/tests/stream_schema_contract.rs
git commit -m "fix: accept stream v2 and v3 manifests in both readers (#36)"
```

---

## Task 2 — Trainer stride panic and trace ordering (#39)

**Why:** `stride = rollout_steps / sample_steps.max(1)` truncates to `0` for `--rollout 4`, then `step % stride` panics. Separately, `trace_iteration` runs after `agent.update`, so the trace explains the **post-update** policy at pre-update observations.

**Files:**
- Modify: `rl_agent/src/tracer.rs` (new `trace_sample_indices`)
- Modify: `rl_agent/src/trainer/run.rs` (sampling, ordering, telemetry gating)
- Modify: `rl_agent/src/trainer/tests.rs` (boundary + ordering tests)

**Interfaces:**
- Produces: `pub fn trace_sample_indices(rollout_steps: usize, sample_steps: usize) -> Vec<usize>` — exactly `min(sample_steps, rollout_steps)` indices in `0..rollout_steps`, ascending.
- Keeps: `trace_iteration` signature unchanged.

- [ ] **Step 1: Write the failing sampling test** in `rl_agent/src/tracer.rs` tests:

```rust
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
```

- [ ] **Step 2: Write the failing boundary test** in `rl_agent/src/trainer/tests.rs`:

```rust
#[test]
fn rollout_shorter_than_sample_steps_does_not_panic() {
    let device = crate::backend::cpu_device();
    let mut tcfg = tiny_tcfg();
    tcfg.iterations = 1;
    tcfg.rollout_steps = 4;
    tcfg.env_max_steps = 4;
    tcfg.decision_trace = TraceConfig {
        enabled: true,
        sample_steps: 5,
        top_k: 5,
    };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo { config: PpoConfig::default() };
    let mut env = AvionicsEnv::new(&config_path(), tcfg.env_dt, tcfg.env_max_steps).unwrap();
    run_with_env::<Cpu>(
        &tcfg,
        &crate::telemetry::TelemetryConfig::disabled(),
        &ncfg,
        &spec,
        &device,
        None,
        &mut env,
        None, None, None, None, None,
        None,
        &mut TrainObserver::disabled(),
    )
    .expect("a short rollout must not divide by zero");
}
```

If `TrainObserver` is not imported in `trainer/tests.rs`, use `&mut crate::trainer::TrainObserver::disabled()`.

- [ ] **Step 3: Write the failing ordering test.** Add a delegating spy to `trainer/tests.rs`. It wraps a real PPO and records when `update` and `explain_forward` are called:

```rust
use crate::algo::{Algorithm, ExplainOut, UpdateBatch, UpdateStats};
use crate::normalize::RunningNormalizer;
use std::sync::{Arc, Mutex};

struct SpyAlgo {
    inner: Box<dyn Algorithm<Cpu>>,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Algorithm<Cpu> for SpyAlgo {
    fn id(&self) -> &'static str { self.inner.id() }
    fn net_config(&self) -> &NetConfig { self.inner.net_config() }
    fn spec(&self) -> AlgoSpec { self.inner.spec() }
    fn td_params(&self) -> (f32, f32) { self.inner.td_params() }
    fn act(&mut self, obs: &[f32]) -> (Vec<f32>, f32) { self.inner.act(obs) }
    fn deterministic_action(&self, obs: &[f32]) -> Vec<f32> { self.inner.deterministic_action(obs) }
    fn value_single(&self, obs: &[f32]) -> f32 { self.inner.value_single(obs) }
    fn value_all(&self, obs: &[f32]) -> Vec<f32> { self.inner.value_all(obs) }
    fn update(&mut self, batch: &UpdateBatch) -> UpdateStats {
        self.log.lock().unwrap().push("update");
        self.inner.update(batch)
    }
    fn imitate(&mut self, o: &[f32], t: &[f32], e: usize, m: usize) -> Option<f32> {
        self.inner.imitate(o, t, e, m)
    }
    fn is_off_policy(&self) -> bool { self.inner.is_off_policy() }
    fn observe_transition(&mut self, t: &crate::buffer::Transition) { self.inner.observe_transition(t) }
    fn gradient_steps_per_env_step(&self) -> f32 { self.inner.gradient_steps_per_env_step() }
    fn set_normalizer(&mut self, n: RunningNormalizer) { self.inner.set_normalizer(n) }
    fn save_weights(&self, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.save_weights(dir)
    }
    fn load_weights(
        &mut self,
        dir: &Path,
        device: &<Cpu as burn::tensor::backend::Backend>::Device,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.load_weights(dir, device)
    }
    fn explain_forward(
        &mut self,
        obs: burn::tensor::Tensor<Cpu, 2>,
        action: burn::tensor::Tensor<Cpu, 2>,
    ) -> ExplainOut<Cpu> {
        self.log.lock().unwrap().push("trace");
        self.inner.explain_forward(obs, action)
    }
    fn explain_dim_scalar(
        &mut self,
        obs: burn::tensor::Tensor<Cpu, 2>,
        dim: usize,
    ) -> burn::tensor::Tensor<Cpu, 1> {
        self.inner.explain_dim_scalar(obs, dim)
    }
    fn device(&self) -> &<Cpu as burn::tensor::backend::Backend>::Device { self.inner.device() }
}

#[test]
fn decision_trace_runs_before_the_update() {
    let device = crate::backend::cpu_device();
    let mut tcfg = tiny_tcfg();
    tcfg.iterations = 1;
    tcfg.rollout_steps = 32;
    tcfg.env_max_steps = 32;
    tcfg.decision_trace = TraceConfig { enabled: true, sample_steps: 3, top_k: 3 };
    let ncfg = NetConfig {
        obs_dim: AVIONICS_OBS_DIM,
        hidden: 16,
        action_dim: ACTION_DIM,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo { config: PpoConfig::default() };
    let inner = crate::algo::make_algorithm(&spec, &ncfg, 7, &device);
    let log = Arc::new(Mutex::new(Vec::new()));
    let spy: Box<dyn Algorithm<Cpu>> = Box::new(SpyAlgo { inner, log: log.clone() });

    let root = scratch("order");
    let tele = crate::telemetry::TelemetryConfig {
        run_root: root.to_str().unwrap().to_string(),
        name: Some("order".into()),
    };
    let mut env = AvionicsEnv::new(&config_path(), tcfg.env_dt, tcfg.env_max_steps).unwrap();
    run_with_env::<Cpu>(
        &tcfg, &tele, &ncfg, &spec, &device, Some(spy), &mut env,
        None, None, None, None, None, None,
        &mut TrainObserver::disabled(),
    )
    .expect("spy run should succeed");

    let events = log.lock().unwrap();
    let trace = events.iter().position(|e| *e == "trace").expect("trace called");
    let update = events.iter().position(|e| *e == "update").expect("update called");
    assert!(trace < update, "trace must run before update, got {events:?}");
    let _ = std::fs::remove_dir_all(&root);
}
```

- [ ] **Step 4: Run the tests; confirm the boundary/ordering tests fail for the expected reasons.**

```bash
cargo test -p rl_agent --lib trainer::tests::rollout_shorter_than_sample_steps_does_not_panic
cargo test -p rl_agent --lib trainer::tests::decision_trace_runs_before_the_update
```

- [ ] **Step 5: Implement sampling.** In `tracer.rs`:

```rust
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
```

- [ ] **Step 6: Implement ordering + gating in `run.rs`.**
  1. Make `needs_frame = streaming || telemetry_on;` (guidelines/trace only feed telemetry; this is #45/M9).
  2. Gate guideline evaluation with `if telemetry_on { if let Some(ref g) = guidelines { ... } }`.
  3. Replace the `stride`/`step % stride` block with a precomputed cursor. Before the `for step in 0..rollout_steps` loop:

```rust
let sample_indices = if telemetry_on && tcfg.decision_trace.enabled {
    crate::tracer::trace_sample_indices(
        tcfg.rollout_steps,
        tcfg.decision_trace.sample_steps,
    )
} else {
    Vec::new()
};
let mut next_sample = 0usize;
```

  Inside the frame block replace the old sampling with:

```rust
if tcfg.decision_trace.enabled
    && next_sample < sample_indices.len()
    && step == sample_indices[next_sample]
{
    trace_samples.push(Sample {
        step: step as u32,
        obs_raw: obs_f32.clone(),
        action: action.clone(),
    });
    next_sample += 1;
}
```

  4. Move the `decision_trace` computation out of the `if let Some(w) = tele.as_mut()` block and put it **immediately after** `let final_obs = final_obs.expect(...)`, before section 2:

```rust
// The trace describes the policy that acted, so it must run before
// `agent.update` mutates the weights.
let decision_trace = if tele.is_some()
    && tcfg.decision_trace.enabled
    && !trace_samples.is_empty()
{
    Some(trace_iteration(
        agent.as_mut(),
        &frozen,
        &trace_samples,
        tcfg.decision_trace.top_k,
    ))
} else {
    None
};
```

  Delete the old computation inside the telemetry block; `IterationRecord { decision_trace, ... }` uses the outer variable. Do not move the conformance summary (it is cheap and independent of policy weights), but keep it inside the telemetry block.

- [ ] **Step 7: Verify.**

```bash
cargo test -p rl_agent --lib trainer::tests
cargo test -p rl_agent --lib tracer::tests
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
```

- [ ] **Step 8: Commit.**

```bash
git add rl_agent/src/tracer.rs rl_agent/src/trainer/run.rs rl_agent/src/trainer/tests.rs
git commit -m "fix: clamp trace sampling and compute the trace before the update (#39)"
```

---

## Task 3 — Pinned CLI flags and honest guidelines disable/error paths (#44)

**Why:** `--no-trace`, `--trace-samples`, `--trace-top-k` were pinned but never implemented. `--guidelines ""` is documented as the disable switch but raises an opaque `No such file or directory`; a typo'd path does the same.

**Files:**
- Modify: `rl_agent/src/main.rs` (`USAGE`, `KNOWN_FLAGS`, `parse_args`, `build_trainer_config`, guidelines loading)
- Modify: `rl_agent/src/guidelines.rs` (`load_guidelines` read error)
- Modify: `rl_agent/guidelines/default.toml` (comment)
- Tests: inline in `main.rs` and `guidelines.rs`

**Interfaces:**
- Produces (private): `fn parse_args_from<I: IntoIterator<Item = String>>(args: I) -> HashMap<String, String>`
- CLI: `--no-trace` (valueless), `--trace-samples N`, `--trace-top-k K`, `--guidelines ""` (disabled).

- [ ] **Step 1: Write failing tests** in `rl_agent/src/main.rs` at the end:

```rust
#[cfg(test)]
mod cli_tests {
    use super::*;
    use std::collections::HashMap;

    fn args(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn no_trace_is_valueless_and_trace_numbers_parse() {
        let parsed = parse_args_from(
            ["--no-trace", "--trace-samples", "2", "--trace-top-k", "3", "--rollout", "8"]
                .into_iter()
                .map(String::from),
        );
        assert_eq!(parsed.get("no-trace").map(String::as_str), Some("on"));
        assert_eq!(parsed.get("rollout").map(String::as_str), Some("8"));

        let cfg = build_trainer_config(&args(&[
            ("no-trace", "on"),
            ("trace-samples", "2"),
            ("trace-top-k", "3"),
        ]))
        .unwrap();
        assert!(!cfg.decision_trace.enabled);
        assert_eq!(cfg.decision_trace.sample_steps, 2);
        assert_eq!(cfg.decision_trace.top_k, 3);
    }

    #[test]
    fn usage_names_the_written_stream_schema() {
        assert!(USAGE.contains("rl_agent.stream.v3"), "USAGE must name v3");
        assert!(USAGE.contains("--no-trace"));
        assert!(USAGE.contains("--trace-samples"));
        assert!(USAGE.contains("--trace-top-k"));
    }
}
```

In `rl_agent/src/guidelines.rs` tests:

```rust
#[test]
fn missing_guidelines_error_names_the_path() {
    let missing = std::path::Path::new("/definitely/not/here/rules.toml");
    let err = load_guidelines(missing).unwrap_err().to_string();
    assert!(err.contains("/definitely/not/here/rules.toml"), "got: {err}");
}
```

- [ ] **Step 2: Run them; watch them fail to compile / assert.**

```bash
cargo test -p rl_agent --bin rl_agent --lib cli_tests
cargo test -p rl_agent --lib guidelines::tests::missing_guidelines_error_names_the_path
```

- [ ] **Step 3: Implement argument parsing.** Rename the body of `parse_args` into `parse_args_from` and keep `parse_args` as a thin wrapper:

```rust
fn parse_args() -> HashMap<String, String> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I: IntoIterator<Item = String>>(args: I) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if arg == "--help" || arg == "-h" {
            print!("{USAGE}");
            std::process::exit(0);
        }
        match arg.strip_prefix("--") {
            Some(key) => {
                if !KNOWN_FLAGS.contains(&key) {
                    eprintln!("rl_agent: unknown flag --{key}");
                    std::process::exit(2);
                }
                if key == "no-trace" {
                    out.insert(key.to_string(), "on".to_string());
                    continue;
                }
                match it.next() {
                    Some(value) => { out.insert(key.to_string(), value); }
                    None => {
                        eprintln!("rl_agent: missing value for --{key}");
                        std::process::exit(2);
                    }
                }
            }
            None => {
                eprintln!("rl_agent: unexpected argument `{arg}` (see --help)");
                std::process::exit(2);
            }
        }
    }
    out
}
```

Add `no-trace`, `trace-samples`, `trace-top-k` to `KNOWN_FLAGS`.

- [ ] **Step 4: Implement config overrides** at the end of `build_trainer_config`:

```rust
if args.contains_key("no-trace") {
    cfg.decision_trace.enabled = false;
}
if let Some(v) = args.get("trace-samples") {
    let n: usize = v.parse().map_err(|_| format!("--trace-samples expects an integer, got `{v}`"))?;
    if n == 0 {
        return Err("--trace-samples must be >= 1".into());
    }
    cfg.decision_trace.sample_steps = n;
}
if let Some(v) = args.get("trace-top-k") {
    let k: usize = v.parse().map_err(|_| format!("--trace-top-k expects an integer, got `{v}`"))?;
    if k == 0 {
        return Err("--trace-top-k must be >= 1".into());
    }
    cfg.decision_trace.top_k = k;
}
```

- [ ] **Step 5: Implement `--guidelines ""` and path-wrapped errors.** In `main.rs`'s `"train"` arm replace the guideline block with:

```rust
let guidelines = match args.get("guidelines").map(String::as_str) {
    Some("") => None,
    Some(path) => Some(load_guidelines(std::path::Path::new(path))?),
    None => {
        let default_path = std::path::Path::new("guidelines/default.toml");
        if default_path.exists() {
            Some(load_guidelines(default_path)?)
        } else {
            None
        }
    }
};
```

In `guidelines.rs`:

```rust
let content = std::fs::read_to_string(path)
    .map_err(|e| format!("guidelines {}: {e}", path.display()))?;
```

Fix `guidelines/default.toml`'s second comment line to:

```toml
# Disable with `--guidelines ""`.
```

- [ ] **Step 6: Update `USAGE`.** Add under `TELEMETRY (train mode)`:

```
  --no-trace            disable per-iteration decision tracing     (default tracing on)
  --trace-samples N     rollout steps sampled per iteration        (default 5)
  --trace-top-k K       salient features kept per sample           (default 5)
```

Change the artifact line `stream.json ... schema rl_agent.stream.v2` to `v3`. Also mention `obs.bin` / `obs_head.bin` there.

- [ ] **Step 7: Verify.**

```bash
cargo test -p rl_agent --bin rl_agent cli_tests
cargo test -p rl_agent --lib guidelines
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
```

- [ ] **Step 8: Commit.**

```bash
git add rl_agent/src/main.rs rl_agent/src/guidelines.rs rl_agent/guidelines/default.toml
git commit -m "fix: implement trace CLI flags and honest guidelines disable/error paths (#44)"
```

---

## Task 4 — Attribution correctness, end-to-end trace test, CI explain coverage (#40)

**Why:** `Engine::saliency` hardcodes a zero action, so it attributes `log π(0|s)`; the two numeric tests were reduced to `is_finite()`; the CLI trace test never drives the CLI; CI never compiles `--features explain`.

**Design decision (important):** the review's literal suggestion — pass `action_stats[..4]` (the Gaussian mean) into `explain_forward` — is **degenerate for PPO/A2C**. Their scalar is `log π(a|s)`; at `a = μ(s)` the gradient w.r.t. the observation is exactly zero because `log_std` is state-independent. Therefore saliency targets the per-action-dim policy mean via `explain_dim_scalar(obs, dim)` — the same target spec §5.4 pins for PPO/A2C and the same target the IG heatmap uses. This also removes the "three different targets under the name saliency" problem.

**Files:**
- Modify: `rl_agent/src/explain.rs` (`saliency` + tests)
- Rewrite: `rl_agent/tests/trace_cli.rs`
- Modify: `.github/workflows/ci.yml`

**Interfaces:**
- Changes: `Engine::saliency(&mut self, obs_raw: &[f32], dim: usize) -> Vec<f32>` (new `dim` parameter).
- New test-only helper: `fn dim_value(agent: &mut dyn Algorithm<Cpu>, normalizer: &RunningNormalizer, obs_raw: &[f32], dim: usize) -> f32`.

- [ ] **Step 1: Replace the gutted engine tests.** In `rl_agent/src/explain.rs`'s `mod tests`, replace `saliency_matches_finite_difference_on_one_channel` and `integrated_gradients_satisfies_completeness` with:

```rust
fn dim_value(
    agent: &mut dyn crate::algo::Algorithm<Cpu>,
    normalizer: &crate::normalize::RunningNormalizer,
    obs_raw: &[f32],
    dim: usize,
) -> f32 {
    let n = normalizer.normalize_f32(obs_raw);
    let device = crate::backend::cpu_device();
    let t = Tensor::<Cpu, 1>::from_floats(n.as_slice(), &device)
        .reshape([1, n.len()]);
    agent.explain_dim_scalar(t, dim).into_scalar()
}

#[test]
fn saliency_matches_finite_difference_on_one_channel() {
    let device = crate::backend::cpu_device();
    let net_cfg = NetConfig {
        obs_dim: 19,
        hidden: 8,
        action_dim: 4,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo { config: PpoConfig::default() };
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
    let analytic = engine.saliency(&obs, dim);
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
fn integrated_gradients_satisfies_completeness() {
    let device = crate::backend::cpu_device();
    let net_cfg = NetConfig {
        obs_dim: 19,
        hidden: 8,
        action_dim: 4,
        log_std_init: -0.5,
    };
    let spec = AlgoSpec::Ppo { config: PpoConfig::default() };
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
    let attr = engine.integrated_gradients(&obs, dim, 64, &baseline);
    let sum: f32 = attr.iter().sum();
    let f_obs = dim_value(engine.agent.as_mut(), &normalizer, &obs, dim);
    let f_base = dim_value(engine.agent.as_mut(), &normalizer, &baseline, dim);
    let delta = f_obs - f_base;
    assert!(
        (sum - delta).abs() <= 1e-2 * (1.0 + delta.abs()),
        "IG sum {sum} vs F(obs)-F(base) {delta}"
    );
}
```

Stronger counterfactual test:

```rust
#[test]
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
    let baseline = engine.counterfactual(&obs, &[]);
    let patched = engine.counterfactual(
        &obs,
        &[(crate::contracts::OBS_BARO_ALTITUDE, 1000.0)],
    );
    assert_eq!(patched.len(), 4);
    assert!(patched.iter().all(|v| v.is_finite()));
    let l1: f32 = baseline.iter().zip(&patched).map(|(a, b)| (a - b).abs()).sum();
    assert!(l1 > 1e-6, "a 1000 m patch must move the policy mean");
}
```

- [ ] **Step 2: Run the engine tests; confirm saliency fails to compile (old signature) and the numeric tests would fail.**

```bash
cargo test -p rl_agent --features explain --lib explain::tests
```

- [ ] **Step 3: Implement `saliency`.**

```rust
/// grad×input of action dimension `dim`'s policy mean, w.r.t. the normalized
/// observation. For PPO/A2C/SAC/TD3 the target is `μ_dim(obs)`; for D3QN it is
/// `Q(s, argmax Q)`. Passing a fixed action into `explain_forward` is not used
/// because `log π(μ|s)` is constant in the observation for a Gaussian policy.
pub fn saliency(&mut self, obs_raw: &[f32], dim: usize) -> Vec<f32> {
    assert!(
        dim < self.agent.net_config().action_dim,
        "saliency dim {dim} out of range for action_dim {}",
        self.agent.net_config().action_dim
    );
    let normalized = self.normalizer.normalize_f32(obs_raw);
    let obs_dim = normalized.len();
    let obs_t = Tensor::<B, 1>::from_floats(normalized.as_slice(), self.agent.device())
        .reshape([1, obs_dim])
        .require_grad();
    let scalar = self.agent.explain_dim_scalar(obs_t.clone(), dim);
    let grads = scalar.backward();
    let g = obs_t.grad(&grads).expect("grad must exist");
    let grad_vec: Vec<f32> = g.into_data().to_vec::<f32>().expect("grad f32");
    grad_vec
        .into_iter()
        .zip(normalized)
        .map(|(grad, inp)| grad * inp)
        .collect()
}
```

- [ ] **Step 4: Rewrite `rl_agent/tests/trace_cli.rs`** as a real CLI test. Keep the imports minimal; define helpers:

```rust
//! End-to-end: a CLI training run writes telemetry v2 trace/conformance keys,
//! and `--no-trace` writes a v1-shaped record.

use std::process::Command;

fn bin() -> &'static str { env!("CARGO_BIN_EXE_rl_agent") }

fn config_path() -> String {
    if std::path::Path::new("aircraft.toml").exists() {
        "aircraft.toml".into()
    } else {
        "../aircraft.toml".into()
    }
}

fn run_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("raptor-trace-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn find_run_dir(root: &std::path::Path) -> std::path::PathBuf {
    for entry in std::fs::read_dir(root).expect("run root") {
        let path = entry.expect("entry").path();
        if path.is_dir() && path.join("metrics.jsonl").exists() {
            return path;
        }
    }
    panic!("no run dir under {}", root.display());
}

#[test]
fn training_run_emits_trace_and_conformance() {
    let root = run_dir("on");
    let guidelines = root.join("guidelines.toml");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        &guidelines,
        r#"
[[rule]]
id = "always-fire"
severity = "warning"
description = "Always fire for testing"
all = [{ metric = "airspeed", op = "greater", value = 0.0 }]
"#,
    )
    .unwrap();

    let out = Command::new(bin())
        .args([
            "--mode", "train", "--algo", "ppo", "--backend", "cpu",
            "--iterations", "1", "--rollout", "32", "--env-max-steps", "32",
            "--seed", "42", "--telemetry", "on", "--stream", "off",
            "--trace-samples", "3", "--trace-top-k", "3",
            "--run-dir",
        ])
        .arg(&root)
        .arg("--checkpoint")
        .arg(root.join("ckpt"))
        .arg("--guidelines")
        .arg(&guidelines)
        .arg("--config")
        .arg(config_path())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    let dir = find_run_dir(&root);
    let text = std::fs::read_to_string(dir.join("metrics.jsonl")).unwrap();
    let line: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("record")).unwrap();

    let trace = line.get("decision_trace").expect("decision_trace present");
    assert!(trace["sample_steps"].as_array().map(Vec::len).unwrap_or(0) <= 3);
    assert_eq!(trace["sample_steps"].as_array().map(Vec::len), trace["topk_features"].as_array().map(Vec::len));
    assert!(line.get("conformance").is_some(), "conformance present");
    let violations = line["conformance"]["violations_per_rule"].as_array().expect("per-rule");
    assert!(violations.iter().any(|v| v[0] == "always-fire"), "{violations:?}");

    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(
        manifest["feature_names"].as_array().map(Vec::len),
        Some(rl_agent::AVIONICS_OBS_DIM),
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn no_trace_run_omits_the_v2_keys() {
    let root = run_dir("off");
    std::fs::create_dir_all(&root).unwrap();

    let out = Command::new(bin())
        .args([
            "--mode", "train", "--algo", "ppo", "--backend", "cpu",
            "--iterations", "1", "--rollout", "32", "--env-max-steps", "32",
            "--seed", "42", "--telemetry", "on", "--stream", "off",
            "--no-trace", "--guidelines", "",
            "--run-dir",
        ])
        .arg(&root)
        .arg("--checkpoint")
        .arg(root.join("ckpt"))
        .arg("--config")
        .arg(config_path())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    let dir = find_run_dir(&root);
    let text = std::fs::read_to_string(dir.join("metrics.jsonl")).unwrap();
    let line: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("record")).unwrap();
    assert!(line.get("decision_trace").is_none(), "{line}");
    assert!(line.get("conformance").is_none(), "{line}");

    let _ = std::fs::remove_dir_all(&root);
}
```

- [ ] **Step 5: Run the new tests; confirm they exercise the binary.**

```bash
cargo test -p rl_agent --test trace_cli -q
```

- [ ] **Step 6: Add the CI explain jobs** to `.github/workflows/ci.yml`, after the existing `rl_agent` clippy/test steps:

```yaml
      - name: Clippy rl_agent explain
        run: cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
      - name: Test rl_agent explain
        run: cargo test -p rl_agent --features explain -q
```

- [ ] **Step 7: Verify all non-dashboard gates.**

```bash
cargo test -p rl_agent --features explain -q
cargo test -p rl_agent -q
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo fmt --all --check
```

- [ ] **Step 8: Commit.**

```bash
git add rl_agent/src/explain.rs rl_agent/tests/trace_cli.rs .github/workflows/ci.yml
git commit -m "test: prove attribution correctness and trace output end to end (#40)"
```

---

## Task 5 — Write the obs sidecar and publish the real obs dim/stride (#37, #45/M4)

**Why:** `TrainObserver::bind` discards `obs_sink`, so `obs.bin` is a 9.25 MiB zero ring and G2 is unmet. The writer only drains obs on timeout/shutdown, so once the trainer pushes, the channel would be systematically full. The manifest hardcodes `obs_dim = 35` even for 19-channel avionics runs and names the stride `obs_record_bytes` while spec §5.2 says `obs_bytes_per_frame`.

**Files:**
- Modify: `rl_agent/src/stream.rs` (`StreamManifest`, `manifest_with_dim`, `FrameStream::start_with_dim`, `writer_loop`, `drain_obs_channel`, tests)
- Modify: `rl_agent/src/trainer/observer.rs` (`obs` field, `bind(run_dir, obs_dim)`)
- Modify: `rl_agent/src/trainer/run.rs` (bind call + push normalized obs)
- Modify: `rl_agent/src/trainer/tests.rs` (obs sidecar integration test)
- Modify: `docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md` (§5.2 key name)

**Interfaces:**
- `TrainObserver.obs: crate::stream::ObsSink`
- `TrainObserver::bind(&mut self, run_dir: &Path, obs_dim: usize)`
- `FrameStream::start_with_dim(run_dir: &Path, obs_dim: usize) -> Option<(FrameSink, ObsSink, Self)>`; `start` delegates with `MISSION_OBS_DIM`.
- `StreamManifest.obs_bytes_per_frame: usize` (deserialize alias `obs_record_bytes`).

- [ ] **Step 1: Write the failing sidecar test** in `rl_agent/src/trainer/tests.rs`:

```rust
#[test]
fn observer_writes_the_normalized_obs_sidecar_for_every_frame() {
    let mut obs = TrainObserver::pending(true, false);
    let run_dir = trained_with_observer(&mut obs, tiny_tcfg());
    let (_, _, _) = obs.stream.as_ref().unwrap().counters();
    // Drop so the writer flushes the tail and the obs episode files.
    drop(obs);

    let obs_path = run_dir.join(crate::stream::OBS_FILE);
    let head_path = run_dir.join(crate::stream::OBS_HEAD_FILE);
    let bytes = std::fs::read(&obs_path).expect("obs.bin");
    assert_eq!(
        bytes.len(),
        crate::stream::RING_SLOTS * crate::stream::OBS_BYTES,
        "the obs ring must be the manifest's fixed size"
    );
    let head = crate::flight::wire::read_head(&head_path).expect("obs head published");
    assert!(head > 0, "the writer never published obs records");

    let manifest: crate::stream::StreamManifest = serde_json::from_str(
        &std::fs::read_to_string(run_dir.join(crate::stream::STREAM_MANIFEST)).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest.obs_dim, AVIONICS_OBS_DIM);
    assert_eq!(manifest.obs_bytes_per_frame, crate::stream::OBS_BYTES);

    let episodes = run_dir.join(crate::stream::EPISODES_DIR);
    let mut obs_eps: Vec<_> = std::fs::read_dir(&episodes)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("f32"))
        .filter(|p| p.file_name().unwrap().to_string_lossy().contains(".obs."))
        .collect();
    obs_eps.sort();
    assert!(!obs_eps.is_empty(), "no per-episode obs file was written");
}
```

`crate::flight` is the dashboard's module, not rl_agent's — do **not** use it. For the head, read the first 8 bytes directly:

```rust
let head = u64::from_le_bytes(
    std::fs::read(&head_path).unwrap()[..8].try_into().unwrap(),
);
```

- [ ] **Step 2: Rewrite the stream join test** in `rl_agent/src/stream.rs` tests. Replace `obs_sidecar_rings_wraps_and_joins_by_key` with one that drops a record and joins by key:

```rust
#[test]
fn obs_sidecar_joins_by_episode_and_step_when_records_are_dropped() {
    let dir = tmp_dir("obs_join");
    let (frame_sink, obs_sink, stream) = FrameStream::start_with_dim(&dir, 19).unwrap();

    for ep in 0..2u32 {
        for step in 0..4u32 {
            frame_sink.push(Frame {
                episode: ep,
                step,
                ..Default::default()
            });
            // Deliberately skip (ep 1, step 2) to simulate a lossy channel.
            if !(ep == 1 && step == 2) {
                let mut values = [0.0f32; crate::contracts::MISSION_OBS_DIM];
                let v = ep as f32 * 10.0 + step as f32;
                values[..19].fill(v);
                obs_sink.push(ObsRecord { episode: ep, step, values });
            }
        }
    }
    drop(frame_sink);
    drop(obs_sink);
    drop(stream);

    let bytes = std::fs::read(dir.join(OBS_FILE)).unwrap();
    let head = u64::from_le_bytes(
        std::fs::read(dir.join(OBS_HEAD_FILE)).unwrap()[..8].try_into().unwrap(),
    );
    let n = head as usize;
    assert_eq!(n, 7, "one record was dropped");
    let mut joined = std::collections::BTreeMap::new();
    for i in 0..n {
        let off = (i % RING_SLOTS) * OBS_BYTES;
        let rec: ObsRecord =
            unsafe { std::ptr::read_unaligned(bytes[off..off + OBS_BYTES].as_ptr() as *const _) };
        joined.insert((rec.episode, rec.step), rec.values[0]);
    }
    for ep in 0..2u32 {
        for step in 0..4u32 {
            let expected = ep as f32 * 10.0 + step as f32;
            match joined.get(&(ep, step)) {
                Some(v) => assert_eq!(*v, expected, "wrong record at ({ep},{step})"),
                None => assert_eq!((ep, step), (1, 2), "only the dropped key may be missing"),
            }
        }
    }
}
```

If the unsafe read is undesirable, add `ObsRecord::decode(&[u8]) -> Option<Self>` (mirroring `Frame::decode`) and use it. Prefer adding the safe decoder:

```rust
impl ObsRecord {
    /// Decode one record from an [`OBS_BYTES`]-length slice.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != OBS_BYTES {
            return None;
        }
        Some(unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const ObsRecord) })
    }
}
```

- [ ] **Step 3: Run the tests; confirm they fail.**

```bash
cargo test -p rl_agent --lib trainer::tests::observer_writes_the_normalized_obs_sidecar_for_every_frame
cargo test -p rl_agent --lib stream::tests::obs_sidecar_joins_by_episode_and_step_when_records_are_dropped
```

- [ ] **Step 4: Implement the manifest.**

```rust
pub fn manifest_with_dim(obs_dim: usize) -> StreamManifest {
    StreamManifest {
        schema: STREAM_SCHEMA.to_string(),
        frame_bytes: FRAME_BYTES,
        ring_slots: RING_SLOTS,
        field_offsets: FRAME_FIELD_OFFSETS.to_vec(),
        obs_dim,
        obs_bytes_per_frame: OBS_BYTES,
        obs_ring_slots: RING_SLOTS,
    }
}

/// Backwards-compatible default used by tests/tools that do not know the run's
/// observation width.
pub fn manifest() -> StreamManifest {
    manifest_with_dim(crate::contracts::MISSION_OBS_DIM)
}
```

Rename the struct field:

```rust
    /// Bytes per observation record (for v3+).
    #[serde(alias = "obs_record_bytes")]
    pub obs_bytes_per_frame: usize,
```

Update every construction/read of the old field (search `obs_record_bytes`).

`FrameStream::start` becomes:

```rust
pub fn start(run_dir: &Path) -> Option<(FrameSink, ObsSink, Self)> {
    Self::start_with_dim(run_dir, crate::contracts::MISSION_OBS_DIM)
}

pub fn start_with_dim(
    run_dir: &Path,
    obs_dim: usize,
) -> Option<(FrameSink, ObsSink, Self)> {
    // ...same body, but serialize `manifest_with_dim(obs_dim)`...
}
```

- [ ] **Step 5: Implement the observer.**

```rust
pub struct TrainObserver {
    pub frames: crate::stream::FrameSink,
    /// Post-normalization observations for the v3 sidecar.
    pub obs: crate::stream::ObsSink,
    pub control: crate::stream::ControlChannel,
    pub stream: Option<crate::stream::FrameStream>,
    wants_frames: bool,
    wants_control: bool,
}

pub fn disabled() -> Self {
    Self {
        frames: crate::stream::FrameSink::disabled(),
        obs: crate::stream::ObsSink::disabled(),
        control: crate::stream::ControlChannel::disabled(),
        stream: None,
        wants_frames: false,
        wants_control: false,
    }
}

pub fn bind(&mut self, run_dir: &Path, obs_dim: usize) -> std::io::Result<()> {
    // ...same guards...
    if self.wants_frames {
        if let Some((sink, obs_sink, stream)) =
            crate::stream::FrameStream::start_with_dim(run_dir, obs_dim)
        {
            self.frames = sink;
            self.obs = obs_sink;
            self.stream = Some(stream);
        }
    }
    // ...
}
```

- [ ] **Step 6: Push normalized obs in `run.rs`.** Change the bind call to `obs.bind(w.run_dir(), ncfg.obs_dim)?;`. In the step block, replace `if streaming { obs.frames.push(frame); }` with:

```rust
if streaming {
    obs.frames.push(frame);
    let mut values = [0.0f32; crate::contracts::MISSION_OBS_DIM];
    let n = norm.len().min(values.len());
    values[..n].copy_from_slice(&norm[..n]);
    obs.obs.push(crate::stream::ObsRecord {
        episode: episode_id,
        step: step as u32,
        values,
    });
}
```

`norm` is the already-computed `frozen.normalize_f32(&obs_f32)` — exactly what the policy consumed. Do not re-normalize.

- [ ] **Step 7: Drain obs per frame with independent episode state.** In `writer_loop`:
  - Add `let mut current_obs_episode: u32 = u32::MAX;`.
  - After `ring.push(&frame)?;`, call:

```rust
drain_obs_channel(
    &obs_rx,
    &mut current_obs,
    &mut current_obs_episode,
    episodes_dir,
    stats,
    &mut obs_ring,
)?;
```

  - Pass `&mut current_obs_episode` in the timeout branch too.
  - At shutdown, flush the obs episode with `current_obs_episode`, not the frame `current_episode`.
  - `drain_obs_channel` already takes the episode argument; no signature change.
  - Remove the `continue` ordering hazard: the timeout branch should drain and `continue`, as it does today.

- [ ] **Step 8: Update spec §5.2** to name the key `obs_bytes_per_frame` (keep a note that pre-remediation runs may contain the legacy `obs_record_bytes`).

- [ ] **Step 9: Verify.**

```bash
cargo test -p rl_agent --lib stream::tests -q
cargo test -p rl_agent --lib trainer::tests -q
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
```

- [ ] **Step 10: Commit.**

```bash
git add rl_agent/src/stream.rs rl_agent/src/trainer/observer.rs rl_agent/src/trainer/run.rs rl_agent/src/trainer/tests.rs docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md
git commit -m "feat: write the normalized obs sidecar and publish its real dim/stride (#37)"
```

---

## Task 6 — Export HTML correctness (#42)

**Why:** `markdown_inline` inserts `<strong>`/`<em>`/`<code>` and then HTML-escapes the whole string, so every emphasis renders as literal tags. Pairing is broken (`**a**` → `<strong>a<strong>`), table state leaks, separators are detected by `contains("---")`, empty cells vanish, and `svg_bars` discards negative values and mismatched lengths.

**Files:**
- Modify: `rl_dash/src/explain/export.rs`
- Tests: existing `mod tests` in the same file

**Interfaces:** keep `to_html(md, title)`, `svg_bars(values, labels)`.

- [ ] **Step 1: Add failing tests** to `rl_dash/src/explain/export.rs`:

```rust
#[test]
fn inline_markup_is_emitted_as_tags_not_escaped_text() {
    let html = markdown_to_html("- **Steps**: 12 and `code` and __em__");
    assert!(html.contains("<strong>Steps</strong>"), "{html}");
    assert!(html.contains("<code>code</code>"), "{html}");
    assert!(html.contains("<em>em</em>"), "{html}");
    assert!(!html.contains("&lt;strong&gt;"), "{html}");
}

#[test]
fn unmatched_inline_marker_is_literal_text() {
    let html = markdown_to_html("a **b");
    assert!(html.contains("a **b"), "{html}");
    assert!(!html.contains("<strong>"), "{html}");
}

#[test]
fn blank_line_closes_a_table() {
    let html = markdown_to_html("| A | B |\n|---|---|\n| 1 | 2 |\n\nafter");
    let table_end = html.find("</table>").expect("table closed");
    let para = html.find("<p>after</p>").expect("paragraph after table");
    assert!(table_end < para, "{html}");
    assert!(!html[..table_end].contains("<p>"), "paragraph leaked into table: {html}");
}

#[test]
fn separator_row_is_only_dashes_and_colons() {
    let html = markdown_to_html("| A | B |\n|---|---|\n| x---y | 2 |");
    assert!(html.contains("<td>x---y</td>"), "{html}");
}

#[test]
fn empty_cells_keep_their_column_slot() {
    let html = markdown_to_html("| A | B | C |\n|---|---|---|\n| 1 |  | 3 |");
    assert!(html.contains("<td>1</td>"), "{html}");
    assert!(html.contains("<td></td>"), "{html}");
    assert!(html.contains("<td>3</td>"), "{html}");
}

#[test]
fn svg_bars_handles_negative_values_and_mismatched_lengths() {
    let svg = svg_bars(&[1.0, -1.0], &["up".to_string(), "down".to_string()]);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("<rect"), "{svg}");
    assert!(svg.contains("steelblue"));
    assert!(svg.contains("tomato"), "negative bar needs a distinct fill: {svg}");

    let svg = svg_bars(&[1.0, 2.0, 3.0], &["a".to_string()]);
    assert!(svg.contains("a"));
    assert!(svg.contains("f1"), "missing label should be synthesized: {svg}");
}
```

- [ ] **Step 2: Run; confirm failure.**

```bash
cargo test -p rl_dash --lib explain::export::tests
```

- [ ] **Step 3: Implement `markdown_inline` escape-first and pairing-aware.**

```rust
fn markdown_inline(text: &str) -> String {
    // Split on each delimiter and alternate open/close. A trailing unmatched
    // marker is emitted literally. Each text segment is escaped exactly once.
    fn pair(text: &str, delim: &str, open: &str, close: &str, out: &mut String) {
        let parts: Vec<&str> = text.split(delim).collect();
        if parts.len() == 1 {
            out.push_str(&html_escape(text));
            return;
        }
        for (i, part) in parts.iter().enumerate() {
            if i == 0 {
                out.push_str(&html_escape(part));
            } else if i % 2 == 1 {
                out.push_str(open);
                out.push_str(&html_escape(part));
            } else {
                out.push_str(close);
                out.push_str(&html_escape(part));
            }
        }
        if (parts.len() - 1) % 2 == 1 {
            // Odd number of delimiters: the last opener has no closer.
            out.push_str(&html_escape(delim));
        }
    }

    // Nest by processing code first, then bold, then italic. This is a
    // deliberately tiny subset, not a general markdown parser.
    let mut out = String::new();
    pair(text, "**", "<strong>", "</strong>", &mut out);
    let mut em = String::new();
    pair(&out, "__", "<em>", "</em>", &mut em);
    let mut code = String::new();
    pair(&em, "`", "<code>", "</code>", &mut code);
    code
}
```

**Caveat:** the recursive `pair` above re-escapes already-inserted tags. Replace it with a single left-to-right tokenizer that tracks which tags are open. Use this implementation instead — it escapes only input characters:

```rust
fn markdown_inline(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    let mut bold = false;
    let mut em = false;
    let mut code = false;
    while !rest.is_empty() {
        let (open, close, marker, flag) = if rest.starts_with("**") {
            ("<strong>", "</strong>", "**", &mut bold)
        } else if rest.starts_with("__") {
            ("<em>", "</em>", "__", &mut em)
        } else if rest.starts_with('`') {
            ("<code>", "</code>", "`", &mut code)
        } else {
            let ch = rest.chars().next().unwrap();
            out.push_str(&html_escape(&ch.to_string()));
            rest = &rest[ch.len_utf8()..];
            continue;
        };
        if *flag {
            out.push_str(close);
        } else {
            out.push_str(open);
        }
        *flag = !*flag;
        rest = &rest[marker.len()..];
    }
    // Close any tag left open by an unmatched marker.
    if bold { out.push_str("</strong>"); }
    if em { out.push_str("</em>"); }
    if code { out.push_str("</code>"); }
    out
}
```

This opens on the first marker and closes on the second, which is the desired pairing. An unmatched marker leaves its tag open at the end; close it at EOF so the output is valid HTML. (The "literal unmatched marker" test above should then expect `a <strong>b</strong>`; change that test to assert balanced output instead: `assert_eq!(html.matches("<strong>").count(), html.matches("</strong>").count())`.)

- [ ] **Step 4: Close tables on blank lines/lists/paragraphs.** In `markdown_to_html`'s blank-line branch, before `if in_para`, add:

```rust
if in_table {
    html.push_str("</table>\n");
    in_table = false;
    table_header_written = false;
}
```

In the list branch, do the same before opening `<ul>`.

- [ ] **Step 5: Fix separator detection.**

```rust
fn is_separator_row(line: &str) -> bool {
    let cells: Vec<&str> = line
        .trim()
        .trim_start_matches('|')
        .trim_end_matches('|')
        .split('|')
        .map(str::trim)
        .collect();
    !cells.is_empty()
        && cells.iter().all(|c| {
            let c = c.trim_matches(':');
            c.len() >= 3 && c.chars().all(|ch| ch == '-')
        })
}
```

Use `if is_separator_row(trimmed)` instead of `contains("---")`.

- [ ] **Step 6: Preserve empty cells.**

```rust
fn table_row_to_html(line: &str, is_header: bool) -> String {
    let inner = line.trim().trim_start_matches('|').trim_end_matches('|');
    let cells: Vec<&str> = inner.split('|').map(str::trim).collect();
    if cells.is_empty() || (cells.len() == 1 && cells[0].is_empty()) {
        return String::new();
    }
    // ...format each cell with markdown_inline...
}
```

- [ ] **Step 7: Fix `svg_bars`.**

```rust
pub fn svg_bars(values: &[f32], labels: &[String]) -> String {
    if values.is_empty() {
        return String::new();
    }
    let max_abs = values
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()))
        .max(1e-6);
    let bar_height = 20;
    let bar_gap = 5;
    let label_width = 100;
    let chart_width = 400;
    let total_height = (bar_height + bar_gap) * values.len() as u32;
    let mut svg = format!(
        "<svg width=\"{}\" height=\"{}\" xmlns=\"http://www.w3.org/2000/svg\">\n",
        chart_width + label_width,
        total_height
    );
    for (i, &val) in values.iter().enumerate() {
        let label = labels.get(i).cloned().unwrap_or_else(|| format!("f{i}"));
        let y = (i as u32) * (bar_height + bar_gap);
        let width = ((val.abs() / max_abs) * chart_width as f32) as u32;
        let x = if val < 0.0 {
            label_width + chart_width - width
        } else {
            label_width
        };
        let fill = if val < 0.0 { "tomato" } else { "steelblue" };
        svg.push_str(&format!(
            "<text x=\"5\" y=\"{}\" font-family=\"monospace\" font-size=\"12\" fill=\"black\">{}</text>\n",
            y + bar_height - 4,
            html_escape(&label)
        ));
        svg.push_str(&format!(
            "<rect x=\"{x}\" y=\"{y}\" width=\"{width}\" height=\"{}\" fill=\"{fill}\"/>\n",
            bar_height - 2
        ));
    }
    svg.push_str("</svg>\n");
    svg
}
```

- [ ] **Step 8: Verify and commit.**

```bash
cargo test -p rl_dash --lib explain::export -q
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo fmt --all --check
git add rl_dash/src/explain/export.rs
git commit -m "fix: emit balanced inline markup and valid HTML tables on export (#42)"
```

---

## Task 7 — Narrative tests, bounded indices, deterministic and keyed rows (#43)

**Why:** `narrative.rs` has no tests; `topk_features[i]` is unguarded (malformed telemetry panics the GUI); frame lookups use a positional index; HashMap order makes exports non-diffable; "Action anomalies" reports attitude/airspeed.

**Files:**
- Modify: `rl_agent/src/tracer.rs` (`Sample` gains episode/step keys)
- Modify: `rl_agent/src/telemetry.rs` (`DecisionTrace` gains optional keys)
- Modify: `rl_agent/src/trainer/run.rs` (populate the keys)
- Modify: `rl_dash/src/model.rs` (mirror the fields)
- Modify: `rl_dash/src/explain/narrative.rs`

**Interfaces:**
- `tracer::Sample { step: u32, episode: u32, episode_step: u32, obs_raw, action }`
- `telemetry::DecisionTrace { sample_steps, sample_episodes: Vec<u32>, sample_episode_steps: Vec<u32>, … }` with `#[serde(default, skip_serializing_if = "Vec::is_empty")]`.
- `narrative::build_episode_report(title, frames, feature_names, trace, violations, attributions)` signature unchanged.
- `narrative::EpisodeReport` stays `{ markdown: String }`.

- [ ] **Step 1: Add the failing narrative tests** at the bottom of `rl_dash/src/explain/narrative.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::Sample;
    use crate::model::DecisionTrace;

    fn frames() -> Vec<Sample> {
        vec![
            Sample { episode: 3, step: 0, sim_time: 0.0, roll: 0.1, ..Sample::test_frame(3, 0) },
            Sample { episode: 3, step: 1, sim_time: 0.03, roll: 0.4, pitch: 0.2, ..Sample::test_frame(3, 1) },
        ]
    }

    #[test]
    fn report_has_all_sections_and_real_numbers() {
        let trace = DecisionTrace {
            sample_steps: vec![0, 1],
            sample_episodes: vec![3, 3],
            sample_episode_steps: vec![0, 1],
            topk_features: vec![vec![(0, 0.5)], vec![(1, -0.25)]],
            entropy_per_step: vec![1.0, 1.2],
            ..Default::default()
        };
        let report = build_episode_report("Run", &frames(), &["a".into(), "b".into()], Some(&trace), &[], &[]);
        let md = report.markdown;
        assert!(md.contains("# Run"));
        assert!(md.contains("## Key Decision Points"));
        assert!(md.contains("## Conformance"));
        assert!(md.contains("## Anomalies"));
        assert!(md.contains("a (+0.50)"));
        assert!(md.contains("| 1 |"));
    }

    #[test]
    fn malformed_trace_with_short_topk_does_not_panic() {
        let trace = DecisionTrace {
            sample_steps: vec![0, 1, 2],
            topk_features: vec![vec![(0, 0.1)]], // shorter than sample_steps
            entropy_per_step: vec![1.0],
            ..Default::default()
        };
        let report = build_episode_report("Bad", &frames(), &["a".into()], Some(&trace), &[], &[]);
        assert!(report.markdown.contains("## Key Decision Points"));
    }

    #[test]
    fn out_of_range_feature_index_is_named_not_panicked() {
        let trace = DecisionTrace {
            sample_steps: vec![0],
            topk_features: vec![vec![(99, 0.1)]],
            entropy_per_step: vec![0.5],
            ..Default::default()
        };
        let report = build_episode_report("Bad", &frames(), &["a".into()], Some(&trace), &[], &[]);
        assert!(report.markdown.contains("f99"));
    }

    #[test]
    fn conformance_rows_are_sorted_and_deterministic() {
        let v = vec![(0, "z-rule".to_string()), (1, "a-rule".to_string())];
        let a = build_episode_report("R", &frames(), &[], None, &v, &[]).markdown;
        let b = build_episode_report("R", &frames(), &[], None, &v, &[]).markdown;
        assert_eq!(a, b);
        assert!(a.find("a-rule").unwrap() < a.find("z-rule").unwrap());
    }
}
```

`Sample::test_frame` exists in `rl_dash/src/flight/wire.rs` under `#[cfg(test)]`; if it is not exported, construct the structs with the needed fields explicitly. Keep the test in the same crate so it can use `#[cfg(test)]` helpers.

- [ ] **Step 2: Run; confirm compile failure / panic.**

```bash
cargo test -p rl_dash --lib explain::narrative
```

- [ ] **Step 3: Add telemetry keys.** In `rl_agent/src/telemetry.rs` add to `DecisionTrace`:

```rust
#[serde(default, skip_serializing_if = "Vec::is_empty")]
pub sample_episodes: Vec<u32>,
#[serde(default, skip_serializing_if = "Vec::is_empty")]
pub sample_episode_steps: Vec<u32>,
```

Mirror them in `rl_dash/src/model.rs`'s `DecisionTrace` with `#[serde(default)]`.

- [ ] **Step 4: Populate keys.** In `tracer::Sample` add `pub episode: u32` and `pub episode_step: u32`. In `trace_iteration`, push `sample.episode` / `sample.episode_step` into the new vectors. In `run.rs`'s sample push, set `episode: frame.episode` and `episode_step: frame.step`. (`frame` is built before the trace block; use its fields.)

- [ ] **Step 5: Rewrite the narrative's Key Decision Points.** Use a keyed map and bounded lookups:

```rust
let episode = frames.first().map(|f| f.episode);
let by_step: std::collections::BTreeMap<u32, &Sample> =
    frames.iter().map(|f| (f.step, f)).collect();

if let Some(trace) = trace {
    if !trace.topk_features.is_empty() {
        md.push_str("| Rollout step | Episode step | Phase | Top Drivers | Rationale |\n");
        md.push_str("|--------------|--------------|-------|-------------|-----------|\n");
        let n = trace
            .sample_steps
            .len()
            .min(trace.topk_features.len())
            .min(5);
        for i in 0..n {
            let step = trace.sample_steps[i];
            let topk = &trace.topk_features[i];
            let episode_step = trace
                .sample_episode_steps
                .get(i)
                .copied()
                .or_else(|| {
                    // Old traces: only use a frame when the trace's episode
                    // matches and the step is present in this episode.
                    let ep = trace.sample_episodes.get(i).copied().or(episode)?;
                    (ep == episode?).then_some(step)
                });
            let frame = episode_step.and_then(|s| by_step.get(&s).copied());
            let phase_name = frame
                .map(|f| match f.phase {
                    0 => "Outbound",
                    1 => "Capture",
                    2 => "Return",
                    _ => "Done",
                })
                .unwrap_or("—");
            let drivers: Vec<String> = topk
                .iter()
                .take(3)
                .map(|(idx, attr)| {
                    let name = feature_names
                        .get(*idx)
                        .cloned()
                        .unwrap_or_else(|| format!("f{idx}"));
                    format!("{name} ({attr:+.2})")
                })
                .collect();
            let rationale = topk
                .first()
                .map(|(idx, _)| {
                    let name = feature_names
                        .get(*idx)
                        .cloned()
                        .unwrap_or_else(|| format!("f{idx}"));
                    format!("drove the action based on {name}")
                })
                .unwrap_or_else(|| "unknown".to_string());
            md.push_str(&format!(
                "| {step} | {} | {phase_name} | {} | {rationale} |\n",
                episode_step.map(|s| s.to_string()).unwrap_or_else(|| "—".into()),
                drivers.join(", "),
            ));
        }
        md.push('\n');
    } else {
        md.push_str("*No decision trace available for this run.*\n\n");
    }
}
```

Guard the entropy loop too: `trace.sample_steps.get(i)` and `trace.entropy_per_step.len()` are safe because it iterates entropy values.

- [ ] **Step 6: Deterministic conformance + rename anomalies.** Replace `HashMap` with `BTreeMap` in the conformance block. Rename `"## Anomalies"` section's `"Action anomalies"` comment/heading to `"State anomalies"` and the label in the text; keep the anomaly text but call it state.

- [ ] **Step 7: Verify and commit.**

```bash
cargo test -p rl_dash --lib explain::narrative -q
cargo test -p rl_agent --lib tracer -q
cargo fmt --all --check
git add rl_agent/src/tracer.rs rl_agent/src/telemetry.rs rl_agent/src/trainer/run.rs rl_dash/src/model.rs rl_dash/src/explain/narrative.rs
git commit -m "fix: bound narrative indices, key traces by episode and step, and sort reports (#43)"
```

---

## Task 8 — Engine normalized-space APIs and explicit errors (#38 prerequisite, #45/M3)

**Why:** the dashboard reads *normalized* observations from `obs.bin`; the current Engine only accepts raw observations and re-normalizes them. It also panics on unsupported obs dimensions and silently ignores out-of-range counterfactual patches.

**Files:**
- Modify: `rl_agent/src/explain.rs`
- Tests: same file

**Interfaces:**
- `Engine::normalized_saliency(&mut self, obs_norm: &[f32], dim: usize) -> Result<Vec<f32>, String>`
- `Engine::normalized_ig(&mut self, obs_norm: &[f32], dim: usize, steps: usize, baseline_norm: &[f32]) -> Result<Vec<f32>, String>`
- `Engine::normalized_counterfactual(&mut self, obs_norm: &[f32], patches: &[(usize, f32)]) -> Result<Vec<f32>, String>`
- `Engine::load` validates `obs_dim` against 19/35 and errors with the actual value.
- Raw APIs (`saliency`, `integrated_gradients`, `counterfactual`) delegate to the normalized ones after `normalizer.normalize_f32`.
- `counterfactual` changes to `Result<Vec<f32>, String>` (raw-unit wrapper).

- [ ] **Step 1: Write failing tests:**

```rust
#[test]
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
    let err = Engine::<Cpu>::load(&dir, &device, 42).unwrap_err().to_string();
    assert!(err.contains("7"), "error names the bad dim: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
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
}
```

- [ ] **Step 2: Implement.** Extract the graph body into normalized functions; the raw wrappers call `self.normalizer.normalize_f32` once. Use `Result` and `self.obs_dim` length checks:

```rust
fn check_dim(&self, len: usize) -> Result<(), String> {
    if len != self.obs_dim {
        return Err(format!("observation has {len} values, engine expects {}", self.obs_dim));
    }
    Ok(())
}
```

`normalized_counterfactual` validates every patch index and returns `Err(format!("patch index {idx} out of range 0..{}", self.obs_dim))`.

`Engine::load`:

```rust
let feature_names = match net_cfg.obs_dim {
    crate::contracts::AVIONICS_CHANNELS
    | crate::contracts::MISSION_OBS_DIM => feature_names_for(net_cfg.obs_dim),
    other => {
        return Err(format!(
            "checkpoint observation width {other} is not 19 (avionics) or 35 (mission)"
        )
        .into())
    }
};
```

- [ ] **Step 3: Update all call sites/tests** for the `Result` returns (`saliency(...).unwrap()`, `counterfactual(...).unwrap()`).

- [ ] **Step 4: Verify and commit.**

```bash
cargo test -p rl_agent --features explain --lib explain -q
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo fmt --all --check
git add rl_agent/src/explain.rs
git commit -m "feat: add normalized-space explain APIs and explicit engine errors (#38)"
```

---

## Task 9 — `rl_dash` obs sidecar reader (#38 prerequisite)

**Why:** the Explain tab needs the stored normalized observations, keyed by `(episode, step)`; reading the fixed ring by arithmetic in UI code is error-prone.

**Files:**
- Create: `rl_dash/src/flight/obs.rs`
- Modify: `rl_dash/src/flight/mod.rs` (add `pub mod obs;` / re-exports)
- Modify: `rl_dash/Cargo.toml` (restore `rl_agent` path dependency with `features = ["explain"]`)
- Tests: in `obs.rs`

**Interfaces:**
- `pub struct ObsSidecar { pub obs_dim: usize, pub record_bytes: usize, records: Vec<ObsRecordOwned> }`
- `pub struct ObsRecordOwned { pub episode: u32, pub step: u32, pub values: Vec<f32> }`
- `pub fn read_obs_manifest(run_dir: &Path) -> Result<ObsManifest, String>`
- `pub fn load_obs_episode(run_dir: &Path, episode: u32) -> Result<Vec<ObsRecordOwned>, String>` — prefers `episodes/ep_NNNNNN.obs.f32`; returns a clear error if absent.
- `pub fn read_obs_ring(run_dir: &Path) -> Result<Vec<ObsRecordOwned>, String>` — reads `obs.bin` + `obs_head.bin`, up to `min(head, RING_SLOTS)` newest records, in logical order.

- [ ] **Step 1: Write failing tests** with a temp dir:
  - Write a manifest `{"obs_dim":19,"obs_bytes_per_frame":148}` and an `episodes/ep_000001.obs.f32` containing two 148-byte records; assert `load_obs_episode` returns `(episode,step,values[..19])`.
  - Missing file error names `ep_000001.obs.f32`.
  - Ring test: write a 3-record `obs.bin` and `obs_head.bin = 3`; assert logical order.

Use `rl_agent::stream::{ObsRecord, OBS_BYTES}` to encode; rl_dash now depends on rl_agent. If the encoded `values` array is 35 wide, read only `obs_dim`.

- [ ] **Step 2: Implement** with `std::fs::read`, `chunks_exact(record_bytes)`, and `ObsRecord::decode`. Validate `record_bytes == std::mem::size_of::<ObsRecord>()` and error otherwise. Treat a trailing partial record as a torn tail and drop it.

- [ ] **Step 3: Restore the dependency** in `rl_dash/Cargo.toml`:

```toml
rl_agent = { path = "../rl_agent", features = ["explain"] }
```

- [ ] **Step 4: Verify and commit.**

```bash
cargo test -p rl_dash --lib flight::obs -q
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo fmt --all --check
git add rl_dash/Cargo.toml rl_dash/src/flight/obs.rs rl_dash/src/flight/mod.rs
git commit -m "feat: read the normalized observation sidecar in rl_dash (#38)"
```

**Note:** this commit makes `rl_dash` build Burn. That is the accepted cost of Option A (ruling R1).

---

## Task 10 — Explain tab: run resolution, Quick Rationale, violations, export (#38)

**Why:** `explain_panel` resolves the run with `active_group` (a model label under the default `GroupMode::Model`), so the tab is empty by default. Quick Rationale and violations are static labels, and export is not wired.

**Files:**
- Modify: `rl_dash/src/app.rs` (`explain_panel`)
- Rewrite: `rl_dash/src/explain.rs` (state + UI; keep `export`/`narrative` modules)
- Tests: `rl_dash/src/explain.rs`

**Interfaces:**
- `ExplainTab::ui(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>)`
- `ExplainTab { checkpoint_dir: String, selected_iteration: Option<usize>, selected_episode: Option<u32>, action_dim: usize, ig_steps: usize, … , status: Option<String> }`
- Pure helpers for tests:
  - `fn latest_trace_index(run: &RunModel) -> Option<usize>`
  - `fn top_driver_labels(trace: &DecisionTrace, feature_names: &[String], sample: usize) -> Vec<String>`
  - `fn write_episode_reports(dir: &Path, title: &str, frames: &[Sample], feature_names: &[String], trace: Option<&DecisionTrace>, violations: &[(u32, String)], attributions: &[(u32, Vec<f32>)]) -> Result<(PathBuf, PathBuf), String>`

- [ ] **Step 1: Fix run resolution in `app.rs`:**

```rust
pub(crate) fn explain_panel(&mut self, ui: &mut egui::Ui) {
    let active_id = self.active_run_ids().last().cloned();
    let run = active_id.as_ref().and_then(|id| self.runs.get(id));
    if self.explain_tab.is_none() {
        self.explain_tab = Some(crate::explain::ExplainTab::new());
    }
    if let Some(tab) = &mut self.explain_tab {
        tab.ui(ui, run);
        tab.poll_results();
    }
}
```

- [ ] **Step 2: Write failing tests** in `rl_dash/src/explain.rs`:

```rust
#[test]
fn latest_trace_index_picks_the_newest_record_with_a_trace() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![
        crate::model::MetricsRecord { iteration: 1, ..Default::default() },
        crate::model::MetricsRecord {
            iteration: 2,
            decision_trace: Some(crate::model::DecisionTrace::default()),
            ..Default::default()
        },
        crate::model::MetricsRecord { iteration: 3, ..Default::default() },
    ];
    assert_eq!(latest_trace_index(&run), Some(1));
}

#[test]
fn top_driver_labels_use_feature_names_and_tolerate_short_names() {
    let trace = crate::model::DecisionTrace {
        topk_features: vec![vec![(0, 0.5), (99, -0.2)]],
        ..Default::default()
    };
    let labels = top_driver_labels(&trace, &["alpha".into()], 0);
    assert_eq!(labels, vec!["alpha (+0.50)", "f99 (-0.20)"]);
}

#[test]
fn export_writes_markdown_and_html() {
    let dir = std::env::temp_dir().join(format!("explain_export_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (md, html) = write_episode_reports(
        &dir,
        "Episode 1",
        &[],
        &["alpha".into()],
        None,
        &[],
        &[],
    )
    .unwrap();
    assert!(md.exists() && html.exists());
    assert!(std::fs::read_to_string(md).unwrap().contains("# Episode 1"));
    assert!(std::fs::read_to_string(html).unwrap().contains("<html>"));
    let _ = std::fs::remove_dir_all(&dir);
}
```

`RunModel::new` is `pub(crate)` and `records` is `pub(crate)`; `MetricsRecord` needs `Default` (it has it? If not, construct with the existing test pattern). If `RunModel::new` requires a real dir, use an empty temp dir.

- [ ] **Step 3: Implement the tab.** Keep it simple and explicit:
  - **Header row:** run label, checkpoint dir text field (default from `run.manifest.trainer.checkpoint_dir`, else `"checkpoints"`), iteration combo (records with `decision_trace`), episode combo from `list_episodes(&run.dir)` (not records), action dim combo, IG steps drag, "Compute Heatmap" button. Disable Compute with a hint when `load_obs_episode` would fail or the checkpoint dir is missing.
  - **Quick Rationale:** selected trace; for each sample (up to 5), show `Step N` and the top 3 `top_driver_labels`; show entropy and `action_stats` labelled correctly (`μ` first 4, `log σ` for PPO/A2C). Default selection = `latest_trace_index`.
  - **Violations:** collect rule ids across records with `BTreeSet`; for each, `egui_plot::Line` of `run.violations_trend(rule)`; label the plot with the rule id. If empty, say "No conformance data in this run."
  - **Export:** button writes `<run.dir>/explain/ep_<n>_report.md` and `.html`; load frames via `crate::flight::reader::load_episode(&run.dir, episode)`; display the written paths in a status label.
  - **Heatmap/Counterfactual:** in Task 11.

- [ ] **Step 4: Implement `write_episode_reports`.** Create `dir/explain`, build the markdown with `build_episode_report`, write `ep_<n>.md`, convert with `to_html`, write `ep_<n>.html`. Use the episode number from `frames.first().map(|f| f.episode).unwrap_or(0)`.

- [ ] **Step 5: Remove `#[allow(dead_code)]`** from `EpisodeReport`, `build_episode_report`, `to_html`, and `svg_bars` once they are referenced. Keep `#[allow(dead_code)]` only where genuinely unused.

- [ ] **Step 6: Verify and commit.**

```bash
cargo test -p rl_dash --lib explain -q
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo fmt --all --check
git add rl_dash/src/app.rs rl_dash/src/explain.rs rl_dash/src/explain/narrative.rs rl_dash/src/explain/export.rs
git commit -m "feat: wire explain run resolution, rationale, violations, and export (#38)"
```

---

## Task 11 — Explain tab: background heatmap and counterfactual (#38)

**Why:** `spawn_heatmap_computation` sets `computing_heatmap = true` and never sends anything, wedging the button forever. Counterfactual buttons only clear patches. Heavy attribution must refuse runs without an obs sidecar.

**Files:**
- Modify: `rl_dash/src/explain.rs`
- Tests: same file

**Interfaces:**
- `enum HeatmapMsg { Ok { data: Vec<Vec<f32>>, feature_names: Vec<String> }, Err(String) }`
- `fn spawn_heatmap_job(&mut self, checkpoint_dir: PathBuf, obs: Vec<Vec<f32>>, baseline: Vec<f32>, action_dim: usize, steps: usize)`
- `fn poll_results(&mut self)` always clears `computing_heatmap` on a message (Ok **or** Err).
- `fn counterfactual_for(engine: &mut Engine<Cpu>, obs_norm: &[f32], patches: &[(usize, f32)]) -> Result<Vec<f32>, String>` is a thin testable wrapper.

- [ ] **Step 1: Write failing tests:**

```rust
#[test]
fn heatmap_failure_clears_the_computing_flag_and_reports_the_error() {
    let dir = std::env::temp_dir().join(format!("explain_missing_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut tab = ExplainTab::new();
    tab.spawn_heatmap_job(dir.clone(), vec![vec![0.0; 19]], vec![0.0; 19], 4, 4);
    assert!(tab.computing_heatmap);

    let start = std::time::Instant::now();
    while tab.computing_heatmap && start.elapsed() < std::time::Duration::from_secs(10) {
        tab.poll_results();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!tab.computing_heatmap, "the flag must clear on failure");
    let err = tab.heatmap_error.clone().expect("error shown");
    assert!(err.contains("net.json"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn poll_clears_the_flag_on_success() {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut tab = ExplainTab::new();
    tab.computing_heatmap = true;
    tab.heatmap_rx = Some(rx);
    tx.send(HeatmapMsg::Ok {
        data: vec![vec![0.1; 4]; 19],
        feature_names: vec!["f".into(); 19],
    })
    .unwrap();
    tab.poll_results();
    assert!(!tab.computing_heatmap);
    assert!(tab.heatmap_data.is_some());
}

#[test]
fn counterfactual_rejects_an_out_of_range_patch() {
    let device = rl_agent::backend::cpu_device();
    let ncfg = rl_agent::net::NetConfig {
        obs_dim: 19,
        hidden: 8,
        action_dim: 4,
        log_std_init: -0.5,
    };
    let spec = rl_agent::algo::AlgoSpec::Ppo { config: Default::default() };
    let agent = rl_agent::algo::make_algorithm(&spec, &ncfg, 1, &device);
    let normalizer = rl_agent::normalize::RunningNormalizer::new(19);
    let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu> {
        agent,
        normalizer,
        feature_names: rl_agent::contracts::feature_names_for(19),
        obs_dim: 19,
    };
    let err = counterfactual_for(&mut engine, &[0.0; 19], &[(99, 0.0)]).unwrap_err();
    assert!(err.contains("99"), "{err}");
}
```

The `Engine` fields are `pub`, so the test can construct one. If `make_algorithm` is not `pub`, use `Engine::load` on a temp checkpoint or move the test into `rl_agent`.

- [ ] **Step 2: Implement the worker.** Do **not** move an `Engine` across threads (Burn tensors are not `Send`). Move only paths and vectors; load the Engine inside the thread:

```rust
fn spawn_heatmap_computation(&mut self) {
    let Some((run_dir, episode)) = self.current_run_and_episode() else { return; };
    let obs = match crate::flight::obs::load_obs_episode(&run_dir, episode) {
        Ok(records) if !records.is_empty() => records,
        Ok(_) => { self.heatmap_error = Some("the obs sidecar has no records for this episode".into()); return; }
        Err(e) => { self.heatmap_error = Some(e); return; }
    };
    let baseline = mean_values(&obs);
    let obs_values: Vec<Vec<f32>> = obs.into_iter().map(|r| r.values).collect();
    self.heatmap_error = None;
    self.heatmap_data = None;
    self.computing_heatmap = true;
    self.spawn_heatmap_job(
        std::path::PathBuf::from(&self.checkpoint_dir),
        obs_values,
        baseline,
        self.action_dim,
        self.ig_steps,
    );
}

fn spawn_heatmap_job(&mut self, checkpoint_dir: PathBuf, obs: Vec<Vec<f32>>, baseline: Vec<f32>, action_dim: usize, steps: usize) {
    let (tx, rx) = mpsc::channel();
    self.heatmap_rx = Some(rx);
    self.computing_heatmap = true;
    std::thread::spawn(move || {
        let result = (|| -> Result<HeatmapMsg, String> {
            let device = rl_agent::backend::cpu_device();
            let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu>::load(
                &checkpoint_dir, &device, 0,
            ).map_err(|e| e.to_string())?;
            let mut data = Vec::with_capacity(obs.len());
            for o in &obs {
                let mut row = Vec::with_capacity(action_dim);
                for d in 0..action_dim {
                    row.push(engine.normalized_ig(o, d, steps, &baseline)
                        .map_err(|e| e.to_string())?
                        .into_iter().sum::<f32>());
                }
                data.push(row);
            }
            Ok(HeatmapMsg::Ok { data, feature_names: engine.feature_names.clone() })
        })();
        let msg = result.unwrap_or_else(|e| HeatmapMsg::Err(e));
        let _ = tx.send(msg);
    });
}
```

The heatmap cell is the **sum of IG attributions over features** for one (step, action dim); that is a single number per cell and renders as a 35×4 grid. If you prefer a true feature×action heatmap, send `Vec<Vec<f32>>` indexed `[step][feature*action_dim + dim]`; the simpler sum is acceptable for v1 and is what the existing `HeatmapData` shape implies.

- [ ] **Step 3: Implement `poll_results`:**

```rust
pub fn poll_results(&mut self) {
    let Some(rx) = &self.heatmap_rx else { return; };
    match rx.try_recv() {
        Ok(HeatmapMsg::Ok { data, feature_names }) => {
            self.heatmap_data = Some(HeatmapData { data, feature_names, action_dim: self.action_dim });
            self.heatmap_error = None;
            self.computing_heatmap = false;
            self.heatmap_rx = None;
        }
        Ok(HeatmapMsg::Err(e)) => {
            self.heatmap_error = Some(e);
            self.computing_heatmap = false;
            self.heatmap_rx = None;
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {}
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            self.heatmap_error = Some("heatmap worker stopped unexpectedly".into());
            self.computing_heatmap = false;
            self.heatmap_rx = None;
        }
    }
}
```

- [ ] **Step 4: Render the heatmap as a grid.** Replace the `egui_plot` line chart with a simple colored grid:

```rust
fn render_heatmap(&mut self, ui: &mut egui::Ui) {
    if let Some(err) = &self.heatmap_error {
        ui.colored_label(egui::Color32::LIGHT_RED, err);
    }
    if let Some(h) = &self.heatmap_data {
        let max = h.data.iter().flatten().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-6);
        egui::Grid::new("attribution_heatmap").show(ui, |ui| {
            for (i, row) in h.data.iter().enumerate() {
                let name = h.feature_names.get(i).cloned().unwrap_or_else(|| format!("f{i}"));
                ui.label(name);
                for (d, &v) in row.iter().enumerate() {
                    let t = (v / max).clamp(-1.0, 1.0);
                    let color = if t >= 0.0 {
                        egui::Color32::from_rgb(40, (40.0 + 180.0 * t) as u8, 40)
                    } else {
                        egui::Color32::from_rgb((40.0 + 180.0 * -t) as u8, 40, 40)
                    };
                    let (_, rect) = ui.allocate_space(egui::vec2(36.0, 16.0));
                    ui.painter().rect_filled(rect, 2.0, color);
                    let _ = d;
                }
                ui.end_row();
            }
        });
    } else if self.computing_heatmap {
        ui.spinner();
        ui.label("Computing attribution…");
    } else {
        ui.label("Select an episode with an obs sidecar, then click Compute Heatmap.");
    }
}
```

- [ ] **Step 5: Wire the counterfactual.** On episode/step selection, load the obs record. On preset click, set `patches` to normalized zeros for the matching feature indices (by name), then run `counterfactual_for` synchronously (one forward, cheap) and store before/after μ:
  - `Zero control surfaces`: indices of `actual_elevator_deg`, `actual_aileron_deg`, `actual_rudder_deg`.
  - `Zero mission features`: `19..obs_dim`.
  - `Reset`: clear patches and result.
  Show "before" and "after" rows with the four action labels.

- [ ] **Step 6: Verify and commit.**

```bash
cargo test -p rl_dash --lib explain -q
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo fmt --all --check
git add rl_dash/src/explain.rs
git commit -m "feat: run explain attribution on a worker and un-wedge counterfactuals (#38)"
```

---

## Task 12 — Remaining #45 minors

**Files:**
- Modify: `rl_agent/src/algo.rs` (ExplainOut docs)
- Modify: `rl_agent/src/telemetry.rs` + `rl_dash/src/model.rs` (rule catalog: severity + description)
- Modify: `rl_agent/src/trainer/run.rs` (populate the catalog)
- Modify: `rl_dash/src/explain.rs` / `narrative.rs` (show descriptions)
- Modify: `docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md` (§5.3 TOML example)
- Modify: `docs/rl_agent_guide.md`, `README.md` (stream v3, flags, obs sidecar, telemetry fields)
- Modify: `rl_agent/tests/mission_training_cli.rs` (test name `streams_v2` → `streams_v3`; assert `obs_bytes_per_frame` and `obs_dim`)

- [ ] **Step 1: Rule catalog.** Add to `telemetry::ConformanceSummary`:

```rust
#[serde(default, skip_serializing_if = "Vec::is_empty")]
pub rules: Vec<RuleMeta>,
```

with

```rust
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuleMeta {
    pub id: String,
    pub severity: String,
    pub description: String,
}
```

Mirror in `rl_dash/src/model.rs` with `#[serde(default)]`. Populate in `run.rs`:

```rust
let rules = g.rules.iter().map(|r| crate::telemetry::RuleMeta {
    id: r.id.clone(),
    severity: format!("{:?}", r.severity).to_lowercase(),
    description: r.description.clone(),
}).collect();
```

Test: a guidelines run writes `conformance.rules[0].description`.

- [ ] **Step 2: Docs.**
  - `ExplainOut.action_stats` doc: "PPO/A2C: `[μ(4), log σ(4)]`; SAC: `[μ(4), σ(4)]`; TD3: `[μ(4), 0(4)]`; D3QN: one Q value repeated 4×."
  - Spec §5.4 table note: same.
  - Spec §5.3 TOML example: use the real syntax:
    ```toml
    [[rule]]
    id = "bank-near-terrain"
    severity = "critical"
    description = "No steep bank below 100 m AGL"
    all = [
      { metric = "agl", op = "less", value = 100.0 },
      { metric = "roll", op = "abs_greater", value = 0.5236 },
    ]
    ```
  - `docs/rl_agent_guide.md`: stream v3, `--no-trace`/`--trace-samples`/`--trace-top-k`, `decision_trace`/`conformance` fields, `obs.bin`/`obs_head.bin`, `--guidelines ""`.
  - `README.md`: one short paragraph under the RL section pointing at the Explain tab and the guide.

- [ ] **Step 3: Mission CLI assertions.** In `mission_training_cli.rs` rename `mission_training_streams_v2_frames...` to `...streams_v3_frames...`; assert `manifest["obs_dim"] == 35`, `manifest["obs_bytes_per_frame"] == 148` (or read `OBS_BYTES`), and that `obs.bin`/`obs_head.bin` exist with head > 0.

- [ ] **Step 4: Verify and commit.**

```bash
cargo test -p rl_agent -q
cargo test -p rl_dash -q
cargo fmt --all --check
git add rl_agent rl_dash docs README.md .github 2>/dev/null || true
git commit -m "docs: align spec, guide, and mission test with shipped v2 telemetry and v3 stream (#45)"
```

Use explicit paths in `git add`; `git add rl_agent rl_dash` would swallow unrelated files. Add only the files touched.

---

## Task 13 — Honest CHANGELOG, spec close-out, final review (#41)

**Why:** the current `[Unreleased]` entry describes `--no-trace`, the obs sidecar, a working Explain tab, and an export path that did not exist. After Tasks 1–12 they do exist; the entry must now describe exactly what ships and name what does not.

**Files:**
- Modify: `CHANGELOG.md`
- Modify: `docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md` (status/close-out section)
- Modify: `.superpowers/sdd/2026-12-04-rl-decision-tracing-plan-plans/progress.md` (rulings + outcome)

- [ ] **Step 1: Run the entire verification matrix** (all seven gates). Do this before writing the CHANGELOG so the claims are true.

- [ ] **Step 2: Rewrite `CHANGELOG.md` `[Unreleased]`.** Structure:

```markdown
### Added
- Per-iteration decision traces (`decision_trace` in `metrics.jsonl`, telemetry
  v2): top-k gradient×input features, entropy, and action statistics. Disable
  with `--no-trace`; tune with `--trace-samples` / `--trace-top-k`.
- Conformance guidelines (`guidelines/*.toml`) evaluated per step; violations
  summarized in telemetry with rule severity and description. Disable with
  `--guidelines ""`.
- `episodes/ep_*.obs.f32` and `obs.bin` (stream v3) record the post-normalization
  observation the policy consumed, keyed by `(episode, step)`.
- Explain tab in `rl_dash`: Quick Rationale, Integrated-Gradients attribution,
  counterfactual explorer, violation trends, and Markdown/HTML episode export.

### Changed
- Stream manifest is `rl_agent.stream.v3`. The 160-byte frame layout is
  unchanged; `rl_dash` and the Godot panel now accept both v2 and v3.
- `--guidelines ""` is the working disable switch; a missing explicit path now
  names the path in the error.

### Known limitations
- Attribution needs a run recorded with `--stream on` *and* a checkpoint
  directory. Runs without `obs.bin` show an explicit "no obs sidecar" message.
- The engine uses the final normalizer for raw-unit counterfactuals; stored obs
  are already normalized, so IG/saliency on them are exact.
- KernelSHAP, CART surrogates, and PDF export remain post-v1.
```

Do **not** claim "retroactively for every existing run" for heavy attribution: only conformance works retroactively (it needs only `frames.bin`).

- [ ] **Step 3: Spec close-out.** Add a "Status after remediation" subsection to the spec's §6/§9 listing verified vs not-yet-shipped. Verify each claim against a command in Step 1.

- [ ] **Step 4: Final whole-branch review.** Dispatch two independent reviews (or run the `code-review` skill) against the spec's G1–G6/AG1–AG4 and the issue bodies. Fix any blocking findings as their own commits, then re-run the matrix.

- [ ] **Step 5: Commit.**

```bash
git add CHANGELOG.md docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md .superpowers/sdd/2026-12-04-rl-decision-tracing-plan-plans/progress.md
git commit -m "docs: describe only the decision-tracing features that actually ship (#41)"
```

---

## Execution Notes

- **Do not batch tasks.** Each task's failing test must be observed failing for the stated reason before implementation.
- **Do not skip the e2e CLI tests** because "run_with_env is private" or "the test is slow". `run_with_env` is `pub`, the repo already uses `CARGO_BIN_EXE_rl_agent`, and #40 exists precisely because that excuse was used before.
- **Do not add `#[allow(dead_code)]` to silence a stub.** If a control is not implemented, show a user-visible "not available" message and leave the warning until the implementation lands in its task.
- **Do not re-normalize stored obs.** `obs.bin` holds `(raw - mean)/std` clipped; the Engine's normalized APIs consume it directly.
- **Join by key.** Any code that reads obs records and frames must use `(episode, step)`, never an index.
- **Keep the frame layout frozen.** If a change would add a field to `Frame`, stop and re-read AG4.
- **If a later task forces a change to an earlier interface**, update the earlier task's tests in the same commit and say so in the commit body.
- **Before the final CHANGELOG commit**, run all seven verification gates from a clean `git status` and paste the commands into the commit body or the SDD ledger.
