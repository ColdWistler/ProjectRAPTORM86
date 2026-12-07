# RL Decision Tracing & Explainability — Design Spec (Rev 2)

**Project:** ProjectRAPTORM86
**Date:** 2026-12-04
**Status:** Draft — awaiting approval
**Rev 2 changes:** obs sidecar added (frames.bin has no observations); attribution engine moved to `rl_agent` behind a feature flag; conformance checker replaces "extracted rules only" as the guidelines feature; effort re-scoped honestly; retroactive claim corrected.

---

## 1. Intent & Why

The RL trainer produces policies that fly aircraft, but there is no visibility into **why** a policy chose an action, and no way to check whether it **obeys the rules we care about**. This design adds:

1. **Decision traces** — lightweight per-iteration attribution in telemetry (live), heavy attribution (IG/SHAP) computed from checkpoints on demand.
2. **A conformance checker** — guidelines authored in TOML ("never bank >30° below 100 m AGL"), evaluated per step in the trainer, with violations summarized in telemetry. The evaluator itself reads only frame fields, so it *can* be re-run over an old `frames.bin`; the dashboard does not do that yet — it renders what telemetry recorded. A retroactive "re-check this old run" control is a follow-up.
3. **An Explain tab in rl_dash** — rationale panels, attribution heatmaps, violation timelines, narratives, exportable reports.

Use cases: debug failures ("why did it stall at step 1,247?"), validate learning ("does throttle use airspeed_indicated or true airspeed?"), safety audit ("does the policy ever violate the terrain rule?"), communication (reports for reviewers/handoffs).

---

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- **G1**: Trainer emits a lightweight `DecisionTrace` per iteration (top-k salient features via gradient×input, entropy, action distribution stats) — <1% rollout overhead, opt-out via config.
- **G2**: Trainer records the **normalized observation vector** it fed the policy into an `obs.bin` sidecar (same writer thread, same ring/head pattern), enabling exact retroactive heavy attribution for runs recorded after this ships.
- **G3**: Conformance checker: TOML rules over frame metrics, evaluated per step; violations summarized in telemetry and renderable as overlays/timelines. The evaluator reads only `Frame` fields, so it **can** be re-run over an existing `frames.bin` — as an API (`Guidelines::evaluate`). The dashboard does **not** re-run it: no control exists, so the Violations panel renders what `metrics.jsonl` recorded, and a run with no `conformance` block says so.
- **G4**: Explain tab: Quick Rationale (instant), Attribution Heatmap (IG, per action dim), Counterfactual explorer, Violations panel, Episode narrative.
- **G5**: Export Markdown/HTML decision-audit reports (episode or run scope). PDF deferred to post-v1.
- **G6**: Backward-compatible: telemetry v2 fields optional; old runs parse everywhere; no schema break for the Godot panel.

### Non-Goals
- NG1: Real-time SHAP during training. NG2: causal/interventional explanations. NG3: LLM narratives (templates only). NG4: policy distillation. NG5: exact heavy attribution for runs recorded **before** this feature ships (approximations only — see §5.2 caveat).

### Anti-Goals
- AG1: No per-step heavy data in `metrics.jsonl`. AG2: No breakage of existing consumers (rl_dash model, Godot panel). AG3: No Burn dependency added to `rl_dash` — attribution lives in `rl_agent`. AG4: `frames.bin` v2 layout stays frozen (obs goes to a sidecar; stream manifest bumps to v3).

---

## 3. Constraints (verified against the codebase)

| Constraint | Impact |
|---|---|
| Rollout hot path: 2048 steps/iter | Trainer trace: ≤5 extra forward+backward passes per iteration on the autodiff model; conformance eval is pure comparisons (free) |
| `frames.bin` v2 has **no observation vector** (41 fields, 160 B, capped ≤256 B by compile-time assert) | Observations must go to a sidecar; exact retroactive attribution is only possible for post-feature runs |
| `rl_dash` deps: eframe/egui/egui_plot/serde/sysinfo — **no Burn** | Attribution engine lives in `rl_agent` (already owns Burn, model types, checkpoint + normalizer loading); `rl_dash` gains a workspace dependency on `rl_agent` |
| Checkpoint format: `net.json` + `normalizer.json` + weight bins | Reused as-is by the explain engine; no new artifacts |
| Stream contract: `stream.json` manifest with field offsets | Bump to `rl_agent.stream.v3` adding obs sidecar fields |
| Actions: 4-D tanh-space (roll, pitch, yaw-rate, throttle) | Attribution is per action dimension; per-algo target functions pinned in §5.4 |

---

## 4. Approaches Considered

| Approach | Verdict |
|---|---|
| **A: Telemetry-first + obs sidecar (chosen)** | Live rationale, exact retroactive attribution going forward, one telemetry stream, tiny trainer cost |
| B: Dashboard-only compute | Rejected: no obs stored anywhere → cannot reconstruct policy inputs; would force env re-simulation |
| C: Sidecar decisions.jsonl | Rejected: second write path; the single `metrics.jsonl` + sidecars pattern is simpler |

---

## 5. Design

### 5.1 Telemetry v2 — `rl_agent.telemetry.v2`

`IterationRecord` gains two optional fields (pattern matches the mission fields: `Option` + `skip_serializing_if` so avionics/old consumers are byte-identical when unused):

```rust
pub decision_trace: Option<DecisionTrace>,
pub conformance: Option<ConformanceSummary>,

#[derive(Serialize, Deserialize)]
pub struct DecisionTrace {
    pub sample_steps: Vec<u32>,                 // e.g. [0, 512, 1024, 1536, 2047]
    pub topk_features: Vec<Vec<(usize, f32)>>,  // per sampled step: (feature_idx, |grad×input|), sorted desc
    pub entropy_per_step: Vec<f32>,
    pub action_stats: Vec<Vec<f32>>,            // per sampled step: PPO/A2C [μ(4), log σ(4)]; SAC [μ(4), σ(4)]; TD3 [μ(4), 0(4)]; D3QN Q-values
    pub method: &'static str,                   // "grad_input"
    pub obs_dim: usize,
}

#[derive(Serialize, Deserialize)]
pub struct ConformanceSummary {
    pub rules_checked: u32,
    pub violations_per_rule: Vec<(String, u32)>, // rule_id → violations this rollout
    pub violating_steps: Vec<u32>,               // sampled offending steps (capped, e.g. first 64)
}
```

`run.json` manifest gains `feature_names: Vec<String>` (written **once per run**, from name tables in `contracts.rs` — avionics 19 + mission 16; NOT duplicated per iteration). Schema const bumps to `rl_agent.telemetry.v2`.

### 5.2 Observation Sidecar — `rl_agent.stream.v3`

Same writer thread, same bounded-channel pattern as frames:

- `obs.bin` — ring, same `RING_SLOTS` count, fixed-width records of `obs_bytes_per_frame` bytes (`8 + 4 × MISSION_OBS_DIM` today), holding the **post-normalization observation actually fed to the policy** at each streamed step. Only the first `obs_dim` `f32`s of each record are meaningful; the rest are zero padding so the record width stays fixed across avionics (19) and mission (35) runs.
- Per-episode replay: `episodes/ep_<n>.obs.f32` alongside the existing `ep_<n>.f32`, same frame count/order.
- `stream.json` (v3) gains: `obs_dim`, `obs_bytes_per_frame`, `obs_ring_slots`. Readers without obs support ignore it; readers validate strides before use. Use `obs_bytes_per_frame` as the record stride — not `obs_dim × 4`, which understates a padded record. Pre-remediation runs may instead carry the legacy key `obs_record_bytes` with the same meaning; readers should accept both.
- **Honest caveat:** exact retroactive heavy attribution requires `obs.bin`; runs recorded before this feature have no stored obs → the Explain tab shows Quick Rationale + conformance only, and offers env re-simulation as a future option (deterministic env + recorded actions in frames make replay feasible, but it is explicitly out of scope for v1).

### 5.3 Trainer-Side Lightweight Trace + Conformance

New `rl_agent/src/tracer.rs`:

- **Trace**: after each rollout, run ≤5 sampled steps through a cloned autodiff model: forward → scalar target (per-algo, §5.4) → backward → `grad × obs` → top-k. ~0.25% overhead, batched on GPU.
- **Conformance**: `guidelines.toml` (repo default + user overrides) parsed at startup; evaluated per step in the rollout loop — comparisons only, effectively free. Violations accumulate into `ConformanceSummary` per iteration.
- Config in `TrainerConfig`: `decision_trace: DecisionTraceConfig { enabled, sample_steps: 5, top_k: 5 }`, `guidelines_path: Option<String>`.
- Rule grammar (TOML):

```toml
[[rule]]
id = "bank-near-terrain"
severity = "critical"
description = "No steep bank below 100 m AGL"
all = [
  { metric = "agl",  op = "less",        value = 100.0 },
  { metric = "roll", op = "abs_greater", value = 0.5236 },
]
```

`all` is an AND, `any` an OR, and the implemented ops are `less`, `greater`, `abs_less`, `abs_greater` (`less_equal` and `greater_equal` are not implemented — a rule naming one fails to parse). Metrics resolve against Frame fields (`roll`, `pitch`, `agl`, `altitude`, `airspeed`, `g_load`, `throttle`, `phase`, …) — an explicit whitelist so rules are honest about what they can see. Unknown metric = config error at startup, not silent skip. Disable guideline checking entirely with `--guidelines ""`.

### 5.4 Attribution Engine — `rl_agent/src/explain/` (feature flag `explain`)

Gated behind `[features] explain = []` so trainer-only builds stay lean. rl_dash builds with the flag via its workspace dependency.

Per-algo scalar target `F_i(obs)` (pinned):

| Algo | F(obs) attributed |
|---|---|
| PPO / A2C (Gaussian) | μ_i(obs) — policy mean per action dim (4 backward passes, batched) |
| SAC / TD3 | deterministic policy mean μ_i(obs) |
| D3QN | Q(s, argmax_a Q(s,a)) |

Methods (all Burn CPU ndarray inside rl_agent):

- **Gradient×Input** — single backward; powers live tooltips and the trainer trace.
- **Integrated Gradients** (default for heatmap): 20–50 steps, baseline = mean normalized obs sampled from the run's `obs.bin`; per action dim.
- **KernelSHAP** (post-v1, export-grade): 200 stratified background obs, ≤2048 evaluations.

API sketch: `explain::Engine::load(run_dir) -> Result<Engine>` (checkpoint + normalizer + feature names), `Engine::ig(obs, action_dim, steps) -> Vec<f32>`, `Engine::saliency(...)`, `Engine::counterfactual(obs, patches) -> ActionStats`. **Caveat stated honestly:** the normalizer evolves during training; `obs.bin` stores post-normalization vectors, so stored obs are exact inputs regardless; for counterfactual patches the engine uses the final normalizer stats (documented approximation).

### 5.5 rl_dash Explain Tab (v1 scope)

New module `rl_dash/src/explain/` (UI + background job plumbing only; math delegated to `rl_agent::explain`):

- **Quick Rationale** — from `metrics.jsonl` decision_trace; instant, no checkpoint load.
- **Attribution Heatmap** — obs × action-dim grid (IG), Compute button runs the engine on a background thread.
- **Counterfactual** — preset patches + before/after action means. Shipped presets: "Zero control surfaces" (elevator/aileron/rudder set to the channel's normalized zero) and "Zero mission features" (channels 19..obs_dim). Not shipped: zero-wind, zero-AoA, nominal presets, and custom channel edits (there is no channel index/value entry field).
- **Violations** — per-rule counts over iterations (chartable trend). Not shipped: the offending-steps list, jump-to-frame from the chart, and the Flight-tab violation overlay.
- **Narrative + Export** — episode/run Markdown or HTML (§5.6).

### 5.6 Narrative & Export (post-attribution)

Template-based: Overview (duration, outcome, phases) · Key Decision Points (top-5 sampled steps, with top-3 drivers) · Rule conformance (per-rule violation counts plus a rule catalog with severity and description) · Anomalies (entropy spikes, extreme states). Exporters: Markdown (tables) and standalone HTML in v1; PDF (`printpdf` + `plotters`) post-v1.

**Shipped vs planned (2026-12-06):** shipped — all four sections, Markdown + HTML. Key Decision Points lists the first ≤5 trace samples in stored order; it is not ranked by |attribution| × |reward delta|, and no charts are embedded (`svg_bars` exists but is unreferenced). The `attributions` parameter is threaded through both signatures and always passed empty — an unimplemented input that makes the feature look wired.

### 5.7 Surrogate Rule Extraction (post-v1)

Minimal CART (no `linfa`): shallow tree per action dim over stored obs/actions; rules shown with support/purity; complements the conformance checker ("what it does" vs "what it must do").

---

## 6. Implementation Phases (revised, honest)

| Phase | Scope | Est. |
|---|---|---|
| 0 | Telemetry v2: DecisionTrace + ConformanceSummary + manifest feature_names + name tables in contracts.rs | 1–2 d |
| 1 | Stream v3: obs.bin sidecar + per-episode obs files + manifest fields | 1–2 d |
| 2 | Trainer: tracer.rs (grad×input, per-algo targets), conformance evaluator, config, tests | 2–3 d |
| 3 | rl_agent `explain` feature: checkpoint/normalizer load, Engine, IG, saliency, counterfactual | 3–4 d |
| 4 | rl_dash Explain tab v1: Quick Rationale, heatmap, counterfactual, violations panel + Flight overlay | 3–4 d |
| 5 | Narrative + Markdown/HTML export | 2–3 d |
| 6 | Post-v1: KernelSHAP, CART rules, PDF export, env re-simulation for legacy runs | open |

**v1 = Phases 0–5: ~12–18 working days.** Full design including post-v1 items: ~3.5–5 weeks. Phases 3–5 parallelize after 0–2 land.

---

## 7. Open Questions (defaulted; override anytime)

Q1 feature names: static from contracts.rs in run.json ✓ · Q2 IG baseline: mean obs from obs.bin ✓ · Q3 SHAP background: 200 (post-v1) ✓ · Q4 CART: minimal hand-rolled (post-v1) ✓ · Q5 PDF: printpdf, post-v1 ✓ · Q6 counterfactual: presets + custom ✓ · Q7 Flight-tab saliency: precompute per loaded episode ✓ · **Q8 guideline metrics: Frame-field whitelist (agl, roll, pitch, airspeed, throttle, g_load, phase, …)** ✓

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| IG interactivity on CPU | Cache per episode; 20-step default; saliency fallback; background thread |
| Normalizer drift vs stored obs | Non-issue for stored obs (already normalized); documented approximation for counterfactual patches |
| Schema break for external consumers | v2 fields optional + skip_serializing_if; stream.json v3 with stride validation; CHANGELOG entry |
| Spurious conformance rules / crashes from bad TOML | Strict parse (fail at startup), metric whitelist, violation caps |
| Surrogate rules overfit noise (post-v1) | Min support 1%, purity >0.7, display confidence |
| rl_dash binary size from rl_agent dep | Feature-flagged; only `explain` API pulled in |

---

## 9. Success Criteria — Status After Remediation (2026-12-06)

Checked off against a verification command, not a recollection. Gates:
`cargo fmt --all --check`, `cargo clippy -p rl_agent --all-targets -- -D
warnings` (and the same with `--features explain`), `cargo clippy -p rl_dash
--all-targets -- -D warnings`, `cargo test -p rl_agent -q`, `cargo test -p
rl_agent --features explain -q`, `cargo test -p rl_dash -q`.

- [x] New training runs emit v2 `decision_trace` (+ `conformance` when
  guidelines enabled). Proven end to end in `rl_agent/tests/trace_cli.rs`,
  which runs the real binary. The trace runs before `agent.update`
  (`trainer::tests::decision_trace_runs_before_the_update`).
- [x] `obs.bin` + per-episode obs files stream for new runs; old runs are
  unaffected (frame layout unchanged, readers accept v2 and v3).
  `trainer::tests::observer_writes_the_normalized_obs_sidecar_for_every_frame`.
- [x] Explain tab Quick Rationale is instant — it reads telemetry already in
  memory. The IG heatmap runs on a worker thread
  (`explain::tests::heatmap_failure_clears_the_computing_flag_and_reports_the_error`).
- [x] Conformance checker flags seeded violations in a test run.
  `trace_cli::training_run_emits_trace_and_conformance` asserts a rule fires
  and that its severity and description reach telemetry.
- [x] Guidelines work retroactively on existing runs (frames-only path) — the
  evaluator reads `stream::Frame` fields only. **As an API:** yes.
  `Guidelines::evaluate` is frames-only and can be pointed at an old run.
  **In the dashboard:** no — no control re-runs it, so the Violations panel
  shows only what `metrics.jsonl` recorded, and a pre-remediation run reads
  "No conformance data in this run.".
- [x] Markdown/HTML export opens cleanly. `explain::tests::export_writes_markdown_and_html`
  plus `export::tests::*` cover escaping, table closure and balanced inline
  markup.
- [x] `cargo test -p rl_agent -q` / `--features explain` / `-p rl_dash -q` green;
  IG correctness has a real finite-difference check and an
  integrated-gradients completeness check.

### Not shipped in this pass

- **Per-step attribution tooltips.** The heatmap cell is one summed IG number
  per (episode step, action dimension), not a per-feature value.
- **KernelSHAP, CART surrogates, PDF export.** §5.6/§5.7 remain post-v1.
- **Retroactive heavy attribution on pre-v3 runs.** Only conformance works
  retroactively; attribution needs `obs.bin`, which does not exist for runs
  recorded before this change. The UI states that rather than substituting a
  different computation.
- **Terrains in `agl`.** The AGL channel is still flat-datum, exactly.

### Acceptance checklist (retired)

The unchecked box list that closed the first draft of this section survived the
rewrite above and contradicted it — it still asserted that nothing had shipped.
Every one of its criteria is now covered by the status list above, with the
command that verifies it, so the duplicate is removed rather than ticked
retrospectively. One sub-claim in it was never measured and is not claimed
here: the IG heatmap's 5-second bound for 20 steps × 35 obs × 4 action dims. It
is known to run on a worker thread (`explain::tests::
heatmap_failure_clears_the_computing_flag_and_reports_the_error`), and known to
be correct, but no test asserts a wall-clock budget.

---

## 10. File Map

```
rl_agent/
├── src/
│   ├── telemetry.rs        # + DecisionTrace, ConformanceSummary, schema v2
│   ├── tracer.rs           # NEW: grad×input sampler + conformance evaluator
│   ├── stream.rs           # stream v3: obs sidecar, manifest fields
│   ├── explain/            # NEW, feature "explain"
│   │   ├── mod.rs          #   Engine::load / ig / saliency / counterfactual
│   │   ├── ig.rs           #   Integrated Gradients
│   │   └── shap.rs         #   (post-v1) KernelSHAP
│   ├── guidelines.rs       # NEW: TOML parse/validate, metric whitelist
│   └── contracts.rs        # + feature name tables
├── guidelines/default.toml # NEW: starter rule set

rl_dash/
├── src/
│   ├── model.rs            # + parse decision_trace / conformance / feature_names
│   ├── explain/            # NEW: tab UI, background jobs, narrative, export
│   └── main.rs             # + tab wiring; Cargo.toml + rl_agent dep (features.explain)
```

---

**Next step:** approval → `writing-plans` skill for the implementation plan.
