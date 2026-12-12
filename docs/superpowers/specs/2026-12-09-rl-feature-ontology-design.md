# RL Feature Ontology & Decision Explanation — Design Spec

**Project:** ProjectRAPTORM86
**Date:** 2026-12-09
**Status:** Implemented (2026-12-10)
**Scope:** A + B. A semantic ontology tree over observation channels, feeding a
pre-deployment assurance surface (A) and a post-incident forensics surface (B),
both over the explain pipeline that already ships.

---

## 1. Intent & Why

A trained UAV policy is a black box in the sense that matters for aviation:
when it rolls, pitches, yaws or throttles, nobody can reconstruct *why* in terms
the accountable people understand. The engine can already say
`baro_altitude (+0.31)`; that is a number attached to a sensor name, not an
explanation a safety reviewer or an investigator can reason about.

This feature adds the missing semantic layer: a **versioned ontology tree** that
maps every observation channel to an aircraft-domain concept, and rolls the
existing attribution up that tree so a decision is explained as
"Air data drove this, mainly baro_altitude" instead of a flat list of 35 names.

Two consumers share one offline core:

- **A — Pre-deployment assurance.** A safety reviewer asks: what does this
  policy rely on, is that reliance stable, and does it stay inside the rules?
  Needs concept-level coverage across runs and versioned, reproducible evidence.
- **B — Post-incident forensics.** An investigator asks: at time *t* of this
  flight, why did it do that? Needs a per-decision card and a timeline of
  notable decisions, joined to phase and conformance violations.

Both are offline. There is no live/in-flight inference path in this project, and
this design does not add one.

### Why this is the "proper" version

The existing Explain tab is not wrong; it is unlabelled. Integrated Gradients
already computes faithful, signed per-channel attribution. What is missing is
the contract between those 35 channels and the domain vocabulary (attitude, air
data, power, navigation, capture), plus the safeguards that stop an explanation
from claiming more than it computed. The ontology is that contract. A learned
CART surrogate (spec §5.7) is a different, later feature; mission phases are a
view inside this tree, not a separate hierarchy.

---

## 2. Goals, Non-Goals, Anti-Goals

### Goals

- **G1 — Versioned ontology as data.** A TOML ontology maps every observation
  channel to exactly one leaf of a concept tree. Structural and coverage errors
  fail at load with the offending id or channel. No silent unmapped bucket.
- **G2 — Pure, deterministic roll-up.** Given feature names and per-channel
  attribution, produce per-node **net** (signed sum) and **magnitude** (sum of
  absolute values), plus coverage. Same input → byte-identical output.
- **G3 — One core, three surfaces.** The same `AttributeTree` feeds Quick
  Rationale, the Explain tab's interactive views, and the exported report.
- **G4 — Assurance surface (A).** An episode concept summary ranked by
  magnitude, a run-level concept-reliance trend from trace samples, and an
  exportable, versioned evidence report.
- **G5 — Forensics surface (B).** A per-decision card for any
  `(episode, step, action dimension)` with the concept tree, raw channels,
  phase, entropy, policy mean, and conformance violations at that step; plus a
  timeline of notable decisions.
- **G6 — Provenance on every artifact.** Ontology version + content hash,
  checkpoint directory + digest, run id, git commit, attribution method, IG
  steps, baseline, episode/step/dimension.
- **G7 — Honest fidelity labels.** Full IG vectors are labelled complete;
  top-k telemetry traces are labelled partial and scoped to the joint taken
  action. No source is ever presented as another.
- **G8 — Backward compatible.** Telemetry schema, `frames.bin`, `obs.bin`, and
  `stream.json` do not change. Old runs parse. External consumers (Godot) are
  untouched.

### Non-Goals

- **NG1 — Certification.** This supports an assurance argument; it does not
  certify a policy, prove safety, or establish causation from attribution.
- **NG2 — New ML.** No CART, KernelSHAP, or surrogate rule extraction in v1.
  The design leaves room for §5.7 to attach rules to ontology nodes later.
- **NG3 — Live transparency.** No in-flight or real-time inference path.
- **NG4 — LLM narratives.** Template text only.
- **NG5 — Telemetry schema change.** No new fields in `metrics.jsonl`; the
  ontology is applied at read/explain time.
- **NG6 — Per-channel counterfactual editing.** The existing preset-only
  limitation stands.

### Anti-Goals

- **AG1 — No hidden channels.** Every channel in the active contract is mapped
  exactly once. An unmapped channel is a load error.
- **AG2 — No borrowed credibility.** A partial source (top-k trace) must never
  be rendered or exported as a complete attribution.
- **AG3 — No breakage.** Old runs, pre-v3 observation sidecars, and the Godot
  panel keep working.
- **AG4 — No Burn in new places.** The ontology and roll-up live in `rl_agent`
  without requiring the `explain` feature; `rl_dash` already depends on
  `rl_agent`.

---

## 3. Constraints (verified against the codebase)

| Constraint | Impact |
|---|---|
| Observation contracts: 19 avionics channels, 35 mission channels (`contracts.rs`); `Engine::load` rejects any other width | The ontology must bind to one of the two known feature-name sets and reject anything else. |
| Feature names live in `contracts.rs` (`AVIONICS_FEATURE_NAMES`, `MISSION_FEATURE_NAMES`) | The ontology maps **by name**, not index, so channel order can change without silently re-labelling. |
| IG/saliency attributions are signed and per action dimension; values can cancel | Nodes carry both net and magnitude; summaries rank by magnitude and show net. |
| Telemetry trace top-k is `log_prob.sum_dim(0)` of the taken action (`ppo.rs`), summed across all four dims | The trace tree is labelled "taken action, all dimensions" and is never shown as per-dimension. |
| The IG heatmap is per action dimension and computed from full observation vectors | The decision card and concept summary use the per-dimension full source. |
| `HeatmapMsg` currently carries only summed cells (`Vec<Vec<f32>>`) | The decision card needs per-feature values; the worker message must retain them. An episode at 2 000 steps × 4 dims × 35 channels is ≈1.1 MB of `f32`, so storing it is acceptable. |
| `obs.bin` stores post-normalization observations; the dashboard IG baseline is the episode mean | Provenance records the baseline kind; the decision card labels it. |
| Frames carry `(iteration, step, episode)` (`Sample` in `flight/wire.rs`). `ConformanceSummary.violating_steps` is `(rollout step, rule)` inside a metrics record that carries the `iteration`. `ObsRecord.step` is written as the rollout step (`trainer/run.rs:531`) although its doc comment says "within the episode". | Violations join on `(record iteration, step)` to a frame, then filter by that frame's episode. Correct the misleading `ObsRecord.step` comment while implementing. Heatmap `row_steps` are rollout steps, so they join to frames directly. |
| Reports are expected to be byte-identical for identical inputs (`narrative.rs` test) | No generation timestamp in the body; stable ordering; deterministic hashing. |
| `rl_dash` depends on `rl_agent` with `explain`; `rl_agent` already owns name tables, guidelines, and the engine | Ontology + roll-up belong in `rl_agent`; UI and export stay in `rl_dash`. |
| Feature names can be absent from an old manifest | The explain path falls back to the engine's `feature_names_for(obs_dim)`; Quick Rationale from a manifest without names says so instead of guessing. |

---

## 4. Approaches Considered

| Approach | Verdict |
|---|---|
| **A: Semantic feature ontology + attribution roll-up (chosen)** | Reuses the existing engine, name tables, and export path; deterministic; no new ML; works on every run that has traces or an obs sidecar. |
| B: Learned decision-tree surrogate (CART) | Post-v1. Needs stored observations, enough samples, support/purity tuning, and an overfit story. It describes the policy statistically but does not make the existing attribution readable. |
| C: Mission-phase hierarchy | Folded into A as an annotation (phase shown on the decision card and in reports). A separate hierarchy would duplicate what frames already record. |

C and B remain compatible with A: phase is a node label/annotation, and learned
rules can later hang off ontology nodes. They are not built in v1.

---

## 5. Design

### 5.1 Module layout

```
rl_agent/src/
├── ontology.rs        # NEW: model, validation, binding, roll-up (always compiled)
└── ontology/
    └── uav.toml       # NEW: default ontology, embedded with include_str!

rl_dash/src/explain/
├── ontology_view.rs   # NEW: tree / summary / decision-card rendering
├── provenance.rs      # NEW: stable hashes + provenance assembly
├── narrative.rs       # + concept sections, provenance, limitations
├── export.rs          # unchanged renderer; report content grows
└── explain.rs         # + heatmap full attributions, selection, notable steps
```

`rl_dash/src/explain.rs` is currently a file module with `pub mod export;
pub mod narrative;` at the bottom. `ontology_view` and `provenance` follow the
same pattern.

### 5.2 Ontology data model

Authored TOML is a flat list of nodes with `parent` links. Flat lists are easier
to validate and diff than nested tables, and let a node's contract be declared
once.

```toml
# rl_agent/ontology/uav.toml
version = "uav.ontology.v1"

[[node]]
id = "policy_input"
label = "Policy input"
contract = "avionics"

[[node]]
id = "vehicle"
label = "Vehicle state"
parent = "policy_input"
contract = "avionics"

[[node]]
id = "vehicle.rates"
label = "Attitude & rates"
description = "Body-axis angular rates and linear acceleration"
parent = "vehicle"
contract = "avionics"
channels = ["gyro_p", "gyro_q", "gyro_r", "accel_x", "accel_y", "accel_z"]

# ... one leaf per concept ...

[[node]]
id = "mission"
label = "Mission"
parent = "policy_input"
contract = "mission"

[[node]]
id = "mission.pickup"
label = "Pickup guidance"
parent = "mission"
contract = "mission"
channels = ["pickup_distance", "pickup_bearing_sin", "pickup_bearing_cos", "pickup_altitude_error"]
```

```rust
// rl_agent/src/ontology.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contract { Avionics, Mission }

#[derive(Debug, Clone, Deserialize)]
struct NodeDef {
    id: String,
    label: String,
    #[serde(default)] parent: Option<String>,
    #[serde(default)] description: Option<String>,
    #[serde(default)] contract: Option<Contract>,
    #[serde(default)] channels: Vec<String>,
    /// Advisory links to guideline rule ids. Never points into telemetry;
    /// rendered only when the run's catalog contains the id.
    #[serde(default)] rules: Vec<String>,
}

pub struct Ontology { /* version, nodes, root index, source hash */ }

impl Ontology {
    pub fn embedded() -> Result<Self, String>;
    pub fn parse_str(source: &str) -> Result<Self, String>;
    pub fn load(path: &Path) -> Result<Self, String>;
    pub fn version(&self) -> &str;
    pub fn content_hash(&self) -> u64;              // FNV-1a 64 of source
    pub fn bind(&self, feature_names: &[String]) -> Result<BoundOntology, String>;
}
```

The implemented `BoundOntology` **owns** its compiled adjacency (no lifetime
parameter) so the dashboard can cache it beside the ontology it came from
without a self-referential borrow. The `&self`-borrowing form sketched above
would force the UI to re-bind every frame.

**Validation at parse time** (all errors name the offending value):

1. Non-empty `version`.
2. Unique node `id`; non-empty `id` and `label`.
3. Every `parent` exists; exactly one root; no cycles.
4. A node is either a **leaf** (`channels` non-empty, no children) or an
   **internal** node (`channels` empty, at least one child). Mixed nodes error.
5. A channel appears in at most one leaf across the whole file.
6. `contract` defaults to `avionics`; children may not be in an inactive
   contract under an active parent without the contract being explicit.
7. `rules` are advisory; no load-time validation against guidelines (the
   guideline file is run-specific).

**Binding to a run** (`bind`):

- Derive the active contract set from `feature_names`: exactly the 19 avionics
  names → avionics; exactly the 19 + 16 mission names → avionics + mission.
  Any other set is an error naming the length.
- Deactivate every node whose explicit contract is not active. A deactivated
  subtree is dropped whole.
- Every active leaf channel must be in `feature_names`; a typo or contract
  mismatch errors with the channel and node id.
- Every feature name must be covered by exactly one active leaf. Missing names
  are listed (not one at a time); duplicates cannot occur by parse rule 5.
- Return a `BoundOntology` with the compiled adjacency, `channel → leaf` map,
  and active flags. The ontology is bound once per run/width, not per frame.

### 5.3 Default ontology content

One file, two contracts, a single root. The mission contract is the superset;
the avionics run drops the mission subtree at bind time, so there is no second
file to drift.

```
policy_input
├── vehicle                         [avionics]
│   ├── vehicle.rates               gyro_p, gyro_q, gyro_r, accel_x, accel_y, accel_z
│   ├── vehicle.air_data            baro_altitude, airspeed_indicated
│   ├── vehicle.position            gps_north, gps_east, gps_altitude, gps_fix_quality
│   ├── vehicle.power               battery_voltage, battery_capacity_pct, actual_esc_output
│   └── vehicle.actuation           actual_elevator_deg, actual_aileron_deg, actual_rudder_deg
├── context                         [avionics]  sim_time
└── mission                         [mission]
    ├── mission.pickup              pickup_distance, pickup_bearing_sin, pickup_bearing_cos, pickup_altitude_error
    ├── mission.return              home_distance, home_bearing_sin, home_bearing_cos
    ├── mission.capture             capture_dwell, horizontal_offset, vertical_offset
    ├── mission.guidance_errors     bearing_rate, climb_rate, speed_target_error
    └── mission.state               phase, speed_margin, time_remaining
```

Advisory rule links in the default file: `vehicle.actuation → bank-near-terrain`
and `stall-margin`; `vehicle.power →` any battery rule present; `mission.capture
→` any capture rule present. Links render only if the run's catalog contains
the id, so a custom guideline set never produces dangling labels.

A test asserts the default ontology covers exactly the contract tables: every
name in `AVIONICS_FEATURE_NAMES` and `MISSION_FEATURE_NAMES` appears exactly
once.

### 5.4 Roll-up semantics

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Complete,
    Partial { present: usize, total: usize },
}

#[derive(Debug, Clone)]
pub struct ChannelValue { pub name: String, pub value: f32 }

#[derive(Debug, Clone)]
pub struct NodeValue {
    pub id: String,
    pub label: String,
    pub description: Option<String>,
    pub rules: Vec<String>,
    /// Signed sum of the present leaf attributions in this subtree.
    pub net: f32,
    /// Sum of absolute leaf attributions in this subtree.
    pub magnitude: f32,
    pub coverage: Coverage,
    pub children: Vec<NodeValue>,
    /// Non-empty only for leaves.
    pub channels: Vec<ChannelValue>,
}

#[derive(Debug, Clone)]
pub struct AttributionTree {
    pub root: NodeValue,
    /// Attributions whose channel had no ontology leaf (e.g. a malformed trace
    /// index). Surfaced, never folded into a concept.
    pub unmapped: Vec<(String, f32)>,
    pub coverage: Coverage,
}

impl BoundOntology<'_> {
    pub fn attribute(&self, values: &BTreeMap<String, f32>) -> AttributionTree;
}
```

- **net** answers "which way did this concept push the target"; **magnitude**
  answers "how much did it matter". A node can have near-zero net and large
  magnitude (internal disagreement). Both are always shown; summaries sort by
  magnitude.
- **Coverage** is `present / total` channels *in the active ontology*, computed
  per node and aggregated at the root. Full IG is `Complete`; a top-k trace is
  `Partial { present: 5, total: 19 }`.
- **unmapped** carries any attribution whose name/index has no leaf. The UI and
  report render it as a warning row. This mirrors the existing `f{idx}` honesty
  in `top_driver_labels`; it is not an "other" concept.
- Aggregation is a single recursive walk; no floating-point reordering, so the
  same map yields the same tree.

### 5.5 Attribution sources and fidelity

There are two sources, and they are not interchangeable:

| Source | Target | Scope | Coverage | Used by |
|---|---|---|---|---|
| **Telemetry trace** (`DecisionTrace.topk_features`) | `log_prob.sum_dim(0)` of the **taken action, all dimensions** | top-k channels only | `Partial` | Quick Rationale, run trend |
| **IG heatmap** (`Engine::normalized_ig`) | policy mean of **one action dimension** | all channels | `Complete` | Decision card, episode summary, export appendix |

The trace's target is a joint log-probability, not a per-dimension mean. The UI
must say "taken action (all dims)" anywhere it renders the trace tree, and the
per-dimension selector must not be applied to it. This is a correctness
requirement, not a wording preference.

A tree is rendered with its source label and coverage. A helper returns the
human string, e.g. `"top-k trace, taken action (all dims): 5 of 19 channels"` or
`"IG, pitch command: complete (35 channels)"`.

### 5.6 Surfaces

#### 5.6.1 Quick Rationale (trace, partial, joint)

For each sampled step, in addition to the existing raw drivers:

- Each driver is annotated with its concept path:
  `Air data / baro_altitude (+0.42)`.
- A short **concept roll-up** lists the top three concepts by magnitude, with
  net and magnitude, over the present top-k channels.
- The panel header carries the source/coverage label and "taken action (all
  dims)".

The existing `top_driver_labels(trace, names, sample)` keeps its shape and
gains a path-aware sibling so old tests continue to prove the raw path works.

#### 5.6.2 Episode concept summary (A)

Under the heatmap, a summary for the selected action dimension:

- Sum each leaf's `magnitude` across every computed step, roll it up the tree,
  and rank the top-level concepts. The root's net/magnitude is shown too.
- A row per concept: label, magnitude bar, net, coverage.
- Header: method, IG steps, baseline, episode, action dimension, step count.

This is the "what does this policy rely on for this episode" answer. It is
computed from the same full IG data the heatmap already produces, so it adds no
new engine work.

#### 5.6.3 Run-level concept trend (A)

From the per-iteration `DecisionTrace`, compute for each iteration the summed
magnitude per top-level concept over its trace samples, normalized by the number
of samples. Plot one line per concept across iterations. The panel is labelled
**"top-k trace, taken action (all dims) — partial"**, and it is explicitly a
trend, not a complete attribution. A run with no traces says so.

This is the stability question a reviewer asks ("does this policy keep relying
on the same cues?"), answered with data that already exists.

#### 5.6.4 Decision card (B)

The heatmap worker retains per-feature IG values, not just the summed cell:

```rust
struct HeatmapData {
    data: Vec<Vec<f32>>,                    // [step][dim] summed, unchanged
    full: Vec<Vec<Vec<f32>>>,               // [step][dim][channel], new
    feature_names: Vec<String>,             // new
    episode: u32,                           // new
    action_labels: Vec<String>,
    row_steps: Vec<u32>,
}
```

At ~1.1 MB for a 2 000-step mission episode, this is cheap; it is the attribution
the card needs. Clicking a heatmap cell selects `(row step, action dim)` and
opens the card:

- Identity: episode, rollout step, action dimension, phase (joined from the
  frame by `(episode, step)`).
- Policy: entropy, policy mean for that dimension (from the trace sample when the
  step is traced; otherwise "not traced").
- The concept tree, expandable: every node shows label, net, magnitude, and
  coverage; leaves show the raw channel and its signed value.
- Conformance: violations recorded at that step, with rule severity and
  description from the catalog, plus any rule links on the node.
- Source label: "IG, <action> command: complete".

The card renders from `AttributionTree` only; it performs no attribution math.

#### 5.6.5 Notable decisions timeline (B)

A compact list above the card, each entry jumping into the card. Every entry
carries `(iteration, rollout step, episode)` and the rule that produced it:

- **Entropy spikes** — from the *selected iteration's* `DecisionTrace`, filtered
  to `sample_episodes == selected episode`, using the existing
  `entropy > 2× mean` rule. The entry keeps the trace's `sample_episodes` and
  `sample_steps` (rollout step). It opens the card only when a heatmap row with
  that `(episode, rollout step)` exists; otherwise it is shown as "no stored
  observation at this step", never as a different step.
- **Conformance violations** — the record's `iteration` is part of the key.
  A violation `(step, rule)` in the record for iteration *i* joins to a frame
  with `frame.iteration == i && frame.step == step`; the matching frame's
  `episode` selects the episode. Filtering on `step` alone is forbidden because
  rollout step numbers restart each iteration. A violation whose frame is no
  longer on disk is listed as "unplaced (iteration *i*, step *s*)".
- **Largest concept magnitudes** — the top N steps by root magnitude for the
  selected dimension, when the heatmap is computed.

No new detector is introduced. Entropy entries need a trace; violation entries
need a frame; magnitude entries need computed IG. The list renders whichever
sources exist and states which one each entry came from. Entries that cannot be
placed on the timeline are shown as unplaced rather than guessed. The selected
episode's frames are loaded once and cached for the join, keyed by episode.

### 5.7 Export and provenance

The report grows five sections (Provenance, Concept Summary, Key Decision
Points, Decision Appendix, Limitations). The existing renderer
(`export::to_html`) is unchanged; the Markdown generator gains content.

```rust
pub enum SourceKind { Trace, IntegratedGradients }

pub struct SourceProvenance {
    pub source: SourceKind,
    pub method: String,                 // "grad_input" | "integrated_gradients"
    pub ig_steps: Option<usize>,
    pub baseline: BaselineKind,         // Zero | EpisodeMean | Absent
    pub coverage: Coverage,
    /// Human scope, e.g. "taken action (all dims), top-k".
    pub scope: String,
}

pub struct Provenance {
    pub run_id: String,
    pub git_commit: Option<String>,
    pub checkpoint_dir: String,
    pub checkpoint_digest: Option<String>,   // FNV-1a 64, hex
    pub ontology_version: String,
    pub ontology_digest: String,             // FNV-1a 64, hex
    pub episode: u32,
    pub action_dim: Option<usize>,
    /// Only the sources actually used by this report, one entry per source.
    pub sources: Vec<SourceProvenance>,
}
```

- **`## Provenance`** — the fields above, stable and sorted. No wall-clock
  generation time, so two exports of the same inputs are byte-identical.
- **Sources are plural on purpose.** A trace-only export records one
  `Trace` source: `method = "grad_input"`, `ig_steps = None`,
  `baseline = Absent`, `coverage = Partial { .. }`, scope "taken action (all
  dims), top-k". A heatmap-backed export adds an `IntegratedGradients` source:
  `method = "integrated_gradients"`, `ig_steps = Some(n)`,
  `baseline = EpisodeMean`, `coverage = Complete`, scope "<action> command,
  full". A mixed report lists both and each section names the source it used;
  this is what keeps the report honest when key points come from telemetry but
  the concept summary comes from IG.
- **`## Concept Summary`** — the episode summary from §5.6.2, or an explicit
  "compute the heatmap first; this run has no stored attributions" line.
- **`## Key Decision Points`** — the existing table gains a **Concept** column
  (the top driver's full path) and the rationale sentence names the concept path.
- **`## Decision Appendix`** — for notable steps, the concept tree as nested
  Markdown bullets with net/magnitude. Uses the same `AttributionTree` values as
  the card.
- **`## Limitations`** — attribution is not causation; trace sources are
  partial; the report supports assurance but does not certify the policy.

Hashing: a small FNV-1a 64 implementation in `provenance.rs` (no new
dependency). The checkpoint digest walks regular files in the checkpoint
directory in sorted order, hashing `name + length + bytes`; if the total exceeds
64 MiB it records size-only with an explicit note. The ontology digest comes from
`Ontology::content_hash()`.

`write_episode_reports` and `build_episode_report` take a `ReportContext` struct
instead of eight positional arguments:

```rust
pub struct ReportContext<'a> {
    pub run_dir: &'a Path,
    pub title: &'a str,
    pub frames: &'a [Sample],
    pub feature_names: &'a [String],
    pub trace: Option<&'a DecisionTrace>,
    pub violations: &'a [(u32, String)],
    pub catalog: &'a [RuleMeta],
    pub attributions: &'a [(u32, Vec<f32>)],
    pub action_dim: Option<usize>,
    pub ontology: Option<&'a BoundOntology>,
    pub provenance: &'a Provenance,
}
```

The `attributions` parameter already exists and is always passed empty; this
feature finally supplies it from the computed heatmap. Its contract, fixed here
so the report and the decision card build identical trees:

- Each tuple is `(rollout step, per-channel IG vector)` for **exactly the
  selected `action_dim`**; `action_dim` is `Some(d)` iff `attributions` is
  non-empty.
- The vector is `feature_names.len()` wide (`obs_dim` for the bound run), with
  no padding and no reordering.
- Entries are sorted by rollout step, one entry per computed heatmap row in the
  episode. There are no per-dimension sums and no pre-filtering to notable
  rows; notable selection happens after roll-up.
- Keys are rollout steps (the same key as `frames[].step` and heatmap
  `row_steps`), not episode-relative indices.

If `attributions` is empty, `action_dim` is `None` and the concept sections say
so rather than fabricating. This is the only shape the export path builds from
`HeatmapData.full`.

### 5.8 UI state and data flow

```
RunModel (records, manifest)
   │
   ├─ trace samples ──► BoundOntology.attribute(topk map) ──► Quick Rationale (partial, joint)
   │                                                       └─► run concept trend (partial, joint)
   │
   └─ heatmap worker ──► full IG [step][dim][channel] ──► AttributionTree per (step, dim)
                                                         ├─► episode summary (complete, per dim)
                                                         ├─► decision card (complete, per dim)
                                                         └─► export appendix (complete, per dim)
```

- The ontology is parsed once (embedded default unless the user supplies a
  path) and bound once per run/feature-name width. The Explain tab gains an
  "Ontology" path field; an invalid path shows the load error and falls back to
  the flat view, never to a guessed tree.
- The heatmap worker's message grows but its threading contract does not: Burn
  tensors still never cross the thread boundary. The worker returns plain
  vectors.
- `poll_results` stores `full` alongside the summed cells; existing tests that
  construct `HeatmapMsg` are updated.

### 5.9 Backward compatibility

- No telemetry, frame, obs, or stream-schema change.
- Runs without an obs sidecar still get Quick Rationale and the trace tree.
- Runs before feature names reached `run.json` fall back to the engine's name
  table when a checkpoint is available; Quick Rationale without a checkpoint
  says "no feature names in this run" and renders the flat list.
- The default ontology is additive; a run with an unknown observation width
  already fails in `Engine::load`, and binding fails with the width named.

---

## 6. Implementation Phases

| Phase | Scope | Est. |
|---|---|---|
| 0 | `ontology.rs`: model, validation, binding, roll-up, default TOML, FNV hash; unit tests | 2 d |
| 1 | `rl_dash` Quick Rationale concept paths + ontology loading; trace concept roll-up; tests | 1 d |
| 2 | Heatmap worker retains full attributions; decision card + episode summary; tests | 2 d |
| 3 | Notable decisions timeline; run-level concept trend; tests | 1–2 d |
| 4 | Export: `ReportContext`, provenance, concept summary, decision appendix, limitations; determinism tests | 1–2 d |
| 5 | Docs (`rl_explainability_guide.md`, README), CHANGELOG, full gate run | 1 d |

**v1: ~8–10 working days.** Phases 1–4 are independent after 0 lands; the
decision card and export both consume phase 2's full-attribution payload.

---

## 7. Testing Strategy

**Ontology (`rl_agent`, no `explain` feature needed):**

- Embedded default parses and binds to 19 and 35.
- Default covers every name in `AVIONICS_FEATURE_NAMES` and
  `MISSION_FEATURE_NAMES` exactly once.
- Rejects: duplicate id, missing parent, cycle, multiple roots, leaf with
  children, internal node with channels, channel in two leaves, unknown
  channel, missing channel (all listed), wrong width.
- `bind` drops the mission subtree for 19 and keeps it for 35; a mission
  channel in an avionics leaf errors on the 19-binding.

**Roll-up:**

- net/magnitude arithmetic on a hand-built three-level tree.
- Cancellation: `+0.5` and `-0.5` in one concept → net 0, magnitude 1.
- Coverage: complete from a full vector; partial from a 5-entry top-k map.
- Unmapped channel is returned in `unmapped`, never folded into a concept.
- Determinism: same map twice → identical tree; child order is declaration
  order.
- FNV hash is stable across parses of the same source.

**`rl_dash`:**

- Quick Rationale path annotation uses the ontology; a missing ontology falls
  back to raw names.
- Episode summary ranks by magnitude and reports coverage.
- Decision card data selection picks the right `(step, dim)` slice from `full`.
- Violation join: the same rollout step number in two iterations resolves to
  only the frame whose `iteration` matches the conformance record; a violation
  with no matching frame is reported unplaced, never matched by step alone.
- Notable timeline: entropy spikes are filtered to the selected episode and
  never mix samples from another episode; an unplaceable entry is labelled.
- Export contains Provenance, Concept Summary, a Concept column, and
  Limitations; a mixed report lists both sources; two exports of the same
  inputs are byte-identical.
- Attribution payload: export consumes `(rollout step, per-dim channel vector)`
  for the selected dimension only, sorted by step.
- A run without computed attributions exports the explicit "unavailable" line,
  not an empty table.
- Existing `HeatmapMsg` / `top_driver_labels` tests updated for the new fields.

**Gates:**

```
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo test -p rl_agent -q
cargo test -p rl_agent --features explain -q
cargo test -p rl_dash -q
```

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Signed cancellation makes a concept look unimportant | Always show net **and** magnitude; rank by magnitude; document the distinction in the UI and report. |
| Top-k trace misread as full attribution | Source/coverage label on every trace view; trace scoped to "taken action (all dims)"; never per-dimension. |
| Rollout step numbers repeat across iterations | Conformance joins on `(iteration, step)` then filters by frame episode; violations without a frame stay unplaced; collision test. |
| Ontology drifts from contract tables | Load-time exact coverage; default-coverage test; binding errors name the channel and node. |
| A typo hides a channel | Duplicate/missing/unknown channel checks fail loudly; no "other" bucket. |
| Full IG storage grows with episode length | ≈1.1 MB for a 2 000-step × 4-dim × 35-channel episode; measured and documented. |
| Reports stop being byte-identical | No generation timestamp; declaration-order nodes; sorted provenance; FNV hashes stable. |
| Over-reading by a reviewer/regulator | Limitations section in every export; explicit "not a certification" language. |
| Legacy runs lack names or obs | Explicit fallbacks and "unavailable" messages; no substituted computation. |

---

## 9. Open Questions (defaulted; override anytime)

- **Q1 — One file or two?** One `uav.toml` with `contract` tags on nodes; the
  mission subtree is dropped at bind time. Defaulted: one file, no drift.
- **Q2 — Hash algorithm?** FNV-1a 64 implemented locally; no new dependency.
  Defaulted: FNV-1a.
- **Q3 — Store full IG in the UI?** Yes; ~1.1 MB per mission episode. Defaulted:
  store.
- **Q4 — Rule links validated at load?** No; guideline sets are run-specific.
  Links render only when the run's catalog contains the id. Defaulted: advisory.
- **Q5 — Report timestamp?** None, to preserve byte-identical exports.
  Defaulted: no timestamp.
- **Q6 — Ontology override UI?** A path field in the Explain tab, seeded to
  "embedded". Defaulted: field + embedded fallback.
- **Q7 — Node order?** Declaration order. Defaulted: declaration order.

---

## 10. What's Left to the Builder

- Choose the exact node labels/descriptions and advisory rule tags; the tree
  shape above is the contract, the wording is yours.
- Choose the egui layout for the tree, the summary bars, and the notable-step
  list; the data types are fixed.
- Choose the top-N magnitude threshold for the notable-decisions list and state
  it in the UI.
- Decide whether the run concept trend normalizes per sample or per iteration;
  either is honest if labelled.
- Tune the checkpoint-digest cap and the size-only note.
- Add the ontology path field's persistence if the session config supports it.

---

## 11. See Also

- [`docs/rl_explainability_guide.md`](../rl_explainability_guide.md) — the
  shipped explain pipeline this extends.
- [`docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md`](2026-12-04-rl-decision-tracing-design.md)
  — trace schema, obs sidecar, engine targets.
- [`rl_agent/src/contracts.rs`](../../rl_agent/src/contracts.rs) — feature name
  tables the ontology must cover.
- [`rl_agent/src/guidelines.rs`](../../rl_agent/src/guidelines.rs) — rule ids
  the ontology links to.
