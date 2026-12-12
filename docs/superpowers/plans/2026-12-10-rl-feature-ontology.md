# RL Feature Ontology & Decision Explanation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every policy decision a versioned, aircraft-domain concept tree whose nodes aggregate the existing per-channel attributions, and expose it through a pre-deployment assurance report and a post-incident decision card.

**Architecture:** A new always-compiled `rl_agent::ontology` module parses a TOML tree, validates exact channel coverage, binds it to a run's feature names, and rolls signed attributions up into per-node net/magnitude/coverage. `rl_dash` consumes that core in three places: Quick Rationale (partial top-k trace), the Explain tab (complete IG per action dimension), and the Markdown/HTML audit export. No telemetry or stream schema changes.

**Tech Stack:** Rust workspace (`rl_agent`, `rl_dash`), `serde`/`toml` already present, `egui`/`egui_plot` already present. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-09-rl-feature-ontology-design.md`

## Global Constraints

- Do **not** change `metrics.jsonl`, `frames.bin`, `obs.bin`, or `stream.json` layouts. Old runs must parse.
- Ontology model, binding, and roll-up live in `rl_agent` and must compile **without** the `explain` cargo feature. UI/export stay in `rl_dash`.
- Every active leaf channel maps to exactly one feature name; every active feature name maps to exactly one leaf. Any mismatch is a load/bind error naming the offending id/channel. No silent “other” bucket.
- A trace attribution is **partial and joint** (`log_prob.sum_dim(0)` of the taken action across all dimensions). An IG attribution is **complete and per action dimension**. Never render one as the other.
- Nodes carry **net** (signed sum) and **magnitude** (sum of absolute values). Rank by magnitude; show both.
- Reports are byte-identical for identical inputs: no wall-clock timestamp, declaration-order nodes, sorted provenance, stable FNV-1a 64 hashes.
- FNV-1a 64 is implemented locally; no new dependency.
- Conventional Commits, one task per commit. Run the task’s tests before committing.
- Full gate at the end: `cargo fmt --all --check`, clippy for `rl_agent` (with and without `explain`) and `rl_dash`, and tests for all three configurations.

## Review Focus

These are the input classes most likely to bite a user. Each has a test in the owning task.

1. **A run with no feature names or an older trace** — Quick Rationale must fall back to raw channel names and say so; it must not guess a tree or panic.
2. **Rollout step numbers repeat across iterations** — conformance violations must join on `(iteration, step)`, then filter by the matched frame’s episode; a step-only join is wrong.
3. **Top-k trace mistaken for a complete attribution** — every trace view is labelled “top-k trace, taken action (all dims) — partial”; the per-dimension selector never applies to it.
4. **A custom ontology typo, duplicate channel, or unknown width** — loading/binding fails loudly with the offending id/channel; nothing is silently dropped.
5. **Opposing attributions inside one concept** — net can cancel to ~0 while magnitude stays large; the UI and report rank by magnitude and show both numbers.

---

## File Structure

| File | Responsibility |
|---|---|
| `rl_agent/src/ontology.rs` | Ontology model, TOML parse/validation, binding to a feature set, roll-up (`attribute`, `attribute_series`), FNV-1a 64. |
| `rl_agent/src/ontology/uav.toml` | Default versioned ontology (embedded with `include_str!`). |
| `rl_agent/src/lib.rs` | Export `pub mod ontology;`. |
| `rl_dash/src/explain.rs` | Explain-tab state, ontology binding, full-IG retention, selection, notable decisions, violation joins, export wiring. |
| `rl_dash/src/explain/ontology_view.rs` | Pure data helpers for the tree: sample/card trees, episode series, concept paths, ranking. |
| `rl_dash/src/explain/provenance.rs` | Provenance structs, stable Markdown, FNV/checkpoint digests. |
| `rl_dash/src/explain/narrative.rs` | Report generator: provenance, concept summary, concept column, decision appendix, limitations. |
| `rl_dash/src/explain/export.rs` | Unchanged renderer. |
| `docs/rl_explainability_guide.md`, `CHANGELOG.md` | User-facing documentation. |

---

### Task 0A: Ontology model, default tree, and validation

**Files:**
- Create: `rl_agent/src/ontology.rs`
- Create: `rl_agent/src/ontology/uav.toml`
- Modify: `rl_agent/src/lib.rs:51-77` (add `pub mod ontology;` after `pub mod normalize;`)
- Test: `rl_agent/src/ontology.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `crate::contracts::{AVIONICS_FEATURE_NAMES, MISSION_FEATURE_NAMES}`.
- Produces: `Contract`, `Coverage`, `ChannelValue`, `NodeValue`, `AttributionTree`, `Ontology::{embedded, parse_str, load, version, content_hash}`, `fnv1a_64`.

- [ ] **Step 1: Create the module with the tests and the module declaration**

Add `pub mod ontology;` in `rl_agent/src/lib.rs` and create `rl_agent/src/ontology.rs` containing only the type stubs needed to compile plus this test module. The tests must fail because parse/validation is not implemented.

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ontology_covers_every_contract_channel_exactly_once() {
        let ont = Ontology::embedded().unwrap();
        assert_eq!(ont.version(), "uav.ontology.v1");
        let mut channels = Vec::new();
        for n in ont.nodes.iter() {
            channels.extend(n.channels.iter().cloned());
        }
        assert_eq!(channels.len(), 35);
        channels.sort();
        channels.dedup();
        assert_eq!(channels.len(), 35, "every channel appears exactly once");
        for name in crate::contracts::AVIONICS_FEATURE_NAMES
            .iter()
            .chain(crate::contracts::MISSION_FEATURE_NAMES.iter())
        {
            assert!(channels.contains(&name.to_string()), "missing {name}");
        }
    }

    #[test]
    fn rejects_duplicate_ids_missing_parents_and_cycles() {
        let dup = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "root"
label = "Again"
"#;
        assert!(Ontology::parse_str(dup).unwrap_err().contains("duplicate node id `root`"));

        let missing = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "nope"
"#;
        assert!(Ontology::parse_str(missing).unwrap_err().contains("unknown parent `nope`"));

        let cycle = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "b"
[[node]]
id = "b"
label = "B"
parent = "a"
"#;
        assert!(Ontology::parse_str(cycle).unwrap_err().contains("cycle"));
    }

    #[test]
    fn rejects_multiple_roots_and_mixed_nodes() {
        let roots = r#"
version = "v1"
[[node]]
id = "r1"
label = "R1"
[[node]]
id = "r2"
label = "R2"
"#;
        assert!(Ontology::parse_str(roots).unwrap_err().contains("exactly one root"));

        let mixed = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["gyro_p"]
[[node]]
id = "b"
label = "B"
parent = "a"
"#;
        assert!(Ontology::parse_str(mixed).unwrap_err().contains("both channels and children"));
    }

    #[test]
    fn rejects_duplicate_unknown_and_misplaced_channels() {
        let dup = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["gyro_p"]
[[node]]
id = "b"
label = "B"
parent = "root"
channels = ["gyro_p"]
"#;
        assert!(Ontology::parse_str(dup).unwrap_err().contains("appears in both"));

        let unknown = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["not_a_channel"]
"#;
        assert!(Ontology::parse_str(unknown).unwrap_err().contains("unknown channel `not_a_channel`"));

        let misplaced = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["pickup_distance"]
"#;
        assert!(Ontology::parse_str(misplaced)
            .unwrap_err()
            .contains("mission channel"));
    }

    #[test]
    fn rejects_a_contract_switch_below_the_root() {
        let src = r#"
version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "v"
label = "Vehicle"
parent = "root"
[[node]]
id = "m"
label = "Mission"
parent = "v"
contract = "mission"
"#;
        assert!(Ontology::parse_str(src)
            .unwrap_err()
            .contains("conflicts with parent"));
    }
}
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_agent ontology::tests -q`
Expected: FAIL to compile (missing `Ontology`, `Contract`, `Coverage`, etc.) or failing assertions. Do not proceed until the failure is about missing behavior, not a typo in the test.

- [ ] **Step 3: Implement the model, parser, and validation**

In `rl_agent/src/ontology.rs`, implement exactly:

```rust
pub const ONTOLOGY_VERSION: &str = "uav.ontology.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Contract { Avionics, Mission }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Complete,
    Partial { present: usize, total: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelValue { pub name: String, pub value: f32 }

#[derive(Debug, Clone, PartialEq)]
pub struct NodeValue {
    pub id: String,
    pub label: String,
    pub description: Option<String>,
    pub rules: Vec<String>,
    pub net: f32,
    pub magnitude: f32,
    pub coverage: Coverage,
    pub children: Vec<NodeValue>,
    pub channels: Vec<ChannelValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttributionTree {
    pub root: NodeValue,
    pub unmapped: Vec<(String, f32)>,
    pub coverage: Coverage,
}

#[derive(Debug, Clone)]
pub struct Ontology { /* version, content_hash, validated nodes, root index */ }

impl Ontology {
    pub fn embedded() -> Result<Self, String>; // include_str!("ontology/uav.toml")
    pub fn parse_str(source: &str) -> Result<Self, String>;
    pub fn load(path: &std::path::Path) -> Result<Self, String>;
    pub fn version(&self) -> &str;
    pub fn content_hash(&self) -> u64; // fnv1a_64(source.as_bytes())
}
```

Internal validated node: `id`, `label`, `description: Option<String>`, `rules: Vec<String>`, `parent: Option<usize>`, `children: Vec<usize>`, `channels: Vec<String>`, `contract: Contract`.

Validation order (each error names the value):
1. TOML parse error → `parse ontology: {e}`.
2. Non-empty `version`.
3. At least one node; unique ids.
4. Exactly one node with no `parent`; every other `parent` resolves.
5. DFS over the child adjacency for all nodes → `ontology has a cycle through node \`{id}\``.
6. A node with both `channels` and `children` → “has both channels and children”; a non-root with neither → “has no channels and no children”.
7. A channel may appear in at most one leaf → “channel `{ch}` appears in both `{a}` and `{b}`”.
8. Channel must be one of `AVIONICS_FEATURE_NAMES` or `MISSION_FEATURE_NAMES` → “unknown channel `{ch}` in node `{id}`”.
9. Effective contract: root uses its explicit contract or `Avionics`; a direct child of root may set a different contract; a deeper node’s explicit contract must equal its parent’s effective contract → “node `{id}` contract `{c}` conflicts with parent `{parent}` contract `{pc}`”.
10. A channel’s owning contract must match the channel’s table → “channel `{ch}` is a mission channel but node `{id}` is avionics” (and the inverse).
11. `version` is stored; `content_hash = fnv1a_64(source.as_bytes())`; `ONTOLOGY_VERSION` is what the default file declares, not a hardcoded replacement.

`fnv1a_64`:

```rust
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
```

Add `impl Coverage { pub fn is_complete(self) -> bool; pub fn label(self) -> String }` returning `"complete"` or `"partial ({present}/{total})"`. Add `impl Contract { fn as_str(self) -> &'static str }`.

- [ ] **Step 4: Write the default ontology file**

`rl_agent/src/ontology/uav.toml` (channels exactly once; labels may be edited, ids/channels must not):

```toml
# Versioned UAV observation ontology. One leaf owns each active channel.
version = "uav.ontology.v1"

[[node]]
id = "policy_input"
label = "Policy input"

[[node]]
id = "vehicle"
label = "Vehicle state"
parent = "policy_input"

[[node]]
id = "vehicle.rates"
label = "Attitude & rates"
description = "Body-axis angular rates and linear acceleration"
parent = "vehicle"
channels = ["gyro_p", "gyro_q", "gyro_r", "accel_x", "accel_y", "accel_z"]
rules = ["bank-near-terrain"]

[[node]]
id = "vehicle.air_data"
label = "Air data"
description = "Barometric altitude and indicated airspeed"
parent = "vehicle"
channels = ["baro_altitude", "airspeed_indicated"]
rules = ["stall-margin"]

[[node]]
id = "vehicle.position"
label = "Position & GPS"
parent = "vehicle"
channels = ["gps_north", "gps_east", "gps_altitude", "gps_fix_quality"]

[[node]]
id = "vehicle.power"
label = "Power & propulsion"
parent = "vehicle"
channels = ["battery_voltage", "battery_capacity_pct", "actual_esc_output"]

[[node]]
id = "vehicle.actuation"
label = "Control surfaces"
parent = "vehicle"
channels = ["actual_elevator_deg", "actual_aileron_deg", "actual_rudder_deg"]

[[node]]
id = "context"
label = "Context"
parent = "policy_input"
channels = ["sim_time"]

[[node]]
id = "mission"
label = "Mission"
parent = "policy_input"
contract = "mission"

[[node]]
id = "mission.pickup"
label = "Pickup guidance"
parent = "mission"
channels = ["pickup_distance", "pickup_bearing_sin", "pickup_bearing_cos", "pickup_altitude_error"]

[[node]]
id = "mission.return"
label = "Return guidance"
parent = "mission"
channels = ["home_distance", "home_bearing_sin", "home_bearing_cos"]

[[node]]
id = "mission.capture"
label = "Capture guidance"
parent = "mission"
channels = ["capture_dwell", "horizontal_offset", "vertical_offset"]

[[node]]
id = "mission.guidance_errors"
label = "Guidance errors"
parent = "mission"
channels = ["bearing_rate", "climb_rate", "speed_target_error"]

[[node]]
id = "mission.state"
label = "Mission state"
parent = "mission"
channels = ["phase", "speed_margin", "time_remaining"]
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cargo test -p rl_agent ontology::tests -q`
Expected: PASS (5 tests).

- [ ] **Step 6: Commit**

```bash
git add rl_agent/src/lib.rs rl_agent/src/ontology.rs rl_agent/src/ontology/uav.toml
git commit -m "feat(rl_agent): add validated UAV feature ontology"
```

---

### Task 0B: Binding and attribution roll-up

**Files:**
- Modify: `rl_agent/src/ontology.rs`
- Test: `rl_agent/src/ontology.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: Task 0A’s `Ontology`, `NodeValue`, `AttributionTree`, `Coverage`.
- Produces: `BoundOntology` (owning), `Ontology::bind`, `BoundOntology::{version, content_hash, channel_count, channel_names, concept_path, attribute, attribute_series}`, `ranked_concepts`.

- [ ] **Step 1: Write the failing tests**

Append these tests to the existing module. They use the embedded 19-channel ontology, so no synthetic fixture is needed.

```rust
#[test]
fn binds_19_and_35_and_drops_the_mission_subtree_for_avionics() {
    let ont = Ontology::embedded().unwrap();
    let av = ont.bind(&crate::contracts::feature_names_for(19)).unwrap();
    assert_eq!(av.channel_count(), 19);
    assert!(av.concept_path("pickup_distance").is_none());

    let mission = ont.bind(&crate::contracts::feature_names_for(35)).unwrap();
    assert_eq!(mission.channel_count(), 35);
    assert_eq!(
        mission.concept_path("pickup_distance").as_deref(),
        Some("Mission / Pickup guidance / pickup_distance")
    );
}

#[test]
fn bind_rejects_an_unknown_width_and_missing_coverage() {
    let ont = Ontology::embedded().unwrap();
    let err = ont.bind(&crate::contracts::feature_names_for(7)).unwrap_err();
    assert!(err.contains("7 channels"), "{err}");

    let partial = r#"
version = "test.v1"
[[node]] id = "root" label = "Root"
[[node]] id = "only" label = "Only" parent = "root" channels = ["gyro_p"]
"#;
    let err = Ontology::parse_str(partial)
        .unwrap()
        .bind(&crate::contracts::feature_names_for(19))
        .unwrap_err();
    assert!(err.contains("not covered"), "{err}");
    assert!(err.contains("gyro_q"), "{err}");
}

#[test]
fn rolls_up_net_and_magnitude_and_preserves_cancellation() {
    let ont = Ontology::embedded().unwrap();
    let bound = ont.bind(&crate::contracts::feature_names_for(19)).unwrap();
    let mut values = std::collections::BTreeMap::new();
    values.insert("gyro_p".to_string(), 0.5f32);
    values.insert("gyro_q".to_string(), -0.2f32);
    values.insert("sim_time".to_string(), 0.1f32);

    let tree = bound.attribute(&values);
    let vehicle = tree.root.children.iter().find(|n| n.id == "vehicle").unwrap();
    assert!((vehicle.net - 0.3).abs() < 1e-6);
    assert!((vehicle.magnitude - 0.7).abs() < 1e-6);
    assert!((tree.root.net - 0.4).abs() < 1e-6);
    assert!((tree.root.magnitude - 0.8).abs() < 1e-6);

    values.insert("gyro_p".to_string(), 0.2f32);
    values.insert("gyro_q".to_string(), -0.2f32);
    let cancelling = bound.attribute(&values);
    let rates = cancelling
        .root
        .children
        .iter()
        .find(|n| n.id == "vehicle")
        .unwrap()
        .children
        .iter()
        .find(|n| n.id == "vehicle.rates")
        .unwrap();
    assert!(rates.net.abs() < 1e-6);
    assert!((rates.magnitude - 0.4).abs() < 1e-6);
}

#[test]
fn reports_partial_coverage_and_unmapped_names() {
    let bound = Ontology::embedded()
        .unwrap()
        .bind(&crate::contracts::feature_names_for(19))
        .unwrap();
    let mut values = std::collections::BTreeMap::new();
    values.insert("gyro_p".to_string(), 0.5f32);
    values.insert("not_mapped".to_string(), 0.3f32);

    let tree = bound.attribute(&values);
    assert_eq!(tree.coverage, Coverage::Partial { present: 1, total: 19 });
    assert_eq!(tree.unmapped, vec![("not_mapped".to_string(), 0.3)]);
    assert_eq!(tree.root.magnitude, 0.5);
}

#[test]
fn attribute_series_sums_net_and_magnitude_per_step() {
    let bound = Ontology::embedded()
        .unwrap()
        .bind(&crate::contracts::feature_names_for(19))
        .unwrap();
    let step = |v: f32| {
        let mut m = std::collections::BTreeMap::new();
        m.insert("gyro_p".to_string(), v);
        m
    };
    let tree = bound.attribute_series(&[step(1.0), step(-1.0)]);
    assert!(tree.root.net.abs() < 1e-6);
    assert!((tree.root.magnitude - 2.0).abs() < 1e-6);
}

#[test]
fn concept_paths_and_ranking_are_deterministic() {
    let bound = Ontology::embedded()
        .unwrap()
        .bind(&crate::contracts::feature_names_for(19))
        .unwrap();
    assert_eq!(
        bound.concept_path("gyro_q").as_deref(),
        Some("Vehicle state / Attitude & rates / gyro_q")
    );
    let mut values = std::collections::BTreeMap::new();
    values.insert("gyro_p".to_string(), 0.1f32);
    values.insert("sim_time".to_string(), 0.9f32);
    let tree = bound.attribute(&values);
    let ranked = ranked_concepts(&tree.root, 2);
    assert_eq!(ranked[0].id, "context");
    assert_eq!(ranked[1].id, "vehicle");
}

#[test]
fn fnv1a_64_matches_known_vectors() {
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
}
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_agent ontology::tests -q`
Expected: FAIL (missing `bind`, `BoundOntology`, `ranked_concepts`).

- [ ] **Step 3: Implement binding**

Add an owning type (the spec’s borrowing sketch is realized this way so the UI can cache it):

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct BoundOntology { /* version, content_hash, active nodes, root, channel->leaf, active channel count */ }

impl Ontology {
    pub fn bind(&self, feature_names: &[String]) -> Result<BoundOntology, String>;
}

impl BoundOntology {
    pub fn version(&self) -> &str;
    pub fn content_hash(&self) -> u64;
    pub fn channel_count(&self) -> usize;
    pub fn channel_names(&self) -> Vec<&str>;
    pub fn concept_path(&self, channel: &str) -> Option<String>;
    pub fn attribute(&self, values: &std::collections::BTreeMap<String, f32>) -> AttributionTree;
    pub fn attribute_series(
        &self,
        steps: &[std::collections::BTreeMap<String, f32>],
    ) -> AttributionTree;
}

pub fn ranked_concepts(node: &NodeValue, n: usize) -> Vec<&NodeValue>;
```

Binding rules:
1. Derive active contracts from the exact feature set: exactly the 19 avionics names → `{Avionics}`; exactly the 19 + 16 mission names → `{Avionics, Mission}`. Otherwise:
   - length neither 19 nor 35 → `feature set has {n} channels; expected 19 (avionics) or 35 (mission)`;
   - 19/35 but wrong names → `{n}-channel feature set does not match the {avionics|mission} contract`.
2. Keep active nodes (`contract ∈ active`), preserving declaration order and parent/child links. A deactivated subtree is dropped whole.
3. Every active leaf channel must be in `feature_names`; error `channel \`{ch}\` in node \`{id}\` is not in this run's features`.
4. Every feature name must be covered exactly once. Report all uncovered names at once: `feature(s) not covered by ontology: a, b`. Duplicates are impossible after 0A rule 7.
5. `active_channels` = sum of active leaf channels; it must equal `feature_names.len()`.

`attribute`:
- Walk the input map; names present in `channel_leaf` feed their leaf; every other name goes to `unmapped` in map (sorted) order.
- Recurse leaves first. Leaf: `channels` in declaration order with present values; `net = Σ value`; `magnitude = Σ |value|`; coverage `present/total` where `total = leaf channel count`.
- Internal: net/magnitude are the sums of children; coverage aggregates `present` and `total` over descendant leaves.
- `AttributionTree.coverage = root.coverage`; `unmapped` is not folded into any node.

`attribute_series`:
- For each leaf channel, iterate steps in order: `net += v`, `magnitude += |v|`; the channel is present if it appears in any step.
- Leaf `channels` hold the net per channel (magnitude stays on the node).
- Unmapped names are summed across steps, deduplicated by name.
- Same tree shape and declaration order as `attribute`.

`concept_path`: walk leaf → parent until the root’s child, reverse the labels, append the channel, join with `" / "`. The root label is never included. `ranked_concepts` sorts children by `magnitude` descending, then `id` ascending, and takes `n`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p rl_agent ontology::tests -q`
Expected: PASS (12 tests total).

- [ ] **Step 5: Run the crate tests and clippy**

Run: `cargo test -p rl_agent -q`
Expected: PASS.
Run: `cargo clippy -p rl_agent --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add rl_agent/src/ontology.rs
git commit -m "feat(rl_agent): bind ontology and roll up attributions"
```

---

### Task 1: Bind the ontology in the Explain tab and annotate Quick Rationale

**Files:**
- Create: `rl_dash/src/explain/ontology_view.rs`
- Modify: `rl_dash/src/explain.rs` (state, `ui`, `sync_selection`, `render_header`, `render_quick_rationale`, bottom module declarations)
- Test: `rl_dash/src/explain.rs` and `rl_dash/src/explain/ontology_view.rs`

**Interfaces:**
- Consumes: `rl_agent::ontology::{BoundOntology, Ontology, AttributionTree, NodeValue, ranked_concepts}`; `RunModel::{dir, manifest, records}`.
- Produces: `feature_names_for_run`, `bind_ontology_for_path`, `ontology_view::{driver_path, sample_tree, ranked_concept_lines}`.

- [ ] **Step 1: Write the failing tests**

In `ontology_view.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rl_agent::contracts::feature_names_for;
    use rl_agent::ontology::Ontology;

    fn bound19() -> (Vec<String>, rl_agent::ontology::BoundOntology) {
        let names = feature_names_for(19);
        let bound = Ontology::embedded().unwrap().bind(&names).unwrap();
        (names, bound)
    }

    #[test]
    fn sample_tree_rolls_topk_into_concepts() {
        let (names, bound) = bound19();
        let tree = sample_tree(&bound, &names, &[(10, 0.5), (0, 0.2)]);
        let vehicle = tree.root.children.iter().find(|n| n.id == "vehicle").unwrap();
        assert!((vehicle.net - 0.7).abs() < 1e-6);
        assert_eq!(tree.coverage, rl_agent::ontology::Coverage::Partial { present: 2, total: 19 });
    }

    #[test]
    fn driver_path_uses_the_tree_and_falls_back_to_f_index() {
        let (names, bound) = bound19();
        assert_eq!(
            driver_path(&bound, &names, 10),
            "Vehicle state / Air data / baro_altitude"
        );
        assert_eq!(driver_path(&bound, &names, 99), "f99");
    }

    #[test]
    fn concept_lines_rank_by_magnitude_and_show_both_numbers() {
        let (names, bound) = bound19();
        let tree = sample_tree(&bound, &names, &[(0, 0.1), (10, 0.9)]);
        let lines = ranked_concept_lines(&tree, 2);
        assert!(lines[0].contains("Vehicle state"), "{lines:?}");
        assert!(lines[0].contains("net +1.00") || lines[0].contains("net +0.90"), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("magnitude")));
    }
}
```

In `explain.rs` tests:

```rust
#[test]
fn feature_names_prefer_the_manifest_then_the_checkpoint() {
    let dir = std::env::temp_dir().join(format!("onto_names_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut run = crate::model::RunModel::new(dir.clone());
    run.manifest = Some(crate::model::RunManifest {
        feature_names: Some(vec!["manifest_name".into()]),
        ..Default::default()
    });
    assert_eq!(feature_names_for_run(&run, dir.to_str().unwrap()), vec!["manifest_name"]);

    run.manifest = Some(crate::model::RunManifest::default());
    let cfg = rl_agent::net::NetConfig {
        obs_dim: 19,
        hidden: 8,
        action_dim: 4,
        log_std_init: -0.5,
    };
    std::fs::write(dir.join("net.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(feature_names_for_run(&run, dir.to_str().unwrap()).len(), 19);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bind_ontology_for_path_uses_embedded_default_and_reports_bad_paths() {
    let names = rl_agent::contracts::feature_names_for(35);
    let bound = bind_ontology_for_path("embedded", &names).unwrap();
    assert_eq!(bound.channel_count(), 35);
    let err = bind_ontology_for_path("/definitely/not/here.toml", &names).unwrap_err();
    assert!(err.contains("not/here.toml"), "{err}");
}
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_dash -q`
Expected: FAIL (missing module/functions).

- [ ] **Step 3: Implement the resolver and the view helpers**

`explain.rs`:

```rust
pub fn feature_names_for_run(run: &RunModel, checkpoint_dir: &str) -> Vec<String> {
    // 1. Non-empty manifest names win.
    // 2. Else read <checkpoint>/net.json; on success use
    //    rl_agent::contracts::feature_names_for_checked(cfg.obs_dim).
    // 3. Else empty vec. Never invent generic f0.. names here.
}

pub fn bind_ontology_for_path(
    path: &str,
    feature_names: &[String],
) -> Result<rl_agent::ontology::BoundOntology, String> {
    // empty or "embedded" -> Ontology::embedded(); else Ontology::load(Path::new(path)),
    // then .bind(feature_names)
}
```

Add to `ExplainTab`:

```rust
ontology_path: String,                       // "embedded"
ontology_error: Option<String>,
bound_ontology: Option<rl_agent::ontology::BoundOntology>,
bound_key: Option<(String, Vec<String>)>,
```

Seed `ontology_path: "embedded".into()` in `new()`. Add `fn sync_ontology(&mut self, run: Option<&RunModel>)` called at the top of `ui`:
- no run → clear `bound_ontology`, `bound_key`, `ontology_error`.
- `names = feature_names_for_run(run, &self.checkpoint_dir)`.
- empty names → clear tree; `ontology_error = Some("no feature names in this run; showing flat channels")`.
- key `(ontology_path.clone(), names.clone())` unchanged → return.
- `bind_ontology_for_path`; on error store the message and clear the tree; on success store the bound tree.
- Never fall back to a guessed tree.

Header: add a labelled text field `Ontology` bound to `ontology_path`, and a status line showing `bound.version()` + `bound.channel_count()`, or `ontology_error`.

`ontology_view.rs`:

```rust
pub fn sample_tree(
    bound: &rl_agent::ontology::BoundOntology,
    feature_names: &[String],
    topk: &[(usize, f64)],
) -> rl_agent::ontology::AttributionTree {
    // Map every index to its feature name (out-of-range -> "f{idx}"),
    // accumulate duplicate names, convert f64 -> f32, then bound.attribute.
}

pub fn driver_path(
    bound: &rl_agent::ontology::BoundOntology,
    feature_names: &[String],
    idx: usize,
) -> String {
    // name = feature_names.get(idx).cloned().unwrap_or_else(|| format!("f{idx}"));
    // bound.concept_path(&name).unwrap_or(name)
}

pub fn ranked_concept_lines(
    tree: &rl_agent::ontology::AttributionTree,
    n: usize,
) -> Vec<String> {
    // ranked_concepts(&tree.root, n) -> "Label  net +0.42  magnitude 0.51  (complete)"
}
```

- [ ] **Step 4: Annotate Quick Rationale**

In `render_quick_rationale`:
- Keep the existing panel title. Add a header line only when a trace exists:
  `top-k trace, taken action (all dims) — partial`.
- Resolve names with `feature_names_for_run`.
- For each of the first five samples, keep the raw `top_driver_labels` output; if `bound_ontology` is `Some`, prepend a concept roll-up using `sample_tree` + `ranked_concept_lines(tree, 3)` and annotate each raw driver with `driver_path(...)`.
- If no ontology is bound, render exactly today’s flat list (the fallback test above proves the path).

- [ ] **Step 5: Run the tests and clippy**

Run: `cargo test -p rl_dash -q`
Expected: PASS.
Run: `cargo clippy -p rl_dash --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/ontology_view.rs
git commit -m "feat(rl_dash): bind ontology and annotate quick rationale"
```

---

### Task 2: Retain full IG vectors, summarize the episode, and select a decision cell

**Files:**
- Modify: `rl_dash/src/explain.rs` (`HeatmapMsg`, `HeatmapData`, spawn/poll, heatmap rendering, state)
- Modify: `rl_dash/src/explain/ontology_view.rs` (`episode_summary`, `card_tree`, `concept_summary_lines`)
- Test: `rl_dash/src/explain.rs` and `rl_dash/src/explain/ontology_view.rs`

**Interfaces:**
- Consumes: Task 1’s bound ontology and view helpers.
- Produces: `HeatmapData` with full per-channel attributions; `episode_summary`, `card_tree`, `concept_summary_lines`; `ExplainTab.selected_cell`.

- [ ] **Step 1: Write the failing tests**

Update the existing `poll_clears_the_flag_on_success` to send the new fields and assert retention:

```rust
let full = vec![vec![vec![0.1, 0.2, 0.3, 0.4]; 4]; 19];
tx.send(HeatmapMsg::Ok {
    data: vec![vec![0.1; 4]; 19],
    full: full.clone(),
    feature_names: vec!["a".into(), "b".into(), "c".into(), "d".into()],
    episode: 7,
    ig_steps: 20,
    action_labels: ACTION_LABELS.iter().map(|s| s.to_string()).collect(),
    row_steps: (0..19u32).collect(),
}).unwrap();
tab.poll_results();
let h = tab.heatmap_data.as_ref().expect("heatmap stored");
assert_eq!(h.episode, 7);
assert_eq!(h.ig_steps, 20);
assert_eq!(h.full, full);
```

Add to `ontology_view.rs`:

```rust
#[test]
fn episode_summary_uses_the_selected_dimension_and_sums_per_step() {
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = Ontology::embedded().unwrap().bind(&names).unwrap();
    let h = super::tests_support::heatmap(names.clone());
    // Row 0 dim 0 = 1.0 per channel; row 1 dim 0 = 3.0 per channel.
    // Row 0 dim 1 = 2.0; row 1 dim 1 = 4.0.
    let d0 = episode_summary(&h, 0, &bound).unwrap();
    assert!((d0.root.net - 76.0).abs() < 1e-4);
    let d1 = episode_summary(&h, 1, &bound).unwrap();
    assert!((d1.root.net - 114.0).abs() < 1e-4);
    assert_eq!(d0.coverage, rl_agent::ontology::Coverage::Complete);
}

#[test]
fn card_tree_picks_the_requested_row_and_dimension() {
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = Ontology::embedded().unwrap().bind(&names).unwrap();
    let h = super::tests_support::heatmap(names);
    let t = card_tree(&h, 1, 1, &bound).unwrap();
    assert!((t.root.net - 76.0).abs() < 1e-4);
    assert!(card_tree(&h, 9, 0, &bound).is_none());
}
```

Add a `#[cfg(test)] pub(crate) mod tests_support` in `explain.rs` with `pub(crate) fn heatmap(names: Vec<String>) -> HeatmapData`. It builds two rows × two dims × `names.len()` channels, with `full[0][0] = 1.0`, `full[1][0] = 3.0`, `full[0][1] = 2.0`, `full[1][1] = 4.0` (each value repeated across every channel), `data` equal to the per-row per-dimension sums, `feature_names = names`, `row_steps = [10, 11]`, `action_labels = ["Roll","Pitch"]`, `episode = 1`, `ig_steps = 20`.

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_dash -q`
Expected: FAIL (new fields/functions missing).

- [ ] **Step 3: Extend the worker payload**

```rust
pub(crate) struct HeatmapData {
    pub(crate) data: Vec<Vec<f32>>,          // [step][dim] summed, unchanged
    pub(crate) full: Vec<Vec<Vec<f32>>>,     // [step][dim][channel]
    pub(crate) feature_names: Vec<String>,   // channel order of `full`
    pub(crate) episode: u32,
    pub(crate) ig_steps: usize,
    pub(crate) action_labels: Vec<String>,
    pub(crate) row_steps: Vec<u32>,
}

enum HeatmapMsg {
    Ok {
        data: Vec<Vec<f32>>,
        full: Vec<Vec<Vec<f32>>>,
        feature_names: Vec<String>,
        episode: u32,
        ig_steps: usize,
        action_labels: Vec<String>,
        row_steps: Vec<u32>,
    },
    Err(String),
}
```

`spawn_heatmap_job` gains `episode: u32`. Inside the worker, collect `row_full: Vec<Vec<f32>>` per observation as `normalized_ig` returns, push `row_full` to `full`, and push its sums to `data` exactly as today. Store `engine.feature_names.clone()` and the passed `steps` as `ig_steps`. Update the failure test’s direct call with an episode argument.

`poll_results` stores every new field. On success, clear `selected_cell`.

- [ ] **Step 4: Implement summary and card data helpers**

`ontology_view.rs`:

```rust
pub fn episode_summary(
    heatmap: &super::HeatmapData,
    dim: usize,
    bound: &rl_agent::ontology::BoundOntology,
) -> Option<rl_agent::ontology::AttributionTree>;

pub fn card_tree(
    heatmap: &super::HeatmapData,
    row: usize,
    dim: usize,
    bound: &rl_agent::ontology::BoundOntology,
) -> Option<rl_agent::ontology::AttributionTree>;

pub fn concept_summary_lines(
    tree: &rl_agent::ontology::AttributionTree,
    n: usize,
) -> Vec<String>;
```

`episode_summary`: return `None` if `full` is empty, `dim >= action_labels.len()`, or a row is shorter than `feature_names`. Build one `BTreeMap` per row from `full[row][dim]` zipped with `feature_names` (missing name → `f{idx}`), then `bound.attribute_series(&steps)`. This preserves per-step magnitude.

`card_tree`: bounds-check `row` and `dim`, then build one map and call `bound.attribute`.

`concept_summary_lines`: top `n` root children by magnitude, each formatted with net, magnitude, and `coverage.label()`; append an `unmapped` warning line when present.

- [ ] **Step 5: Render the summary and make cells selectable**

Add `selected_cell: Option<(usize, usize)>` to `ExplainTab` (row index, action dim), cleared on a new computation and when the episode changes.

In `render_heatmap`:
- Change each cell allocation to `ui.allocate_exact_size(egui::vec2(36.0, 16.0), egui::Sense::click())`, paint as today, and on click set `selected_cell`.
- Add a hover tooltip with step, action label, signed cell value, and (when bound) the root net/magnitude from `card_tree`.
- Below the grid, if a bound ontology is present, render the episode summary for `self.action_dim`: a source line `integrated gradients, {ig_steps} steps, episode-mean baseline — {action} command, complete`, then one row per `concept_summary_lines` entry.
- If either the heatmap or ontology is missing, show the existing explainable message; do not invent values.

- [ ] **Step 6: Run the tests and clippy**

Run: `cargo test -p rl_dash -q`
Expected: PASS.
Run: `cargo clippy -p rl_dash --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 7: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/ontology_view.rs
git commit -m "feat(rl_dash): retain full IG and summarize episode concepts"
```

---

### Task 3: Decision card, iteration-safe violation joins, and notable timeline

**Files:**
- Modify: `rl_dash/src/explain.rs` (joins, notable decisions, state, UI)
- Modify: `rl_dash/src/explain/ontology_view.rs` (tree rendering helper if needed)
- Test: `rl_dash/src/explain.rs` and `rl_dash/src/explain/ontology_view.rs`

**Interfaces:**
- Consumes: Task 2’s `HeatmapData`, `card_tree`; `Sample { iteration, step, episode, phase }`; `DecisionTrace` mirrors.
- Produces: `EpisodeViolationJoin` helpers, `NotableDecision`, `notable_decisions`, card selection.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn episode_violations_join_on_iteration_not_step_alone() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    let rec = |iteration: i64, rule: &str| crate::model::MetricsRecord {
        iteration,
        conformance: Some(crate::model::ConformanceSummary {
            violating_steps: vec![(5, rule.to_string())],
            ..Default::default()
        }),
        ..Default::default()
    };
    run.records = vec![rec(1, "rule-a"), rec(2, "rule-b")];

    let frames_ep4 = vec![Sample {
        iteration: 2,
        ..Sample::test_frame(4, 5)
    }];
    assert_eq!(
        episode_violations(&run, 4, &frames_ep4),
        vec![(5, "rule-b".to_string())]
    );

    let frames_ep3 = vec![Sample {
        iteration: 1,
        ..Sample::test_frame(3, 5)
    }];
    assert_eq!(
        episode_violations(&run, 3, &frames_ep3),
        vec![(5, "rule-a".to_string())]
    );
}

#[test]
fn entropy_spikes_are_filtered_to_the_selected_episode() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![crate::model::MetricsRecord {
        iteration: 1,
        decision_trace: Some(crate::model::DecisionTrace {
            sample_steps: vec![0, 1, 2, 3],
            sample_episodes: vec![3, 3, 3, 4],
            entropy_per_step: vec![10.0, 1.0, 1.0, 1.0],
            ..Default::default()
        }),
        ..Default::default()
    }];
    let frames = vec![Sample::test_frame(4, 3)];
    let entries = notable_decisions(&run, Some(0), 4, &frames, None, 0, None, 5);
    assert!(entries.iter().all(|e| !matches!(
        e.kind,
        NotableKind::EntropySpike { .. }
    )), "{entries:?}");

    let frames3 = vec![Sample::test_frame(3, 0)];
    let entries3 = notable_decisions(&run, Some(0), 3, &frames3, None, 0, None, 5);
    assert!(entries3.iter().any(|e| matches!(
        e.kind,
        NotableKind::EntropySpike { .. }
    )));
}

#[test]
fn unplaceable_violations_are_reported_without_a_frame() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![crate::model::MetricsRecord {
        iteration: 7,
        conformance: Some(crate::model::ConformanceSummary {
            violating_steps: vec![(9, "no-frame".into())],
            ..Default::default()
        }),
        ..Default::default()
    }];
    let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
    let v = entries
        .iter()
        .find(|e| matches!(e.kind, NotableKind::Conformance { .. }))
        .expect("unplaced violation kept");
    assert!(!v.placeable);
    assert_eq!(v.step, 9);
}
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_dash -q`
Expected: FAIL (missing helpers/types).

- [ ] **Step 3: Implement the joins**

```rust
pub fn episode_violations(run: &RunModel, episode: u32, frames: &[Sample]) -> Vec<(u32, String)> {
    // For each record, for each (step, rule):
    //   match a frame with frame.iteration == record.iteration as u32 && frame.step == step
    //   (frames are already episode-scoped). Keep only matched frames.
    // Sort by step then rule; dedup.
}

pub fn decision_violations(
    run: &RunModel,
    episode: u32,
    frames: &[Sample],
    step: u32,
) -> Vec<String> {
    // episode_violations(...), keep rule ids whose step == step.
}
```

A negative record iteration is skipped (cast checked). Never match on step alone.

- [ ] **Step 4: Implement notable decisions**

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum NotableKind {
    EntropySpike { ratio: f32 },
    Conformance { rule: String },
    Magnitude { magnitude: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct NotableDecision {
    pub kind: NotableKind,
    pub iteration: i64,
    pub step: u32,
    pub episode: u32,
    pub placeable: bool,
}

pub fn notable_decisions(
    run: &RunModel,
    iteration_index: Option<usize>,
    episode: u32,
    frames: &[Sample],
    heatmap: Option<&HeatmapData>,
    action_dim: usize,
    bound: Option<&rl_agent::ontology::BoundOntology>,
    top_n: usize,
) -> Vec<NotableDecision>;

pub fn trace_sample_at(
    trace: &crate::model::DecisionTrace,
    episode: u32,
    step: u32,
) -> Option<usize>;

pub fn card_policy_stats(
    trace: Option<&crate::model::DecisionTrace>,
    episode: u32,
    step: u32,
    dim: usize,
) -> Option<(f32, f32)>; // (entropy, policy mean for dim)
```

Rules:
- **Entropy**: from `iteration_index`’s trace, only samples with `sample_episodes[i] == episode`; keep `entropy > 2 × mean(filtered)` when mean > 0. `placeable` iff `heatmap` has a row with that step.
- **Conformance**: scan every record’s `violating_steps`. If a frame matches `(record.iteration, step)`, it belongs to this episode (frames are episode-scoped) → placeable iff the heatmap has that step; if no frame matches, keep it as unplaced (label includes iteration/step).
- **Magnitude**: when `heatmap` and `bound` are present, rank rows by `card_tree(...).root.magnitude` for `action_dim`, take `top_n`, all placeable.
- Deduplicate by `(kind discriminant, iteration, step, rule)`; sort by `step`, then kind rank, then rule; cap at 20.

- [ ] **Step 5: Add the card and timeline UI**

State: `selected_cell: Option<(usize, usize)>`, `card_frames: Option<(u32, Vec<Sample>)>`.

Add `fn render_notable_decisions(&mut self, ui, run)` above the heatmap/card:
- Render a compact list with `NotableDecision` labels; include the rule/source in each label.
- A placeable entry is a clickable button that finds the row whose `row_steps` equals `step`, sets `selected_cell = Some((row, action_dim))`, and opens the card. An unplaced entry renders as a weak label such as `unplaced (iteration 7, step 9)`.

Add `fn render_decision_card(&mut self, ui, run)` when `selected_cell` is set:
- Load `frames` for the episode once into `card_frames` (keyed by episode).
- Header: episode, rollout step, action label, phase (from the matching `(episode, step)` frame), source line `IG, {action} command: complete`.
- Policy line: `entropy` and `μ[dim]` from `card_policy_stats`, or `not traced`.
- Concept tree: recursively render `NodeValue`s from `card_tree`, indenting children; every node shows label, `net`, `magnitude`, `coverage.label()`; leaves show `channel name (+value)`.
- Conformance: `decision_violations(...)` with severity/description looked up in the run’s catalog.
- Render no math in the UI layer; use only `AttributionTree` values.

- [ ] **Step 6: Run the tests and clippy**

Run: `cargo test -p rl_dash -q`
Expected: PASS.
Run: `cargo clippy -p rl_dash --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 7: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/ontology_view.rs
git commit -m "feat(rl_dash): add decision card and notable timeline"
```

---

### Task 4: Run-level concept reliance trend

**Files:**
- Modify: `rl_dash/src/explain.rs` (trend data + UI)
- Modify: `rl_dash/src/explain/ontology_view.rs` (reuse `sample_tree`)
- Test: `rl_dash/src/explain.rs`

**Interfaces:**
- Consumes: `sample_tree`, `BoundOntology`, `RunModel.records`.
- Produces: `ConceptTrend`, `concept_trend`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn concept_trend_averages_per_sample_and_skips_records_without_traces() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![
        crate::model::MetricsRecord {
            iteration: 1,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![3],
                topk_features: vec![vec![(0, 1.0), (10, 2.0)]],
                ..Default::default()
            }),
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 2,
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 3,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![4],
                topk_features: vec![vec![(0, 0.5)]],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded()
        .unwrap()
        .bind(&names)
        .unwrap();
    let trends = concept_trend(&run, &bound, &names);
    let vehicle = trends.iter().find(|t| t.concept == "Vehicle state").unwrap();
    assert_eq!(vehicle.points, vec![[1.0, 3.0], [3.0, 0.5]]);
}
```

- [ ] **Step 2: Run the test to confirm it fails**

Run: `cargo test -p rl_dash concept_trend -q`
Expected: FAIL (missing function).

- [ ] **Step 3: Implement the trend**

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptTrend {
    pub concept: String,
    pub points: Vec<[f64; 2]>, // [iteration, mean magnitude over the trace samples]
}

pub fn concept_trend(
    run: &RunModel,
    bound: &rl_agent::ontology::BoundOntology,
    feature_names: &[String],
) -> Vec<ConceptTrend>;
```

For each record with a trace:
- Build one tree per sample with `sample_tree(bound, feature_names, &trace.topk_features[i])`.
- For each root child, accumulate `magnitude`; divide by the number of samples in that trace.
- Emit `[record.iteration as f64, mean]`; skip records without a trace or with zero samples.
- Sort trends by concept label; points stay in record order.

- [ ] **Step 4: Render the trend**

In `render_quick_rationale` (or a sibling collapsing panel), when an ontology is bound and `concept_trend` is non-empty, plot one `Line` per trend keyed by concept name. Header exactly: `Concept reliance — top-k trace, taken action (all dims) — partial`. If there are no traces, say so; never substitute IG data.

- [ ] **Step 5: Run the tests and clippy**

Run: `cargo test -p rl_dash -q`
Expected: PASS.
Run: `cargo clippy -p rl_dash --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/ontology_view.rs
git commit -m "feat(rl_dash): plot concept reliance trends"
```

---

### Task 5: Provenance, concept report sections, and deterministic export

**Files:**
- Create: `rl_dash/src/explain/provenance.rs`
- Modify: `rl_dash/src/explain.rs` (export context, attributions, violation filtering, bottom declarations)
- Modify: `rl_dash/src/explain/narrative.rs` (`ReportContext`, concept sections)
- Test: `rl_dash/src/explain/provenance.rs`, `rl_dash/src/explain/narrative.rs`, `rl_dash/src/explain.rs`

**Interfaces:**
- Consumes: `BoundOntology`, `Coverage`, `fnv1a_64`, `episode_violations`, `HeatmapData`, `driver_path`.
- Produces: `BaselineKind`, `SourceKind`, `SourceProvenance`, `Provenance`, `checkpoint_digest`, `ReportContext`, `build_episode_report(&ReportContext)`, `write_episode_reports(&ReportContext)`.

- [ ] **Step 1: Write the failing tests**

Provenance:

```rust
#[test]
fn provenance_markdown_is_stable_and_has_no_timestamp() {
    let p = Provenance {
        run_id: "run-1".into(),
        git_commit: Some("abc123".into()),
        checkpoint_dir: "checkpoints".into(),
        checkpoint_digest: Some("0123456789abcdef".into()),
        ontology_version: "uav.ontology.v1".into(),
        ontology_digest: "fedcba9876543210".into(),
        episode: 3,
        action_dim: Some(1),
        sources: vec![
            SourceProvenance {
                source: SourceKind::Trace,
                method: "grad_input".into(),
                ig_steps: None,
                baseline: BaselineKind::Absent,
                coverage: Coverage::Partial { present: 5, total: 19 },
                scope: "taken action (all dims), top-k".into(),
            },
            SourceProvenance {
                source: SourceKind::IntegratedGradients,
                method: "integrated_gradients".into(),
                ig_steps: Some(20),
                baseline: BaselineKind::EpisodeMean,
                coverage: Coverage::Complete,
                scope: "Pitch command, full".into(),
            },
        ],
    };
    let a = p.to_markdown();
    let b = p.to_markdown();
    assert_eq!(a, b);
    assert!(a.contains("## Provenance"));
    assert!(a.contains("run-1"));
    assert!(!a.to_lowercase().contains("generated at"));
}

#[test]
fn checkpoint_digest_is_stable_and_content_sensitive() {
    let dir = std::env::temp_dir().join(format!("ckpt_digest_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.bin"), b"one").unwrap();
    std::fs::write(dir.join("b.bin"), b"two").unwrap();
    let a = checkpoint_digest(&dir).unwrap();
    assert_eq!(a, checkpoint_digest(&dir).unwrap());
    std::fs::write(dir.join("b.bin"), b"changed").unwrap();
    assert_ne!(a, checkpoint_digest(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
```

Narrative:

```rust
fn context<'a>(
    frames: &'a [Sample],
    names: &'a [String],
    bound: &'a rl_agent::ontology::BoundOntology,
    attributions: &'a [(u32, Vec<f32>)],
    provenance: &'a Provenance,
) -> ReportContext<'a> {
    ReportContext {
        run_dir: std::path::Path::new("unused"),
        title: "Episode 3",
        frames,
        feature_names: names,
        trace: None,
        violations: &[],
        catalog: &[],
        attributions,
        action_dim: Some(1),
        ontology: Some(bound),
        provenance,
    }
}

#[test]
fn report_includes_provenance_concept_summary_and_limitations() {
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded().unwrap().bind(&names).unwrap();
    let mut v = vec![0.0f32; 19];
    v[0] = 0.5; // gyro_p
    v[1] = -0.2; // gyro_q
    let attrs = vec![(10u32, v)];
    let p = test_provenance();
    let md = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
    assert!(md.contains("## Provenance"), "{md}");
    assert!(md.contains("## Concept Summary"), "{md}");
    assert!(md.contains("Vehicle state"), "{md}");
    assert!(md.contains("## Decision Appendix"), "{md}");
    assert!(md.contains("## Limitations"), "{md}");
    assert!(md.contains("not proof of causation") || md.contains("not causation"), "{md}");
}

#[test]
fn report_without_attributions_says_unavailable_instead_of_blank() {
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded().unwrap().bind(&names).unwrap();
    let p = test_provenance();
    let md = build_episode_report(&context(&frames(), &names, &bound, &[], &p)).markdown;
    assert!(md.contains("No integrated-gradient attributions"), "{md}");
}

#[test]
fn identical_inputs_produce_byte_identical_reports() {
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded().unwrap().bind(&names).unwrap();
    let attrs = vec![(10u32, vec![0.1f32; 19])];
    let p = test_provenance();
    let a = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
    let b = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
    assert_eq!(a, b);
}
```

Add `fn test_provenance() -> Provenance` in the narrative tests using the same values as the provenance test.

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `cargo test -p rl_dash -q`
Expected: FAIL (missing provenance module/context fields).

- [ ] **Step 3: Implement provenance**

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind { Zero, EpisodeMean, Absent }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind { Trace, IntegratedGradients }

#[derive(Debug, Clone, PartialEq)]
pub struct SourceProvenance {
    pub source: SourceKind,
    pub method: String,
    pub ig_steps: Option<usize>,
    pub baseline: BaselineKind,
    pub coverage: rl_agent::ontology::Coverage,
    pub scope: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    pub run_id: String,
    pub git_commit: Option<String>,
    pub checkpoint_dir: String,
    pub checkpoint_digest: Option<String>,
    pub ontology_version: String,
    pub ontology_digest: String,
    pub episode: u32,
    pub action_dim: Option<usize>,
    pub sources: Vec<SourceProvenance>,
}

impl Provenance {
    pub fn to_markdown(&self) -> String;
}

pub fn checkpoint_digest(dir: &std::path::Path) -> Option<String>;
```

`to_markdown`: fixed field order, `—` for `None`, then one bullet per source in `sources` order with `source`, `method`, `IG steps`, `baseline`, `coverage.label()`, `scope`. No wall-clock line.

`checkpoint_digest`: collect regular files recursively, relative paths sorted lexicographically; hash `relative path bytes + length as u64 LE + file bytes` in that order with `fnv1a_64`; return `format!("{hash:016x}")`. If the summed file size exceeds 64 MiB, hash paths + lengths only and append `" (size-only)"`. Missing/unreadable dir → `None`.

- [ ] **Step 4: Define `ReportContext` and rebuild the report**

In `narrative.rs`:

```rust
pub struct ReportContext<'a> {
    pub run_dir: &'a std::path::Path,
    pub title: &'a str,
    pub frames: &'a [Sample],
    pub feature_names: &'a [String],
    pub trace: Option<&'a crate::model::DecisionTrace>,
    pub violations: &'a [(u32, String)],
    pub catalog: &'a [crate::model::RuleMeta],
    pub attributions: &'a [(u32, Vec<f32>)],
    pub action_dim: Option<usize>,
    pub ontology: Option<&'a rl_agent::ontology::BoundOntology>,
    pub provenance: &'a Provenance,
}

pub fn build_episode_report(ctx: &ReportContext<'_>) -> EpisodeReport;
```

**Migration:** the existing narrative tests call `build_episode_report` positionally with seven arguments. Update each call site to build a `ReportContext` (with `ontology: None`, `attributions: &[]`, and a `test_provenance()` helper) and pass `&ctx`. Keep the existing section assertions intact so the refactor is proven not to drop output.

Keep the existing Overview, Key Decision Points, Conformance, Anomalies sections. Add:
- **`## Provenance`** right after Overview: `ctx.provenance.to_markdown()`.
- **`## Concept Summary`** after Provenance: if `ontology`, `action_dim`, and non-empty `attributions`, build per-step `BTreeMap`s (`feature_names.get(i)` else `f{i}`), call `attribute_series`, then list the top five root children by magnitude with net/magnitude/coverage, plus an unmapped warning. Header names the source (`integrated gradients, {ig_steps} steps, episode-mean baseline — {action} command, complete`). Otherwise print `*No integrated-gradient attributions were computed for this episode; compute the heatmap first.*`
- **Key Decision Points**: add a `Concept` column. Resolve each driver with `super::ontology_view::driver_path` when bound, else the raw name. The rationale sentence names the resolved path.
- **`## Decision Appendix`**: take the top five `(step, vector)` by root magnitude, reusing `attribute`; render nested bullets `- {label}: net {net:+.3}, magnitude {magnitude:.3} ({coverage})`, and leaf channels as `- {name} ({value:+.3})`. If `attributions` is empty, print the same explicit unavailable line.
- **`## Limitations`** at the end:
  `- Attribution shows what the policy's output is sensitive to; it is not proof of causation.`
  `- Top-k telemetry traces are partial and cover the taken action across all dimensions.`
  `- This report supports an assurance review; it does not certify the policy.`

Use declaration order for nodes and stable formatting for every number. Never include a generation time.

- [ ] **Step 5: Wire the export path**

In `write_episode_reports`, change the signature to `pub fn write_episode_reports(ctx: &ReportContext<'_>) -> Result<(PathBuf, PathBuf), String>`, create `ctx.run_dir.join("explain")`, derive `episode` from `ctx.frames.first()`, call `build_episode_report(ctx)`, and keep the existing HTML renderer/file names.

In `export_report`:
- Resolve names with `feature_names_for_run`.
- Load frames as today, and compute `violations = episode_violations(run, episode, &frames)` (fixes the old all-records aggregation).
- Build attributions from `heatmap_data` when present and `self.action_dim` is in range:
  `row_steps[i]` paired with `full[i][action_dim].clone()`, sorted by step.
- Build `Provenance`:
  - `run_id` from the manifest or the run directory’s file name.
  - `git_commit` from the manifest.
  - `checkpoint_dir` from `self.checkpoint_dir`; `checkpoint_digest` from `provenance::checkpoint_digest`.
  - ontology version/digest from the bound tree (`"none"` when unbound).
  - `episode`; `action_dim = Some(self.action_dim)` iff attributions are non-empty.
  - Trace source when a trace exists: method from `trace.method` (or `"none"`), `ig_steps = None`, `baseline = Absent`, coverage `Partial { present: max top-k length capped at total, total: bound channel count or trace.obs_dim }`, scope `"taken action (all dims), top-k"`.
  - IG source when attributions exist: `"integrated_gradients"`, `ig_steps = heatmap.ig_steps`, `baseline = EpisodeMean`, `Complete`, scope `"{action} command, full"`.
- Pass `ontology: self.bound_ontology.as_ref()`.

Update the existing `export_writes_markdown_and_html` test to build a `ReportContext`.

- [ ] **Step 6: Run the tests and clippy**

Run: `cargo test -p rl_dash -q`
Expected: PASS.
Run: `cargo clippy -p rl_dash --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 7: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/provenance.rs rl_dash/src/explain/narrative.rs
git commit -m "feat(rl_dash): add provenance and concept sections to audit export"
```

---

### Task 6: Documentation, changelog, and full verification

**Files:**
- Modify: `docs/rl_explainability_guide.md`
- Modify: `CHANGELOG.md`
- Modify: `docs/superpowers/specs/2026-12-09-rl-feature-ontology-design.md` (status → implemented)

**Interfaces:**
- Consumes: everything above.
- Produces: user-facing documentation that matches the shipped behavior.

- [ ] **Step 1: Update the guide**

In `docs/rl_explainability_guide.md`:
- Add a section under the Explain tab describing the **Ontology** path field, the embedded `uav.ontology.v1` tree, and the exact binding rule (19/35 channels, loud failure, flat fallback when no names).
- Add **Episode concept summary**, **Decision card**, **Notable decisions**, and **Concept reliance trend** subsections. State source/fidelity for each: IG complete/per-dim; trace partial/joint.
- Add the export sections (`Provenance`, `Concept Summary`, `Decision Appendix`, `Limitations`) and the byte-identical guarantee.
- Extend **Known limitations**: attribution is not causation; top-k traces are partial; the report supports assurance but does not certify.

- [ ] **Step 2: Add the changelog entry**

Under `## [Unreleased]` in `CHANGELOG.md`, add one concise entry for the versioned ontology, concept roll-up, Quick Rationale paths, episode summary, decision card/timeline, trend, and report provenance. Do not claim certification or causal proof.

- [ ] **Step 3: Mark the spec implemented**

In the spec header, change `**Status:** Draft — awaiting approval` to `**Status:** Implemented (2026-12-10)`.

- [ ] **Step 4: Run the full gate**

```bash
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo test -p rl_agent -q
cargo test -p rl_agent --features explain -q
cargo test -p rl_dash -q
```

Expected: all commands exit 0 with no warnings. If `cargo fmt --check` fails, run `cargo fmt --all` and re-run the gate.

- [ ] **Step 5: Commit**

```bash
git add docs/rl_explainability_guide.md CHANGELOG.md \
  docs/superpowers/specs/2026-12-09-rl-feature-ontology-design.md
git commit -m "docs: document ontology explanations and assurance evidence"
```

---

## Self-Review Notes

- **Spec coverage:** 0A/0B implement §5.2–5.4; Task 1 §5.6.1; Task 2 §5.6.2 and the full payload in §5.8; Task 3 §5.6.4–5.6.5 and the iteration-safe joins added to §3; Task 4 §5.6.3; Task 5 §5.7; Task 6 §7/§10 docs.
- **Deliberate deviations from the spec sketch:** `BoundOntology` owns its compiled tree (documented in the spec) so `ExplainTab` can cache it; FNV lives once in `ontology.rs` and is reused by provenance rather than duplicated.
- **Type consistency:** `HeatmapData` fields are the single source for Tasks 2–5; `ReportContext` is the only report input; `Coverage::label()` is used by both UI and report.
- **Review Focus mapping:** no-names fallback → Task 1; repeated-step join → Task 3; trace/IG labels → Tasks 1, 4, 5; ontology mismatch → Task 0A/0B; cancellation → Task 0B.
