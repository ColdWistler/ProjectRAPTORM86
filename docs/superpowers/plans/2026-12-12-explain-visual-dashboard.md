# Explain Visual Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the `rl_dash` Explain tab into a visual dashboard: a drawn ontology tree per decision, ranked concept bars, an episode overview strip, and a clickable decision timeline, without changing telemetry or report formats.

**Architecture:** New pure modules (`explain/episode.rs`, `explain/charts.rs`, `explain/tree_view.rs`) hold derivation, encoding, and layout logic that unit tests can pin. `explain.rs` becomes a thin shell that composes them; `narrative.rs` consumes the shared episode overview. All visuals read the existing `HeatmapData`, `DecisionTrace`, bound ontology, and notable-decision data.

**Tech Stack:** Rust, `egui`/`eframe` 0.35 painters and widgets, existing `egui_plot` 0.36. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-12-explain-visual-dashboard-design.md`

**Branch:** `feature/explain-visual-dashboard` (already created and contains the approved spec).

## Global Constraints

- Do NOT change `metrics.jsonl`, `frames.bin`, `obs.bin`, `stream.json`, or `run.json` layouts; old runs must parse.
- No `rl_agent` changes. All code in this plan lives in `rl_dash`.
- No new crate dependency; use egui's painter and the existing `egui_plot`.
- IG attribution is COMPLETE per action dimension (episode-mean baseline). Trace top-k is PARTIAL and JOINT over the taken action. Never render or label one as the other.
- No invented values: unplaced timeline entries keep `unplaced (iteration i, step s)`; missing heatmap/ontology/attribution gets an explicit message.
- Deterministic output for identical inputs: declaration-order nodes, magnitude-desc/id-asc ties, no wall-clock timestamps in state used by export.
- Reports (`explain/ep_*.md|html`) must stay byte-identical for identical inputs; the Overview text must not change.
- Conventional Commits; one task per commit. Every task must pass `cargo fmt --all`, `cargo clippy -p rl_dash --all-targets -- -D warnings`, and `cargo test -p rl_dash -q`.

## Review Focus

1. A deep/wide tree (35 channels) must not overlap nodes, clip branches silently, or render unreadable text; collapsed branches must report a hidden count.
2. Action width > 4 (or a missing heatmap) must keep the header combo, tree switcher, heatmap labels, and report in agreement, with no out-of-bounds indexing.
3. Missing heatmap / ontology / attribution must produce explicit messages or a flat channel fallback, never a guessed tree or fabricated numbers.
4. Focus changes (heatmap click, timeline click, dim switch, episode switch, fresh heatmap) must keep the tree and summary on the same `(row, dim)` and clear stale state.
5. Trace vs IG conflation: quick-rationale bars and the reliance trend say partial/joint; the tree and concept bars say complete per dim. No trace data may feed the tree.

---

### Task 1: Shared episode overview

**Files:**
- Create: `rl_dash/src/explain/episode.rs`
- Modify: `rl_dash/src/explain.rs` (module declaration)
- Modify: `rl_dash/src/explain/narrative.rs:36-66` (Overview derivation)
- Test: inside `episode.rs` and existing `narrative.rs` tests

**Interfaces:**
- Consumes: `crate::flight::wire::Sample` (`flags`, `sim_time`, `phase`).
- Produces:
  ```rust
  #[derive(Debug, Clone, PartialEq)]
  pub enum Outcome { TerminatedCrash, TruncatedStepBudget, Unknown }
  impl Outcome { pub fn label(self) -> &'static str } // exact report strings

  #[derive(Debug, Clone, PartialEq)]
  pub struct EpisodeOverview {
      pub steps: usize,
      pub duration_s: f32,
      pub outcome: Outcome,
      pub phase_counts: [usize; 3],
  }
  pub fn episode_overview(frames: &[Sample]) -> EpisodeOverview
  ```

- [ ] **Step 1: Write the failing tests** in `rl_dash/src/explain/episode.rs`

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::{Sample, PHASE_NONE};

    fn frame(step: u32, flags: u32, phase: u32, sim_time: f64) -> Sample {
        Sample { step, episode: 1, flags, phase, sim_time, ..Sample::test_frame(1, step) }
    }

    #[test]
    fn empty_frames_are_unknown_and_zeroed() {
        let o = episode_overview(&[]);
        assert_eq!(o.steps, 0);
        assert_eq!(o.duration_s, 0.0);
        assert_eq!(o.outcome, Outcome::Unknown);
        assert_eq!(o.phase_counts, [0, 0, 0]);
    }

    #[test]
    fn crash_wins_when_the_last_frame_sets_the_low_flag_bit() {
        let frames = [frame(0, 0, 0, 0.0), frame(1, 1, 1, 1.5)];
        let o = episode_overview(&frames);
        assert_eq!(o.duration_s, 1.5);
        assert_eq!(o.outcome, Outcome::TerminatedCrash);
        assert_eq!(o.outcome.label(), "TERMINATED (crash)");
    }

    #[test]
    fn non_crash_flags_mean_the_step_budget_ran_out() {
        let frames = [frame(0, 0, 0, 0.0), frame(1, 2, 1, 0.5)];
        let o = episode_overview(&frames);
        assert_eq!(o.outcome, Outcome::TruncatedStepBudget);
        assert_eq!(o.outcome.label(), "TRUNCATED (step budget)");
    }

    #[test]
    fn zero_flags_mean_unknown_and_phases_count_only_known_phases() {
        let frames = [
            frame(0, 0, 0, 0.0),
            frame(1, 0, 1, 0.1),
            frame(2, 0, 2, 0.2),
            frame(3, 0, 3, 0.3),
            frame(4, 0, PHASE_NONE, 0.4),
        ];
        let o = episode_overview(&frames);
        assert_eq!(o.outcome, Outcome::Unknown);
        assert_eq!(o.outcome.label(), "UNKNOWN");
        assert_eq!(o.phase_counts, [1, 1, 1]);
        assert_eq!(o.steps, 5);
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p rl_dash -q episode::`
Expected: FAIL — `cannot find function episode_overview` / `cannot find type Outcome`.

- [ ] **Step 3: Implement `episode.rs`**

Outcome label strings must be exactly `TERMINATED (crash)`, `TRUNCATED (step budget)`, `UNKNOWN`. Outcome follows the current report logic: any non-zero flag makes it terminated; if the last frame has `flags & 1 != 0` it is a crash, otherwise truncation; no non-zero flags is unknown. `phase_counts` increments only for `phase < 3`; `duration_s` is the last frame's `sim_time` as `f32` (0.0 when empty).

Declare the module in `rl_dash/src/explain.rs` next to the others:

```rust
pub mod episode;
```

- [ ] **Step 4: Refactor `narrative.rs` to use the helper**

Replace the inline steps/duration/outcome/phase block (currently `narrative.rs:36-66`) with `episode::episode_overview(frames)` and print the same lines in the same order and wording. Output must be byte-identical; do not add fields.

- [ ] **Step 5: Run the full `rl_dash` tests**

Run: `cargo test -p rl_dash -q`
Expected: PASS, including the existing `narrative` byte-identical/section tests.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/episode.rs rl_dash/src/explain/narrative.rs
git commit -m "feat(rl_dash): share episode overview between report and dashboard"
```

---

### Task 2: Pure chart encoders

**Files:**
- Create: `rl_dash/src/explain/charts.rs`
- Modify: `rl_dash/src/explain.rs` (module declaration)
- Test: inside `charts.rs`

**Interfaces:**
- Consumes: `rl_agent::ontology::{AttributionTree, NodeValue, Coverage}`, `crate::explain::HeatmapData`, `crate::explain::{NotableDecision, NotableKind}`.
- Produces:
  ```rust
  #[derive(Debug, Clone, PartialEq)]
  pub struct BarRow {
      pub label: String,
      pub net: f32,
      pub magnitude: f32,
      pub share: f32, // 0.0..=1.0, length of the bar
      pub note: String,
  }
  pub fn concept_bars(tree: &AttributionTree, n: usize) -> Vec<BarRow>;
  pub fn channel_bars(names: &[String], values: &[f32], n: usize) -> Vec<BarRow>;
  pub fn trace_driver_bars(topk: &[(usize, f64)], names: &[String], n: usize) -> Vec<BarRow>;
  pub fn violation_bars(counts: &[(String, usize)]) -> Vec<BarRow>;
  pub fn bar_color(net: f32, max_abs: f32) -> egui::Color32;
  pub fn edge_width(magnitude: f32, root_magnitude: f32) -> f32; // clamped 1.0..=6.0

  pub const LANE_SPIKE: u8 = 0;
  pub const LANE_VIOLATION: u8 = 1;
  pub const LANE_MAGNITUDE: u8 = 2;
  pub const LANE_LABELS: [&str; 3] = ["entropy", "violation", "IG magnitude"];

  #[derive(Debug, Clone, PartialEq)]
  pub struct LaneMarker {
      pub entry: usize,      // index into the caller's entry slice
      pub step: u32,
      pub lane: u8,
      pub label: String,     // exactly `notable_label(entry)`
      pub placeable: bool,
      pub row: Option<usize>,
  }
  pub fn timeline_markers(entries: &[NotableDecision], heatmap: Option<&HeatmapData>) -> Vec<LaneMarker>;
  ```
- Rendering functions (also here; no unit tests beyond empty-input no-panic):
  ```rust
  pub fn draw_bars(ui: &mut egui::Ui, id_salt: &str, rows: &[BarRow], width: f32);
  pub fn draw_timeline(ui: &mut egui::Ui, markers: &[LaneMarker], max_step: u32) -> Option<usize>;
  ```

- [ ] **Step 1: Write the failing tests** in `charts.rs`

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rl_agent::ontology::{AttributionTree, Coverage, NodeValue};

    fn node(id: &str, label: &str, net: f32, magnitude: f32, children: Vec<NodeValue>) -> NodeValue {
        NodeValue {
            id: id.into(), label: label.into(), description: None, rules: vec![],
            net, magnitude, coverage: Coverage::Complete, children, channels: vec![],
        }
    }

    fn tree() -> AttributionTree {
        AttributionTree {
            root: node("root", "UAV", 0.3, 0.5, vec![
                node("a", "Altitude", 0.2, 0.4, vec![]),
                node("b", "Lateral", 0.1, 0.1, vec![]),
            ]),
            unmapped: vec![],
            coverage: Coverage::Complete,
        }
    }

    #[test]
    fn concept_bars_rank_by_magnitude_and_scale_to_the_root() {
        let rows = concept_bars(&tree(), 5);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].label, "Altitude");
        assert!((rows[0].share - 0.8).abs() < 1e-6);
        assert!((rows[1].share - 0.2).abs() < 1e-6);
        assert_eq!(rows[0].net, 0.2);
        assert!(rows[0].note.contains("complete"));
    }

    #[test]
    fn a_zero_root_does_not_divide_by_zero() {
        let t = AttributionTree { root: node("root", "UAV", 0.0, 0.0, vec![]), unmapped: vec![], coverage: Coverage::Complete };
        assert!(concept_bars(&t, 5).is_empty());
    }

    #[test]
    fn channel_bars_sort_by_absolute_value_and_name_missing_channels() {
        let names = vec!["a".to_string()];
        let rows = channel_bars(&names, &[0.2, -0.5], 5);
        assert_eq!(rows[0].label, "f1");
        assert_eq!(rows[0].net, -0.5);
        assert_eq!(rows[0].share, 1.0);
        assert!((rows[1].share - 0.4).abs() < 1e-6);
    }

    #[test]
    fn trace_driver_bars_keep_signed_values_and_out_of_range_names() {
        let rows = trace_driver_bars(&[(0, 0.5), (7, -0.25)], &["a".to_string()], 3);
        assert_eq!(rows[0].label, "a");
        assert_eq!(rows[0].net, 0.5);
        assert_eq!(rows[1].label, "f7");
        assert_eq!(rows[1].net, -0.25);
    }

    #[test]
    fn edge_width_clamps_between_one_and_six_pixels() {
        assert_eq!(edge_width(0.0, 0.0), 1.0);
        assert_eq!(edge_width(1.0, 1.0), 6.0);
        assert_eq!(edge_width(0.5, 1.0), 3.5);
    }

    #[test]
    fn bar_color_splits_sign_and_greys_at_zero() {
        let pos = bar_color(1.0, 1.0);
        let neg = bar_color(-1.0, 1.0);
        assert!(pos.g() > pos.r());
        assert!(neg.r() > neg.g());
        assert_eq!(bar_color(0.0, 1.0), bar_color(0.0, 2.0));
    }

    #[test]
    fn timeline_markers_keep_labels_lanes_and_row_mapping() {
        let entries = vec![
            NotableDecision { kind: NotableKind::Magnitude { magnitude: 1.0 }, iteration: None, step: 20, episode: 1, placeable: true },
            NotableDecision { kind: NotableKind::Conformance { rule: "r".into() }, iteration: Some(7), step: 30, episode: 1, placeable: false },
        ];
        let heatmap = HeatmapData {
            data: vec![vec![0.0]], full: vec![vec![vec![0.0]]], feature_names: vec![],
            episode: 1, ig_steps: 20, action_labels: vec!["Roll".into()], row_steps: vec![10, 20],
        };
        let m = timeline_markers(&entries, Some(&heatmap));
        assert_eq!(m[0].lane, LANE_MAGNITUDE);
        assert_eq!(m[0].row, Some(1));
        assert!(m[0].placeable);
        assert_eq!(m[1].lane, LANE_VIOLATION);
        assert_eq!(m[1].row, None);
        assert!(!m[1].placeable);
        assert_eq!(m[1].label, "unplaced (iteration 7, step 30) — violation r");
    }

    #[test]
    fn violation_bars_rank_by_count() {
        let rows = violation_bars(&[("a".into(), 2usize), ("b".into(), 4usize)]);
        assert_eq!(rows[0].label, "b");
        assert_eq!(rows[0].share, 1.0);
        assert_eq!(rows[1].share, 0.5);
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p rl_dash -q charts::`
Expected: FAIL — module/types not found.

- [ ] **Step 3: Implement `charts.rs`**

Rules the tests pin:
- `concept_bars`: use `rl_agent::ontology::ranked_concepts(&tree.root, n)`; `share = magnitude / tree.root.magnitude` when root magnitude > 0, else no rows; `note = coverage.label()`.
- `channel_bars`: iterate `values` with `names.get(i).cloned().unwrap_or_else(|| format!("f{i}"))`; sort by `magnitude` desc then label asc; `share = magnitude / max_abs` (max 0 → empty).
- `trace_driver_bars`: preserve stored order, `net = attr as f32`, `magnitude = |attr|`, names fall back to `f{idx}`, `share = magnitude / max_abs`.
- `violation_bars`: empty when none; `net = count as f32`, `magnitude` same, `share = count / max_count`, note `"violations in this episode"`.
- `bar_color`: neutral grey at zero; positive green-leaning, negative red-leaning, scaled by `|net|/max_abs` clamped to 1. Both calls with zero net return the same colour regardless of `max_abs`.
- `edge_width`: `1.0 + 5.0 * (magnitude / root_magnitude).clamp(0.0, 1.0)`, and `1.0` when `root_magnitude <= 0`.
- `timeline_markers`: map `kind` to lane (`EntropySpike` → 0, `Conformance` → 1, `Magnitude` → 2); `row = heatmap.and_then(|h| h.row_steps.iter().position(|&s| s == entry.step))`; `placeable = entry.placeable && row.is_some()`; `label = crate::explain::notable_label(entry)`; preserve entry order.
- `draw_bars`: per row, label text left (ellipsized to 24 chars), bar rect width `share * width`, colour from `bar_color`, value text `net {:+0.3} · magnitude {0.3} · note`.
- `draw_timeline`: allocate `(available_width, LANE_LABELS.len() as f32 * 22.0 + 24.0)`, draw the three lane labels left, step ticks, one circle per marker at `x = step/max_step`, `y = lane`; hover shows `label`; click within 8 px returns `Some(entry)`; axis label says `rollout step`.

Declare in `rl_dash/src/explain.rs`:

```rust
pub mod charts;
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p rl_dash -q charts::`
Expected: PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/charts.rs
git commit -m "feat(rl_dash): add pure chart encoders for explain visuals"
```

---

### Task 3: Ontology tree layout and painter

**Files:**
- Create: `rl_dash/src/explain/tree_view.rs`
- Modify: `rl_dash/src/explain.rs` (module declaration)
- Test: inside `tree_view.rs`

**Interfaces:**
- Consumes: `rl_agent::ontology::NodeValue`, `crate::explain::charts::edge_width`.
- Produces:
  ```rust
  #[derive(Debug, Clone, Copy)]
  pub struct TreeConstraints {
      pub node_height: f32,   // default 24.0
      pub row_gap: f32,       // default 8.0
      pub layer_width: f32,   // default 190.0
      pub layer_gap: f32,     // default 40.0
      pub max_label_chars: usize, // default 28
  }
  impl Default for TreeConstraints { /* the values above */ }

  #[derive(Debug, Clone, PartialEq)]
  pub struct SceneNode {
      pub id: String,        // path id: "id/id" / "id/id/channel"
      pub label: String,     // ellipsized
      pub full_label: String,
      pub net: f32,
      pub magnitude: f32,
      pub coverage: String,
      pub depth: usize,      // root children start at 0
      pub pos: egui::Pos2,   // top-left
      pub size: egui::Vec2,
      pub is_channel: bool,
  }

  #[derive(Debug, Clone, PartialEq)]
  pub struct SceneEdge { pub from: String, pub to: String, pub width: f32, pub net: f32 }

  #[derive(Debug, Clone, PartialEq)]
  pub struct TreeScene {
      pub nodes: Vec<SceneNode>,
      pub edges: Vec<SceneEdge>,
      pub size: egui::Vec2,
      pub hidden: usize,     // descendants of collapsed nodes
  }

  pub fn layout_tree(
      root: &rl_agent::ontology::NodeValue,
      collapsed: &std::collections::BTreeSet<String>,
      c: &TreeConstraints,
  ) -> TreeScene;

  #[derive(Debug, Clone, Default)]
  pub struct TreeHit { pub clicked: Option<String>, pub hovered: Option<String> }
  pub fn draw_tree(ui: &mut egui::Ui, id_salt: &str, scene: &TreeScene) -> TreeHit;
  ```

- [ ] **Step 1: Write the failing layout tests** in `tree_view.rs`

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rl_agent::ontology::{ChannelValue, Coverage, NodeValue};
    use std::collections::BTreeSet;

    fn node(id: &str, label: &str, children: Vec<NodeValue>, channels: Vec<ChannelValue>) -> NodeValue {
        NodeValue {
            id: id.into(), label: label.into(), description: None, rules: vec![],
            net: 1.0, magnitude: 1.0, coverage: Coverage::Complete,
            children, channels,
        }
    }
    fn ch(name: &str, value: f32) -> ChannelValue { ChannelValue { name: name.into(), value } }

    fn tree() -> NodeValue {
        node("root", "UAV", vec![
            node("a", "Altitude", vec![node("a1", "Climb", vec![], vec![ch("altitude", 0.4)])], vec![ch("vz", 0.1)]),
            node("b", "Lateral", vec![], vec![ch("roll_rate", -0.2)]),
        ], vec![])
    }

    fn scene(collapsed: &BTreeSet<String>) -> TreeScene {
        layout_tree(&tree(), collapsed, &TreeConstraints::default())
    }

    #[test]
    fn root_children_start_at_depth_zero_and_channels_are_leaves() {
        let s = scene(&BTreeSet::new());
        let alt = s.nodes.iter().find(|n| n.full_label == "Altitude").unwrap();
        assert_eq!(alt.depth, 0);
        assert!(!alt.is_channel);
        let vz = s.nodes.iter().find(|n| n.full_label == "vz").unwrap();
        assert_eq!(vz.depth, 1);
        assert!(vz.is_channel);
        assert_eq!(vz.net, 0.1);
        assert_eq!(vz.magnitude, 0.1);
    }

    #[test]
    fn leaves_stack_without_overlap_parents_centre_on_children() {
        let s = scene(&BTreeSet::new());
        let mut leaves: Vec<f32> = s.nodes.iter()
            .filter(|n| n.children_leaves_marker())
            .map(|n| n.pos.y)
            .collect();
        // fallback if helper absent: use channels and childless nodes
        if leaves.is_empty() {
            leaves = s.nodes.iter()
                .filter(|n| n.is_channel || !s.nodes.iter().any(|m| s.edges.iter().any(|e| e.from == n.id && e.to == m.id)))
                .map(|n| n.pos.y)
                .collect();
        }
        leaves.sort_by(f32::total_cmp);
        for w in leaves.windows(2) { assert!(w[1] > w[0], "leaves overlap: {w:?}"); }

        let alt = s.nodes.iter().find(|n| n.full_label == "Altitude").unwrap();
        let kids: Vec<&SceneNode> = s.nodes.iter()
            .filter(|n| alt_contains(&s, &alt.id, &n.id))
            .collect();
        if let (Some(first), Some(last)) = (kids.first(), kids.last()) {
            let mid = (first.pos.y + last.pos.y) / 2.0;
            assert!((alt.pos.y + alt.size.y / 2.0 - mid).abs() <= 8.0);
        }
    }

    fn alt_contains(_s: &TreeScene, _from: &str, _to: &str) -> bool { true } // replaced by real check below

    #[test]
    fn collapsing_a_node_hides_its_descendants_and_counts_them() {
        let mut collapsed = BTreeSet::new();
        collapsed.insert("a".to_string());
        let s = scene(&collapsed);
        assert!(s.nodes.iter().all(|n| n.full_label != "Climb" && n.full_label != "altitude"));
        assert!(s.hidden >= 2);
        assert!(s.nodes.iter().any(|n| n.full_label == "Altitude"));
    }

    #[test]
    fn layout_is_deterministic_and_edges_reference_visible_nodes() {
        let a = scene(&BTreeSet::new());
        let b = scene(&BTreeSet::new());
        assert_eq!(a, b);
        for e in &a.edges {
            assert!(a.nodes.iter().any(|n| n.id == e.from));
            assert!(a.nodes.iter().any(|n| n.id == e.to));
            assert!((1.0..=6.0).contains(&e.width));
        }
    }

    #[test]
    fn long_labels_are_ellipsized_but_keep_the_full_text() {
        let long = "Very long concept label that cannot fit in one node box";
        let t = node("root", "UAV", vec![node("x", long, vec![], vec![ch("altitude", 0.1)])], vec![]);
        let s = layout_tree(&t, &BTreeSet::new(), &TreeConstraints::default());
        let n = s.nodes.iter().find(|n| n.full_label == long).unwrap();
        assert!(n.label.chars().count() <= 29, "{}", n.label);
        assert!(n.label.ends_with('…'));
    }
}
```

Note to implementer: the two helper calls in `leaves_stack_without_overlap_parents_centre_on_children` are placeholders. Replace them with direct checks before running: a leaf is a node with no children and no channels, or `is_channel`; a parent's centre is the midpoint of the first and last of its direct children in `s.nodes` order (edges give parent/child ids). Do not leave placeholder helpers in the committed test.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p rl_dash -q tree_view::`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `layout_tree` and `draw_tree`**

Layout rules:
1. Do not draw the root. Its children are depth 0; each node's channels come first at `depth + 1`, then its children at `depth + 1`, in declaration order.
2. Node id is the slash path (`a`, `a/vz`, `a/a1`); channel id is `parent_path/channel_name`. Channel node label is the channel name, `net = value`, `magnitude = |value|`, `coverage = ""`, `is_channel = true`.
3. A node with no visible children is a leaf and takes the next row: `y = cursor`, `cursor += node_height + row_gap`. A node with visible children lays them out first, then centres itself on the midpoint of its first and last child centres.
4. `x = depth as f32 * (layer_width + layer_gap)`; every node's size is `(layer_width, node_height)`.
5. If a node id is in `collapsed` and it has children or channels, do not emit its descendants; add their count (all channel and child descendants, recursively) to `hidden`.
6. `scene.size = (max x + layer_width, cursor - row_gap)` with zero when nothing is drawn. `edges` join each emitted parent to each emitted direct child (channels and concept children) with `width = charts::edge_width(child.magnitude, root.magnitude)` and `net = child.net`.
7. Labels longer than `max_label_chars` become `first (max_label_chars - 1) chars + "…"`; `full_label` keeps the original.

`draw_tree` rules: allocate `scene.size` with `Sense::click()`; paint edges first (stroke width/colour by `charts::bar_color(edge.net, root_max_abs)` where root max is `scene.nodes` max magnitude, or neutral when 0), then node boxes (fill `charts::bar_color`, rounded 4 px, text label + `net {:+0.2}` + `{magnitude:.2}`), channel nodes as rounded pills. `hovered`/`clicked` come from `response.hover_pos()`/`response.clicked()` hit-testing node rects. When a node is hovered, `response.clone().on_hover_ui` shows `full_label`, `net`, `magnitude`, and `coverage` (or channel sign). Return the ids.

Declare in `rl_dash/src/explain.rs`:

```rust
pub mod tree_view;
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p rl_dash -q tree_view::`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain/tree_view.rs
git commit -m "feat(rl_dash): add ontology tree layout and painter"
```

---

### Task 4: Decision tree panel (replaces the text card)

**Files:**
- Modify: `rl_dash/src/explain.rs` (`ExplainTab` fields, `render_header`, `render_heatmap`, replace `render_decision_card` with `render_decision_tree`)
- Test: inside `explain.rs` tests

**Interfaces:**
- Consumes: `explain::tree_view::{layout_tree, draw_tree, TreeConstraints, TreeScene}`, `explain::charts::{channel_bars, draw_bars}`, `ontology_view::card_tree`, `action_label`.
- Produces (in `explain.rs`):
  ```rust
  pub(crate) fn action_labels_for(heatmap: Option<&HeatmapData>) -> Vec<String>;
  impl ExplainTab {
      fn set_focus(&mut self, row: usize, dim: usize);
      fn render_decision_tree(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>);
  }
  ```
  New field: `tree_collapsed: std::collections::BTreeSet<String>` (empty in `new()`).

- [ ] **Step 1: Write the failing tests** in `explain.rs` tests

```rust
#[test]
fn action_labels_come_from_the_heatmap_past_four_dims() {
    let heatmap = HeatmapData {
        data: vec![], full: vec![], feature_names: vec![], episode: 1, ig_steps: 20,
        action_labels: (0..6).map(|i| format!("action {i}")).collect(), row_steps: vec![],
    };
    let labels = action_labels_for(Some(&heatmap));
    assert_eq!(labels.len(), 6);
    assert_eq!(labels[4], "action 4");
    let fallback = action_labels_for(None);
    assert_eq!(fallback, vec!["Roll", "Pitch", "Yaw", "Throttle"]);
}

#[test]
fn focusing_a_cell_syncs_the_action_dim_and_clears_collapse() {
    let mut tab = ExplainTab::new();
    tab.tree_collapsed.insert("a".into());
    tab.set_focus(3, 2);
    assert_eq!(tab.selected_cell, Some((3, 2)));
    assert_eq!(tab.action_dim, 2);
    assert!(tab.tree_collapsed.is_empty());
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p rl_dash -q explain::tests::action_labels_come_from_the_heatmap`
Expected: FAIL — function/field not found.

- [ ] **Step 3: Implement the state and helpers**

- `action_labels_for`: return `heatmap.action_labels.clone()` when a heatmap exists with a non-empty label list; otherwise `(0..ACTION_LABELS.len()).map(action_label).collect()`.
- `set_focus(row, dim)`: set `selected_cell`, set `action_dim = dim`, clear `tree_collapsed`.
- Header combo: build its items from `action_labels_for(self.heatmap_data.as_ref())` instead of the fixed `ACTION_LABELS`; selecting an item calls `set_focus` for the currently selected row when one exists, else just sets `action_dim` and clears `selected_cell`.
- Heatmap cell click: call `self.set_focus(i, d)`.

- [ ] **Step 4: Implement `render_decision_tree`**

Delete the old text card body and render instead:
- Nothing focused: `"Click a heatmap cell to explain a decision."`
- Header when focused:
  - `Decision — episode {e}, step {s}, {action} command` (action from the focused column label).
  - Identity line `episode {e} · rollout step {s} · {action} command · {phase}` (phase rules unchanged from the old card).
  - `source: IG, {action} command: complete`.
  - Policy line unchanged: `policy: entropy {e:.3} · μ[{action}] {mu:+.3}` or `policy: not traced`.
  - Conformance lines unchanged from the old card.
- Dim switcher: segmented buttons from `action_labels_for(heatmap)`, `selected == Some(self.action_dim)`; click calls `set_focus(row, dim)`.
- Tree area, capped height 460 px inside `egui::ScrollArea::vertical()` and `ScrollArea::horizontal()`:
  - Compute `card_tree` and `layout_tree(&tree.root, &self.tree_collapsed, &TreeConstraints::default())`.
  - `draw_tree`; on `clicked`, toggle the id in `tree_collapsed` (cleared with "Show all" button when the set is non-empty); show `"{hidden} hidden by collapsed branches"` when `scene.hidden > 0`.
  - Under the canvas, show the selected node's values (full label, net, magnitude, coverage) so hover data is not hover-only.
- Fallbacks in this order:
  1. No `heatmap_data`: `"Compute the heatmap to see the attribution tree."`
  2. No `bound_ontology` but a row exists: flat bars from `charts::channel_bars(&h.feature_names, h.full[row][dim], 10)` with the exact line `"no ontology bound — flat channel attribution (IG, complete per dim)"`.
  3. `card_tree` returns `None`: `"no stored attribution for this cell"`.
- Keep the function called from `ui()` in the old order for this task (the dashboard shell arrives in Task 5).

- [ ] **Step 5: Run the tests**

Run: `cargo test -p rl_dash -q`
Expected: PASS, including the two new tests and all existing explain tests.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/explain.rs
git commit -m "feat(rl_dash): draw the decision ontology tree in the Explain tab"
```

---

### Task 5: Dashboard shell, overview strip, timeline, and details

**Files:**
- Modify: `rl_dash/src/explain.rs` (layout shell, overview, timeline, details, quick-rationale move)
- Test: inside `explain.rs` tests

**Interfaces:**
- Consumes: everything from Tasks 1–4 plus `episode::episode_overview`, `charts::{concept_bars, violation_bars, timeline_markers, draw_timeline, draw_bars, trace_driver_bars}`, existing `notable_decisions`, `concept_trend`, `episode_violations`, `notable_label`.
- Produces:
  ```rust
  const NOTABLE_TOP_N: usize = 5;
  impl ExplainTab {
      fn render_overview(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>);
      fn render_timeline(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>);
      fn render_details(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>);
      fn focused_sample_index(&self, trace: &crate::model::DecisionTrace) -> Option<usize>;
  }
  ```

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn focused_sample_prefers_the_focused_rollout_step_then_the_newest() {
    let mut tab = ExplainTab::new();
    let trace = DecisionTrace {
        sample_steps: vec![10, 42, 99],
        topk_features: vec![vec![], vec![], vec![]],
        ..Default::default()
    };
    tab.selected_cell = Some((0, 0));
    tab.heatmap_data = Some(HeatmapData {
        data: vec![vec![0.0], vec![0.0], vec![0.0]], full: vec![vec![vec![0.0]]; 3],
        feature_names: vec![], episode: 1, ig_steps: 20, action_labels: vec!["Roll".into()],
        row_steps: vec![10, 42, 99],
    });
    assert_eq!(tab.focused_sample_index(&trace), Some(1));
    tab.selected_cell = None;
    assert_eq!(tab.focused_sample_index(&trace), Some(2));
}

#[test]
fn the_timeline_and_the_fallback_list_use_the_same_entries() {
    let entries = notable_decisions(&RunModel::default(), None, 1, &[], None, 0, None, NOTABLE_TOP_N);
    let markers = charts::timeline_markers(&entries, None);
    assert_eq!(markers.len(), entries.len());
}
```

(`RunModel::default()` may not implement Default; if it does not, build the smallest `RunModel` the existing tests use, or assert the shared-constant relationship with a literal `entries: Vec<NotableDecision>` passed through `timeline_markers`.)

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p rl_dash -q explain::tests::focused_sample`
Expected: FAIL — method not found.

- [ ] **Step 3: Implement the shell and overview**

- `ui()` becomes:
  1. `egui::ScrollArea::vertical().show(ui, |ui| { ... })` around everything.
  2. `self.render_header(ui, run);`
  3. `self.render_overview(ui, run); ui.separator();`
  4. Main area: if `ui.available_width() >= 1000.0`, `ui.columns(2, |cols| { self.render_heatmap(&mut cols[0], run); self.render_decision_tree(&mut cols[1], run); })`; otherwise `render_heatmap` then `render_decision_tree`.
  5. `self.render_timeline(ui, run);`
  6. `self.render_details(ui, run);`
- `render_overview`:
  - Ensure the episode frames (`ensure_card_frames`) and call `episode::episode_overview`; empty frames says `"no replay frames for episode {e}"`.
  - Snapshot line: `"{steps} steps · {duration:.1} s · {outcome label} · phases {a}/{b}/{c}"`.
  - Violations: `episode_violations(run, episode, frames)`, count per rule into a sorted `Vec<(String, usize)>`, render `charts::draw_bars` with `violation_bars`; label `"violations in this episode ({n})"`; none says `"no violations in this episode"`.
  - Move the concept-reliance plot here from `render_quick_rationale`, keeping its label exactly `"Concept reliance — top-k trace, taken action (all dims) — partial"` and its empty message `"no decision traces in this run"`.
- `render_timeline`:
  - `entries = notable_decisions(run, self.selected_iteration, episode, frames, self.heatmap_data.as_ref(), self.action_dim, self.bound_ontology.as_ref(), NOTABLE_TOP_N)`.
  - `markers = charts::timeline_markers(&entries, self.heatmap_data.as_ref())`; `max_step = heatmap.row_steps.max() or entries.max(step)`.
  - Draw with `charts::draw_timeline`; on `Some(entry)`, if `markers[entry].placeable` and `row` is set, `set_focus(row, self.action_dim)`.
  - Under the chart, a collapsing "entries" list rendered from the same `entries` with `notable_label`, exactly as today (including the unplaced format).
  - No run/episode says the corresponding explicit message.

- [ ] **Step 4: Implement details and quick-rationale bars**

- `render_details` is one `ui.collapsing("Details", ...)` containing: quick rationale, counterfactual explorer, conformance violations (full plots), and export status. Export button stays in the header.
- Quick rationale: keep the source label `"top-k trace, taken action (all dims) — partial"`. Choose `focused_sample_index(trace)` (exact rollout step from the focused heatmap row, else the newest sample); render `trace_driver_bars(topk, names, 5)` with `charts::draw_bars`; each bar's note gains `driver_path` when an ontology is bound. Keep the entropy and `μ`/`log σ` lines from today.
- `focused_sample_index(trace)`: focused heatmap row → `row_steps[row]`; return `trace.sample_steps.iter().position(|&s| s == u64::from(step))`; otherwise `trace.sample_steps.len().min(trace.topk_features.len()).checked_sub(1)`. Trace steps are `u64`; convert with `u64::from`.

- [ ] **Step 5: Run the full tests and clippy**

Run:
```
cargo test -p rl_dash -q
cargo clippy -p rl_dash --all-targets -- -D warnings
```
Expected: PASS and clean.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/explain.rs
git commit -m "feat(rl_dash): lay out the Explain visual dashboard"
```

---

### Task 6: Documentation and full verification

**Files:**
- Modify: `docs/rl_explainability_guide.md` (Explain tab section)
- Modify: `docs/superpowers/specs/2026-12-12-explain-visual-dashboard-design.md` (status → implemented)
- Test: full gate

**Interfaces:**
- Consumes: everything above.
- Produces: docs matching shipped behavior.

- [ ] **Step 1: Update the guide**

Rewrite the Explain tab section to match the dashboard:
- Toolbar, overview strip (episode snapshot, concept reliance trend, violations-in-episode bars), two-column main area, timeline, Details.
- Decision tree: layout (root concepts → sub-concepts → channels), encodings (edge width by magnitude, signed colour and printed numbers), IG complete per dim, coverage badges, collapse and hidden count.
- Action-dimension switcher and its labels (`action {n}` past four).
- Timeline chart: lanes, click-to-focus, placeable vs unplaced behaviour.
- Fallbacks: no heatmap, no ontology (flat channel bars), no stored attribution, no replay frames.
- Update the existing "Known limitations" only where behavior changed; the source/fidelity prose stays.

- [ ] **Step 2: Set the spec status**

Change the design spec's status line to exactly `**Status:** Implemented (2026-12-12)`.

- [ ] **Step 3: Format and run the full gate** (check exit codes explicitly; do not pipe a gate through `tail` without checking it)

```
cargo fmt --all --check
cargo clippy -p rl_agent --all-targets -- -D warnings
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
cargo clippy -p rl_dash --all-targets -- -D warnings
cargo test -p rl_agent -q
cargo test -p rl_agent --features explain -q
cargo test -p rl_dash -q
```
Expected: every command exits 0 with no warnings. If `cargo fmt` rewrites files, commit formatting in a separate `style: apply rustfmt` commit before the docs commit.

- [ ] **Step 4: Commit**

```bash
git add docs/rl_explainability_guide.md docs/superpowers/specs/2026-12-12-explain-visual-dashboard-design.md
git commit -m "docs: document the visual explain dashboard"
```

- [ ] **Step 5: Whole-branch review**

Generate the review package from the branch base and run the standard whole-branch review (constraints, cross-task wiring, fidelity labels, layout edge cases), then fix findings before merging.

---

## Self-Review Notes

- Spec coverage: episode overview (Task 1), concept/driver/violation bars and timeline encoders (Task 2), tree layout/painter (Task 3), decision tree panel + dimension sync + fallbacks (Task 4), dashboard shell + overview + timeline + details (Task 5), docs/gate (Task 6).
- Type consistency: `HeatmapData` stays the single payload; `TimelineMarker.entry` indexes the caller's entry vec; `action_labels_for` is the only label source; `set_focus` is the only focus mutator.
- Deliberately left to the builder: exact colours beyond the tested sign property, bar/timeline pixel geometry, breakpoint constants, and whether to cache `TreeScene` (recompute is cheap at ~50 nodes).
