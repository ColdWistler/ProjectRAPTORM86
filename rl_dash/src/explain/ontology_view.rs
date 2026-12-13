//! Ontology-backed rendering helpers for the Explain tab's Quick Rationale.
//!
//! The trace attribution is PARTIAL and JOINT (top-k of `log_prob.sum_dim(0)`
//! of the taken action over all dims), so the roll-ups here are labelled
//! partial; IG heatmaps are the COMPLETE per-dimension attribution and are
//! rendered elsewhere.

use rl_agent::ontology::{ranked_concepts, AttributionTree, BoundOntology};

/// Roll one trace sample's top-k attributions up the bound ontology.
///
/// Every index maps to its feature name (`f{idx}` when out of range), duplicate
/// names accumulate, and the f64 attributions narrow to the f32 the ontology
/// rolls up in.
pub fn sample_tree(
    bound: &BoundOntology,
    feature_names: &[String],
    topk: &[(usize, f64)],
) -> AttributionTree {
    let mut values = std::collections::BTreeMap::new();
    for &(idx, attr) in topk {
        let name = feature_names
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("f{idx}"));
        *values.entry(name).or_insert(0.0) += attr as f32;
    }
    bound.attribute(&values)
}

/// `"Label / ... / channel"` for a feature index, falling back to `f{idx}`
/// when the index has no name or the name is not bound to a leaf.
pub fn driver_path(bound: &BoundOntology, feature_names: &[String], idx: usize) -> String {
    let name = feature_names
        .get(idx)
        .cloned()
        .unwrap_or_else(|| format!("f{idx}"));
    bound.concept_path(&name).unwrap_or(name)
}

/// Top-`n` concept roll-up lines, ranked by magnitude descending, showing both
/// the signed net and the magnitude plus the node's coverage.
pub fn ranked_concept_lines(tree: &AttributionTree, n: usize) -> Vec<String> {
    ranked_concepts(&tree.root, n)
        .iter()
        .map(|node| {
            format!(
                "{}  net {:+.2}  magnitude {:.2}  ({})",
                node.label,
                node.net,
                node.magnitude,
                node.coverage.label()
            )
        })
        .collect()
}

/// One `BTreeMap` from a `[dim][channel]` slice to channel names, naming
/// unnamed channels `f{idx}` rather than dropping them.
fn channel_map(
    heatmap: &super::HeatmapData,
    values: &[f32],
) -> std::collections::BTreeMap<String, f32> {
    let mut map = std::collections::BTreeMap::new();
    for (idx, &v) in values.iter().enumerate() {
        let name = heatmap
            .feature_names
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("f{idx}"));
        *map.entry(name).or_insert(0.0) += v;
    }
    map
}

/// Roll the whole episode's full IG vectors up the ontology for one action
/// dimension: one step map per row, so per-step magnitude is preserved.
///
/// `None` when the heatmap is empty, `dim` has no label column, or a row's
/// channel vector is shorter than the feature-name list (the roll-up would
/// silently skip channels).
pub fn episode_summary(
    heatmap: &super::HeatmapData,
    dim: usize,
    bound: &BoundOntology,
) -> Option<AttributionTree> {
    if heatmap.full.is_empty() || dim >= heatmap.action_labels.len() {
        return None;
    }
    let mut steps = Vec::with_capacity(heatmap.full.len());
    for row in &heatmap.full {
        let values = row.get(dim)?;
        if values.len() < heatmap.feature_names.len() {
            return None;
        }
        steps.push(channel_map(heatmap, values));
    }
    Some(bound.attribute_series(&steps))
}

/// Roll one heatmap cell's full per-channel IG vector up the ontology.
///
/// `None` when `row` or `dim` is out of bounds.
pub fn card_tree(
    heatmap: &super::HeatmapData,
    row: usize,
    dim: usize,
    bound: &BoundOntology,
) -> Option<AttributionTree> {
    let values = heatmap.full.get(row)?.get(dim)?;
    Some(bound.attribute(&channel_map(heatmap, values)))
}

/// Flatten a node into display lines: each node one line with its label,
/// net, magnitude, and coverage, then its channels one indented
/// `name (+value)` line each, then children recursed. Returns `(depth, line)`
/// pairs so the UI can indent without doing any math of its own.
#[allow(dead_code)]
pub fn tree_lines(node: &rl_agent::ontology::NodeValue) -> Vec<(usize, String)> {
    fn walk(node: &rl_agent::ontology::NodeValue, depth: usize, out: &mut Vec<(usize, String)>) {
        out.push((
            depth,
            format!(
                "{}  net {:+.2}  magnitude {:.2}  ({})",
                node.label,
                node.net,
                node.magnitude,
                node.coverage.label()
            ),
        ));
        for ch in &node.channels {
            out.push((depth + 1, format!("{} ({:+.2})", ch.name, ch.value)));
        }
        for child in &node.children {
            walk(child, depth + 1, out);
        }
    }
    let mut out = Vec::new();
    walk(node, 0, &mut out);
    out
}

/// Top-`n` root-child concept lines for an episode summary, plus an
/// `unmapped` warning line when any channel value fell outside the ontology.
#[allow(dead_code)]
pub fn concept_summary_lines(tree: &AttributionTree, n: usize) -> Vec<String> {
    let mut lines = ranked_concept_lines(tree, n);
    if !tree.unmapped.is_empty() {
        let names: Vec<&str> = tree
            .unmapped
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        lines.push(format!("unmapped (not in ontology): {}", names.join(", ")));
    }
    lines
}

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
        let vehicle = tree
            .root
            .children
            .iter()
            .find(|n| n.id == "vehicle")
            .unwrap();
        assert!((vehicle.net - 0.7).abs() < 1e-6);
        assert_eq!(
            tree.coverage,
            rl_agent::ontology::Coverage::Partial {
                present: 2,
                total: 19
            }
        );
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
        assert!(
            lines[0].contains("net +1.00") || lines[0].contains("net +0.90"),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("magnitude")));
    }

    #[test]
    fn episode_summary_uses_the_selected_dimension_and_sums_per_step() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = Ontology::embedded().unwrap().bind(&names).unwrap();
        let h = crate::explain::tests_support::heatmap(names.clone());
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
        let h = crate::explain::tests_support::heatmap(names);
        let t = card_tree(&h, 1, 1, &bound).unwrap();
        assert!((t.root.net - 76.0).abs() < 1e-4);
        assert!(card_tree(&h, 9, 0, &bound).is_none());
    }

    #[test]
    fn tree_lines_show_node_numbers_and_indent_leaf_channels() {
        let (names, bound) = bound19();
        let tree = sample_tree(&bound, &names, &[(0, 0.5), (10, -0.25)]);
        let lines = tree_lines(&tree.root);
        // Root carries net (signed sum) and magnitude (sum of absolute values).
        assert!(lines[0].0 == 0);
        assert!(lines[0].1.contains("net +0.25"), "{}", lines[0].1);
        assert!(lines[0].1.contains("magnitude 0.75"), "{}", lines[0].1);
        assert!(lines[0].1.contains("partial (2/19)"), "{}", lines[0].1);
        // A leaf's channel renders as `name (+value)`, indented under its node.
        let ch = lines
            .iter()
            .find(|(_, l)| l.contains(&names[0]) && l.contains("+0.50"))
            .unwrap_or_else(|| panic!("no channel line for {}: {lines:?}", names[0]));
        assert!(ch.0 > 0, "channel line is indented: {lines:?}");
        // Children are indented deeper than the root.
        assert!(lines.iter().any(|(d, _)| *d > 0), "{lines:?}");
    }
}
