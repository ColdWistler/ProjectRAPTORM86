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
