use crate::explain::charts::edge_width;
use eframe::egui;
use rl_agent::ontology::{ChannelValue, NodeValue};
use std::collections::BTreeSet;

#[allow(dead_code)]
pub struct TreeConstraints {
    #[allow(dead_code)]
    pub node_height: f32,
    pub row_gap: f32,
    pub layer_width: f32,
    pub layer_gap: f32,
    pub max_label_chars: usize,
}

impl Default for TreeConstraints {
    fn default() -> Self {
        Self {
            node_height: 24.0,
            row_gap: 8.0,
            layer_width: 190.0,
            layer_gap: 40.0,
            max_label_chars: 28,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct SceneNode {
    pub id: String,
    pub label: String,
    pub full_label: String,
    pub net: f32,
    pub magnitude: f32,
    pub coverage: String,
    pub depth: usize,
    pub pos: egui::Pos2,
    pub size: egui::Vec2,
    pub is_channel: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneEdge {
    pub from: String,
    pub to: String,
    pub width: f32,
    pub net: f32,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct TreeScene {
    pub nodes: Vec<SceneNode>,
    pub edges: Vec<SceneEdge>,
    pub size: egui::Vec2,
    pub hidden: usize,
}

#[allow(dead_code)]
fn ellipsize(label: &str, max_label_chars: usize) -> String {
    if label.chars().count() <= max_label_chars {
        label.to_string()
    } else {
        let first = &label[..max_label_chars - 1];
        format!("{}…", first)
    }
}

#[allow(dead_code)]
fn coverage_to_string(cov: rl_agent::ontology::Coverage) -> String {
    match cov {
        rl_agent::ontology::Coverage::Complete => "complete".into(),
        rl_agent::ontology::Coverage::Partial { present, total } => {
            format!("partial ({present}/{total})")
        }
    }
}

#[allow(dead_code)]
fn has_visible_concept_children(
    node: &NodeValue,
    edges: &[SceneEdge],
    collapsed: &BTreeSet<String>,
) -> bool {
    if collapsed.contains(&node.id) {
        return false;
    }
    edges
        .iter()
        .any(|e| e.from == node.id && !collapsed.contains(&e.to))
}

#[allow(dead_code)]
fn has_visible_channels(node: &NodeValue, collapsed: &BTreeSet<String>) -> bool {
    if collapsed.contains(&node.id) {
        return false;
    }
    !node.channels.is_empty()
}

#[allow(dead_code)]
fn is_node_leaf(node: &NodeValue, edges: &[SceneEdge], collapsed: &BTreeSet<String>) -> bool {
    !has_visible_concept_children(node, edges, collapsed) && !has_visible_channels(node, collapsed)
}

#[allow(dead_code)]
pub fn layout_tree(
    root: &NodeValue,
    collapsed: &BTreeSet<String>,
    c: &TreeConstraints,
) -> TreeScene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut hidden = 0usize;

    if root.children.is_empty() && root.channels.is_empty() {
        return TreeScene {
            nodes,
            edges,
            size: egui::vec2(0.0, 0.0),
            hidden,
        };
    }

    let root_magnitude = root.magnitude.max(0.0);
    let mut cursor_y = 0.0f32;

    #[allow(clippy::too_many_arguments)]
    fn layout_visible(
        node: &NodeValue,
        depth: usize,
        collapsed: &BTreeSet<String>,
        c: &TreeConstraints,
        cursor_y: &mut f32,
        nodes: &mut Vec<SceneNode>,
        edges: &mut Vec<SceneEdge>,
        root_magnitude: f32,
    ) {
        let is_collapsed = collapsed.contains(&node.id);

        let visible_concept_children: Vec<&NodeValue> = if is_collapsed {
            vec![]
        } else {
            node.children.iter().collect()
        };
        let visible_channels: Vec<&ChannelValue> = if is_collapsed {
            vec![]
        } else {
            node.channels.iter().collect()
        };

        let leaf = is_node_leaf(node, edges, collapsed);

        let x = depth as f32 * (c.layer_width + c.layer_gap);

        if leaf {
            let label_ellipsized = ellipsize(&node.label, c.max_label_chars);
            let net = node.net;
            let magnitude = node.magnitude.abs();
            let coverage = coverage_to_string(node.coverage);

            let scene_node = SceneNode {
                id: node.id.clone(),
                label: label_ellipsized,
                full_label: node.label.clone(),
                net,
                magnitude,
                coverage,
                depth,
                pos: egui::Pos2::new(x, *cursor_y),
                size: egui::Vec2::new(c.layer_width, c.node_height),
                is_channel: false,
            };
            nodes.push(scene_node);
            *cursor_y += c.node_height + c.row_gap;
        } else {
            for channel in &visible_channels {
                let ch_id = format!("{}/{}", node.id, channel.name);
                let ch_label = channel.name.clone();
                let ch_full_label = channel.name.clone();
                let ch_net = channel.value;
                let ch_magnitude = channel.value.abs();
                let ch_coverage = "".to_string();

                let scene_node = SceneNode {
                    id: ch_id.clone(),
                    label: ch_label,
                    full_label: ch_full_label,
                    net: ch_net,
                    magnitude: ch_magnitude,
                    coverage: ch_coverage,
                    depth: depth + 1,
                    pos: egui::Pos2::new(
                        (depth + 1) as f32 * (c.layer_width + c.layer_gap),
                        *cursor_y,
                    ),
                    size: egui::Vec2::new(c.layer_width, c.node_height),
                    is_channel: true,
                };
                nodes.push(scene_node);
                *cursor_y += c.node_height + c.row_gap;

                let width = edge_width(ch_magnitude, root_magnitude);
                edges.push(SceneEdge {
                    from: node.id.clone(),
                    to: ch_id,
                    width,
                    net: ch_net,
                });
            }

            let label_ellipsized = ellipsize(&node.label, c.max_label_chars);
            let net = node.net;
            let magnitude = node.magnitude.abs();
            let coverage = coverage_to_string(node.coverage);

            let scene_node = SceneNode {
                id: node.id.clone(),
                label: label_ellipsized,
                full_label: node.label.clone(),
                net,
                magnitude,
                coverage,
                depth,
                pos: egui::Pos2::new(x, *cursor_y),
                size: egui::Vec2::new(c.layer_width, c.node_height),
                is_channel: false,
            };
            nodes.push(scene_node);
            *cursor_y += c.node_height + c.row_gap;

            for child in &visible_concept_children {
                layout_visible(
                    child,
                    depth + 1,
                    collapsed,
                    c,
                    cursor_y,
                    nodes,
                    edges,
                    root_magnitude,
                );
            }
        }
    }

    for child in &root.children {
        if collapsed.contains(child.id.as_str()) {
            hidden += 1 + child.channels.len();
            layout_visible(
                child,
                0,
                collapsed,
                c,
                &mut cursor_y,
                &mut nodes,
                &mut edges,
                root_magnitude,
            );
            continue;
        }
        layout_visible(
            child,
            0,
            collapsed,
            c,
            &mut cursor_y,
            &mut nodes,
            &mut edges,
            root_magnitude,
        );
    }

    let node_index: std::collections::HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.clone(), i))
        .collect();

    let mut adjustments: Vec<(String, f32)> = Vec::new();

    for node in nodes.iter().cloned() {
        if node.is_channel {
            continue;
        }
        let all_edge_targets: Vec<String> = edges
            .iter()
            .filter(|e| e.from == node.id)
            .map(|e| e.to.clone())
            .collect();

        if all_edge_targets.is_empty() {
            continue;
        }

        let first_target = all_edge_targets.first();
        let last_target = all_edge_targets.last();

        let first_node_idx = node_index.get(first_target.unwrap());
        let last_node_idx = node_index.get(last_target.unwrap());

        if let (Some(&first_idx), Some(&last_idx)) = (first_node_idx, last_node_idx) {
            let first = &nodes[first_idx];
            let last = &nodes[last_idx];
            let mid = (first.pos.y + last.pos.y) / 2.0;
            let new_y = mid - node.size.y / 2.0;
            adjustments.push((node.id.clone(), new_y));
        }
    }

    for (id, new_y) in &adjustments {
        if let Some(idx) = node_index.get(id) {
            nodes[*idx].pos.y = *new_y;
        }
    }

    let scene_size = if nodes.is_empty() {
        egui::vec2(0.0, 0.0)
    } else {
        let max_x: f32 = nodes
            .iter()
            .map(|n| n.pos.x + n.size.x)
            .fold(0.0, |a, b| a.max(b));
        egui::vec2(max_x + c.layer_width, cursor_y - c.row_gap)
    };

    TreeScene {
        nodes,
        edges,
        size: scene_size,
        hidden,
    }
}

#[allow(dead_code)]
fn count_descendants(node: &NodeValue, collapsed: &BTreeSet<String>) -> usize {
    if collapsed.contains(&node.id) {
        return 0;
    }
    let mut count = node.channels.len();
    for child in &node.children {
        count += 1 + count_descendants(child, collapsed);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_agent::ontology::{ChannelValue, Coverage, NodeValue};
    use std::collections::BTreeSet;

    fn node(
        id: &str,
        label: &str,
        children: Vec<NodeValue>,
        channels: Vec<ChannelValue>,
    ) -> NodeValue {
        NodeValue {
            id: id.into(),
            label: label.into(),
            description: None,
            rules: vec![],
            net: 1.0,
            magnitude: 1.0,
            coverage: Coverage::Complete,
            children,
            channels,
        }
    }
    fn ch(name: &str, value: f32) -> ChannelValue {
        ChannelValue {
            name: name.into(),
            value,
        }
    }

    fn tree() -> NodeValue {
        node(
            "root",
            "UAV",
            vec![
                node(
                    "a",
                    "Altitude",
                    vec![node("a1", "Climb", vec![], vec![ch("altitude", 0.4)])],
                    vec![ch("vz", 0.1)],
                ),
                node("b", "Lateral", vec![], vec![ch("roll_rate", -0.2)]),
            ],
            vec![],
        )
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
        let leaves: Vec<f32> = s
            .nodes
            .iter()
            .filter(|n| n.is_channel || !s.edges.iter().any(|e| e.from == n.id && e.to != n.id))
            .map(|n| n.pos.y)
            .collect();
        let mut leaves_sorted = leaves;
        leaves_sorted.sort_by(f32::total_cmp);
        for w in leaves_sorted.windows(2) {
            assert!(w[1] > w[0], "leaves overlap: {w:?}");
        }

        let alt = s.nodes.iter().find(|n| n.full_label == "Altitude").unwrap();
        let all_edge_targets: Vec<String> = s
            .edges
            .iter()
            .filter(|e| e.from == alt.id)
            .map(|e| e.to.clone())
            .collect();
        let kids: Vec<&SceneNode> = if let (Some(first), Some(last)) =
            (all_edge_targets.first(), all_edge_targets.last())
        {
            let first_node = s.nodes.iter().find(|n| n.id == *first);
            let last_node = s.nodes.iter().find(|n| n.id == *last);
            vec![first_node, last_node].into_iter().flatten().collect()
        } else {
            vec![]
        };
        if let (Some(first), Some(last)) = (kids.first(), kids.last()) {
            let mid = (first.pos.y + last.pos.y) / 2.0;
            assert!((alt.pos.y + alt.size.y / 2.0 - mid).abs() <= 8.0);
        }
    }

    #[test]
    fn collapsing_a_node_hides_its_descendants_and_counts_them() {
        let mut collapsed = BTreeSet::new();
        collapsed.insert("a".to_string());
        let s = scene(&collapsed);
        assert!(s
            .nodes
            .iter()
            .all(|n| n.full_label != "Climb" && n.full_label != "altitude"));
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
        let long = "Very long concept label that cannot Fit in one node box";
        let t = node(
            "root",
            "UAV",
            vec![node("x", long, vec![], vec![ch("altitude", 0.1)])],
            vec![],
        );
        let s = layout_tree(&t, &BTreeSet::new(), &TreeConstraints::default());
        let n = s.nodes.iter().find(|n| n.full_label == long).unwrap();
        assert!(n.label.chars().count() <= 29, "{}", n.label);
        assert!(n.label.ends_with('…'));
    }
}
