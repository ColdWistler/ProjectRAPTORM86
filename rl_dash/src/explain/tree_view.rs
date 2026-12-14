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

/// Hit test result from `draw_tree`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TreeHit {
    pub clicked: Option<String>,
    pub hovered: Option<String>,
}

#[allow(dead_code)]
fn ellipsize(label: &str, max_label_chars: usize) -> String {
    if label.chars().count() <= max_label_chars {
        label.to_string()
    } else {
        // Truncate by chars, not bytes: ontology labels may be non-ASCII.
        let first: String = label
            .chars()
            .take(max_label_chars.saturating_sub(1))
            .collect();
        format!("{first}…")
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
fn count_hidden_descendants(node: &NodeValue) -> usize {
    node.channels.len()
        + node
            .children
            .iter()
            .map(|c| 1 + count_hidden_descendants(c))
            .sum::<usize>()
}

#[allow(dead_code)]
pub fn layout_tree(
    root: &NodeValue,
    collapsed: &BTreeSet<String>,
    c: &TreeConstraints,
) -> TreeScene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    if root.children.is_empty() && root.channels.is_empty() {
        return TreeScene {
            nodes,
            edges,
            size: egui::vec2(0.0, 0.0),
            hidden: 0,
        };
    }

    let root_magnitude = root.magnitude.max(0.0);
    let mut cursor_y = 0.0f32;
    let mut hidden = 0usize;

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
        hidden: &mut usize,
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

        let leaf = visible_concept_children.is_empty() && visible_channels.is_empty();

        let x = depth as f32 * (c.layer_width + c.layer_gap);

        if is_collapsed {
            *hidden += count_hidden_descendants(node);
        }

        if leaf {
            let net = node.net;
            let magnitude = node.magnitude.abs();
            let coverage = coverage_to_string(node.coverage);
            let label_ellipsized = ellipsize(
                &node.label,
                if coverage.is_empty() {
                    c.max_label_chars
                } else {
                    c.max_label_chars.saturating_sub(8)
                },
            );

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

            let net = node.net;
            let magnitude = node.magnitude.abs();
            let coverage = coverage_to_string(node.coverage);
            let label_ellipsized = ellipsize(
                &node.label,
                if coverage.is_empty() {
                    c.max_label_chars
                } else {
                    c.max_label_chars.saturating_sub(8)
                },
            );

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
                    hidden,
                );
                let width = edge_width(child.magnitude.abs(), root_magnitude);
                edges.push(SceneEdge {
                    from: node.id.clone(),
                    to: child.id.clone(),
                    width,
                    net: child.net,
                });
            }
        }
    }

    for child in &root.children {
        layout_visible(
            child,
            0,
            collapsed,
            c,
            &mut cursor_y,
            &mut nodes,
            &mut edges,
            root_magnitude,
            &mut hidden,
        );
    }

    let node_index: std::collections::HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.clone(), i))
        .collect();

    let node_ids_rev: Vec<String> = nodes.iter().rev().map(|n| n.id.clone()).collect();

    for id in node_ids_rev {
        let idx = node_index[&id];
        let node = &nodes[idx];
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

        let first_target = all_edge_targets.first().unwrap();
        let last_target = all_edge_targets.last().unwrap();

        let first_idx = node_index[first_target];
        let last_idx = node_index[last_target];

        let first = &nodes[first_idx];
        let last = &nodes[last_idx];
        let mid = (first.pos.y + last.pos.y) / 2.0;
        let new_y = mid - node.size.y / 2.0;
        nodes[idx].pos.y = new_y;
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

/// Render the tree scene and return hit test results.
pub fn draw_tree(ui: &mut egui::Ui, id_salt: &str, scene: TreeScene) -> TreeHit {
    let mut hit = TreeHit::default();
    let id = ui.make_persistent_id(id_salt);
    let response = ui.allocate_response(scene.size, egui::Sense::click_and_drag());

    // Handle panning
    let pan_offset = ui.data_mut(|d| d.get_temp::<egui::Vec2>(id).unwrap_or_default());
    let pan_offset = if response.dragged() {
        let new_pan = pan_offset + response.drag_delta();
        ui.data_mut(|d| d.insert_temp(id, new_pan));
        new_pan
    } else {
        pan_offset
    };

    let painter = ui.painter_at(response.rect);
    let origin = response.rect.min.to_vec2() + pan_offset;

    // Draw edges first (behind nodes)
    let node_map: std::collections::HashMap<_, _> =
        scene.nodes.iter().map(|n| (n.id.clone(), n)).collect();
    for edge in &scene.edges {
        if let (Some(from), Some(to)) = (node_map.get(&edge.from), node_map.get(&edge.to)) {
            let from_pos =
                origin + from.pos.to_vec2() + egui::vec2(from.size.x / 2.0, from.size.y / 2.0);
            let to_pos = origin + to.pos.to_vec2() + egui::vec2(to.size.x / 2.0, to.size.y / 2.0);
            let color = if edge.net >= 0.0 {
                egui::Color32::from_rgb(0, 128, 0)
            } else {
                egui::Color32::from_rgb(128, 0, 0)
            };
            painter.line_segment(
                [from_pos.to_pos2(), to_pos.to_pos2()],
                egui::Stroke::new(edge.width, color),
            );
        }
    }

    // Draw nodes and check hover/click
    for node in &scene.nodes {
        let rect = egui::Rect::from_min_size((origin + node.pos.to_vec2()).to_pos2(), node.size);
        let node_response = ui.interact(rect, id.with(&node.id), egui::Sense::click());

        // Node fill is diverging by signed net (warm positive, cool negative),
        // kept light enough for the printed numbers to stay readable.
        let bg_color = if node.net > 0.0 {
            if node.is_channel {
                egui::Color32::from_rgb(232, 246, 232)
            } else {
                egui::Color32::from_rgb(214, 239, 214)
            }
        } else if node.net < 0.0 {
            if node.is_channel {
                egui::Color32::from_rgb(248, 232, 232)
            } else {
                egui::Color32::from_rgb(242, 214, 214)
            }
        } else {
            egui::Color32::from_rgb(235, 235, 235)
        };
        painter.rect_filled(rect, 4.0, bg_color);
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(128)),
            egui::StrokeKind::Inside,
        );

        // Node label, with the coverage badge right-aligned beside it.
        let text_color = if node.net >= 0.0 {
            egui::Color32::from_rgb(0, 100, 0)
        } else {
            egui::Color32::from_rgb(100, 0, 0)
        };
        painter.text(
            rect.left_center() + egui::vec2(6.0, 0.0),
            egui::Align2::LEFT_CENTER,
            &node.label,
            egui::FontId::proportional(12.0),
            text_color,
        );
        if !node.coverage.is_empty() && !node.is_channel {
            painter.text(
                rect.right_center() - egui::vec2(6.0, 0.0),
                egui::Align2::RIGHT_CENTER,
                &node.coverage,
                egui::FontId::proportional(9.0),
                egui::Color32::from_gray(90),
            );
        }

        if node_response.hovered() {
            hit.hovered = Some(node.id.clone());
        }
        if node_response.clicked() {
            hit.clicked = Some(node.id.clone());
        }
    }

    hit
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
    fn ellipsize_truncates_by_chars_not_bytes() {
        let s = ellipsize("μ-α very long label", 8);
        assert!(s.ends_with('…'));
        assert_eq!(s.chars().count(), 8);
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

    #[test]
    fn concept_with_only_concept_children_is_non_leaf() {
        let t = node(
            "root",
            "UAV",
            vec![
                node(
                    "a",
                    "Altitude",
                    vec![node("a1", "Climb", vec![], vec![])],
                    vec![],
                ),
                node("b", "Lateral", vec![], vec![ch("roll_rate", -0.2)]),
            ],
            vec![],
        );
        let s = layout_tree(&t, &BTreeSet::new(), &TreeConstraints::default());
        let a = s.nodes.iter().find(|n| n.full_label == "Altitude").unwrap();
        let a1 = s.nodes.iter().find(|n| n.full_label == "Climb").unwrap();
        assert!(!a.is_channel);
        assert!(!a1.is_channel);
        assert!(s.edges.iter().any(|e| e.from == a.id && e.to == a1.id));
    }

    #[test]
    fn collapsing_node_reports_full_descendant_count() {
        let mut collapsed = BTreeSet::new();
        collapsed.insert("a".to_string());
        let s = scene(&collapsed);
        assert_eq!(s.hidden, 3);
        assert!(s.nodes.iter().any(|n| n.full_label == "Altitude"));
        assert!(s.nodes.iter().all(|n| n.full_label != "Climb"
            && n.full_label != "altitude"
            && n.full_label != "vz"));
    }

    #[test]
    fn nested_collapse_reports_partial_descendant_count() {
        let mut collapsed = BTreeSet::new();
        collapsed.insert("a1".to_string());
        let s = scene(&collapsed);
        assert_eq!(s.hidden, 1);
        assert!(s.nodes.iter().any(|n| n.full_label == "Climb"));
        assert!(s.nodes.iter().all(|n| n.full_label != "altitude"));
    }
}
