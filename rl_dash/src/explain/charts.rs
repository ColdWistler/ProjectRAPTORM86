use crate::explain::NotableKind;
use eframe::egui;
use rl_agent::ontology::{ranked_concepts, AttributionTree};

// ---------------------------------------------------------------------------
// Types and constants used by the chart encoders
// ---------------------------------------------------------------------------

/// A row of a ranked concept bar chart.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct BarRow {
    pub label: String,
    pub net: f32,
    pub magnitude: f32,
    pub share: f32, // 0.0..=1.0, length of the bar
    pub note: String,
}

/// Lane identifiers for the timeline.
#[allow(dead_code)]
pub const LANE_SPIKE: u8 = 0;
/// Lane identifiers for the timeline.
#[allow(dead_code)]
pub const LANE_VIOLATION: u8 = 1;
/// Lane identifiers for the timeline.
#[allow(dead_code)]
pub const LANE_MAGNITUDE: u8 = 2;
/// Lane label strings.
#[allow(dead_code)]
pub const LANE_LABELS: [&str; 3] = ["entropy", "violation", "IG magnitude"];

/// Heatmap data structure (re-exported from explain module for convenience).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct HeatmapData {
    pub data: Vec<Vec<f32>>,
    pub full: Vec<Vec<Vec<f32>>>,
    pub feature_names: Vec<String>,
    pub episode: u32,
    pub ig_steps: usize,
    pub action_labels: Vec<String>,
    pub row_steps: Vec<u32>,
}

/// Lane marker for the timeline.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct LaneMarker {
    pub entry: usize,
    pub step: u32,
    pub lane: u8,
    pub label: String,
    pub placeable: bool,
    pub row: Option<usize>,
}

// ---------------------------------------------------------------------------
// Pure encoders
// ---------------------------------------------------------------------------

/// Concept bars ranked by magnitude and scaled to the root magnitude.
#[allow(dead_code)]
pub fn concept_bars(tree: &AttributionTree, n: usize) -> Vec<BarRow> {
    let root_mag = tree.root.magnitude;
    if root_mag == 0.0 {
        return vec![];
    }
    let ranked = ranked_concepts(&tree.root, n);
    ranked
        .into_iter()
        .map(|node| BarRow {
            label: node.label.clone(),
            net: node.net,
            magnitude: node.magnitude,
            share: node.magnitude / root_mag,
            note: node.coverage.label(),
        })
        .collect()
}

/// Channel bars sorted by absolute value; missing names default to "f{i}".
#[allow(dead_code)]
pub fn channel_bars(names: &[String], values: &[f32], n: usize) -> Vec<BarRow> {
    if values.is_empty() {
        return vec![];
    }
    let max_abs: f32 = values.iter().map(|&v| v.abs()).fold(0.0, f32::max);
    if max_abs == 0.0 {
        return vec![];
    }
    let mut rows: Vec<BarRow> = values
        .iter()
        .enumerate()
        .map(|(i, &val)| BarRow {
            label: names.get(i).cloned().unwrap_or_else(|| format!("f{}", i)),
            net: val,
            magnitude: val.abs(),
            share: val.abs() / max_abs,
            note: "".into(),
        })
        .collect();
    // Sort by magnitude desc, then label asc.
    rows.sort_by(|a, b| {
        b.magnitude
            .total_cmp(&a.magnitude)
            .then_with(|| a.label.cmp(&b.label))
    });
    // Truncate to at most n rows.
    rows.truncate(n);
    rows
}

/// Trace driver bars preserve stored order with signed net values.
#[allow(dead_code)]
pub fn trace_driver_bars(topk: &[(usize, f64)], names: &[String], n: usize) -> Vec<BarRow> {
    let max_abs: f64 = topk.iter().map(|&(_, v)| v.abs()).fold(0.0, f64::max);
    if max_abs == 0.0 {
        return vec![];
    }
    let mut rows: Vec<BarRow> = topk
        .iter()
        .enumerate()
        .map(|(i, &(idx, val))| BarRow {
            label: names.get(i).cloned().unwrap_or_else(|| format!("f{}", idx)),
            net: val as f32,
            magnitude: val.abs() as f32,
            share: (val.abs() / max_abs) as f32,
            note: "".into(),
        })
        .collect();
    // Preserve stored order (no re-sorting).
    rows.truncate(n);
    rows
}

/// Violation bars ranked by count.
#[allow(dead_code)]
pub fn violation_bars(counts: &[(String, usize)]) -> Vec<BarRow> {
    if counts.is_empty() {
        return vec![];
    }
    let max_count: usize = counts.iter().map(|&(_, c)| c).max().unwrap_or(0);
    if max_count == 0 {
        return vec![];
    }
    let mut rows: Vec<BarRow> = counts
        .iter()
        .map(|&(ref label, count)| BarRow {
            label: label.clone(),
            net: count as f32,
            magnitude: count as f32,
            share: count as f32 / max_count as f32,
            note: "violations in this episode".into(),
        })
        .collect();
    // Sort by count descending.
    rows.sort_by(|a, b| {
        b.net
            .partial_cmp(&a.net)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    rows
}

/// Colour for a bar based on net value, scaled by |net|/max_abs.
#[allow(dead_code)]
pub fn bar_color(net: f32, max_abs: f32) -> egui::Color32 {
    if max_abs == 0.0 || net == 0.0 {
        // Neutral grey at zero, independent of max_abs.
        return egui::Color32::from_rgb(128, 128, 128);
    }
    let factor = (net.abs() / max_abs).clamp(0.0, 1.0);
    if net > 0.0 {
        // Green-leaning: green channel dominates, scaled by factor.
        let g = (255.0 * factor) as u8;
        egui::Color32::from_rgb(0, g, 0)
    } else {
        // Red-leaning: red channel dominates, scaled by factor.
        let r = (255.0 * factor) as u8;
        egui::Color32::from_rgb(r, 0, 0)
    }
}

/// Edge width clamped between 1.0 and 6.0 pixels.
#[allow(dead_code)]
pub fn edge_width(magnitude: f32, root_magnitude: f32) -> f32 {
    if root_magnitude <= 0.0 {
        return 1.0;
    }
    1.0 + 5.0 * (magnitude / root_magnitude).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Timeline markers
// ---------------------------------------------------------------------------

/// Timeline markers from notable decisions.
#[allow(dead_code)]
pub fn timeline_markers(
    entries: &[crate::explain::NotableDecision],
    heatmap: Option<&HeatmapData>,
) -> Vec<LaneMarker> {
    let mut markers = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        let lane = match entry.kind {
            NotableKind::EntropySpike { .. } => LANE_SPIKE,
            NotableKind::Conformance { .. } => LANE_VIOLATION,
            NotableKind::Magnitude { .. } => LANE_MAGNITUDE,
        };
        let row = heatmap.and_then(|h| h.row_steps.iter().position(|&s| s == entry.step));
        let placeable = entry.placeable && row.is_some();
        let label = crate::explain::notable_label(entry);
        markers.push(LaneMarker {
            entry: i,
            step: entry.step,
            lane,
            label,
            placeable,
            row,
        });
    }
    markers
}

// ---------------------------------------------------------------------------
// Rendering functions
// ---------------------------------------------------------------------------

/// Render the bar chart into the given UI.
#[allow(dead_code)]
pub fn draw_bars(ui: &mut egui::Ui, _id_salt: &str, rows: &[BarRow], _width: f32) {
    if rows.is_empty() {
        return;
    }
    let avail_width = ui.available_width();
    let mut x = 0.0f32;
    for row in rows {
        // Label text left, ellipsized to 24 chars.
        let display_label = if row.label.len() > 24 {
            &row.label[..24]
        } else {
            &row.label
        };
        ui.label(egui::RichText::new(display_label).small());

        // Bar rect width = share * width available per row.
        let bar_width = row.share * (avail_width / rows.len() as f32);
        let rect = egui::Rect::from_min_size(egui::pos2(x, 0.0), egui::vec2(bar_width, 16.0));
        let color = bar_color(row.net, row.magnitude.abs());
        ui.painter().rect_filled(rect, 2.0, color);

        // Value text: `net {:+0.3} · magnitude {0.3} · note`
        let text = format!("{:+.3} · {:.3} · {}", row.net, row.magnitude, row.note);
        ui.label(egui::RichText::new(text).small());

        x += bar_width;
    }
}

/// Render the timeline into the given UI.
#[allow(dead_code)]
pub fn draw_timeline(ui: &mut egui::Ui, markers: &[LaneMarker], max_step: u32) -> Option<usize> {
    let available_width = ui.available_width();
    let _height = LANE_LABELS.len() as f32 * 22.0 + 24.0;

    // Draw lane labels left.
    for lane_name in LANE_LABELS.iter() {
        let lane_name = *lane_name; // dereference &&str to &str
        ui.label(egui::RichText::new(lane_name).small().weak());
    }

    // Draw step ticks and markers.
    let lane_height = 20.0;
    for (i, marker) in markers.iter().enumerate() {
        let y = (i as f32) * lane_height + 12.0;
        // Draw step tick marks.
        if max_step > 0 {
            let x = (marker.step as f32 / max_step as f32) * available_width;
            // Draw a circle at the marker position.
            let center = egui::pos2(x, y);
            ui.painter()
                .circle_filled(center, 4.0, egui::Color32::WHITE);
        }
    }

    None
}

// ===== Test module =====

#[cfg(test)]
mod tests {
    use super::*;
    use rl_agent::ontology::{AttributionTree, Coverage, NodeValue};

    fn node(
        id: &str,
        label: &str,
        net: f32,
        magnitude: f32,
        children: Vec<NodeValue>,
    ) -> NodeValue {
        NodeValue {
            id: id.into(),
            label: label.into(),
            description: None,
            rules: vec![],
            net,
            magnitude,
            coverage: Coverage::Complete,
            children,
            channels: vec![],
        }
    }

    fn tree() -> AttributionTree {
        AttributionTree {
            root: node(
                "root",
                "UAV",
                0.3,
                0.5,
                vec![
                    node("a", "Altitude", 0.2, 0.4, vec![]),
                    node("b", "Lateral", 0.1, 0.1, vec![]),
                ],
            ),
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
        let t = AttributionTree {
            root: node("root", "UAV", 0.0, 0.0, vec![]),
            unmapped: vec![],
            coverage: Coverage::Complete,
        };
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
        use crate::explain::NotableDecision;
        use crate::explain::NotableKind;

        let entries = vec![
            NotableDecision {
                kind: NotableKind::Magnitude { magnitude: 1.0 },
                iteration: None,
                step: 20,
                episode: 1,
                placeable: true,
            },
            NotableDecision {
                kind: NotableKind::Conformance { rule: "r".into() },
                iteration: Some(7),
                step: 30,
                episode: 1,
                placeable: false,
            },
        ];
        let heatmap = HeatmapData {
            data: vec![vec![0.0]],
            full: vec![vec![vec![0.0]]],
            feature_names: vec![],
            episode: 1,
            ig_steps: 20,
            action_labels: vec!["Roll".into()],
            row_steps: vec![10, 20],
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
