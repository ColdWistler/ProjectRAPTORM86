//! Explain tab: decision traces, attribution heatmap, decision tree,
//! counterfactuals, conformance and export — all driven by the worker's
//! `ExplainSnapshot`, with heavy compute staying off the UI thread.

use gpui::{div, prelude::*, px, App, Div, Point, SharedString, Window};

use super::charts::{self, ChartSpec, SeriesSpec};
use super::{
    bar, cmd_button, cmd_option, label, label_colored, label_muted, label_strong, paint_rect,
    paint_text, palette_color, text_field, BAD, CARD_BORDER, GOOD, PALETTE, TEXT_MUTED, WARN,
};
use crate::state::{CfPreset, DashboardSnapshot, UiCommand};

use super::root::{EditField, RootView};

/// Explain tab panel.
pub fn explain_tab(
    snap: &DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &RootView,
) -> Div {
    let ex = &snap.explain;
    let mut col = div().flex().flex_col().gap_2().w_full();

    // ── header controls ───────────────────────────────────────────────
    let mut title_row = div().flex().flex_wrap().items_center().gap_2();
    title_row = title_row
        .child(label_strong("Explain — decision rationale"))
        .child(label_muted(format!(
            "run: {}",
            ex.active_run.clone().unwrap_or_else(|| "none".into())
        )));
    if let Some(bound) = &ex.ontology_bound {
        title_row = title_row.child(label_muted(format!("ontology: {bound}")));
    }
    if let Some(status) = &ex.status {
        title_row = title_row.child(label_colored(status.clone(), GOOD));
    }
    if let Some(reason) = &ex.blocked_reason {
        title_row = title_row.child(label_muted(reason.clone()));
    }
    if let Some(err) = &ex.heatmap_error {
        title_row = title_row.child(label_colored(err.clone(), BAD));
    }
    if let Some(err) = &ex.ontology_error {
        title_row = title_row.child(label_colored(format!("Ontology: {err}"), WARN));
    }
    col = col.child(title_row);

    let controls = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded_sm()
        .bg(gpui::rgb(super::CARD_BG))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(label_muted("checkpoint"))
                .child(div().min_w(px(180.0)).max_w(px(320.0)).child(text_field(
                    "checkpoint_dir",
                    &ex.checkpoint_dir,
                    "checkpoints",
                    root.edit == Some(EditField::CheckpointDir),
                    {
                        let view = view.clone();
                        move |cx: &mut App| {
                            view.update(cx, |v, cx| {
                                v.edit = Some(EditField::CheckpointDir);
                                v.edit_buffer = v.snapshot.explain.checkpoint_dir.clone();
                                cx.notify();
                            })
                            .ok();
                        }
                    },
                    view,
                )))
                .child(label_muted("ontology"))
                .child(div().min_w(px(140.0)).max_w(px(260.0)).child(text_field(
                    "ontology_path",
                    &ex.ontology_path,
                    "embedded",
                    root.edit == Some(EditField::OntologyPath),
                    {
                        let view = view.clone();
                        move |cx: &mut App| {
                            view.update(cx, |v, cx| {
                                v.edit = Some(EditField::OntologyPath);
                                v.edit_buffer = v.snapshot.explain.ontology_path.clone();
                                cx.notify();
                            })
                            .ok();
                        }
                    },
                    view,
                )))
                .child(cmd_button(
                    "explain_compute",
                    if ex.computing_heatmap {
                        "Computing…".to_string()
                    } else {
                        "Compute heatmap".to_string()
                    },
                    UiCommand::ExplainComputeHeatmap,
                    view,
                ))
                .child(cmd_button(
                    "explain_export",
                    "Export report".to_string(),
                    UiCommand::ExplainExport,
                    view,
                )),
        )
        .child({
            let mut row = div().flex().flex_wrap().items_center().gap_1();
            row = row.child(label_muted("action"));
            let action_labels: Vec<String> = ex
                .heatmap
                .as_ref()
                .map(|h| h.action_labels.clone())
                .filter(|labels| !labels.is_empty())
                .unwrap_or_else(|| (0..4).map(crate::explain::action_label).collect());
            for (d, action_label) in action_labels.iter().enumerate() {
                row = row.child(cmd_option(
                    &format!("explain_dim_{d}"),
                    action_label.clone(),
                    ex.action_dim == d,
                    UiCommand::ExplainSetActionDim(d),
                    view,
                ));
            }
            row = row.child(label_muted("IG steps"));
            for steps in [10usize, 20, 40, 80] {
                row = row.child(cmd_option(
                    &format!("ig_{steps}"),
                    steps.to_string(),
                    ex.ig_steps == steps,
                    UiCommand::ExplainSetIgSteps(steps),
                    view,
                ));
            }
            row
        })
        .child({
            let mut row = div().flex().flex_wrap().items_center().gap_1();
            row = row.child(label_muted("trace"));
            if ex.trace_records.is_empty() {
                row = row.child(label_muted("none in this run"));
            } else {
                let chosen = ex
                    .selected_iteration
                    .or_else(|| ex.trace_records.last().map(|(i, _)| *i));
                for (idx, iteration) in ex.trace_records.iter().rev().take(12) {
                    row = row.child(cmd_option(
                        &format!("explain_iter_{idx}"),
                        format!("it {iteration}"),
                        chosen == Some(*idx),
                        UiCommand::ExplainSelectIteration(Some(*idx)),
                        view,
                    ));
                }
                if ex.trace_records.len() > 12 {
                    row = row.child(label_muted(format!(
                        "+{} more",
                        ex.trace_records.len() - 12
                    )));
                }
            }
            row
        })
        .child({
            let mut row = div().flex().flex_wrap().items_center().gap_1();
            row = row.child(label_muted("episode"));
            if ex.episodes.is_empty() {
                row = row.child(label_muted("none"));
            } else {
                for ep in ex.episodes.iter().rev().take(16) {
                    row = row.child(cmd_option(
                        &format!("explain_ep_{}", ep.episode),
                        format!("#{}", ep.episode),
                        ex.selected_episode == Some(ep.episode),
                        UiCommand::ExplainSelectEpisode(Some(ep.episode)),
                        view,
                    ));
                }
                if ex.episodes.len() > 16 {
                    row = row.child(label_muted(format!("+{} more", ex.episodes.len() - 16)));
                }
            }
            row
        });
    col = col.child(controls);

    // ── episode overview ──────────────────────────────────────────────
    col = col.child(overview_card(ex));

    // ── heatmap + tree ────────────────────────────────────────────────
    col = col
        .child(heatmap_card(snap, view))
        .child(tree_card(snap, view));

    // ── timeline ──────────────────────────────────────────────────────
    col = col.child(timeline_card(snap, view));

    // ── details ───────────────────────────────────────────────────────
    col = col
        .child(rationale_card(snap))
        .child(counterfactual_card(snap, view))
        .child(conformance_card(snap));
    col
}

fn overview_card(ex: &crate::state::ExplainSnapshot) -> Div {
    let Some(ov) = &ex.overview else {
        return super::card("Episode overview", label_muted("Select an episode."));
    };
    let mut body = div().flex().flex_col().gap_2();
    body = body.child(label(format!(
        "{} steps · {:.1} s · {} · phases {}/{}/{}",
        ov.steps, ov.duration_s, ov.outcome, ov.phases[0], ov.phases[1], ov.phases[2]
    )));
    if ex.violation_counts.is_empty() {
        body = body.child(label_muted("no violations in this episode"));
    } else {
        let max = ex
            .violation_counts
            .iter()
            .map(|(_, n)| *n)
            .max()
            .unwrap_or(1)
            .max(1);
        for (rule, count) in &ex.violation_counts {
            body = body
                .child(label_muted(format!("{rule}: {count}")))
                .child(bar(*count as f32 / max as f32, BAD, 8.0));
        }
    }
    if !ex.concept_trends.is_empty() {
        let spec = ChartSpec {
            title: "Concept reliance — top-k trace (all dims) — partial".into(),
            x_label: "iteration".into(),
            y_label: "mean magnitude".into(),
            series: ex
                .concept_trends
                .iter()
                .enumerate()
                .map(|(i, (name, points))| SeriesSpec {
                    name: name.clone(),
                    color_index: i % PALETTE.len(),
                    pts: points.clone(),
                    dashed: false,
                    width: 1.5,
                })
                .collect(),
            ..Default::default()
        };
        body = body.child(concept_trend_chart(&spec));
    }
    super::card("Episode overview", body)
}

fn concept_trend_chart(spec: &ChartSpec) -> Div {
    let frame = charts::ChartFrame::new(
        spec.x_bounds().unwrap_or((0.0, 1.0)),
        spec.y_bounds().unwrap_or((0.0, 1.0)),
    );
    div()
        .w_full()
        .h(px(150.0))
        .rounded_sm()
        .bg(gpui::rgb(0x0c_12_18))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .child(gpui::canvas(|_, _, _| {}, {
            let spec = spec.clone();
            move |bounds: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, _cx: &mut App| {
                let plot = gpui::Bounds {
                    origin: bounds.origin + Point::new(px(8.0), px(6.0)),
                    size: gpui::size(
                        px((f32::from(bounds.size.width) - 16.0).max(10.0)),
                        px((f32::from(bounds.size.height) - 16.0).max(10.0)),
                    ),
                };
                let w = f32::from(plot.size.width);
                let h = f32::from(plot.size.height);
                for s in &spec.series {
                    if s.pts.len() < 2 {
                        continue;
                    }
                    let pts: Vec<Point<gpui::Pixels>> = s
                        .pts
                        .iter()
                        .map(|p| {
                            plot.origin
                                + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h)))
                        })
                        .collect();
                    super::paint_polyline(window, &pts, palette_color(s.color_index), 1.5);
                }
            }
        }))
}

fn heatmap_card(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let ex = &snap.explain;
    let Some(h) = &ex.heatmap else {
        let body = if ex.computing_heatmap {
            label_muted("Computing attribution…")
        } else {
            label_muted("Select an episode with an obs sidecar, then click Compute Heatmap.")
        };
        return super::card("Attribution heatmap (integrated gradients)", body);
    };
    let mut body = div().flex().flex_col().gap_2();
    body = body.child(label_muted(format!(
        "Heatmap for episode {} ({} steps).",
        h.episode,
        h.row_steps.len()
    )));

    let mut grid = div().flex().flex_col().gap_1();
    let mut columns = div().flex().gap_1().child(label_muted("step"));
    for label in &h.action_labels {
        columns = columns.child(div().w(px(46.0)).child(label_muted(label.clone())));
    }
    grid = grid.child(columns);
    for (row_index, row) in h.cells.iter().enumerate() {
        let step = h
            .row_steps
            .get(row_index)
            .map(|s| s.to_string())
            .unwrap_or_else(|| row_index.to_string());
        let mut cells = div().flex().gap_1().child(label_muted(step));
        for (dim, &v) in row.iter().enumerate() {
            let selected = ex.selected_cell == Some((row_index, dim));
            cells = cells.child(heat_cell(
                v,
                selected,
                &format!("hm_{row_index}_{dim}"),
                {
                    let view = view.clone();
                    move |cx: &mut App| {
                        view.update(cx, |v, _| {
                            let next = if v.snapshot.explain.selected_cell == Some((row_index, dim))
                            {
                                None
                            } else {
                                Some((row_index, dim))
                            };
                            v.send(UiCommand::ExplainSelectCell(next));
                        })
                        .ok();
                    }
                },
                view,
            ));
        }
        grid = grid.child(cells);
    }
    body = body.child(super::scroll("heatmap", 360.0, grid));

    if !ex.channel_bars.is_empty() {
        let max = ex
            .channel_bars
            .iter()
            .map(|(_, v)| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let mut bars = div().flex().flex_col().gap_1();
        bars = bars.child(label_muted(format!(
            "integrated gradients, {} steps, episode-mean baseline — {} command",
            ex.ig_steps,
            h.action_labels
                .get(ex.action_dim)
                .cloned()
                .unwrap_or_else(|| "action".into())
        )));
        for (name, value) in &ex.channel_bars {
            bars = bars
                .child(label_muted(format!("{name}: {value:+.3}")))
                .child(bar(
                    (value.abs() / max).clamp(0.0, 1.0),
                    if *value >= 0.0 { GOOD } else { BAD },
                    6.0,
                ));
        }
        body = body.child(super::card("Concept / channel attribution", bars));
    }
    super::card("Attribution heatmap (integrated gradients)", body)
}

fn heat_cell(
    value: f32,
    selected: bool,
    key: &str,
    on_click: impl FnMut(&mut App) + 'static,
    view: &gpui::WeakEntity<RootView>,
) -> super::StatefulDiv {
    let view = view.clone();
    let cb = super::Callback::new(on_click);
    let (r, g, b) = if value >= 0.0 {
        (40u8, (40.0 + 180.0 * value) as u8, 40u8)
    } else {
        (((40.0 + 180.0 * -value) as u8), 40u8, 40u8)
    };
    div()
        .id(SharedString::from(format!("cell:{key}")))
        .w(px(46.0))
        .h(px(16.0))
        .rounded_sm()
        .bg(gpui::rgb(u32::from_be_bytes([0, r, g, b])))
        .border_1()
        .border_color(gpui::rgb(if selected { 0xff_ff_ff } else { CARD_BORDER }))
        .cursor_pointer()
        .on_click(move |_, _, cx| {
            cb.run(cx);
            super::poke(&view, cx);
        })
        .child(div().w_full().h_full())
}

fn tree_card(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let ex = &snap.explain;
    if ex.selected_cell.is_none() {
        return super::card(
            "Decision tree",
            label_muted("Click a heatmap cell to explain a decision."),
        );
    }
    if ex.tree_nodes.is_empty() {
        return super::card(
            "Decision tree",
            label_muted("Compute the heatmap (and bind an ontology) to see the attribution tree."),
        );
    }
    let mut body = div().flex().flex_col().gap_2();
    body = body
        .child(label_muted(format!(
            "{} nodes · {} links · {} hidden",
            ex.tree_nodes.len(),
            ex.tree_edges.len(),
            ex.tree_hidden
        )))
        .child(super::scroll("tree", 260.0, tree_canvas(ex)));
    if !ex.collapsed.is_empty() {
        body = body.child(div().flex().flex_wrap().gap_2().children(
            ex.collapsed.iter().take(20).map(|id| {
                cmd_button(
                    &format!("uncollapse_{id}"),
                    format!("expand {id}"),
                    UiCommand::ExplainToggleCollapsed(id.clone()),
                    view,
                )
            }),
        ));
    }
    super::card("Decision tree", body)
}

/// The laid-out decision tree, drawn with GPUI primitives.
fn tree_canvas(ex: &crate::state::ExplainSnapshot) -> Div {
    // Resolve the ids to screen-space geometry before the canvas: the paint
    // closure then moves two small vectors instead of the whole snapshot.
    let nodes: Vec<([f32; 4], String, f32)> = ex
        .tree_nodes
        .iter()
        .map(|n| ([n.x, n.y, n.w, n.h], n.label.clone(), n.net))
        .collect();
    let edges: Vec<([f32; 2], [f32; 2], f32)> = ex
        .tree_edges
        .iter()
        .filter_map(|(from, to, width)| {
            let a = ex.tree_nodes.iter().find(|n| &n.id == from)?;
            let b = ex.tree_nodes.iter().find(|n| &n.id == to)?;
            Some((
                [a.x + a.w / 2.0, a.y + a.h / 2.0],
                [b.x + b.w / 2.0, b.y + b.h / 2.0],
                *width,
            ))
        })
        .collect();
    div()
        .w(px(ex.tree_size.0.max(200.0)))
        .h(px(ex.tree_size.1.max(60.0)))
        .rounded_sm()
        .bg(gpui::rgb(0x0c_12_18))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .child(gpui::canvas(
            |_, _, _| {},
            move |bounds: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, cx: &mut App| {
                let origin = bounds.origin;
                // Edges first, boxes on top.
                for (a, b, width) in &edges {
                    super::paint_polyline(
                        window,
                        &[
                            origin + Point::new(px(a[0]), px(a[1])),
                            origin + Point::new(px(b[0]), px(b[1])),
                        ],
                        gpui::rgb(0x00_80_60).into(),
                        *width,
                    );
                }
                for (rect, label, net) in &nodes {
                    let fill = if *net >= 0.0 {
                        gpui::rgb(0xe8_f6_e8)
                    } else {
                        gpui::rgb(0xf8_e8_e8)
                    };
                    paint_rect(
                        window,
                        gpui::Bounds {
                            origin: origin + Point::new(px(rect[0]), px(rect[1])),
                            size: gpui::size(px(rect[2]), px(rect[3])),
                        },
                        fill.into(),
                        3.0,
                    );
                    paint_text(
                        window,
                        cx,
                        origin + Point::new(px(rect[0] + 4.0), px(rect[1] + 2.0)),
                        label.clone(),
                        10.0,
                        gpui::black(),
                    );
                }
            },
        ))
}

fn timeline_card(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let ex = &snap.explain;
    if ex.notable.is_empty() {
        return super::card(
            "Notable decisions",
            label_muted("No notable decisions for this episode."),
        );
    }
    let lanes = [
        ("entropy", WARN),
        ("violation", BAD),
        ("IG magnitude", GOOD),
    ];
    let mut body = div().flex().flex_col().gap_2();
    for marker in &ex.notable {
        let (lane_name, color) = lanes
            .get(marker.lane as usize)
            .copied()
            .unwrap_or(("?", TEXT_MUTED));
        let mut row = div().flex().gap_2();
        row = row
            .child(label_colored(
                format!("{} step {}", lane_name, marker.step),
                color,
            ))
            .child(label_muted(marker.label.clone()));
        if marker.placeable {
            row = row.child(super::action_selectable(
                &format!("notable_{}", marker.step),
                "explain".to_string(),
                ex.selected_cell
                    .map(|(r, _)| Some(r) == marker.row)
                    .unwrap_or(false),
                {
                    let view = view.clone();
                    let row_index = marker.row;
                    move |cx: &mut App| {
                        view.update(cx, |v, _| {
                            let dim = v.snapshot.explain.action_dim;
                            v.send(UiCommand::ExplainSelectCell(row_index.map(|r| (r, dim))));
                        })
                        .ok();
                    }
                },
                view,
            ));
        }
        body = body.child(row);
    }
    super::card("Notable decisions (top 5)", body)
}

fn rationale_card(snap: &DashboardSnapshot) -> Div {
    let ex = &snap.explain;
    let mut body = div().flex().flex_col().gap_2();
    body = body.child(label_muted(
        "top-k trace, taken action (all dims) — partial",
    ));
    if let Some(step) = ex.trace_step {
        body = body.child(label_muted(format!("Step {step}")));
    }
    for line in &ex.concept_lines {
        body = body.child(label_muted(format!("concept: {line}")));
    }
    for (name, value) in ex.trace_topk.iter().take(8) {
        body = body.child(label_muted(format!("{name}: {value:+.3}")));
    }
    if let Some((entropy, mean)) = ex.policy_stats {
        body = body.child(label_muted(format!(
            "entropy {entropy:.3} · μ(action dim) {mean:+.3}"
        )));
    }
    super::card("Quick rationale (from telemetry)", body)
}

fn counterfactual_card(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let ex = &snap.explain;
    let mut body = div().flex().flex_col().gap_2();
    body = body.child(
        div()
            .flex()
            .flex_wrap()
            .gap_2()
            .child(cmd_button(
                "cf_zero_surfaces",
                "Zero control surface deflections".to_string(),
                UiCommand::ExplainCounterfactual(CfPreset::ZeroSurfaces),
                view,
            ))
            .child(cmd_button(
                "cf_zero_mission",
                "Zero mission features".to_string(),
                UiCommand::ExplainCounterfactual(CfPreset::ZeroMission),
                view,
            ))
            .child(cmd_button(
                "cf_reset",
                "Reset".to_string(),
                UiCommand::ExplainCounterfactual(CfPreset::Reset),
                view,
            )),
    );
    if let Some(base) = &ex.counterfactual_base {
        body = body.child(label_muted("Observation from the obs sidecar:"));
        let mut row = div().flex().flex_wrap().gap_2();
        for (i, &v) in base.iter().take(6).enumerate() {
            let name = ex
                .counterfactual_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("f{i}"));
            row = row.child(label_muted(format!("{name}: {v:.2}")));
        }
        body = body.child(row);
    }
    for (title, values) in [
        ("before", &ex.counterfactual_before),
        ("after", &ex.counterfactual_after),
    ] {
        if let Some(values) = values {
            body = body.child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .child(label_muted(format!("μ {title}:")))
                    .children(values.iter().enumerate().map(|(i, v)| {
                        label_muted(format!(
                            "{} {v:.3}",
                            ["roll", "pitch", "yaw", "throttle"][i.min(3)]
                        ))
                    })),
            );
        }
    }
    if !ex.counterfactual_patches.is_empty() {
        body = body.child(label_muted(format!(
            "{} channel(s) patched",
            ex.counterfactual_patches.len()
        )));
    }
    if let Some(err) = &ex.counterfactual_error {
        body = body.child(label_colored(err.clone(), BAD));
    }
    super::card("Counterfactual explorer", body)
}

fn conformance_card(snap: &DashboardSnapshot) -> Div {
    let ex = &snap.explain;
    if ex.conformance_rules.is_empty() {
        return super::card(
            "Conformance",
            label_muted("No conformance data in this run."),
        );
    }
    let mut body = div().flex().flex_col().gap_2();
    for rule in &ex.conformance_rules {
        let color = if rule.violations > 0 { BAD } else { GOOD };
        body = body.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(label_colored(
                    format!(
                        "{} [{}] — {} violation(s)",
                        rule.id, rule.severity, rule.violations
                    ),
                    color,
                ))
                .child(label_muted(rule.description.clone())),
        );
    }
    super::card("Conformance", body)
}
