//! Summary / KPI / alert / leaderboard cards and the chart panels that host
//! them. Pure derivations (alerts, deltas, leaderboard rows) live here next to
//! the drawing so they stay testable without a GUI.

use gpui::{div, prelude::*, px, App, Div, Hsla, Point, Window};

use super::charts::{self, BandSpec, ChartSpec, SeriesSpec};
use super::{
    bar, card, cmd_selectable, label, label_colored, label_muted, label_strong, paint_polyline,
    paint_rect, paint_text, BAD, CARD_BG, CARD_BORDER, GOOD, PALETTE, TEXT_MUTED, WARN,
};
use crate::state::{GroupMode, RunSnapshot, UiCommand, ViewMode};
use crate::{best_so_far, friendly_run_short, log10_pts, lower_is_better, smooth, METRICS};

use super::root::RootView;
use super::{poke, Callback};

/// Metrics judged against their own rolling baseline.
const ALERT_RULES: &[(&str, &str, bool)] = &[
    ("mean_reward_per_step", "Reward regressing", false),
    ("crash_rate", "Safety", true),
    ("steps_per_s", "Throughput collapsing", false),
    ("entropy", "Premature convergence", false),
];

const MIN_ALERT_ITERATIONS: usize = 10;

// ── chart spec construction ────────────────────────────────────────────

/// Build the chart for one metric key from the snapshot: smoothing,
/// best-so-far, log-y, seed bands and the eval/checkpoint overlays.
///
/// `compact` is the command-center mode: no legend, because a card's plot is
/// the content and the run-to-colour mapping lives in the Latest values card.
pub fn metric_spec(snap: &crate::state::DashboardSnapshot, key: &str, label: &str) -> ChartSpec {
    metric_spec_compact(snap, key, label, false)
}

pub fn metric_spec_compact(
    snap: &crate::state::DashboardSnapshot,
    key: &str,
    label: &str,
    compact: bool,
) -> ChartSpec {
    let lower = lower_is_better(key);
    let mut spec = ChartSpec {
        title: label.to_string(),
        x_label: snap.x_mode.label().to_string(),
        y_label: if snap.log_y {
            format!("log₁₀({label})")
        } else {
            label.to_string()
        },
        log_y: snap.log_y,
        empty_note: "no visible data — tick a run on the left".to_string(),
        legend: !compact,
        ..Default::default()
    };
    let mut palette_i = 0usize;
    let mut groups: std::collections::BTreeMap<String, Vec<(RunSnapshot, usize)>> =
        std::collections::BTreeMap::new();

    for run in &snap.runs {
        if !snap.visible.get(&run.id).copied().unwrap_or(false) {
            continue;
        }
        if !run_in_group(snap, run) {
            continue;
        }
        if run.series.is_empty() {
            continue;
        }
        let color = palette_i % PALETTE.len();
        palette_i += 1;
        if snap.show_evals && key == "mean_reward_per_step" {
            // eval dots come from the worker's per-run eval list; kept in the
            // snapshot's series for the chart overlay.
            let dots: Vec<[f64; 2]> = run.eval_dots.iter().map(|p| [p[0], p[1]]).collect();
            if !dots.is_empty() {
                spec.eval_dots.push((color, dots));
            }
        }
        if snap.show_evals {
            spec.eval_guides.extend(run.eval_xs.iter().copied());
        }
        if snap.show_checkpoints {
            spec.ckpt_guides.extend(run.checkpoint_xs.iter().copied());
        }
        let pts = smooth(&run.series, snap.window);
        let best = best_so_far(&pts, lower);
        let name = friendly_run_short(&run.id);
        if snap.seed_bands {
            if let Some(g) = &run.group_key {
                groups
                    .entry(g.clone())
                    .or_default()
                    .push((run.clone(), color));
                continue;
            }
        }
        spec.series.push(SeriesSpec {
            name: name.clone(),
            color_index: color,
            pts: if snap.log_y {
                log10_pts(&pts)
            } else {
                pts.clone()
            },
            dashed: false,
            width: 2.0,
        });
        if snap.show_best && !best.is_empty() {
            spec.series.push(SeriesSpec {
                name: format!("{name} best"),
                color_index: color,
                pts: if snap.log_y { log10_pts(&best) } else { best },
                dashed: true,
                width: 1.0,
            });
        }
    }

    for (_g, members) in groups {
        if members.len() < 2 {
            for (run, color) in members {
                let pts = smooth(&run.series, snap.window);
                let best = best_so_far(&pts, lower);
                let name = friendly_run_short(&run.id);
                spec.series.push(SeriesSpec {
                    name: name.clone(),
                    color_index: color,
                    pts: if snap.log_y {
                        log10_pts(&pts)
                    } else {
                        pts.clone()
                    },
                    dashed: false,
                    width: 2.0,
                });
                if snap.show_best && !best.is_empty() {
                    spec.series.push(SeriesSpec {
                        name: format!("{name} best"),
                        color_index: color,
                        pts: if snap.log_y { log10_pts(&best) } else { best },
                        dashed: true,
                        width: 1.0,
                    });
                }
            }
            continue;
        }
        // Align members by record index; x is the mean of the members' x.
        let n = members
            .iter()
            .map(|(r, _)| r.series.len())
            .max()
            .unwrap_or(0);
        let mut mean = Vec::new();
        let mut lower_pts = Vec::new();
        let mut upper = Vec::new();
        for i in 0..n {
            let vs: Vec<(f64, f64)> = members
                .iter()
                .filter_map(|(r, _)| r.series.get(i).map(|p| (p[0], p[1])))
                .collect();
            if vs.is_empty() {
                continue;
            }
            let m = vs.iter().map(|(_, y)| *y).sum::<f64>() / vs.len() as f64;
            let var = vs.iter().map(|(_, y)| (*y - m).powi(2)).sum::<f64>() / vs.len() as f64;
            let sd = var.sqrt();
            let x = vs.iter().map(|(x, _)| *x).sum::<f64>() / vs.len() as f64;
            mean.push([x, m]);
            lower_pts.push([x, m - sd]);
            upper.push([x, m + sd]);
        }
        let algo = members
            .first()
            .map(|(r, _)| r.algo.clone())
            .unwrap_or_default();
        let short = if algo.is_empty() {
            "group".to_string()
        } else {
            algo
        };
        let color = members[0].1;
        let (mean, lower_pts, upper) = if snap.log_y {
            (log10_pts(&mean), log10_pts(&lower_pts), log10_pts(&upper))
        } else {
            (mean, lower_pts, upper)
        };
        spec.bands.push(BandSpec {
            name: format!("{short} ± std (n={})", members.len()),
            color_index: color,
            mean,
            lower: lower_pts,
            upper,
        });
    }
    spec
}

fn run_in_group(snap: &crate::state::DashboardSnapshot, run: &RunSnapshot) -> bool {
    snap.active_group
        .as_deref()
        .is_none_or(|g| run.mission == g)
}

/// One-line summary under a chart.
pub fn chart_subtitle(snap: &crate::state::DashboardSnapshot, spec: &ChartSpec) -> String {
    let shown = snap
        .runs
        .iter()
        .filter(|r| snap.visible.get(&r.id).copied().unwrap_or(false) && run_in_group(snap, r))
        .filter(|r| !r.series.is_empty())
        .count();
    if shown == 0 {
        "no visible data — tick a run on the left".to_string()
    } else {
        format!(
            "{shown} runs overlaid · {} series · x = {}",
            spec.series.len() + spec.bands.len(),
            snap.x_mode.label()
        )
    }
}

// ── panels ─────────────────────────────────────────────────────────────

/// Main dashboard: the command-center card grid.
pub fn command_center(
    snap: &crate::state::DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &RootView,
) -> Div {
    let mut col = div().flex().flex_col().gap_2().w_full();
    col = col
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(label_strong("Command Center"))
                .child(label_muted(
                    "Live training overview. Open Detailed for drilldowns.",
                )),
        )
        .child(status_strip(snap))
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(label_strong("Executive summary"))
                .child(kpi_headline(snap, view)),
        )
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap_2()
                .child(
                    div()
                        .flex_1()
                        .min_w(px(320.0))
                        .child(card("Alerts", alerts_body(snap))),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(320.0))
                        .child(card("Metric snapshot", metric_snapshot_body(snap))),
                ),
        )
        .child(if snap.show_kpis {
            card("All metrics", kpi_strip(snap, view))
        } else {
            div()
        })
        .child(trend_row(snap, view, root))
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap_2()
                .child(
                    div()
                        .flex_1()
                        .min_w(px(320.0))
                        .child(card("Run health", run_health_body(snap))),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(360.0))
                        .child(card("Latest values", latest_values_body(snap))),
                ),
        )
        .child(card("Run leaderboard", leaderboard_body(snap)));
    col
}

/// Six one-glance status cards: what is checked, what is live, what is stale,
/// which tab is active, when the last poll ran and whether following is on.
fn status_strip(snap: &crate::state::DashboardSnapshot) -> Div {
    let mut visible = 0usize;
    let mut live = 0usize;
    let mut stale = 0usize;
    for run in &snap.runs {
        if !snap.visible.get(&run.id).copied().unwrap_or(false) || !run_in_group(snap, run) {
            continue;
        }
        visible += 1;
        let is_stale = run.is_live && run.stale_secs.unwrap_or(u64::MAX) > 30;
        if run.is_live && is_stale {
            stale += 1;
        } else if run.is_live {
            live += 1;
        }
    }
    let active_tab = snap
        .active_group
        .clone()
        .unwrap_or_else(|| "All".to_string());
    let cards: &[(&str, String, u32)] = &[
        (
            "Visible runs",
            format!("{visible}/{total}", total = snap.runs.len()),
            if visible > 0 { GOOD } else { WARN },
        ),
        (
            "Live runs",
            live.to_string(),
            if live > 0 { GOOD } else { TEXT_MUTED },
        ),
        (
            "Stale live",
            stale.to_string(),
            if stale > 0 { WARN } else { TEXT_MUTED },
        ),
        ("Active tab", active_tab, 0x78_b4_ff),
        (
            "Last poll",
            format!("{}ms ago", snap.last_poll_ms_ago),
            0xc8_d2_e1,
        ),
        (
            "Mode",
            if snap.follow_live {
                "Following live run".to_string()
            } else {
                "Manual follow off".to_string()
            },
            if snap.follow_live { GOOD } else { WARN },
        ),
    ];
    let mut row = div().flex().flex_wrap().gap_2();
    for (label, value, color) in cards {
        row = row.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .min_w(px(150.0))
                .px_2()
                .py_1()
                .rounded_sm()
                .border_1()
                .border_color(gpui::rgb(CARD_BORDER))
                .bg(gpui::rgb(CARD_BG))
                .child(label_muted((*label).to_string()))
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(gpui::rgb(*color))
                        .child(value.clone()),
                ),
        );
    }
    row
}

/// Detailed Analysis → Chart tab.
pub fn detail_chart(
    snap: &crate::state::DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &RootView,
) -> Div {
    let key = METRICS[snap.selected_metric.min(METRICS.len() - 1)]
        .0
        .to_string();
    let label = METRICS[snap.selected_metric.min(METRICS.len() - 1)]
        .1
        .to_string();
    let mut col = div().flex().flex_col().gap_3().w_full();
    if snap.show_summary {
        col = col.child(card("Run summary", leaderboard_body(snap)));
    }
    col = col.child(root.metric_chart(snap, &key, &label, 340.0, view));
    let _ = view;
    col
}

/// Detailed Analysis → all-metric grid.
pub fn all_charts(
    snap: &crate::state::DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &RootView,
) -> Div {
    let mut grid = div().flex().flex_wrap().gap_3().w_full();
    for (i, (key, label)) in METRICS.iter().enumerate() {
        let spec = metric_spec(snap, key, label);
        if spec.series.is_empty() && spec.bands.is_empty() {
            continue;
        }
        grid = grid.child(
            div()
                .w(px(430.0))
                // The spec is already built: reusing it keeps this grid from
                // paying for two full-series passes per metric per frame.
                .child(root.chart_spec(snap, &format!("all:{i}"), &spec, 220.0, view)),
        );
    }
    grid
}

// ── the four analysis panels ───────────────────────────────────────────

/// Runs the analysis panels consider: checked, in the active tab, newest
/// first — the row order the old panels used.
fn panel_runs(snap: &crate::state::DashboardSnapshot) -> Vec<&RunSnapshot> {
    snap.runs
        .iter()
        .rev()
        .filter(|r| snap.visible.get(&r.id).copied().unwrap_or(false) && run_in_group(snap, r))
        .collect()
}

/// Iteration × run heatmap for the selected metric.
///
/// Every row (run) normalizes over its own value range so per-run trends stay
/// readable; each column buckets a span of iterations into the mean value.
pub fn heatmap_panel(
    snap: &crate::state::DashboardSnapshot,
    _view: &gpui::WeakEntity<RootView>,
) -> Div {
    let idx = snap.selected_metric.min(METRICS.len() - 1);
    let (metric_key, metric_label) = METRICS[idx];
    let mut head = div().flex().flex_col().gap_1();
    head = head
        .child(label_strong(format!("Heatmap — {metric_label}")))
        .child(label_muted("Rows normalized • Buckets by iteration"));
    let rows: Vec<&RunSnapshot> = panel_runs(snap)
        .into_iter()
        .filter(|r| !r.series.is_empty())
        .collect();
    if rows.is_empty() {
        return head.child(label_muted(
            "no visible data — tick a run on the left (or train!)",
        ));
    }

    let grid = heatmap_grid(&rows, metric_key);
    let mut body = div().flex().flex_col().gap_2().child(heatmap_canvas(&grid));
    // Gradient legend: low → high, per-run normalized.
    let mut legend = div().flex().gap_1().items_center();
    legend = legend.child(label_muted("Low"));
    legend = legend.child(div().flex().h(px(10.0)).children((0..64).map(|i| {
        div()
            .w(px(4.0))
            .h_full()
            .bg(gpui::rgb(value_color(i as f64 / 63.0)))
    })));
    legend = legend.child(label_muted(format!(
        "High (per-run normalized) • darker = missing • each cell ≈ {} iteration(s)",
        grid.bucket
    )));
    body = body.child(legend);
    head.child(body)
}

/// One bucketed heatmap row per run, plus the bucket size for its labels.
struct HeatmapGrid {
    /// `[row][col]`, `None` where the bucket has no data.
    cells: Vec<Vec<Option<f64>>>,
    /// `(min, max)` of each row's own values, for normalization.
    norms: Vec<Option<(f64, f64)>>,
    cols: usize,
    /// Iterations per bucket.
    bucket: usize,
}

/// Bucket every visible run's iteration series into `MAX_COLS` columns.
fn heatmap_grid(rows: &[&RunSnapshot], _key: &str) -> HeatmapGrid {
    const MAX_COLS: usize = 96;
    let max_iter = rows
        .iter()
        .map(|r| {
            r.series
                .last()
                .map(|p| p[0])
                .unwrap_or_default()
                .max((r.iters as f64) - 1.0)
                .max(0.0)
        })
        .fold(0.0f64, f64::max);
    let total = max_iter as usize + 1;
    let cols = total.clamp(1, MAX_COLS);
    let bucket = (total as f64 / cols as f64).ceil().max(1.0) as usize;

    let mut cells = Vec::with_capacity(rows.len());
    let mut norms = Vec::with_capacity(rows.len());
    for run in rows {
        let mut counts = vec![0usize; cols];
        let mut sums = vec![0.0f64; cols];
        for p in &run.series {
            let col = ((p[0] as usize) / bucket).min(cols - 1);
            counts[col] += 1;
            sums[col] += p[1];
        }
        let row: Vec<Option<f64>> = counts
            .iter()
            .zip(&sums)
            .map(|(&n, &s)| if n == 0 { None } else { Some(s / n as f64) })
            .collect();
        let vals: Vec<f64> = row.iter().filter_map(|c| *c).collect();
        norms.push(if vals.is_empty() {
            None
        } else {
            let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in &vals {
                mn = mn.min(*v);
                mx = mx.max(*v);
            }
            Some((mn, mx))
        });
        cells.push(row);
    }
    HeatmapGrid {
        cells,
        norms,
        cols,
        bucket,
    }
}

/// Draw the heatmap grid: run labels, normalized cells and row extents.
fn heatmap_canvas(grid: &HeatmapGrid) -> Div {
    let cell_h = 18.0f32;
    let gap = 1.0f32;
    let row_h = cell_h + gap;
    let cell_w = 12.0f32;
    let height = grid.cells.len() as f32 * row_h + 8.0;
    let width = grid.cols as f32 * (cell_w + gap) + 16.0;
    let cells: Vec<([f32; 2], [f32; 2], u32)> = grid
        .cells
        .iter()
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter().enumerate().map(move |(c, cell)| {
                let fill = match cell {
                    None => 0x16_1a_22,
                    Some(v) => match grid.norms[r] {
                        Some((mn, mx)) => {
                            let span = (mx - mn).abs();
                            let t = if span > 1e-12 { (*v - mn) / span } else { 0.5 };
                            value_color(t)
                        }
                        None => value_color(0.5),
                    },
                };
                (
                    [c as f32 * (cell_w + gap), r as f32 * row_h],
                    [cell_w, cell_h],
                    fill,
                )
            })
        })
        .collect();
    div()
        .w(px(width.max(200.0)))
        .h(px(height))
        .rounded_sm()
        .bg(gpui::rgb(0x0c_12_18))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .child(gpui::canvas(
            |_, _, _| {},
            move |bounds: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, _cx: &mut App| {
                for (origin, size, fill) in &cells {
                    paint_rect(
                        window,
                        gpui::Bounds {
                            origin: bounds.origin + Point::new(px(origin[0] + 8.0), px(origin[1])),
                            size: gpui::size(px(size[0]), px(size[1])),
                        },
                        gpui::rgb(*fill).into(),
                        1.0,
                    );
                }
            },
        ))
}

/// The value ramp the old heatmap used, as an `rgb()` word.
fn value_color(t: f64) -> u32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        lerp_rgb(0x1e_3a_8a, 0x2f_a0_4a, t / 0.5)
    } else {
        lerp_rgb(0x2f_a0_4a, 0xf2_cc_4d, (t - 0.5) / 0.5)
    }
}

fn lerp_rgb(a: u32, b: u32, k: f64) -> u32 {
    let mix = |shift: u32| {
        let (x, y) = ((a >> shift) & 0xff, (b >> shift) & 0xff);
        (x as f64 + (y as f64 - x as f64) * k).round() as u32
    };
    (mix(16) << 16) | (mix(8) << 8) | mix(0)
}

/// Per-run metrics table for the selected metric.
pub fn table_panel(
    snap: &crate::state::DashboardSnapshot,
    _view: &gpui::WeakEntity<RootView>,
) -> Div {
    let idx = snap.selected_metric.min(METRICS.len() - 1);
    let (metric_key, metric_label) = METRICS[idx];
    let col = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(label_strong(format!("Metrics table — {metric_label}")))
        .child(label_muted("one row per checked run, newest first"));
    let rows = panel_runs(snap);
    if rows.is_empty() {
        return col.child(label_muted("No visible runs."));
    }
    let headers = [
        "run",
        "status",
        "iters",
        "latest",
        "best",
        "final",
        "wall",
        "env steps",
        "avg SPS",
    ];
    let mut table = div().flex().flex_col().gap_1();
    table = table.child(
        div()
            .flex()
            .flex_wrap()
            .gap_3()
            .children(headers.iter().map(|h| label_muted((*h).to_string()))),
    );
    for run in rows {
        let stat = stat_of(run, metric_key);
        let final_v = run.series.last().map(|p| p[1]);
        table = table.child(
            div()
                .flex()
                .flex_wrap()
                .gap_3()
                .child(label_strong(crate::friendly_run_short(&run.id)))
                .child(label_colored(
                    if run.is_live {
                        "● live".to_string()
                    } else {
                        run.status.clone()
                    },
                    if run.is_live {
                        GOOD
                    } else if run.status == "completed" {
                        0x96_aa_c8
                    } else {
                        0xf2_9a_33
                    },
                ))
                .child(label(run.iters.to_string()))
                .child(label(
                    stat.and_then(|s| s.latest)
                        .map(charts::fmt)
                        .unwrap_or_else(|| "—".into()),
                ))
                .child(label(
                    stat.and_then(|s| s.best)
                        .map(charts::fmt)
                        .unwrap_or_else(|| "—".into()),
                ))
                .child(label(
                    final_v.map(charts::fmt).unwrap_or_else(|| "—".into()),
                ))
                .child(label_muted(charts::fmt_duration(run.wall_secs)))
                .child(label(
                    run.env_steps
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "—".into()),
                ))
                .child(label(
                    run.mean_sps
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "—".into()),
                )),
        );
    }
    col.child(table)
}

/// Per-run bar chart of the selected metric's latest value.
pub fn bar_panel(
    snap: &crate::state::DashboardSnapshot,
    _view: &gpui::WeakEntity<RootView>,
) -> Div {
    let idx = snap.selected_metric.min(METRICS.len() - 1);
    let (_key, metric_label) = METRICS[idx];
    let mut bars: Vec<(String, f64, usize)> = Vec::new();
    for (i, run) in panel_runs(snap).iter().enumerate() {
        let Some(last) = run.series.last() else {
            continue;
        };
        bars.push((
            crate::friendly_run_short(&run.id),
            last[1],
            i % PALETTE.len(),
        ));
    }
    let col = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(label_strong(format!("Bar chart — {metric_label}")));
    if bars.is_empty() {
        return col.child(label_muted("No data for visible runs"));
    }
    let max_v = bars
        .iter()
        .map(|(_, v, _)| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let mut list = div().flex().flex_col().gap_2();
    for (name, val, color) in bars {
        list = list
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(label_colored("●", PALETTE[color]))
                    .child(label_strong(name)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().w(px(260.0)).child(bar(
                        (val.abs() / max_v) as f32,
                        PALETTE[color],
                        14.0,
                    )))
                    .child(label_muted(charts::fmt(val))),
            );
    }
    col.child(list)
}

/// Latest reward against environment steps, one dot per visible run.
pub fn scatter_panel(
    snap: &crate::state::DashboardSnapshot,
    _view: &gpui::WeakEntity<RootView>,
) -> Div {
    let mut col = div().flex().flex_col().gap_2();
    col = col
        .child(label_strong("Scatter"))
        .child(label_muted("Latest Reward vs Env Steps"));
    let mut pts: Vec<(f64, f64, usize)> = Vec::new();
    for (i, run) in panel_runs(snap).iter().enumerate() {
        pts.push((
            run.env_steps.unwrap_or(0.0),
            run.latest_reward.unwrap_or(0.0),
            i % PALETTE.len(),
        ));
    }
    if pts.is_empty() {
        return col.child(label_muted("No data for visible runs"));
    }
    let max_x = pts
        .iter()
        .map(|(x, _, _)| *x)
        .fold(1.0f64, f64::max)
        .max(1.0);
    let (min_y, max_y) = pts
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (_, y, _)| {
            (lo.min(*y), hi.max(*y))
        });
    let span = (max_y - min_y).max(1e-9);
    let dots: Vec<([f32; 2], usize)> = pts
        .iter()
        .map(|(x, y, color)| {
            (
                [(*x / max_x) as f32, (1.0 - (*y - min_y) / span) as f32],
                *color,
            )
        })
        .collect();
    col = col.child(
        div().w(px(560.0)).max_w(px(560.0)).h(px(300.0)).child(
            div()
                .w_full()
                .h_full()
                .rounded_sm()
                .bg(gpui::rgb(0x0c_12_18))
                .border_1()
                .border_color(gpui::rgb(CARD_BORDER))
                .child(gpui::canvas(|_, _, _| {}, {
                    let dots = dots.clone();
                    move |bounds: gpui::Bounds<gpui::Pixels>,
                          _,
                          window: &mut Window,
                          cx: &mut App| {
                        let w = f32::from(bounds.size.width);
                        let h = f32::from(bounds.size.height);
                        for (frac, color) in &dots {
                            let c = bounds.origin
                                + Point::new(
                                    px(frac[0] * (w - 20.0) + 10.0),
                                    px(frac[1] * (h - 20.0) + 10.0),
                                );
                            paint_rect(
                                window,
                                gpui::Bounds {
                                    origin: Point::new(c.x - px(5.0), c.y - px(5.0)),
                                    size: gpui::size(px(10.0), px(10.0)),
                                },
                                gpui::rgb(PALETTE[*color % PALETTE.len()]).into(),
                                5.0,
                            );
                        }
                        paint_text(
                            window,
                            cx,
                            bounds.origin + Point::new(px(4.0), px(h - 14.0)),
                            format!("0 … {max_x:.0} env steps · y = latest reward / step"),
                            9.0,
                            gpui::rgb(TEXT_MUTED).into(),
                        );
                    }
                })),
        ),
    );
    col
}

fn trend_row(
    snap: &crate::state::DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &RootView,
) -> Div {
    let fourth = if snap.runs.iter().any(|r| r.eval_dots.len() > 1) {
        ("eval_reward", "Eval reward")
    } else {
        ("crash_rate", "Crash rate")
    };
    div()
        .flex()
        .flex_wrap()
        .gap_2()
        .child(div().flex_1().min_w(px(320.0)).child(root.chart_for(
            snap,
            "trend:reward",
            "mean_reward_per_step",
            "Reward / step",
            190.0,
            view,
        )))
        .child(div().flex_1().min_w(px(320.0)).child(root.chart_for(
            snap,
            "trend:policy",
            "policy_loss",
            "Policy loss",
            190.0,
            view,
        )))
        .child(div().flex_1().min_w(px(320.0)).child(root.chart_for(
            snap,
            "trend:fourth",
            fourth.0,
            fourth.1,
            190.0,
            view,
        )))
        .child(
            div()
                .flex_1()
                .min_w(px(320.0))
                .child(card("Reward comparison (latest)", reward_bars_body(snap))),
        )
}

/// The 13-tile metric strip, one tile per metric with its sparkline, plus the
/// "KPI Detail: Points / Min / Max / Last" drilldown for the expanded tile.
fn kpi_strip(snap: &crate::state::DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let Some(primary) = primary_run(snap) else {
        return label_muted("No visible runs for KPIs");
    };
    let is_stale = primary.is_live && primary.stale_secs.unwrap_or(u64::MAX) > 30;
    let mut rows = label_muted(format!("Source run: {}", friendly_run_short(&primary.id)));
    let tiles: &[(&str, &str, &str)] = &[
        ("Reward/step", "mean_reward_per_step", ""),
        ("Best Reward", "mean_reward_per_step", "best"),
        ("Iterations", "", "iters"),
        ("Env Steps", "", "steps"),
        ("Avg SPS", "", "sps"),
        ("Crash Rate", "crash_rate", ""),
        ("Eval Reward", "eval_reward", ""),
        ("Entropy", "entropy", ""),
        ("Wall Time", "", "wall"),
        ("Policy Loss", "policy_loss", ""),
        ("Env Alt", "env_alt_mean", ""),
        ("Env Airspeed", "env_airspeed_mean", ""),
        ("Env Throttle", "env_throttle_mean", ""),
    ];
    let mut strip = div().flex().flex_wrap().gap_2();
    for (label, key, mode) in tiles {
        let (value, color) = match *mode {
            "iters" => (primary.iters.to_string(), 0xc8_c8_c8),
            "steps" => (
                primary
                    .env_steps
                    .map(|v| {
                        if v >= 1e6 {
                            format!("{:.1}M", v / 1e6)
                        } else if v >= 1e3 {
                            format!("{:.0}k", v / 1e3)
                        } else {
                            format!("{v:.0}")
                        }
                    })
                    .unwrap_or_else(|| "—".into()),
                0xc8_c8_c8,
            ),
            "sps" => (
                primary
                    .mean_sps
                    .map(charts::fmt)
                    .unwrap_or_else(|| "—".into()),
                0xc8_c8_c8,
            ),
            "wall" => (charts::fmt_duration(primary.wall_secs), 0xc8_c8_c8),
            "best" => {
                let best = stat_of(primary, key).and_then(|s| s.best);
                (
                    best.map(charts::fmt).unwrap_or_else(|| "—".into()),
                    if best.unwrap_or(0.0) >= 0.0 {
                        GOOD
                    } else {
                        0xf2_9a_33
                    },
                )
            }
            _ => {
                let latest = stat_of(primary, key).and_then(|s| s.latest);
                let color = if *key == "crash_rate" {
                    let v = latest.unwrap_or(0.0);
                    if v > 0.1 {
                        BAD
                    } else if v > 0.05 {
                        WARN
                    } else {
                        GOOD
                    }
                } else if *key == "mean_reward_per_step" || *key == "eval_reward" {
                    if latest.unwrap_or(0.0) >= 0.0 {
                        GOOD
                    } else {
                        0xf2_9a_33
                    }
                } else {
                    0xdc_dce0
                };
                let text = if *key == "crash_rate" {
                    format!("{:.1}%", latest.unwrap_or(0.0) * 100.0)
                } else {
                    latest.map(charts::fmt).unwrap_or_else(|| "—".into())
                };
                (text, color)
            }
        };
        let mut tile = div()
            .flex()
            .flex_col()
            .gap_1()
            .min_w(px(128.0))
            .p_2()
            .rounded_sm()
            .border_1()
            .border_color(gpui::rgb(CARD_BORDER))
            .bg(gpui::rgb(CARD_BG))
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(label_muted((*label).to_string()))
                    .children(
                        (is_stale && label.contains("Reward"))
                            .then(|| label_colored("STALE".to_string(), WARN)),
                    ),
            )
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(gpui::rgb(color))
                    .child(value),
            );
        if !key.is_empty() && *mode != "best" {
            let spark = spark_of(primary, key);
            tile = tile.child(sparkline(&spark, 100.0, 14.0, gpui::rgb(color).into()));
        }
        // A tile opens its metric's chart in the Detailed Analysis tab. Every
        // tile gets its own id: GPUI keys hover and pending-mouse-down state by
        // element id, so thirteen tiles sharing one would share their state.
        let tile: super::StatefulDiv = match METRICS.iter().position(|(k, _)| k == key) {
            Some(idx) => {
                let cb_view = view.clone();
                let cb = Callback::new(move |cx: &mut App| {
                    cb_view
                        .update(cx, |v, _| {
                            v.send(UiCommand::SetMetric(idx));
                            v.send(UiCommand::SetView(ViewMode::Detail));
                        })
                        .ok();
                });
                let poke_view = view.clone();
                tile.id(gpui::SharedString::from(format!(
                    "kpi-strip-{label}-{key}-{mode}"
                )))
                .cursor_pointer()
                .on_click(move |_, _, cx| {
                    cb.run(cx);
                    poke(&poke_view, cx);
                })
            }
            None => tile.id(gpui::SharedString::from(format!("kpi-strip-plain-{label}"))),
        };
        strip = strip.child(tile);
    }
    rows = rows.child(strip);

    // Drilldown for the tile that is now selected: the exact numbers the
    // sparkline only suggests.
    let selected = METRICS[snap.selected_metric.min(METRICS.len() - 1)].0;
    let detail = stat_of(primary, selected).map(|s| {
        format!(
            "KPI Detail: {} — Points: {} | Min: {} | Max: {} | Last: {}",
            selected,
            s.points,
            s.min.map(charts::fmt).unwrap_or_else(|| "—".into()),
            s.max.map(charts::fmt).unwrap_or_else(|| "—".into()),
            s.latest.map(charts::fmt).unwrap_or_else(|| "—".into()),
        )
    });
    if let Some(detail) = detail {
        rows = rows.child(label_muted(detail));
    }
    rows
}

/// All-time extremes of one metric for a run, from the worker's summary.
fn stat_of(run: &RunSnapshot, key: &str) -> Option<crate::state::KeyStat> {
    run.key_stats
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, s)| *s)
}

// ── card bodies ────────────────────────────────────────────────────────

fn kpi_headline(snap: &crate::state::DashboardSnapshot, view: &gpui::WeakEntity<RootView>) -> Div {
    let Some(primary) = primary_run(snap) else {
        return label_muted("No visible run — tick one in the panel on the left.");
    };
    let tiles: &[(&str, &str, bool)] = &[
        ("Learning", "mean_reward_per_step", false),
        ("Safety", "crash_rate", true),
        ("Stability", "entropy", false),
        ("Throughput", "steps_per_s", false),
        ("Progress", "", false),
    ];
    let mut row = div().flex().flex_wrap().gap_2();
    for (title, key, lower_better) in tiles.iter().copied() {
        let (value, delta, color) = if key.is_empty() {
            (primary.iters.to_string(), None, gpui::rgb(0x78_b4_ff))
        } else {
            let spark = spark_of(primary, key);
            let latest = spark.last().copied();
            let delta = delta_pct(&spark);
            let Some(v) = latest else {
                row = row.child(label_muted(format!("{title}: no data")));
                continue;
            };
            let improving = match delta {
                Some(d) if lower_better => d < 0.0,
                Some(d) => d > 0.0,
                None => false,
            };
            let worsening = match delta {
                Some(d) if lower_better => d > 0.0,
                Some(d) => d < 0.0,
                None => false,
            };
            let color = if improving {
                gpui::rgb(GOOD)
            } else if worsening {
                gpui::rgb(BAD)
            } else {
                gpui::rgb(0xdc_dce0)
            };
            let text = if key == "crash_rate" {
                format!("{:.1}%", v * 100.0)
            } else {
                charts::fmt(v)
            };
            (text, delta, color)
        };
        let tile = div()
            .flex()
            .flex_col()
            .gap_1()
            .min_w(px(150.0))
            .p_2()
            .rounded_sm()
            .border_1()
            .border_color(gpui::rgb(CARD_BORDER))
            .bg(gpui::rgb(CARD_BG))
            .child(label_muted(title))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(color)
                            .child(value),
                    )
                    .children(delta.map(|d| {
                        let (arrow, dc) = if d >= 0.0 {
                            ("▲", gpui::rgb(GOOD))
                        } else {
                            ("▼", gpui::rgb(BAD))
                        };
                        div()
                            .text_xs()
                            .text_color(dc)
                            .child(format!("{arrow} {:.1}%", d.abs()))
                    })),
            )
            .child(sparkline(
                &spark_of(primary, key),
                90.0,
                14.0,
                Hsla::from(color),
            ));
        let tile = if key.is_empty() {
            // The "Progress" tile has no metric chart target; keep id stable.
            tile.id("tile-empty-progress")
        } else {
            tile.on_click_or_hover(key, title, view)
        };
        row = row.child(tile);
    }
    row
}

trait TileExt {
    fn on_click_or_hover(
        self,
        key: &str,
        title: &str,
        view: &gpui::WeakEntity<RootView>,
    ) -> super::StatefulDiv;
}

impl TileExt for Div {
    fn on_click_or_hover(
        self,
        key: &str,
        title: &str,
        view: &gpui::WeakEntity<RootView>,
    ) -> super::StatefulDiv {
        // A tile opens its own chart: the drilldown the KPI strip promises.
        let idx = METRICS.iter().position(|(k, _)| *k == key);
        let Some(idx) = idx else {
            return gpui::div()
                .id(gpui::SharedString::from(format!("tile-empty-{title}")))
                .flex()
                .flex_col()
                .gap_1()
                .w_full()
                .cursor_pointer();
        };
        let view = view.clone();
        let cb_view = view.clone();
        let cb = Callback::new(move |cx: &mut App| {
            cb_view
                .update(cx, |v, _| {
                    v.send(UiCommand::SetMetric(idx));
                    v.send(UiCommand::SetView(ViewMode::Detail));
                })
                .ok();
        });
        let poke_view = view.clone();
        // One id per tile: GPUI keys hover/pending-mouse-down state by element
        // id, so tiles sharing an id would share their state.
        gpui::div()
            .id(gpui::SharedString::from(format!("kpi-head-{key}")))
            .flex()
            .flex_col()
            .gap_1()
            .w_full()
            .cursor_pointer()
            .on_click(move |_, _, cx| {
                cb.run(cx);
                poke(&poke_view, cx);
            })
    }
}

fn delta_pct(spark: &[f64]) -> Option<f64> {
    let n = spark.len();
    if n < 4 {
        return None;
    }
    let recent = &spark[n - n.min(crate::state::KPI_LOOKBACK)..];
    let prior_end = n - recent.len();
    let prior_start = prior_end.saturating_sub(crate::state::KPI_LOOKBACK);
    let prior = &spark[prior_start..prior_end];
    if prior.is_empty() || recent.is_empty() {
        return None;
    }
    let mean = |v: &[f64]| v.iter().filter(|x| x.is_finite()).sum::<f64>() / v.len().max(1) as f64;
    let (r, p) = (mean(recent), mean(prior));
    if !r.is_finite() || !p.is_finite() || p.abs() < 1e-9 {
        return None;
    }
    Some((r - p) / p.abs() * 100.0)
}

fn spark_of(run: &RunSnapshot, key: &str) -> Vec<f64> {
    run.sparklines
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
}

fn primary_run(snap: &crate::state::DashboardSnapshot) -> Option<&RunSnapshot> {
    snap.runs
        .iter()
        .rev()
        .find(|r| snap.visible.get(&r.id).copied().unwrap_or(false) && run_in_group(snap, r))
}

fn sparkline(values: &[f64], width: f32, height: f32, color: gpui::Hsla) -> Div {
    if values.len() < 2 {
        return div().h(px(height));
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max - min).max(1e-9);
    let pts: Vec<Point<gpui::Pixels>> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            Point::new(
                px(i as f32 / (values.len() - 1) as f32 * width),
                px(height - ((v - min) / span) as f32 * height),
            )
        })
        .collect();
    div()
        .w(px(width))
        .h(px(height))
        .child(gpui::canvas(|_, _, _| {}, {
            let pts = pts.clone();
            move |_: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, _cx: &mut App| {
                paint_polyline(window, &pts, color, 1.5);
            }
        }))
}

fn alerts_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let alerts = training_alerts(snap);
    if alerts.is_empty() {
        return label_muted("No visible run — nothing to check yet.");
    }
    let mut col = div().flex().flex_col().gap_2();
    for alert in alerts {
        let color = match alert.severity.as_str() {
            "bad" => BAD,
            "warn" => WARN,
            _ => GOOD,
        };
        col = col.child(
            div().flex().gap_2().child(label_colored("●", color)).child(
                div()
                    .flex()
                    .flex_col()
                    .child(label_strong(alert.title.clone()))
                    .child(label_muted(alert.detail.clone())),
            ),
        );
    }
    col
}

/// Alert feed for the newest selected run, worst first. Pure: the rules are
/// what makes this worth testing.
pub fn training_alerts(snap: &crate::state::DashboardSnapshot) -> Vec<Alert> {
    let Some(run) = primary_run(snap) else {
        return Vec::new();
    };
    let mut alerts: Vec<Alert> = Vec::new();
    let iters = run.iters;
    let fresh_secs = run.stale_secs.unwrap_or(u64::MAX);
    if run.is_live && fresh_secs > 30 {
        alerts.push(Alert {
            severity: "bad".into(),
            title: "Trainer stopped writing".into(),
            detail: format!("live run, no new telemetry for {fresh_secs}s"),
        });
    }
    if iters < MIN_ALERT_ITERATIONS {
        alerts.push(Alert {
            severity: "ok".into(),
            title: "Too early to judge".into(),
            detail: format!("{iters} iterations logged — alerts need ≥ {MIN_ALERT_ITERATIONS}"),
        });
        return alerts;
    }
    for (key, title, lower_better) in ALERT_RULES {
        let Some((mean, sd)) = run.rolling else {
            continue;
        };
        let Some(latest) = spark_of(run, key).last().copied() else {
            continue;
        };
        if !latest.is_finite() || !mean.is_finite() || sd <= 1e-9 {
            continue;
        }
        let off = (latest - mean) / sd;
        let bad = if *lower_better { off > 2.0 } else { off < -2.0 };
        if bad {
            alerts.push(Alert {
                severity: "warn".into(),
                title: (*title).into(),
                detail: format!(
                    "{key} = {} vs rolling mean {} ± {} (fell outside 2σ)",
                    charts::fmt(latest),
                    charts::fmt(mean),
                    charts::fmt(sd)
                ),
            });
        }
    }
    if let (Some(latest_eval), Some(best_eval)) = (
        spark_of(run, "eval_reward").last().copied(),
        spark_of(run, "eval_reward")
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .pipe_some(),
    ) {
        if latest_eval.is_finite() && best_eval.is_finite() && latest_eval < best_eval {
            let gap = best_eval - latest_eval;
            let severity = if best_eval.abs() > 1e-9 && gap > best_eval.abs() * 0.25 {
                "warn"
            } else {
                "ok"
            };
            alerts.push(Alert {
                severity: severity.into(),
                title: "Eval below best".into(),
                detail: format!(
                    "latest eval {} vs best {} (−{})",
                    charts::fmt(latest_eval),
                    charts::fmt(best_eval),
                    charts::fmt(gap)
                ),
            });
        }
    }
    if alerts.iter().all(|a| a.severity == "ok") {
        alerts.push(Alert {
            severity: "ok".into(),
            title: "All clear".into(),
            detail: format!("no metric beyond 2σ of its own rolling mean over {iters} iterations"),
        });
    }
    alerts.sort_by_key(|a| std::cmp::Reverse(severity_rank(&a.severity)));
    alerts
}

/// Worst-first ordering for the alert feed.
fn severity_rank(severity: &str) -> u8 {
    match severity {
        "bad" => 2,
        "warn" => 1,
        _ => 0,
    }
}

trait PipeSome {
    fn pipe_some(self) -> Option<f64>;
}

impl PipeSome for f64 {
    fn pipe_some(self) -> Option<f64> {
        if self.is_finite() {
            Some(self)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alert {
    pub severity: String,
    pub title: String,
    pub detail: String,
}

fn metric_snapshot_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let Some(run) = primary_run(snap) else {
        return label_muted("No visible run.");
    };
    let keys = [
        "mean_reward_per_step",
        "policy_loss",
        "entropy",
        "crash_rate",
        "eval_reward",
        "steps_per_s",
        "env_alt_mean",
        "env_airspeed_mean",
    ];
    let mut rows = div().flex().flex_col().gap_1();
    rows = rows.child(
        div()
            .flex()
            .gap_4()
            .child(label_muted("metric"))
            .child(label_muted("latest"))
            .child(label_muted("best")),
    );
    for key in keys {
        let spark = spark_of(run, key);
        let latest = spark.last().copied();
        // Best over the whole run, not the 40-point sparkline: a long run's
        // best iteration can be far behind the sparkline window.
        let best = stat_of(run, key).and_then(|s| s.best).or_else(|| {
            spark
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .pipe_some()
        });
        let cell = |v: Option<f64>| -> String {
            match v {
                Some(v) if key == "crash_rate" => format!("{:.1}%", v * 100.0),
                Some(v) => charts::fmt(v),
                None => "—".into(),
            }
        };
        rows = rows.child(
            div()
                .flex()
                .gap_4()
                .child(label_muted(key))
                .child(label(cell(latest)))
                .child(label(cell(best))),
        );
    }
    rows
}

fn run_health_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let mut live = 0usize;
    let mut stale = 0usize;
    let mut completed = 0usize;
    let mut other = 0usize;
    let mut visible = 0usize;
    for run in &snap.runs {
        if !snap.visible.get(&run.id).copied().unwrap_or(false) || !run_in_group(snap, run) {
            continue;
        }
        visible += 1;
        let is_stale = run.is_live && run.stale_secs.unwrap_or(u64::MAX) > 30;
        if run.is_live && is_stale {
            stale += 1;
        } else if run.is_live {
            live += 1;
        } else if run.status == "completed" {
            completed += 1;
        } else {
            other += 1;
        }
    }
    if visible == 0 {
        return label_muted("No visible runs");
    }
    let rows = [
        ("Live", live, GOOD),
        ("Stale", stale, WARN),
        ("Completed", completed, 0x96_aa_c8),
        ("Other", other, 0xf2_9a_33),
    ];
    let mut col = div().flex().flex_col().gap_2();
    for (name, count, color) in rows {
        let pct = count as f32 / visible as f32;
        col = col
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(label_colored("●", color))
                    .child(label(format!("{name}: {count}"))),
            )
            .child(bar(pct, color, 8.0));
    }
    col.child(label_muted(format!("Visible runs: {visible}")))
}

fn latest_values_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let mut any = false;
    let mut col = div().flex().flex_col().gap_2();
    for run in snap.runs.iter().rev() {
        if !snap.visible.get(&run.id).copied().unwrap_or(false) || !run_in_group(snap, run) {
            continue;
        }
        any = true;
        let color = if run.is_live { GOOD } else { 0x96_aa_c8 };
        let mut values = div().flex().flex_wrap().gap_2();
        for (key, short, value) in &run.latest_values {
            if let Some(v) = *value {
                let text = if key == "crash_rate" {
                    format!("{short} {:.1}%", v * 100.0)
                } else {
                    format!("{short} {}", charts::fmt(v))
                };
                values = values.child(label_muted(text));
            }
        }
        col = col.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(label_colored(if run.is_live { "●" } else { "○" }, color))
                        .child(label_strong(friendly_run_short(&run.id))),
                )
                .child(values),
        );
    }
    if !any {
        return label_muted("No visible runs. Tick runs on the left to populate the dashboard.");
    }
    col
}

fn reward_bars_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let mut bars: Vec<(String, usize, f64, Option<f64>)> = Vec::new();
    for (i, run) in snap.runs.iter().enumerate() {
        if !snap.visible.get(&run.id).copied().unwrap_or(false) || !run_in_group(snap, run) {
            continue;
        }
        let Some(v) = run.latest_reward else { continue };
        let best = run
            .series
            .iter()
            .map(|p| p[1])
            .fold(f64::NAN, |a, b| if a.is_nan() { b } else { a.max(b) })
            .pipe_some();
        bars.push((friendly_run_short(&run.id), i % PALETTE.len(), v, best));
    }
    if bars.is_empty() {
        return label_muted("No data for visible runs");
    }
    let max_v = bars
        .iter()
        .map(|(_, _, v, _)| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let mut col = div().flex().flex_col().gap_2();
    for (name, color, val, best) in bars {
        col = col
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(label_colored("●", PALETTE[color]))
                    .child(label_strong(name)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().w(px(180.0)).child(bar(
                        (val.abs() / max_v) as f32,
                        PALETTE[color],
                        12.0,
                    )))
                    .child(label_muted(charts::fmt(val))),
            )
            .children(best.map(|b| label_muted(format!("best ↑ {}", charts::fmt(b)))));
    }
    col
}

fn leaderboard_body(snap: &crate::state::DashboardSnapshot) -> Div {
    let mut rows: Vec<&RunSnapshot> = snap
        .runs
        .iter()
        .rev()
        .filter(|r| snap.visible.get(&r.id).copied().unwrap_or(false) && run_in_group(snap, r))
        .collect();
    if rows.is_empty() {
        return label_muted("No visible runs.");
    }
    let _ = &mut rows;
    let headers = [
        "run",
        "status",
        "iters",
        "wall",
        "env steps",
        "avg SPS",
        "final",
        "best",
        "crash",
        "backend",
    ];
    let mut table = div().flex().flex_col().gap_1();
    table = table.child(
        div()
            .flex()
            .gap_3()
            .children(headers.iter().map(|h| label_muted(h.to_string()))),
    );
    for run in rows {
        let status_color = if run.is_live {
            GOOD
        } else if run.status == "completed" {
            0x96_aa_c8
        } else {
            0xf2_9a_33
        };
        let final_v = run.series.last().map(|p| p[1]);
        let best_v = run
            .series
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max)
            .pipe_some();
        let crash = run
            .latest_values
            .iter()
            .find(|(k, _, _)| k == "crash_rate")
            .and_then(|(_, _, v)| *v);
        table = table.child(
            div()
                .flex()
                .flex_wrap()
                .gap_3()
                .child(label_strong(friendly_run_short(&run.id)))
                .child(label_colored(
                    if run.is_live {
                        "● live".to_string()
                    } else {
                        run.status.clone()
                    },
                    status_color,
                ))
                .child(label(run.iters.to_string()))
                .child(label_muted(charts::fmt_duration(run.wall_secs)))
                .child(label(
                    run.env_steps
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "—".into()),
                ))
                .child(label(
                    run.mean_sps
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "—".into()),
                ))
                .child(label(
                    final_v.map(charts::fmt).unwrap_or_else(|| "—".into()),
                ))
                .child(label(best_v.map(charts::fmt).unwrap_or_else(|| "—".into())))
                .child(label(crash.map(charts::fmt).unwrap_or_else(|| "—".into())))
                .child(label_muted(
                    crate::model::short_backend(Some(&run.backend)).to_string(),
                )),
        );
    }
    table
}

// ── helpers used by root.rs ────────────────────────────────────────────

/// Group tab strip (All + one tab per group).
pub fn group_tabs(
    snap: &crate::state::DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
) -> Div {
    let mut tabs: Vec<(String, String, usize, bool)> = Vec::new();
    let mut index: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for run in &snap.runs {
        let key = run.mission.clone();
        let label = match snap.group_mode {
            GroupMode::Model => run.model_name.clone(),
            GroupMode::Mission => run.mission.clone(),
            GroupMode::Status => run.status.clone(),
        };
        if let Some(&i) = index.get(&key) {
            tabs[i].2 += 1;
            tabs[i].3 |= run.is_live;
        } else {
            index.insert(key.clone(), tabs.len());
            tabs.push((key, label, 1, run.is_live));
        }
    }
    let mut row = div().flex().flex_wrap().items_center().gap_2();
    row = row.child(cmd_selectable(
        "group_all",
        format!("All ({})", snap.runs.len()),
        snap.active_group.is_none(),
        UiCommand::SetActiveGroup(None),
        view,
    ));
    for (key, label, count, live) in tabs {
        let text = if live {
            format!("● {label} ({count})")
        } else {
            format!("{label} ({count})")
        };
        let selected = snap.active_group.as_deref() == Some(key.as_str());
        row = row.child(cmd_selectable(
            &format!("group_{key}"),
            text,
            selected,
            UiCommand::SetActiveGroup(Some(key.clone())),
            view,
        ));
    }
    row
}

// ── tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DashboardSnapshot;

    fn run(id: &str, status: &str, live: bool) -> RunSnapshot {
        RunSnapshot {
            id: id.into(),
            status: status.into(),
            is_live: live,
            ..Default::default()
        }
    }

    fn snap_with(runs: Vec<RunSnapshot>) -> DashboardSnapshot {
        DashboardSnapshot {
            runs,
            ..Default::default()
        }
    }

    #[test]
    fn delta_pct_compares_the_last_window_with_the_one_before() {
        let spark: Vec<f64> = (0..40).map(|i| if i < 20 { 1.0 } else { 2.0 }).collect();
        // recent mean 2 vs prior mean 1 → +100%
        let d = delta_pct(&spark).expect("delta");
        assert!((d - 100.0).abs() < 1e-6, "{d}");
        assert!(delta_pct(&[1.0, 2.0]).is_none(), "too little history");
        assert!(delta_pct(&[]).is_none());
    }

    #[test]
    fn alerts_fire_only_outside_two_sigma_and_sort_worst_first() {
        let mut r = run("20260101_000000_1_ppo_seed1_x", "running", true);
        r.iters = 40;
        r.rolling = Some((10.0, 1.0));
        r.sparklines = vec![
            ("mean_reward_per_step".into(), vec![5.0]),
            ("crash_rate".into(), vec![0.1]),
            ("steps_per_s".into(), vec![100.0]),
            ("entropy".into(), vec![1.0]),
        ];
        r.stale_secs = Some(60);
        let mut snap = snap_with(vec![r]);
        snap.visible
            .insert("20260101_000000_1_ppo_seed1_x".into(), true);
        let alerts = training_alerts(&snap);
        assert_eq!(
            alerts[0].severity, "bad",
            "a stale trainer outranks metric warnings"
        );
        assert!(alerts.iter().any(|a| a.title == "Reward regressing"));
        // reward 5 is far below mean 10 ± 1 → warn
        let warn = alerts
            .iter()
            .find(|a| a.title == "Reward regressing")
            .unwrap();
        assert_eq!(warn.severity, "warn");
    }

    #[test]
    fn no_visible_run_produces_no_alerts() {
        let snap = snap_with(vec![]);
        assert!(training_alerts(&snap).is_empty());
    }

    #[test]
    fn chart_spec_skips_unchecked_and_ungrouped_runs() {
        let mut a = run("a", "completed", false);
        a.series = vec![[0.0, 1.0], [1.0, 2.0]];
        let mut b = run("b", "running", true);
        b.series = vec![[0.0, 3.0], [1.0, 4.0]];
        let mut snap = snap_with(vec![a, b]);
        snap.visible.insert("a".into(), true);
        snap.visible.insert("b".into(), true);
        snap.active_group = Some("a".into());
        let spec = metric_spec(&snap, "mean_reward_per_step", "Reward");
        // 'a' is not in group 'a' (its mission string is empty), so only 'b' shows
        let shown: Vec<&str> = spec.series.iter().map(|s| s.name.as_str()).collect();
        assert!(shown.iter().all(|n| n.contains('b')), "{shown:?}");
    }

    #[test]
    fn key_stats_answer_best_and_points_without_the_drawn_series() {
        let mut a = run("a", "completed", false);
        a.series = vec![[0.0, 1.0], [1.0, 9.0]];
        a.key_stats = vec![(
            "mean_reward_per_step".into(),
            crate::state::KeyStat {
                latest: Some(2.0),
                best: Some(9.0),
                min: Some(1.0),
                max: Some(9.0),
                points: 40,
            },
        )];
        let stat = stat_of(&a, "mean_reward_per_step").expect("the worker ships the stat");
        assert_eq!(
            stat.points, 40,
            "the count covers the full run, not the 2 drawn points"
        );
        assert_eq!(stat.best, Some(9.0));
        assert!(
            stat_of(&a, "policy_loss").is_none(),
            "an absent key has no stat"
        );
    }

    #[test]
    fn smoothing_and_best_so_far_are_applied_to_the_series() {
        let mut a = run("a", "completed", false);
        a.series = vec![[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]];
        let mut snap = snap_with(vec![a]);
        snap.visible.insert("a".into(), true);
        snap.window = 4;
        snap.show_best = true;
        let spec = metric_spec(&snap, "mean_reward_per_step", "Reward");
        assert_eq!(spec.series.len(), 2, "one smoothed line plus best-so-far");
        assert!(spec.series[1].dashed);
        assert!(spec.series[1].name.contains("best"));
    }
}
