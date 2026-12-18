//! System monitor panel, drawn entirely from the worker's sysinfo snapshot.

use gpui::{div, prelude::*, px, App, Div, Point, Window};

use super::charts::{ChartSpec, SeriesSpec};
use super::{
    bar, label, label_muted, label_strong, paint_polyline, paint_rect, paint_text, palette_color,
    BAD, CARD_BORDER, GOOD, PALETTE, TEXT_MUTED, WARN,
};
use crate::state::DashboardSnapshot;

use super::root::RootView;

const HISTORY_LEN: usize = 150;
const SAMPLE_SECS: f64 = 0.2;

/// System Resources tab.
pub fn system_tab(
    snap: &DashboardSnapshot,
    _view: &gpui::WeakEntity<RootView>,
    _root: &RootView,
) -> Div {
    let sys = &snap.system;
    let mut col = div().flex().flex_col().gap_3().w_full();
    col = col
        .child(label_strong("System resources"))
        .child(label_muted(format!(
            "real-time monitoring · {:.0}s history",
            SAMPLE_SECS * HISTORY_LEN as f64
        )));

    // ── CPU ───────────────────────────────────────────────────────────
    col = col.child(label_strong("CPU"));
    let mut cores = div().flex().flex_wrap().gap_2();
    if sys.cpu_per_core.is_empty() {
        cores = cores.child(label_muted("no cpu samples yet"));
    }
    for (i, usage) in sys.cpu_per_core.iter().enumerate() {
        let color = if *usage > 80.0 {
            BAD
        } else if *usage > 50.0 {
            WARN
        } else {
            GOOD
        };
        cores = cores.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .w(px(150.0))
                .child(label_muted(format!("Core {i}")))
                .child(bar(*usage / 100.0, color, 10.0))
                .child(label_muted(format!("{usage:.0}%"))),
        );
    }
    col = col.child(cores).child(
        div().w(px(640.0)).max_w(px(640.0)).child(history_chart(
            &ChartSpec {
                title: "CPU % per core".into(),
                x_label: "elapsed (s)".into(),
                y_label: "%".into(),
                series: (0..sys.cpu_history.len().max(1))
                    .map(|i| SeriesSpec {
                        name: format!("Core {i}"),
                        color_index: i % PALETTE.len(),
                        pts: sys
                            .cpu_history
                            .get(i)
                            .map(|h| {
                                h.iter()
                                    .enumerate()
                                    .map(|(j, v)| [j as f64 * SAMPLE_SECS, f64::from(*v)])
                                    .collect()
                            })
                            .unwrap_or_default(),
                        dashed: false,
                        width: 1.5,
                    })
                    .collect(),
                ..Default::default()
            },
            "CPU % per core",
        )),
    );

    // RAM + swap history
    if sys.mem_history.len() >= 2 {
        let spec = ChartSpec {
            title: "RAM / swap %".into(),
            x_label: "elapsed (s)".into(),
            y_label: "%".into(),
            series: vec![
                SeriesSpec {
                    name: "RAM %".into(),
                    color_index: 0,
                    pts: sys
                        .mem_history
                        .iter()
                        .enumerate()
                        .map(|(i, v)| [i as f64 * SAMPLE_SECS, f64::from(*v)])
                        .collect(),
                    dashed: false,
                    width: 2.0,
                },
                SeriesSpec {
                    name: "Swap %".into(),
                    color_index: 3,
                    pts: sys
                        .swap_history
                        .iter()
                        .enumerate()
                        .map(|(i, v)| [i as f64 * SAMPLE_SECS, f64::from(*v)])
                        .collect(),
                    dashed: true,
                    width: 2.0,
                },
            ],
            ..Default::default()
        };
        col = col.child(
            div()
                .w(px(520.0))
                .max_w(px(520.0))
                .child(history_chart(&spec, "RAM / swap %")),
        );
    }

    // ── Memory ───────────────────────────────────────────────────────
    col = col
        .child(label_strong("Memory"))
        .child(label_muted(format!(
            "used {} MB / {} MB ({:.1}%) · swap {:.1}%",
            sys.mem_used_mb, sys.mem_total_mb, sys.mem_used_pct, sys.swap_used_pct
        )))
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap_3()
                .child(
                    div()
                        .w(px(260.0))
                        .child(bar(sys.mem_used_pct / 100.0, 0x4d_a6_f2, 12.0)),
                )
                .child(
                    div()
                        .w(px(260.0))
                        .child(bar(sys.swap_used_pct / 100.0, WARN, 12.0)),
                ),
        );

    // ── Disk ──────────────────────────────────────────────────────────
    col = col
        .child(label_strong("Disk (runs directory)"))
        .child(label_muted(format!(
            "{:.1} GB / {:.1} GB used ({:.1}%)",
            sys.disk_total_gb - sys.disk_avail_gb,
            sys.disk_total_gb,
            sys.disk_used_pct
        )))
        .child(
            div()
                .w(px(420.0))
                .child(bar(sys.disk_used_pct / 100.0, 0x8c_d9_73, 12.0)),
        );

    if sys.net_rx_history.len() >= 2 {
        let spec = ChartSpec {
            title: "Network KB/s".into(),
            x_label: "elapsed (s)".into(),
            y_label: "KB/s".into(),
            series: vec![
                SeriesSpec {
                    name: "RX KB/s".into(),
                    color_index: 0,
                    pts: sys
                        .net_rx_history
                        .iter()
                        .enumerate()
                        .map(|(i, v)| [i as f64 * SAMPLE_SECS, *v])
                        .collect(),
                    dashed: false,
                    width: 2.0,
                },
                SeriesSpec {
                    name: "TX KB/s".into(),
                    color_index: 7,
                    pts: sys
                        .net_tx_history
                        .iter()
                        .enumerate()
                        .map(|(i, v)| [i as f64 * SAMPLE_SECS, *v])
                        .collect(),
                    dashed: false,
                    width: 2.0,
                },
            ],
            ..Default::default()
        };
        col = col.child(
            div()
                .w(px(520.0))
                .max_w(px(520.0))
                .child(history_chart(&spec, "Network KB/s")),
        );
    }
    if sys.disk_history.len() >= 2 {
        let spec = ChartSpec {
            title: "Disk %".into(),
            x_label: "elapsed (s)".into(),
            y_label: "%".into(),
            series: vec![SeriesSpec {
                name: "Disk %".into(),
                color_index: 3,
                pts: sys
                    .disk_history
                    .iter()
                    .enumerate()
                    .map(|(i, v)| [i as f64 * SAMPLE_SECS, f64::from(*v)])
                    .collect(),
                dashed: false,
                width: 2.0,
            }],
            ..Default::default()
        };
        col = col.child(
            div()
                .w(px(520.0))
                .max_w(px(520.0))
                .child(history_chart(&spec, "Disk %")),
        );
    }

    // ── Network ───────────────────────────────────────────────────────
    col = col
        .child(label_strong("Network"))
        .child(label_muted(format!(
            "↓ {:.1} KB/s  ↑ {:.1} KB/s",
            sys.net_rx_kbps, sys.net_tx_kbps
        )));

    // ── Processes ─────────────────────────────────────────────────────
    col = col.child(label_strong("Tracked processes (rl_agent / rl_dash)"));
    if sys.processes.is_empty() {
        col = col.child(label_muted("No rl_agent or rl_dash processes found"));
    } else {
        let mut rows = div().flex().flex_col().gap_1();
        rows = rows.child(
            div()
                .flex()
                .gap_4()
                .child(label_muted("pid"))
                .child(label_muted("name"))
                .child(label_muted("cpu %"))
                .child(label_muted("rss MB")),
        );
        for proc in &sys.processes {
            rows = rows.child(
                div()
                    .flex()
                    .gap_4()
                    .child(label(proc.pid.to_string()))
                    .child(label(proc.name.clone()))
                    .child(label(format!("{:.1}", proc.cpu_percent)))
                    .child(label(format!("{:.1}", proc.memory_mb))),
            );
        }
        col = col.child(rows);
    }
    col
}

/// A small history chart drawn with the low-level paint API.
fn history_chart(spec: &ChartSpec, label: &str) -> Div {
    if spec.series.iter().all(|s| s.pts.len() < 2) {
        return div();
    }
    let mut spec = spec.clone();
    spec.title = label.to_string();
    div()
        .w_full()
        .h(px(150.0))
        .rounded_sm()
        .bg(gpui::rgb(0x0c_12_18))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .child(gpui::canvas(|_, _, _| {}, {
            let spec = spec.clone();
            move |bounds: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, cx: &mut App| {
                draw_history(&spec, bounds, window, cx);
            }
        }))
}

fn draw_history(
    spec: &ChartSpec,
    bounds: gpui::Bounds<gpui::Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let plot = gpui::Bounds {
        origin: bounds.origin + Point::new(px(34.0), px(6.0)),
        size: gpui::size(
            px((f32::from(bounds.size.width) - 42.0).max(10.0)),
            px((f32::from(bounds.size.height) - 20.0).max(10.0)),
        ),
    };
    let w = f32::from(plot.size.width);
    let h = f32::from(plot.size.height);
    let x_max = spec
        .series
        .iter()
        .flat_map(|s| s.pts.iter().map(|p| p[0]))
        .fold(0.0f64, f64::max)
        .max(1.0);
    let y_max = spec
        .series
        .iter()
        .flat_map(|s| s.pts.iter().map(|p| p[1]))
        .fold(0.0f64, f64::max)
        .max(1.0);
    for t in [0.0, y_max * 0.5, y_max] {
        let y = plot.origin.y + px(h - (t / y_max) as f32 * h);
        paint_rect(
            window,
            gpui::Bounds {
                origin: Point::new(plot.origin.x, y),
                size: gpui::size(px(w), px(1.0)),
            },
            gpui::rgb(0x16_1d_27).into(),
            0.0,
        );
        paint_text(
            window,
            cx,
            Point::new(px(f32::from(bounds.origin.x) + 2.0), y - px(4.0)),
            format!("{t:.0}"),
            9.0,
            gpui::rgb(TEXT_MUTED).into(),
        );
    }
    for s in &spec.series {
        let pts: Vec<Point<gpui::Pixels>> = s
            .pts
            .iter()
            .map(|p| {
                plot.origin
                    + Point::new(
                        px((p[0] / x_max) as f32 * w),
                        px(h - (p[1] / y_max) as f32 * h),
                    )
            })
            .collect();
        paint_polyline(window, &pts, palette_color(s.color_index), s.width);
    }
    paint_text(
        window,
        cx,
        Point::new(plot.origin.x, plot.origin.y + px(h + 3.0)),
        format!("0 … {x_max:.0} s"),
        9.0,
        gpui::rgb(TEXT_MUTED).into(),
    );
}
