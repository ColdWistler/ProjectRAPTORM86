//! Metric chart rendering: line charts with crosshair, legend, markers, bands.
//!
//! All scale/hit-test math is pure and unit-tested; the drawing uses GPUI's
//! canvas element and the low-level paint API. Data comes from the snapshot,
//! so this module never touches the filesystem.

use gpui::{canvas, div, prelude::*, px, App, Bounds, Hsla, Pixels, Point, Window};

use super::{
    paint_polygon, paint_polyline, paint_rect, paint_text, palette_color, CARD_BORDER, CKPT_MARKER,
    EVAL_MARKER, TEXT, TEXT_MUTED,
};

/// One overlay series.
#[derive(Clone, Debug)]
pub struct SeriesSpec {
    pub name: String,
    pub color_index: usize,
    pub pts: Vec<[f64; 2]>,
    pub dashed: bool,
    pub width: f32,
}

/// Seed mean±std band for a config group.
#[derive(Clone, Debug)]
pub struct BandSpec {
    pub name: String,
    pub color_index: usize,
    pub mean: Vec<[f64; 2]>,
    pub lower: Vec<[f64; 2]>,
    pub upper: Vec<[f64; 2]>,
}

/// Series a chart legends before the legend stops being readable and turns
/// into a tall column of run names (one row per series).
pub const MAX_LEGEND_ITEMS: usize = 5;

/// Series named on the crosshair line; the rest are counted, not listed.
pub const MAX_CROSSHAIR_SERIES: usize = 4;

/// Everything a metric chart draws.
#[derive(Clone, Debug, Default)]
pub struct ChartSpec {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<SeriesSpec>,
    pub bands: Vec<BandSpec>,
    pub eval_dots: Vec<(usize, Vec<[f64; 2]>)>,
    pub eval_guides: Vec<f64>,
    pub ckpt_guides: Vec<f64>,
    pub log_y: bool,
    pub empty_note: String,
    /// `false` for the command-center's compact cards: a legend there is a
    /// column of run names, and the Latest values card carries the mapping.
    pub legend: bool,
    /// Axis ranges computed once per spec clone, so per-frame painting does not
    /// walk every series point again on every scroll frame.
    pub frame_cache: Option<ChartFrame>,
}

impl ChartSpec {
    /// Y bounds over every drawn point, with headroom so a flat line is not
    /// pinned to the edge. `None` when there is nothing to draw.
    pub fn y_bounds(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut push = |v: f64| {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        };
        for s in &self.series {
            for p in &s.pts {
                push(p[1]);
            }
        }
        for b in &self.bands {
            for p in b.mean.iter().chain(&b.lower).chain(&b.upper) {
                push(p[1]);
            }
        }
        for (_, dots) in &self.eval_dots {
            for p in dots {
                push(p[1]);
            }
        }
        if lo.is_finite() && hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        }
    }

    pub fn x_bounds(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut push = |v: f64| {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        };
        for s in &self.series {
            for p in &s.pts {
                push(p[0]);
            }
        }
        for b in &self.bands {
            for p in &b.mean {
                push(p[0]);
            }
        }
        if lo.is_finite() && hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        }
    }

    fn visible_series(&self) -> impl Iterator<Item = &SeriesSpec> {
        self.series.iter().filter(|s| s.pts.len() >= 2)
    }
}

/// Axis ranges plus the pixel mapping for one chart instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChartFrame {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl ChartFrame {
    pub fn new(x: (f64, f64), y: (f64, f64)) -> Self {
        let mut f = Self {
            x_min: x.0,
            x_max: x.1,
            y_min: y.0,
            y_max: y.1,
        };
        f.normalize();
        f
    }

    /// Guard against empty, zero-width and non-finite ranges (log scale,
    /// single-point series, NaN telemetry).
    fn normalize(&mut self) {
        if !self.x_min.is_finite() || !self.x_max.is_finite() {
            self.x_min = 0.0;
            self.x_max = 1.0;
        }
        if (self.x_max - self.x_min).abs() < 1e-12 {
            let mid = (self.x_min + self.x_max) * 0.5;
            let pad = mid.abs().max(1.0) * 0.05;
            self.x_min = mid - pad;
            self.x_max = mid + pad;
        }
        if !self.y_min.is_finite() || !self.y_max.is_finite() {
            self.y_min = 0.0;
            self.y_max = 1.0;
        }
        if (self.y_max - self.y_min).abs() < 1e-12 {
            let mid = (self.y_min + self.y_max) * 0.5;
            let pad = mid.abs().max(1e-9) * 0.1;
            self.y_min = mid - pad;
            self.y_max = mid + pad;
        }
    }

    /// Map a data x to a fraction (0..1) of the plot width.
    pub fn x_frac(&self, x: f64) -> f32 {
        ((x - self.x_min) / (self.x_max - self.x_min)) as f32
    }

    /// Map a data y to a fraction (0..1) measured from the *top* of the plot.
    pub fn y_frac_top(&self, y: f64) -> f32 {
        1.0 - ((y - self.y_min) / (self.y_max - self.y_min)) as f32
    }

    pub fn map_y(&self, y: f64, height: f32) -> f32 {
        self.y_frac_top(y) * height
    }

    pub fn map_x(&self, x: f64, width: f32) -> f32 {
        self.x_frac(x) * width
    }

    /// Inverse of [`Self::map_x`].
    pub fn unmap_x(&self, px: f32, width: f32) -> f64 {
        if width <= 0.0 {
            return self.x_min;
        }
        self.x_min + (px / width).clamp(0.0, 1.0) as f64 * (self.x_max - self.x_min)
    }

    /// Inverse of [`Self::map_y`]: the data value at a pixel offset from the
    /// top of the plot, used by the crosshair's `y` read-out.
    pub fn unmap_y(&self, py: f32, height: f32) -> f64 {
        if height <= 0.0 {
            return self.y_min;
        }
        self.y_min + (1.0 - (py / height).clamp(0.0, 1.0)) as f64 * (self.y_max - self.y_min)
    }

    /// ~5 "nice" tick values spanning the range.
    pub fn ticks(&self) -> Vec<f64> {
        nice_ticks(self.y_min, self.y_max, 5)
    }

    pub fn x_ticks(&self) -> Vec<f64> {
        nice_ticks(self.x_min, self.x_max, 5)
    }
}

/// Round ticks like a plotting library: 1/2/5 × 10^n steps.
pub fn nice_ticks(min: f64, max: f64, count: usize) -> Vec<f64> {
    if !min.is_finite() || !max.is_finite() || max <= min || count == 0 {
        return vec![min];
    }
    let raw = (max - min) / count.max(1) as f64;
    let mag = 10f64.powf(raw.abs().log10().floor());
    let norm = raw / mag;
    let step = mag
        * if norm < 1.5 {
            1.0
        } else if norm < 3.0 {
            2.0
        } else if norm < 7.0 {
            5.0
        } else {
            10.0
        };
    let mut out = Vec::new();
    let mut t = (min / step).ceil() * step;
    while t <= max + step * 1e-9 {
        out.push(t);
        t += step;
    }
    if out.is_empty() {
        out.push(min);
    }
    out
}

/// Index of the sample nearest to `x` on the given series.
pub fn hover_index(series: &[[f64; 2]], x: f64) -> Option<usize> {
    series
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a[0] - x)
                .abs()
                .partial_cmp(&(b[0] - x).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
}

/// Compact number formatting shared by every panel.
pub fn fmt(v: f64) -> String {
    if !v.is_finite() {
        return "—".into();
    }
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    if a >= 1e6 {
        format!("{:.2}M", v / 1e6)
    } else if a >= 1e3 {
        format!("{:.2}k", v / 1e3)
    } else if a >= 1.0 {
        format!("{v:.3}")
    } else if a >= 1e-3 {
        format!("{v:.4}")
    } else {
        format!("{v:.2e}")
    }
}

/// `mm:ss` / `h:mm:ss` duration for the run tables.
pub fn fmt_duration(secs: Option<f64>) -> String {
    let Some(s) = secs.filter(|s| s.is_finite() && *s >= 0.0) else {
        return "—".into();
    };
    let total = s as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let sec = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{sec:02}")
    } else {
        format!("{m}:{sec:02}")
    }
}

// ── the drawn chart ─────────────────────────────────────────────────────

const MARGIN_LEFT: f32 = 52.0;
const MARGIN_RIGHT: f32 = 8.0;
const MARGIN_TOP: f32 = 8.0;
const MARGIN_BOTTOM: f32 = 20.0;

/// Most points a chart path carries after decimation. A plot is a few hundred
/// pixels wide, so this keeps every visible segment without paying for the
/// worker's full 1.5 k-point series on every frame.
const MAX_DRAW_POINTS: usize = 900;

/// Draw a metric chart.
///
/// `hover_pos` is the last mouse position in window space, already filtered to
/// this chart by the caller. The crosshair is drawn when it is inside the plot
/// area; the value readout rides on the plot. Hovering the details line shows
/// `note` (the run's manifest).
// Eight distinct inputs: the metric identity, its spec, geometry, the hover
// target, the view handle and the manifest line each stand on their own.
#[allow(clippy::too_many_arguments)]
pub fn metric_chart(
    key: &str,
    spec: &ChartSpec,
    height: f32,
    hover_chart: Option<&str>,
    hover_pos: Option<Point<Pixels>>,
    view: &gpui::WeakEntity<super::RootView>,
    details: String,
    note: Option<&str>,
) -> super::StatefulDiv {
    let mut spec = spec.clone();
    if spec.frame_cache.is_none() {
        // Bounds over the full series are cached once per render; painting then
        // never re-walks the data on every scroll frame.
        spec.frame_cache = Some(ChartFrame::new(
            spec.x_bounds().unwrap_or((0.0, 1.0)),
            spec.y_bounds().unwrap_or((0.0, 1.0)),
        ));
        // Decimate the draw copies once per render too: the path builders below
        // then stay small enough for a 60 fps scroll frame.
        for s in &mut spec.series {
            s.pts = decimate(&s.pts, MAX_DRAW_POINTS).into_owned();
        }
        for b in &mut spec.bands {
            b.mean = decimate(&b.mean, MAX_DRAW_POINTS).into_owned();
            b.lower = decimate(&b.lower, MAX_DRAW_POINTS).into_owned();
            b.upper = decimate(&b.upper, MAX_DRAW_POINTS).into_owned();
        }
    }
    let id = key.to_string();
    let hover_pos = hover_pos.filter(|_| hover_chart == Some(id.as_str()));

    div()
        .id(gpui::SharedString::from(format!("chart:{key}")))
        .flex()
        .flex_col()
        .gap_1()
        .w_full()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(gpui::rgb(TEXT))
                        .text_ellipsis()
                        .child(spec.title.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(gpui::rgb(TEXT_MUTED))
                        .whitespace_nowrap()
                        .child(format!("x: {}", spec.x_label)),
                ),
        )
        .child(
            div()
                .id(gpui::SharedString::from(format!("plot:{key}")))
                .w_full()
                .h(px(height))
                .rounded_sm()
                .bg(gpui::rgb(0x0c_12_18))
                .border_1()
                .border_color(gpui::rgb(CARD_BORDER))
                .on_mouse_move({
                    let id = id.clone();
                    let view = view.clone();
                    move |event: &gpui::MouseMoveEvent, _, cx| {
                        view.update(cx, |v, cx| {
                            let pos = event.position;
                            let changed_chart = v.hover_chart.as_deref() != Some(id.as_str());
                            let moved_enough = v.hover_pos.is_none_or(|p| {
                                (f32::from(p.x) - f32::from(pos.x)).abs() >= 2.0
                                    || (f32::from(p.y) - f32::from(pos.y)).abs() >= 2.0
                            });
                            if changed_chart || moved_enough {
                                v.hover_chart = Some(id.clone());
                                v.hover_pos = Some(pos);
                                cx.notify();
                            }
                        })
                        .ok();
                    }
                })
                // Leaving the plot clears the crosshair: without this the last
                // position's crosshair and values stay painted forever.
                .on_hover({
                    let id = id.clone();
                    let view = view.clone();
                    move |hovered: &bool, _, cx| {
                        if *hovered {
                            return;
                        }
                        view.update(cx, |v, cx| {
                            if v.hover_chart.as_deref() == Some(id.as_str()) {
                                v.hover_chart = None;
                                v.hover_pos = None;
                                cx.notify();
                            }
                        })
                        .ok();
                    }
                })
                // Draw in the *paint* callback, not prepaint: GPUI prepaints the
                // whole tree before painting any of it, so primitives added in
                // prepaint sink beneath the plot's opaque background and vanish.
                .child(
                    canvas(|_, _, _| {}, {
                        let spec = spec.clone();
                        move |bounds: Bounds<Pixels>, _, window: &mut Window, cx: &mut App| {
                            draw_chart(&spec, bounds, hover_pos, window, cx)
                        }
                    })
                    .w_full()
                    .h_full(),
                ),
        )
        .child(
            div()
                .id(gpui::SharedString::from(format!("details:{key}")))
                .text_xs()
                .text_color(gpui::rgb(TEXT_MUTED))
                .text_ellipsis()
                .on_hover({
                    // Hovering the details line shows the run's manifest, so
                    // nothing under the chart has to grow.
                    let view = view.clone();
                    let note = note.map(|n| n.to_string());
                    move |hovered: &bool, _, cx| {
                        let Some(note) = note.clone() else { return };
                        view.update(cx, |v, cx| {
                            v.chart_note = if *hovered { Some(note.clone()) } else { None };
                            cx.notify();
                        })
                        .ok();
                    }
                })
                .child(details),
        )
}

fn decimate(pts: &[[f64; 2]], max_points: usize) -> std::borrow::Cow<'_, [[f64; 2]]> {
    if pts.len() <= max_points || max_points < 3 {
        return std::borrow::Cow::Borrowed(pts);
    }
    let step = (pts.len() as f64 / (max_points - 1) as f64).ceil() as usize;
    let mut out = Vec::with_capacity(max_points + 1);
    let mut i = 0usize;
    while i < pts.len() {
        out.push(pts[i]);
        i += step.max(1);
    }
    if let Some(last) = pts.last().copied() {
        if out.last().copied() != Some(last) {
            out.push(last);
        }
    }
    std::borrow::Cow::Owned(out)
}

/// The paint half of a chart: grid, guides, bands, series, dots, crosshair.
fn draw_chart(
    spec: &ChartSpec,
    bounds: Bounds<Pixels>,
    hover: Option<Point<Pixels>>,
    window: &mut Window,
    cx: &mut App,
) {
    let plot = Bounds {
        origin: bounds.origin + Point::new(px(MARGIN_LEFT), px(MARGIN_TOP)),
        size: gpui::size(
            px((f32::from(bounds.size.width) - MARGIN_LEFT - MARGIN_RIGHT).max(10.0)),
            px((f32::from(bounds.size.height) - MARGIN_TOP - MARGIN_BOTTOM).max(10.0)),
        ),
    };
    let w = f32::from(plot.size.width);
    let h = f32::from(plot.size.height);
    let frame = spec
        .frame_cache
        .unwrap_or_else(|| ChartFrame::new((0.0, 1.0), (0.0, 1.0)));

    // Legend: one row per series, dropped once it stops being readable.
    if spec.legend && spec.series.len() + spec.bands.len() <= MAX_LEGEND_ITEMS {
        let mut y = px(4.0);
        for (i, s) in spec.series.iter().enumerate() {
            if s.pts.len() < 2 {
                continue;
            }
            paint_rect(
                window,
                Bounds {
                    origin: Point::new(
                        plot.origin.x + px(w) - px(96.0),
                        plot.origin.y + y + px(3.0),
                    ),
                    size: gpui::size(px(8.0), px(3.0)),
                },
                palette_color(s.color_index),
                1.0,
            );
            paint_text(
                window,
                cx,
                Point::new(plot.origin.x + px(w) - px(84.0), plot.origin.y + y),
                s.name.clone(),
                10.0,
                palette_color(s.color_index),
            );
            y += px(12.0);
            let _ = i;
        }
        for b in &spec.bands {
            paint_rect(
                window,
                Bounds {
                    origin: Point::new(
                        plot.origin.x + px(w) - px(96.0),
                        plot.origin.y + y + px(3.0),
                    ),
                    size: gpui::size(px(8.0), px(3.0)),
                },
                palette_color(b.color_index),
                1.0,
            );
            paint_text(
                window,
                cx,
                Point::new(plot.origin.x + px(w) - px(84.0), plot.origin.y + y),
                b.name.clone(),
                10.0,
                palette_color(b.color_index),
            );
            y += px(12.0);
        }
    }

    // y axis title
    paint_text(
        window,
        cx,
        Point::new(
            px(f32::from(bounds.origin.x) + 4.0),
            px(f32::from(bounds.origin.y) + 4.0),
        ),
        spec.y_label.clone(),
        9.0,
        gpui::rgb(TEXT_MUTED).into(),
    );

    // background + grid
    for t in frame.ticks() {
        let y = plot.origin.y + px(frame.map_y(t, h));
        let line = Bounds {
            origin: Point::new(plot.origin.x, y),
            size: gpui::size(px(w), px(1.0)),
        };
        paint_rect(window, line, gpui::rgb(0x16_1d_27).into(), 0.0);
        paint_text(
            window,
            cx,
            Point::new(px(f32::from(bounds.origin.x) + 4.0), y - px(4.0)),
            fmt_tick(t, spec.log_y),
            10.0,
            gpui::rgb(TEXT_MUTED).into(),
        );
    }
    for t in frame.x_ticks() {
        let x = plot.origin.x + px(frame.map_x(t, w));
        let line = Bounds {
            origin: Point::new(x, plot.origin.y),
            size: gpui::size(px(1.0), px(h)),
        };
        paint_rect(window, line, gpui::rgb(0x16_1d_27).into(), 0.0);
        paint_text(
            window,
            cx,
            Point::new(x - px(10.0), plot.origin.y + px(h + 3.0)),
            fmt_tick(t, false),
            10.0,
            gpui::rgb(TEXT_MUTED).into(),
        );
    }

    // vertical guides: evals then checkpoints (data on top)
    for (xs, color) in [
        (spec.eval_guides.as_slice(), EVAL_MARKER),
        (spec.ckpt_guides.as_slice(), CKPT_MARKER),
    ] {
        for x in xs {
            let px_x = plot.origin.x + px(frame.map_x(*x, w));
            if px_x < plot.origin.x || px_x > plot.origin.x + px(w) {
                continue;
            }
            paint_rect(
                window,
                Bounds {
                    origin: Point::new(px_x, plot.origin.y),
                    size: gpui::size(px(1.0), px(h)),
                },
                gpui::rgb(color).into(),
                0.0,
            );
        }
    }

    // Safety net: specs built elsewhere may still carry long series.
    let draw_budget = ((w as usize) * 2).clamp(200, MAX_DRAW_POINTS);

    // seed mean±std bands
    for band in &spec.bands {
        if band.lower.len() < 2 {
            continue;
        }
        let upper_src = decimate(&band.upper, draw_budget);
        let lower_src = decimate(&band.lower, draw_budget);
        let mut upper: Vec<Point<Pixels>> = upper_src
            .iter()
            .map(|p| plot.origin + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h))))
            .collect();
        let mut lower: Vec<Point<Pixels>> = lower_src
            .iter()
            .rev()
            .map(|p| plot.origin + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h))))
            .collect();
        upper.append(&mut lower);
        let mut color = palette_color(band.color_index);
        color.a = 0.22;
        paint_polygon(window, &upper, color);

        let mean_src = decimate(&band.mean, draw_budget);
        let mean: Vec<Point<Pixels>> = mean_src
            .iter()
            .map(|p| plot.origin + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h))))
            .collect();
        paint_polyline(window, &mean, palette_color(band.color_index), 2.0);
    }

    // series lines
    for s in spec.visible_series() {
        let src = decimate(&s.pts, draw_budget);
        let pts: Vec<Point<Pixels>> = src
            .iter()
            .map(|p| plot.origin + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h))))
            .collect();
        let color = palette_color(s.color_index);
        if s.dashed {
            paint_dashed(window, &pts, color, s.width);
        } else {
            paint_polyline(window, &pts, color, s.width);
        }
    }

    // eval dots
    for (color_index, dots) in &spec.eval_dots {
        if dots.is_empty() {
            continue;
        }
        let color = palette_color(*color_index);
        for p in dots {
            let c = plot.origin + Point::new(px(frame.map_x(p[0], w)), px(frame.map_y(p[1], h)));
            paint_rect(
                window,
                Bounds {
                    origin: Point::new(c.x - px(3.0), c.y - px(3.0)),
                    size: gpui::size(px(6.0), px(6.0)),
                },
                color,
                3.0,
            );
        }
    }

    // crosshair + readout
    if let Some(hover) = hover {
        let local = Point::new(hover.x - plot.origin.x, hover.y - plot.origin.y);
        if local.x >= px(0.0) && local.x <= px(w) && local.y >= px(0.0) && local.y <= px(h) {
            let cx_x = local.x.clamp(px(0.0), px(w));
            paint_rect(
                window,
                Bounds {
                    origin: Point::new(plot.origin.x + cx_x, plot.origin.y),
                    size: gpui::size(px(1.0), px(h)),
                },
                gpui::rgb(0x8a_a9c0).into(),
                0.0,
            );
            let data_x = frame.unmap_x(f32::from(cx_x), w);
            let data_y = frame.unmap_y(f32::from(local.y.clamp(px(0.0), px(h))), h);
            let mut lines: Vec<(Hsla, String)> = vec![(
                gpui::rgb(0x8a_a9c0).into(),
                format!("x {} y {}", fmt(data_x), fmt(data_y)),
            )];
            for b in &spec.bands {
                if let Some(i) = hover_index(&b.mean, data_x) {
                    lines.push((
                        palette_color(b.color_index),
                        format!("{} · {}", b.name, fmt(b.mean[i][1])),
                    ));
                }
            }
            for s in spec.visible_series() {
                if let Some(i) = hover_index(&s.pts, data_x) {
                    lines.push((
                        palette_color(s.color_index),
                        format!("{} · {}", s.name, fmt(s.pts[i][1])),
                    ));
                }
            }
            let more = lines.len().saturating_sub(MAX_CROSSHAIR_SERIES + 1);
            let mut y_base = local.y - px(14.0);
            for (color, text) in lines.iter().take(MAX_CROSSHAIR_SERIES + 1) {
                paint_text(
                    window,
                    cx,
                    Point::new(plot.origin.x + px(4.0), y_base),
                    text.clone(),
                    10.0,
                    *color,
                );
                y_base -= px(12.0);
            }
            if more > 0 {
                paint_text(
                    window,
                    cx,
                    Point::new(plot.origin.x + px(4.0), y_base),
                    format!("+{more} more"),
                    10.0,
                    gpui::rgb(0x8a_a9c0).into(),
                );
            }
        }
    }
}

fn fmt_tick(v: f64, log_y: bool) -> String {
    if log_y {
        format!("1e{}", v.round() as i64)
    } else if v.abs() >= 10_000.0 {
        format!("{:.1}k", v / 1000.0)
    } else {
        format!("{v:.2}")
    }
}

fn paint_dashed(window: &mut Window, pts: &[Point<Pixels>], color: Hsla, width: f32) {
    let dash = 4.0f32;
    let mut on = true;
    for pair in pts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (ax, ay) = (f32::from(a.x), f32::from(a.y));
        let (bx, by) = (f32::from(b.x), f32::from(b.y));
        let len = (bx - ax).hypot(by - ay).max(0.001);
        let steps = (len / dash).ceil().max(1.0) as usize;
        for i in 0..steps {
            if !on {
                on = true;
                continue;
            }
            let t0 = i as f32 / steps as f32;
            let t1 = (i + 1) as f32 / steps as f32;
            let p0 = Point::new(px(ax + (bx - ax) * t0), px(ay + (by - ay) * t0));
            let p1 = Point::new(px(ax + (bx - ax) * t1), px(ay + (by - ay) * t1));
            paint_polyline(window, &[p0, p1], color, width);
            on = false;
        }
    }
}

// ── tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: GPUI prepaints the whole tree before painting any of it.
    /// Drawing from a canvas's prepaint closure puts primitives underneath the
    /// parent's opaque background, so the frames render but the lines vanish.
    /// Every custom canvas must draw from its paint closure instead.
    #[test]
    fn canvas_drawing_is_never_left_in_prepaint() {
        // Built from fragments so the forbidden literals do not appear in this
        // file (which is itself one of the scanned sources).
        let noops = [
            ["|_, _, ", "_window: &mut Window, _cx: &mut App| {}"].concat(),
            ["|_, _, ", "window: &mut Window, _cx: &mut App| {"].concat(),
        ];
        let sources = [
            include_str!("charts.rs"),
            include_str!("cards.rs"),
            include_str!("explain.rs"),
            include_str!("flight.rs"),
            include_str!("system.rs"),
        ];
        for src in sources {
            for noop in &noops {
                assert!(
                    !src.contains(noop),
                    "a canvas left its drawing in prepaint (paint closure is a noop)"
                );
            }
        }
    }

    #[test]
    fn chart_scale_maps_y_range() {
        let frame = ChartFrame::new((0.0, 10.0), (0.0, 100.0));
        assert_eq!(frame.map_y(0.0, 100.0), 100.0);
        assert_eq!(frame.map_y(100.0, 100.0), 0.0);
        assert_eq!(frame.map_y(50.0, 100.0), 50.0);
        // x maps across the full width
        assert_eq!(frame.map_x(0.0, 200.0), 0.0);
        assert_eq!(frame.map_x(10.0, 200.0), 200.0);
        assert_eq!(frame.unmap_x(100.0, 200.0), 5.0);
    }

    #[test]
    fn chart_frame_survives_empty_and_nan_ranges() {
        let frame = ChartFrame::new((f64::NAN, f64::NAN), (f64::NAN, f64::NAN));
        assert!(frame.y_min.is_finite() && frame.y_max.is_finite());
        assert!(frame.y_max > frame.y_min);
        let flat = ChartFrame::new((1.0, 1.0), (5.0, 5.0));
        assert!(
            flat.y_max > flat.y_min,
            "a flat series keeps a usable range"
        );
        assert!(flat.map_y(5.0, 100.0) >= 0.0 && flat.map_y(5.0, 100.0) <= 100.0);
    }

    #[test]
    fn hover_index_picks_nearest_point() {
        let series = [[0.0, 1.0], [1.0, 2.0], [5.0, 3.0], [9.0, 4.0]];
        assert_eq!(hover_index(&series, 0.2), Some(0));
        assert_eq!(hover_index(&series, 1.1), Some(1));
        assert_eq!(hover_index(&series, 4.9), Some(2));
        assert_eq!(hover_index(&series, 100.0), Some(3));
        assert_eq!(hover_index(&[], 1.0), None);
    }

    #[test]
    fn unmap_y_inverts_map_y_for_the_crosshair_readout() {
        let frame = ChartFrame::new((0.0, 10.0), (0.0, 100.0));
        assert_eq!(frame.unmap_y(0.0, 100.0), 100.0);
        assert_eq!(frame.unmap_y(100.0, 100.0), 0.0);
        assert_eq!(frame.unmap_y(50.0, 100.0), 50.0);
        // A zero-height plot cannot divide by zero.
        assert_eq!(frame.unmap_y(0.0, 0.0), 0.0);
    }

    #[test]
    fn nice_ticks_stay_inside_the_range() {
        let ticks = nice_ticks(0.0, 10.0, 5);
        assert!(ticks.len() >= 2);
        assert!(ticks.iter().all(|t| *t >= 0.0 && *t <= 10.0 + 1e-9));
        assert_eq!(nice_ticks(0.0, 0.0, 5), vec![0.0]);
    }

    #[test]
    fn empty_spec_has_no_bounds() {
        let spec = ChartSpec::default();
        assert!(spec.y_bounds().is_none());
        assert!(spec.x_bounds().is_none());
    }
}
