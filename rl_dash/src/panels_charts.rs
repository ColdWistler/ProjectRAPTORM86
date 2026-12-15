use std::collections::BTreeMap;

use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Points, Polygon, VLine};

use crate::app::DashApp;
use crate::model::*;
use crate::{
    best_so_far, fmt, fmt_duration, friendly_run_short, log10_pts, lower_is_better, smooth,
    value_color, CKPT_MARKER, EVAL_MARKER, PALETTE,
};

/// Series a chart may legend before the legend stops being readable and turns
/// into a tall column of run names (one row per series).
pub(crate) const MAX_LEGEND_ITEMS: usize = 5;

/// Height of a card's compact title line (pixels), reserved in every layout.
const CARD_TITLE_H: f32 = 16.0;
/// Font size for those titles — small enough to yield the space to the chart.
const CARD_TITLE_FONT: f32 = 13.0;
/// Chrome a chart card reserves around its plot: the title line above it and
/// the details line below it. Deliberately tight — the plot is what the card is
/// for.
const CHART_CHROME_H: f32 = 46.0;
/// Height of the one-line details strip under every chart.
const CHART_DETAILS_H: f32 = 18.0;
/// Series named on the crosshair line; the rest are counted, not listed.
const MAX_CROSSHAIR_SERIES: usize = 4;

/// Shared dashboard-card surface: one fill and one border for every card, so
/// the whole command-center reads as one grid.
const CARD_FILL: egui::Color32 = egui::Color32::from_rgb(24, 31, 44);
pub(crate) const CARD_BORDER: egui::Color32 = egui::Color32::from_rgb(55, 72, 96);


/// Which panel a command-center card holds. Cards are chosen by an enum
/// rather than closures so one `&mut self` borrow can draw a whole row.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DashCard {
    RewardTrend,
    PolicyTrend,
    /// `(metric key, label)` — the fourth chart, eval or crash-rate fallback.
    Trend((&'static str, &'static str)),
    Health,
    /// Metric snapshot on its own.
    Snapshot,
    RewardBars,
    LatestValues,
    Leaderboard,
    /// Executive summary: five headline KPIs with deltas and drilldowns.
    Headline,
    /// Self-relative (2σ) alert feed.
    Alerts,
}

/// One line of the alert feed. Severity orders worst-first when sorted.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum AlertSeverity {
    Ok,
    Warn,
    Bad,
}

#[derive(Debug, Clone)]
pub(crate) struct Alert {
    pub(crate) severity: AlertSeverity,
    pub(crate) title: String,
    pub(crate) detail: String,
}

/// A metric judged against its own rolling mean, and which direction is bad.
struct AlertRule {
    key: &'static str,
    title: &'static str,
    lower_better: bool,
}

/// Metrics worth alerting on, in the order they are checked.
///
/// The rules are the domain knowledge: reward regressing, crashes rising,
/// throughput collapsing, and entropy collapsing toward zero (premature
/// convergence) are the four failures that actually stop a training run.
const ALERT_RULES: &[AlertRule] = &[
    AlertRule { key: "mean_reward_per_step", title: "Reward regressing", lower_better: false },
    AlertRule { key: "crash_rate", title: "Safety", lower_better: true },
    AlertRule { key: "steps_per_s", title: "Throughput collapsing", lower_better: false },
    AlertRule { key: "entropy", title: "Premature convergence", lower_better: false },
];

/// Iterations needed before a rolling baseline means anything.
const MIN_ALERT_ITERATIONS: usize = 10;

impl DashCard {
    /// Chart cards size their own plot; every other card scrolls inside the
    /// fixed card height so it can never stretch the row.
    fn is_chart(self) -> bool {
        matches!(
            self,
            DashCard::RewardTrend | DashCard::PolicyTrend | DashCard::Trend(_)
        )
    }

    fn scroll_id(self) -> u8 {
        match self {
            DashCard::RewardTrend => 0,
            DashCard::PolicyTrend => 1,
            DashCard::Trend(_) => 2,
            DashCard::Health => 3,
            DashCard::Snapshot => 4,
            DashCard::RewardBars => 5,
            DashCard::LatestValues => 6,
            DashCard::Leaderboard => 7,
            DashCard::Headline => 8,
            DashCard::Alerts => 9,
        }
    }
}

impl DashApp {
    pub(crate) fn plot_panel(&mut self, ui: &mut egui::Ui) {
        let key = self.metric_key().to_string();
        let label = self.metric_label().to_string();
        self.metric_chart_panel(ui, &key, &label, 320.0, self.show_summary, false);
    }

    /// Reusable metric chart used by both Detail chart and Main command center.
    /// Draw a metric chart.
    ///
    /// `compact` is the command-center mode: no legend and no title-line note,
    /// because a card's plot is the content and the run-to-colour mapping lives
    /// in the Latest values card. The Detailed Analysis chart keeps both.
    pub(crate) fn metric_chart_panel(
        &mut self,
        ui: &mut egui::Ui,
        key: &str,
        label: &str,
        height: f32,
        show_summary: bool,
        compact: bool,
    ) {
        let window = self.window;
        let mode = self.x_mode;
        let log_y = self.log_y;
        let lower_better = lower_is_better(key);

        // Pre-built plot items so the seed-band grouping / log / best-so-far
        // transforms live next to each other instead of inline in the show fn.
        #[derive(Clone)]
        struct SeriesItem {
            name: String,
            color: egui::Color32,
            pts: Vec<[f64; 2]>,
            dashed: bool,
            width: f32,
        }
        struct BandItem {
            name: String,
            color: egui::Color32,
            mean: Vec<[f64; 2]>,
            lower: Vec<[f64; 2]>,
            upper: Vec<[f64; 2]>,
        }

        let mut items: Vec<SeriesItem> = Vec::new();
        let mut bands: Vec<BandItem> = Vec::new();
        let mut eval_dots: Vec<(String, egui::Color32, Vec<[f64; 2]>)> = Vec::new();
        let mut eval_xs: Vec<f64> = Vec::new();
        let mut checkpoint_xs: Vec<f64> = Vec::new();
        let mut shown_runs: Vec<(String, egui::Color32, f64)> = Vec::new();
        // Visible runs grouped by manifest config (for mean±std bands).
        type GroupMembers = Vec<(String, egui::Color32, Vec<[f64; 2]>)>;
        let mut groups: BTreeMap<String, GroupMembers> = BTreeMap::new();
        let mut palette_i = 0usize;

        for (id, run) in self.runs.iter() {
            if !self.run_is_selected(id, run) {
                continue;
            }
            let raw = run.series_for(key, mode);
            if raw.is_empty() {
                continue;
            }
            let color = PALETTE[palette_i % PALETTE.len()];
            palette_i += 1;
            if let Some(&p) = raw.last() {
                shown_runs.push((id.clone(), color, p[1]));
            }

            if key == "mean_reward_per_step" && self.show_evals {
                let dots = run.eval_reward_dots(mode);
                if !dots.is_empty() {
                    eval_dots.push((id.clone(), color, dots));
                }
            }
            if self.show_checkpoints {
                checkpoint_xs.extend(run.checkpoint_xs(mode));
            }
            if self.show_evals {
                eval_xs.extend(run.eval_xs(mode));
            }

            let pts = smooth(&raw, window);
            let best = best_so_far(&pts, lower_better);
            if self.seed_bands {
                if let Some(g) = run.group_key() {
                    groups.entry(g).or_default().push((id.clone(), color, pts));
                    continue;
                }
            }
            let display = friendly_run_short(id);
            items.push(SeriesItem {
                name: display.clone(),
                color,
                pts,
                dashed: false,
                width: 2.0,
            });
            if self.show_best && !best.is_empty() {
                items.push(SeriesItem {
                    name: format!("{display} best-so-far"),
                    color,
                    pts: best,
                    dashed: true,
                    width: 1.0,
                });
            }
        }

        // Collapse config groups (<2 members → plain lines; ≥2 → mean±std band).
        for (g, members) in groups {
            if members.len() < 2 {
                for (mid, color, pts) in members {
                    let best = best_so_far(&pts, lower_better);
                    let mdisplay = friendly_run_short(&mid);
                    items.push(SeriesItem {
                        name: mdisplay.clone(),
                        color,
                        pts,
                        dashed: false,
                        width: 2.0,
                    });
                    if self.show_best && !best.is_empty() {
                        items.push(SeriesItem {
                            name: format!("{mdisplay} best-so-far"),
                            color,
                            pts: best,
                            dashed: true,
                            width: 1.0,
                        });
                    }
                }
                continue;
            }
            // Bands align members by iteration index (records are one per PPO
            // iteration), with x = mean of the members' x at that index.
            let n = members.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
            let (mut mean_pts, mut lower, mut upper) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                let vs: Vec<(f64, f64)> = members
                    .iter()
                    .filter_map(|(_, _, s)| s.get(i).map(|&p| (p[0], p[1])))
                    .collect();
                if vs.is_empty() {
                    continue;
                }
                let mean = vs.iter().map(|(_, y)| *y).sum::<f64>() / vs.len() as f64;
                let var =
                    vs.iter().map(|(_, y)| (*y - mean).powi(2)).sum::<f64>() / vs.len() as f64;
                let sd = var.sqrt();
                let x = vs.iter().map(|(x, _)| *x).sum::<f64>() / vs.len() as f64;
                mean_pts.push([x, mean]);
                lower.push([x, mean - sd]);
                upper.push([x, mean + sd]);
            }
            let algo = g.split('|').next().unwrap_or("group");
            let short = if algo.is_empty() { "group" } else { algo };
            bands.push(BandItem {
                name: format!("{short} ± std (n={})", members.len()),
                color: members[0].1,
                mean: mean_pts,
                lower,
                upper,
            });
        }

        if show_summary {
            self.summary_table(ui);
            ui.separator();
        }

        let total = items.len() + bands.len();
        // Card layout: one title line above the plot, one details line below
        // it. Nothing else is printed on the title line, so it can never be
        // crowded, and the details sit where there is room.
        let _ = Self::card_title(ui, label, None)
            .on_hover_text(format!(
                "{label} · x = {} · {} run(s) selected",
                mode.label(),
                shown_runs.len()
            ));

        if items.is_empty() && bands.is_empty() {
            return;
        }

        let y_axis_label = if log_y {
            format!("log₁₀({label})")
        } else {
            label.to_string()
        };
        // Keep all series for crosshair lookup
        let mut all_series_for_hover: Vec<(String, egui::Color32, Vec<[f64; 2]>)> = Vec::new();
        for band in &bands {
            let mean = if log_y {
                log10_pts(&band.mean)
            } else {
                band.mean.clone()
            };
            if !mean.is_empty() {
                all_series_for_hover.push((band.name.clone(), band.color, mean));
            }
        }
        for item in &items {
            let pts = if log_y {
                log10_pts(&item.pts)
            } else {
                item.pts.clone()
            };
            if !pts.is_empty() {
                all_series_for_hover.push((item.name.clone(), item.color, pts));
            }
        }

        let mut hover: Option<egui_plot::PlotPoint> = None;
        // A legend with one row per series becomes a tall vertical column of
        // run names once a dozen runs are overlaid — the exact thing that
        // looked broken. Under MAX_LEGEND_ITEMS it is genuinely useful, so it
        // stays in a compact text style; above that it is dropped and the
        // "Latest values" card carries the run-to-colour mapping instead.
        let mut plot = Plot::new(format!("metrics_{key}"))
            .width(ui.available_width())
            .height(height)
            .x_axis_label(mode.label())
            .y_axis_label(y_axis_label);
        // A legend is one row per series and has no wrap, so in a card it is a
        // column of run names down the right edge. Compact charts drop it.
        if !compact && total <= MAX_LEGEND_ITEMS {
            plot = plot.legend(
                Legend::default()
                    .text_style(egui::TextStyle::Small)
                    .background_alpha(0.85),
            );
        }
        let _plot_resp = plot.show(ui, |plot_ui| {
                // Vertical guides first so data draws on top of them.
                for (i, &x) in eval_xs.iter().enumerate() {
                    plot_ui.vline(
                        VLine::new("", x)
                            .id(egui::Id::new(("eval_vline", i)))
                            .color(EVAL_MARKER)
                            .width(1.0)
                            .style(LineStyle::dotted_dense()),
                    );
                }
                for (i, &x) in checkpoint_xs.iter().enumerate() {
                    plot_ui.vline(
                        VLine::new("", x)
                            .id(egui::Id::new(("ckpt_vline", i)))
                            .color(CKPT_MARKER)
                            .width(1.0)
                            .style(LineStyle::dashed_loose()),
                    );
                }
                // Seed-replication bands
                for band in &bands {
                    let upper = if log_y {
                        log10_pts(&band.upper)
                    } else {
                        band.upper.clone()
                    };
                    let lower = if log_y {
                        log10_pts(&band.lower)
                    } else {
                        band.lower.clone()
                    };
                    let mut poly = Vec::with_capacity(upper.len() + lower.len());
                    poly.extend(upper.iter().copied());
                    poly.extend(lower.iter().rev().copied());
                    if poly.len() >= 3 {
                        plot_ui.polygon(
                            Polygon::new(format!("{} band", band.name), PlotPoints::from(poly))
                                .fill_color(band.color.gamma_multiply(0.22))
                                .stroke(egui::Stroke::NONE),
                        );
                    }
                    let mean = if log_y {
                        log10_pts(&band.mean)
                    } else {
                        band.mean.clone()
                    };
                    if !mean.is_empty() {
                        plot_ui.line(
                            Line::new(band.name.clone(), PlotPoints::from(mean))
                                .color(band.color)
                                .width(2.0)
                                .style(LineStyle::dashed_dense()),
                        );
                    }
                }
                // Per-run series
                for item in &items {
                    let pts = if log_y {
                        log10_pts(&item.pts)
                    } else {
                        item.pts.clone()
                    };
                    if pts.is_empty() {
                        continue;
                    }
                    let style = if item.dashed {
                        LineStyle::dotted_loose()
                    } else {
                        LineStyle::Solid
                    };
                    plot_ui.line(
                        Line::new(item.name.clone(), PlotPoints::from(pts))
                            .color(item.color)
                            .width(item.width)
                            .style(style),
                    );
                }
                // Sparse eval dots
                for (id, color, dots) in &eval_dots {
                    let pts = if log_y { log10_pts(dots) } else { dots.clone() };
                    if pts.is_empty() {
                        continue;
                    }
                    plot_ui.points(
                        Points::new(format!("{} eval", friendly_run_short(id)), PlotPoints::from(pts))
                            .color(*color)
                            .radius(4.0)
                            .filled(true),
                    );
                }
                hover = plot_ui.pointer_coordinate();
            });

        // The crosshair read-out rides on the one line below the plot, the way
        // every other detail does. It used to be its own grid, which put a row
        // per series under the chart and ran past the card's bottom edge — with
        // a dozen runs overlaid the card overflowed by more than its height.
        let crosshair = hover.map(|p| {
            let mut pairs: Vec<(egui::Color32, String, String)> = Vec::new();
            for (name, color, pts) in &all_series_for_hover {
                if let Some(best) = pts.iter().min_by(|a, b| {
                    ((a[0] - p.x).abs())
                        .partial_cmp(&((b[0] - p.x).abs()))
                        .unwrap_or(std::cmp::Ordering::Equal)
                }) {
                    pairs.push((*color, name.clone(), fmt(best[1])));
                }
            }
            let mut out = String::new();
            out.push_str(&format!("x {} y {} ", fmt(p.x), fmt(p.y)));
            for (color, name, v) in pairs.iter().take(MAX_CROSSHAIR_SERIES) {
                out.push_str(&format!("{} {name} {v} ", Self::swatch(*color)));
            }
            if pairs.len() > MAX_CROSSHAIR_SERIES {
                out.push_str(&format!("+{} more", pairs.len() - MAX_CROSSHAIR_SERIES));
            }
            out
        });

        // The run's manifest, shown on hover of the details line below. It used
        // to be a collapsible section, which grew outside the card once opened.
        let manifest_note = shown_runs.first().and_then(|(id, _, _)| {
            let run = self.runs.get(id)?;
            let m = run.manifest.as_ref()?;
            Some(format!(
                "{} · {}\nstatus    {}\nstarted   {}\nended     {}\nalgo      {}\nbackend   {}\ngit       {}",
                friendly_run_short(id),
                key,
                m.status.as_deref().unwrap_or("?"),
                m.started_utc.as_deref().unwrap_or("?"),
                m.ended_utc.as_deref().unwrap_or("—"),
                m.algo.as_deref().unwrap_or("?"),
                m.backend.as_deref().unwrap_or("?"),
                m.git_commit.as_deref().unwrap_or("—"),
            ))
        });

        // One details line under the plot: the values a person scans after
        // reading the shape of the graph. Hovering over the plot swaps the
        // summary for the values under the cursor. It gets its own exactly-
        // sized region so a narrow or zero-width available rect cannot turn it
        // into a one-item-per-line column (that was the old strip's failure).
        let detail = if let Some(c) = crosshair {
            c
        } else {
            match shown_runs.len() {
                0 => "no visible data — tick a run on the left".to_string(),
                n => format!(
                    "{n} runs overlaid · latest in Latest values · {} series",
                    items.len() + bands.len()
                ),
            }
        };
        let strip_w = ui.max_rect().width();
        if strip_w > 1.0 {
            let (rect, _) =
                ui.allocate_exact_size(egui::vec2(strip_w, CHART_DETAILS_H), egui::Sense::hover());
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(rect)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            // Hovering the line shows the run's manifest, so nothing under the
            // chart has to grow: a drop-down here used to print six lines
            // outside the card.
            let resp = child.add(
                egui::Label::new(egui::RichText::new(&detail).small().weak()).truncate(),
            );
            if let Some(note) = &manifest_note {
                resp.on_hover_text(note.clone());
            }
        }
    }

    /// Main command-center dashboard (B): a card grid where every card in a
    /// row shares one height, so nothing leaves a ragged gap beside it.
    pub(crate) fn command_center_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Command Center");
        ui.label(
            egui::RichText::new(
                "Live training overview · multiple metrics at a glance · switch to Detailed Analysis for deep-dive tabs",
            )
            .small()
            .weak(),
        );
        ui.add_space(8.0);
        self.status_strip(ui);
        ui.add_space(10.0);

        // ── Executive summary ───────────────────────────────────────────
        // Five headline KPIs with delta, trend and drilldown. The full metric
        // list is a drilldown below it, not a competing strip of thirteen
        // tiles: the summary has to answer three questions at a glance (is it
        // learning, is it safe, is it still running) and nothing else.
        self.dash_card(ui, 190.0, DashCard::Headline);
        ui.add_space(8.0);
        self.chart_row(ui, 200.0, DashCard::Alerts, DashCard::Snapshot);
        ui.add_space(8.0);

        // ── Drilldown: every metric, still one click away ───────────────
        egui::CollapsingHeader::new("All metrics")
            .id_salt("kpi_header")
            .default_open(false)
            .show(ui, |ui| {
                self.kpi_strip(ui);
            });
        ui.add_space(10.0);

        let eval_available = self.runs.iter().any(|(id, run)| {
            self.run_is_selected(id, run)
                && run
                    .series_for("eval_reward", self.x_mode)
                    .iter()
                    .any(|p| p[1].is_finite())
        });
        let fourth = if eval_available {
            ("eval_reward", "Eval reward")
        } else {
            ("crash_rate", "Crash rate")
        };

        let two_col = ui.available_width() >= 900.0;
        // One fixed height per row: both cards are pinned to it, so a short
        // right-hand panel can never leave a bare gap beside its neighbour.
        // Anything that can grow (bar lists, latest values, the leaderboard)
        // scrolls inside its own card instead of stretching the row.
        let row_h = 340.0;
        let tall_row_h = 520.0;

        if two_col {
            // Row 1: primary trend chart | stacked health + snapshot cards.
            self.chart_row(ui, tall_row_h, DashCard::RewardTrend, DashCard::Health);
            ui.add_space(8.0);
            // Row 2: loss trend | per-run reward comparison.
            self.chart_row(ui, row_h, DashCard::PolicyTrend, DashCard::RewardBars);
            ui.add_space(8.0);
            // Row 3: eval / crash trend | latest-value comparison.
            self.chart_row(ui, row_h, DashCard::Trend(fourth), DashCard::LatestValues);
        } else {
            let stack = [
                (tall_row_h, DashCard::RewardTrend),
                (row_h, DashCard::Health),
                (row_h, DashCard::PolicyTrend),
                (row_h, DashCard::RewardBars),
                (row_h, DashCard::Trend(fourth)),
                (row_h, DashCard::LatestValues),
            ];
            for (height, card) in stack {
                self.dash_card(ui, height, card);
                ui.add_space(8.0);
            }
        }

        ui.add_space(4.0);
        // Full-width leaderboard: widest table, no card beside it to gap against.
        self.dash_card(ui, 280.0, DashCard::Leaderboard);
    }

    /// A row of two cards pinned to one shared height.
    ///
    /// Each card gets an exactly-sized region rather than a share of whatever
    /// its neighbour happens to want: a wide panel (a plot, a long run name)
    /// then squeezes *inside* its card instead of pushing the row off screen.
    fn chart_row(&mut self, ui: &mut egui::Ui, height: f32, left: DashCard, right: DashCard) {
        let gap = 8.0;
        let half = ((ui.available_width() - gap) / 2.0).max(180.0);
        ui.horizontal(|ui| {
            ui.allocate_ui(egui::vec2(half, height), |ui| {
                self.dash_card(ui, height, left);
            });
            ui.add_space(gap);
            ui.allocate_ui(egui::vec2(half, height), |ui| {
                self.dash_card(ui, height, right);
            });
        });
    }

    /// Draw one dashboard card at a fixed `height`, filling the width it is
    /// given.
    ///
    /// The inner region is *clamped* to one height rather than merely given a
    /// minimum, so both cards in a row always end flush — a short right-hand
    /// panel cannot leave a bare gap beside its neighbour. Content that does
    /// not fit scrolls inside the card, which is what a dashboard tile does.
    pub(crate) fn dash_card(&mut self, ui: &mut egui::Ui, height: f32, card: DashCard) {
        egui::Frame::group(ui.style())
            .fill(CARD_FILL)
            .stroke(egui::Stroke::new(1.0, CARD_BORDER))
            .inner_margin(10.0)
            .show(ui, |ui| {
                let inner_h = (height - 22.0).max(0.0);
                let inner_w = (ui.available_width() - 22.0).max(0.0);
                // The card's inner region is *exactly* sized and the content is
                // drawn into a child ui pinned to it. Sizing a widget from the
                // width it was handed (a plot's axis allocation does this) makes
                // the row's minimum grow each pass, so the next card starts
                // hundreds of pixels to the right and its plot is clipped away
                // off-card. An exact region cannot be pushed.
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(inner_w, inner_h), egui::Sense::hover());
                let mut child = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(rect)
                        .layout(egui::Layout::top_down(egui::Align::Min)),
                );
                let plot_h = if card.is_chart() {
                    (inner_h - CHART_CHROME_H).max(80.0)
                } else {
                    0.0
                };
                if card.is_chart() {
                    // A chart card never scrolls: a fixed plot, a title line and
                    // a details line. The page already scrolls.
                    child.set_width(inner_w);
                    self.draw_command_card(&mut child, card, plot_h);
                } else {
                    egui::ScrollArea::both()
                        .id_salt(("command_card_scroll", card.scroll_id()))
                        .max_width(inner_w)
                        .max_height(inner_h)
                        .show(&mut child, |ui| {
                            ui.set_min_width(inner_w);
                            ui.set_max_width(inner_w);
                            self.draw_command_card(ui, card, plot_h);
                        });
                }
            });
    }

    /// Paint a card's contents; `plot_h` sizes the plot for chart cards, and is
    /// ignored for the others.
    fn draw_command_card(&mut self, ui: &mut egui::Ui, card: DashCard, plot_h: f32) {
        #[allow(clippy::let_unit_value)]
        let _ = &plot_h;
        match card {
            DashCard::RewardTrend => self.metric_chart_panel(
                ui,
                "mean_reward_per_step",
                "Reward / step",
                plot_h,
                false,
                true,
            ),
            DashCard::PolicyTrend => {
                self.metric_chart_panel(ui, "policy_loss", "Policy loss", plot_h, false, true)
            }
            DashCard::Trend((key, label)) => {
                self.metric_chart_panel(ui, key, label, plot_h, false, true)
            }
            DashCard::Health => self.run_health_panel(ui),
            DashCard::Snapshot => self.metric_snapshot_panel(ui),
            DashCard::RewardBars => {
                self.run_compare_bar_panel(ui, "mean_reward_per_step", "Reward comparison (latest)")
            }
            DashCard::LatestValues => self.latest_values_panel(ui),
            DashCard::Headline => self.kpi_headline(ui),
            DashCard::Alerts => self.alerts_panel(ui),
            DashCard::Leaderboard => {
                let _ = Self::card_title(ui, "Run leaderboard", None);
                self.summary_table(ui);
            }
        }
    }

    fn status_strip(&mut self, ui: &mut egui::Ui) {
        let total = self.runs.len();
        let visible = self.runs.iter().filter(|(id, run)| self.run_is_selected(id, run)).count();
        let live = self.runs.iter().filter(|(id, run)| self.run_is_selected(id, run) && run.is_live()).count();
        let stale = self.runs.iter().filter(|(id, run)| {
            if !self.run_is_selected(id, run) || !run.is_live() { return false; }
            self.last_update.get(*id).map(|t| t.elapsed().as_secs() > 30).unwrap_or(true)
        }).count();
        let active_tab = self.active_group.clone().unwrap_or_else(|| "All".to_string());
        let last_poll = format!("{}ms ago", self.last_poll.elapsed().as_millis());
        let cards = [
            ("Visible runs", format!("{visible}/{total}"), if visible > 0 { egui::Color32::from_rgb(115, 217, 134) } else { egui::Color32::from_rgb(242, 204, 77) }),
            ("Live runs", live.to_string(), if live > 0 { egui::Color32::from_rgb(115, 217, 134) } else { egui::Color32::from_gray(170) }),
            ("Stale live", stale.to_string(), if stale > 0 { egui::Color32::from_rgb(242, 204, 77) } else { egui::Color32::from_gray(170) }),
            ("Active tab", active_tab, egui::Color32::from_rgb(120, 180, 255)),
            ("Last poll", last_poll, egui::Color32::from_rgb(200, 210, 225)),
        ];
        // A wrapped row's minimum width is the sum of its children, so the cards
        // have to sit inside a bounded scroll area: otherwise six cards demand
        // six widths and grow the whole dashboard row.
        let strip_w = ui.available_width();
        egui::ScrollArea::both()
            .id_salt("status_strip_scroll")
            .max_width(strip_w)
            .max_height(90.0)
            .show(ui, |ui| {
                ui.set_max_width(strip_w);
                ui.horizontal_wrapped(|ui| {
                    for (label, value, color) in cards {
                        egui::Frame::group(ui.style()).fill(CARD_FILL).stroke(egui::Stroke::new(1.0, CARD_BORDER)).inner_margin(10.0).show(ui, |ui| {
                            ui.set_min_width(120.0);
                            ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(160, 175, 195)));
                            ui.label(egui::RichText::new(value).strong().color(color));
                        });
                    }
                    egui::Frame::group(ui.style()).fill(CARD_FILL).stroke(egui::Stroke::new(1.0, CARD_BORDER)).inner_margin(10.0).show(ui, |ui| {
                        ui.set_min_width(150.0);
                        ui.label(egui::RichText::new("Mode").small().color(egui::Color32::from_rgb(160, 175, 195)));
                        ui.label(egui::RichText::new(if self.follow_live { "Following live run" } else { "Manual follow off" }).strong().color(if self.follow_live { egui::Color32::from_rgb(115,217,134) } else { egui::Color32::from_rgb(242,204,77) }));
                    });
                });
            });
    }

    fn latest_values_panel(&mut self, ui: &mut egui::Ui) {
        let _ = Self::card_title(ui, "Latest values", None);
        let keys = ["mean_reward_per_step", "policy_loss", "entropy", "crash_rate", "eval_reward", "steps_per_s"];
        let mut any = false;
        egui::ScrollArea::vertical()
            .id_salt("latest_values_scroll")
            .max_height(240.0)
            .show(ui, |ui| {
            for (id, run) in self.runs.iter().rev() {
                if !self.run_is_selected(id, run) { continue; }
                any = true;
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        let color = if run.is_live() { egui::Color32::from_rgb(115, 217, 134) } else { egui::Color32::from_rgb(150, 170, 200) };
                        ui.colored_label(color, if run.is_live() { "●" } else { "○" });
                        ui.monospace(friendly_run_short(id));
                    });
                    ui.horizontal_wrapped(|ui| {
                        for key in keys {
                            if let Some(v) = run.latest(key) {
                                let label = match key {
                                    "mean_reward_per_step" => "reward",
                                    "policy_loss" => "p_loss",
                                    "entropy" => "entropy",
                                    "crash_rate" => "crash",
                                    "eval_reward" => "eval",
                                    "steps_per_s" => "sps",
                                    _ => key,
                                };
                                let text = if key == "crash_rate" { format!("{label} {:.1}%", v * 100.0) } else { format!("{label} {}", fmt(v)) };
                                ui.label(egui::RichText::new(text).small().monospace());
                            }
                        }
                    });
                });
                ui.add_space(4.0);
            }
            if !any {
                ui.label(egui::RichText::new("No visible runs. Tick runs on the left to populate the dashboard.").weak());
            }
        });
    }

    fn run_compare_bar_panel(&mut self, ui: &mut egui::Ui, key: &str, title: &str) {
        let _ = Self::card_title(ui, title, None);
        // (friendly name, raw id, latest, best, color) — best fills the card
        // with a second comparable number instead of dead space.
        let mut bars: Vec<(String, String, f64, Option<f64>, egui::Color32)> = Vec::new();
        let mut i = 0usize;
        for (id, run) in self.runs.iter() {
            if !self.run_is_selected(id, run) {
                continue;
            }
            if let Some(v) = run.latest(key) {
                let best = run
                    .series_for(key, self.x_mode)
                    .iter()
                    .map(|p| p[1])
                    .fold(f64::NAN, |a, b| if a.is_nan() { b } else if lower_is_better(key) { a.min(b) } else { a.max(b) });
                let best = if best.is_nan() { None } else { Some(best) };
                bars.push((
                    friendly_run_short(id),
                    id.clone(),
                    v,
                    best,
                    PALETTE[i % PALETTE.len()],
                ));
                i += 1;
            }
        }
        if bars.is_empty() {
            ui.label(egui::RichText::new("No data for visible runs").weak());
            return;
        }
        let max_v = bars.iter().map(|(_, _, v, _, _)| v.abs()).fold(0.0f64, f64::max).max(1e-9);
        egui::ScrollArea::vertical()
            .id_salt(("reward_bars_scroll", key))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (name, _raw, val, best, color) in bars {
                    ui.group(|ui| {
                        ui.set_max_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.colored_label(color, "●");
                            ui.label(egui::RichText::new(name).monospace().small());
                        });
                        ui.horizontal(|ui| {
                            let bar_w = (ui.available_width() - 80.0).clamp(60.0, 260.0);
                            let (rect, _) =
                                ui.allocate_exact_size(egui::vec2(bar_w, 14.0), egui::Sense::hover());
                            let painter = ui.painter();
                            painter.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
                            let pct = ((val.abs() / max_v) as f32).clamp(0.0, 1.0);
                            painter.rect_filled(
                                egui::Rect::from_min_size(
                                    rect.min,
                                    egui::vec2(rect.width() * pct, rect.height()),
                                ),
                                3.0,
                                color,
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(fmt(val)).small().monospace());
                            });
                        });
                        if let Some(b) = best {
                            ui.label(
                                egui::RichText::new(format!(
                                    "best {} {}",
                                    if lower_is_better(key) { "↓" } else { "↑" },
                                    fmt(b)
                                ))
                                .small()
                                .weak(),
                            );
                        }
                    });
                    ui.add_space(4.0);
                }
            });
    }

    fn run_health_panel(&mut self, ui: &mut egui::Ui) {
        let _ = Self::card_title(ui, "Run health", None);
        let mut live=0usize; let mut stale=0usize; let mut completed=0usize; let mut other=0usize; let mut visible=0usize;
        for (id, run) in self.runs.iter() {
            if !self.run_is_selected(id, run) { continue; }
            visible += 1;
            let is_live = run.is_live();
            let is_stale = is_live && self.last_update.get(id).map(|t| t.elapsed().as_secs() > 30).unwrap_or(true);
            if is_live && is_stale { stale += 1; }
            else if is_live { live += 1; }
            else if run.status() == "completed" { completed += 1; }
            else { other += 1; }
        }
        if visible == 0 {
            ui.label(egui::RichText::new("No visible runs").weak());
            return;
        }
        let rows = [
            ("Live", live, egui::Color32::from_rgb(115, 217, 134)),
            ("Stale", stale, egui::Color32::from_rgb(242, 204, 77)),
            ("Completed", completed, egui::Color32::from_rgb(150, 170, 200)),
            ("Other", other, egui::Color32::from_rgb(242, 154, 51)),
        ];
        for (name, count, color) in rows {
            let pct = count as f32 / visible as f32;
            ui.horizontal(|ui| {
                ui.colored_label(color, "●");
                ui.label(format!("{name}: {count}"));
            });
            let bar_w = ui.available_width().clamp(0.0, 360.0);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 10.0), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
            p.rect_filled(egui::Rect::from_min_size(rect.min, egui::vec2(rect.width()*pct, rect.height())), 3.0, color);
            ui.add_space(4.0);
        }
        ui.small(format!("Visible runs: {visible}"));
    }

    /// One compact title line for a dashboard card.
    ///
    /// Both sides truncate: a label that cannot shrink is exactly how the right
    /// half of a card got overrun before.
    fn card_title(ui: &mut egui::Ui, title: &str, note: Option<&str>) -> egui::Response {
        ui.horizontal(|ui| {
            ui.set_height(CARD_TITLE_H);
            ui.add(
                egui::Label::new(egui::RichText::new(title).strong().size(CARD_TITLE_FONT))
                    .truncate(),
            );
            if let Some(n) = note {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(n).small().weak().size(CARD_TITLE_FONT),
                        )
                        .truncate(),
                    );
                });
            }
        })
        .response
    }

    /// Compact count for headline tiles: `12.4k`, `1.2M`.
    fn fmt_count(v: f64) -> String {
        let a = v.abs();
        if a >= 1_000_000.0 {
            format!("{:.1}M", v / 1e6)
        } else if a >= 1_000.0 {
            format!("{:.1}k", v / 1e3)
        } else {
            format!("{v:.0}")
        }
    }

    /// A coloured square for inline series markers in a plain text line.
    fn swatch(color: egui::Color32) -> &'static str {
        let _ = color;
        "■"
    }

    fn short_id(s: &str) -> String {
        if s.chars().count() <= 28 { s.to_string() } else { format!("{}…", s.chars().take(28).collect::<String>()) }
    }

    fn metric_snapshot_panel(&mut self, ui: &mut egui::Ui) {
        let _ = Self::card_title(ui, "Metric snapshot", None);
        let mut primary_id: Option<String> = None;
        for (id, run) in self.runs.iter().rev() { if self.run_is_selected(id, run) { primary_id = Some(id.clone()); break; } }
        let Some(pid) = primary_id else { ui.label(egui::RichText::new("No visible run").weak()); return; };
        let Some(run) = self.runs.get(&pid) else { return; };
        ui.label(egui::RichText::new(friendly_run_short(&pid)).strong()); ui.label(egui::RichText::new(&pid).small().weak().monospace());
        ui.add_space(4.0);
        let keys = ["mean_reward_per_step","policy_loss","entropy","crash_rate","eval_reward","steps_per_s","env_alt_mean","env_airspeed_mean"];
        egui::Grid::new(("metric_snapshot_grid", self.active_group.clone().unwrap_or_else(|| "all".into()))).striped(true).spacing([12.0,4.0]).show(ui, |ui| {
            ui.strong("Metric"); ui.strong("Value"); ui.strong("Best"); ui.end_row();
            for key in keys {
                let latest = run.latest(key);
                let best = run.best(key);
                ui.label(key);
                ui.label(latest.map(|v| if key=="crash_rate" { format!("{:.1}%", v*100.0)} else { fmt(v)}).unwrap_or_else(|| "—".into()));
                ui.label(best.map(|v| if key=="crash_rate" { format!("{:.1}%", v*100.0)} else { fmt(v)}).unwrap_or_else(|| "—".into()));
                ui.end_row();
            }
        });
    }

    /// Per-run leaderboard: status, progress, throughput, reward extremes.
    /// Newest run first; only runs ticked in the side panel are listed.
    pub(crate) fn summary_table(&mut self, ui: &mut egui::Ui) {
        let rows: Vec<(String, &RunModel)> = self
            .runs
            .iter()
            .rev() // newest (lexicographically last) first
            .filter(|(id, run)| self.run_is_selected(id.as_str(), run))
            .map(|(id, run)| (id.clone(), run))
            .collect();
        if rows.is_empty() {
            return;
        }

        egui::Grid::new(("run_summary", self.active_group.clone().unwrap_or_else(|| "all".into())))
            .striped(true)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                        for h in [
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
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();

                        for (id, run) in rows {
                            let status = run.status();
                            let live = run.is_live();
                            let status_color = if live {
                                egui::Color32::from_rgb(115, 217, 134)
                            } else if status == "completed" {
                                egui::Color32::from_rgb(150, 170, 200)
                            } else {
                                egui::Color32::from_rgb(242, 154, 51)
                            };

                            let name = friendly_run_short(&id);
                            ui.add(egui::Label::new(
                                egui::RichText::new(name).monospace().small(),
                            ).truncate());
                            ui.colored_label(status_color, if live { "● live" } else { status });
                            ui.label(run.records.len().to_string());
                            let wall = run.last_elapsed();
                            ui.label(fmt_duration(wall));
                            ui.label(
                                run.total_env_steps()
                                    .map(|v| format!("{v:.0}"))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.label(
                                run.mean_sps()
                                    .map(|v| format!("{v:.0}"))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            let series = run.series_for("mean_reward_per_step", XMode::Iteration);
                            let final_v = series.last().map(|p| p[1]);
                            let best_v = series.iter().map(|p| p[1]).fold(f64::NAN, f64::max);
                            let v = if best_v.is_nan() { None } else { Some(best_v) };
                            ui.label(final_v.map(fmt).unwrap_or_else(|| "—".into()));
                            ui.label(v.map(fmt).unwrap_or_else(|| "—".into()));
                            ui.label(
                                run.records
                                    .iter()
                                    .rev()
                                    .find_map(|r| r.crash_rate)
                                    .map(fmt)
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.label(
                                run.manifest
                                    .as_ref()
                                    .map(|m| short_backend(m.backend.as_deref()).to_string())
                                    .unwrap_or_else(|| "?".into()),
                            );
                            ui.end_row();
                        }
                    });
    }

    /// Iteration × run heatmap for the selected metric. Every row (run)
    /// normalizes over its own value range so per-run trends stay readable;
    /// each column buckets a span of iterations into the mean value.
    pub(crate) fn heatmap_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading(format!("Heatmap — {}", self.metric_label()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new("Rows normalized • Buckets by iteration")
                        .small()
                        .weak(),
                );
            });
        });
        ui.separator();
        let label = self.metric_label();
        let rows: Vec<(String, Vec<[f64; 2]>)> = self
            .runs
            .iter()
            .rev() // newest run on top
            .filter(|(id, run)| {
                self.run_is_selected(id.as_str(), run)
                    && !run
                        .series_for(self.metric_key(), XMode::Iteration)
                        .is_empty()
            })
            .map(|(id, run)| {
                (
                    id.clone(),
                    run.series_for(self.metric_key(), XMode::Iteration),
                )
            })
            .collect();
        if rows.is_empty() {
            ui.label(
                egui::RichText::new("no visible data — tick a run on the left (or train!)").weak(),
            );
            return;
        }

        let max_iter = rows.iter().map(|(_, s)| s.len()).max().unwrap_or(1);
        const MAX_COLS: usize = 96;
        let cols = max_iter.min(MAX_COLS);
        let bucket = (max_iter as f64 / cols as f64).ceil().max(1.0) as usize;

        // Bucket each row into per-column means.
        let mut matrix: Vec<Vec<Option<f64>>> = Vec::with_capacity(rows.len());
        let mut norms: Vec<Option<(f64, f64)>> = Vec::with_capacity(rows.len());
        for (_id, series) in &rows {
            let mut counts = vec![0usize; cols];
            let mut sums = vec![0.0f64; cols];
            for &[x, v] in series {
                let col = ((x as usize) / bucket).min(cols - 1);
                counts[col] += 1;
                sums[col] += v;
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
            matrix.push(row);
        }

        // Layout: run-id labels on the left, colored cells to the right.
        let label_w = 280.0f32;
        let gap = 1.0f32;
        let cell_h = 18.0f32;
        let row_h = cell_h + gap;
        let cell_w = ((ui.available_width() - label_w) / cols as f32).clamp(2.0, 14.0);
        let matrix_w = cell_w * cols as f32 + (cols as f32 - 1.0) * gap;
        let legend_h = 46.0f32;
        let height = rows.len() as f32 * row_h + legend_h;

        egui::ScrollArea::both().id_salt(("heatmap_scroll", self.metric_key())).show(ui, |ui| {
            let (response, painter) = ui.allocate_painter(
                egui::Vec2::new(label_w + matrix_w, height),
                egui::Sense::hover(),
            );
            let origin = response.rect.min;
            let text = egui::FontId::monospace(11.0);
            let weak = egui::Color32::from_gray(170);

            for (r, (((id, _), row), norm)) in rows.iter().zip(&matrix).zip(&norms).enumerate() {
                let y0 = origin.y + r as f32 * row_h;
                painter.text(
                    egui::pos2(origin.x + label_w - 8.0, y0 + cell_h / 2.0),
                    egui::Align2::RIGHT_CENTER,
                    id,
                    text.clone(),
                    weak,
                );
                for (c, cell) in row.iter().enumerate() {
                    let rect = egui::Rect::from_min_size(
                        egui::pos2(origin.x + label_w + c as f32 * (cell_w + gap), y0),
                        egui::vec2(cell_w, cell_h),
                    );
                    let fill = match cell {
                        None => egui::Color32::from_rgb(22, 26, 34), // missing data
                        Some(v) => {
                            let t = match norm {
                                Some((mn, mx)) => (*v - *mn) / (*mx - *mn),
                                None => 0.5,
                            };
                            value_color(t)
                        }
                    };
                    painter.rect_filled(rect, 0.0, fill);
                }
            }

            // Legend: value scale + "per-row normalized" note.
            let leg_y = origin.y + rows.len() as f32 * row_h + 8.0;
            let leg_w = 200.0f32;
            let leg = egui::Rect::from_min_size(
                egui::pos2(origin.x + label_w, leg_y),
                egui::vec2(leg_w, 10.0),
            );
            for i in 0..leg_w as usize {
                let t = i as f64 / leg_w as f64;
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(leg.left() + i as f32, leg.top()),
                        egui::vec2(1.0, leg.height()),
                    ),
                    0.0,
                    value_color(t),
                );
            }
            painter.text(
                egui::pos2(leg.left(), leg.bottom() + 4.0),
                egui::Align2::LEFT_TOP,
                "Low → High (per-run normalized)  •  darker = missing",
                egui::FontId::proportional(11.0),
                weak,
            );

            // Hover tooltip: run, iteration span, and bucketed value.
            if let Some(hp) = response.hover_pos() {
                let dx = hp.x - (origin.x + label_w);
                let dy = hp.y - origin.y;
                if dx >= 0.0 && dy >= 0.0 {
                    let c = (dx / (cell_w + gap)) as usize;
                    let r = (dy / row_h) as usize;
                    if c < cols && r < rows.len() {
                        let (id, _) = &rows[r];
                        let i0 = c * bucket;
                        let i1 = (i0 + bucket).saturating_sub(1);
                        let txt = matrix[r][c]
                            .map(fmt)
                            .unwrap_or_else(|| "no data".to_string());
                        response.clone().on_hover_ui(|ui| {
                            ui.monospace(format!("{id}\niter {i0}–{i1} · {label}: {txt}"));
                        });
                    }
                }
            }
        });
    }

    /// Executive summary: five headline KPIs, not thirteen tiles.
    ///
    /// The dashboard-design guidance is explicit that 5-7 is the ceiling and
    /// that each tile must carry context — a value, a delta against a lookback
    /// window, a trend, and a drilldown. The long metric list moves into the
    /// "All metrics" drilldown below so the summary stays scannable.
    ///
    /// The five chosen for a training run are the three questions an operator
    /// actually asks — *is it learning, is it safe, is it still running* — plus
    /// the two numbers that explain a "no": stability and throughput.
    fn kpi_headline(&mut self, ui: &mut egui::Ui) {
        // newest selected run inside the active tab
        let mut primary_id: Option<String> = None;
        for (id, run) in self.runs.iter().rev() {
            if self.run_is_selected(id, run) {
                primary_id = Some(id.clone());
                break;
            }
        }
        let Some(pid) = primary_id else {
            ui.label(
                egui::RichText::new("No visible run — tick one in the panel on the left.").weak(),
            );
            return;
        };
        let source_pid = pid.clone();
        let Some(run) = self.runs.get(&pid) else {
            return;
        };

        const LOOKBACK: usize = 20;
        type Tile = (&'static str, &'static str, bool);
        // (label, metric key, lower_is_better)
        let tiles: &[Tile] = &[
            ("Learning", "mean_reward_per_step", false),
            ("Safety", "crash_rate", true),
            ("Stability", "entropy", false),
            ("Throughput", "steps_per_s", false),
            ("Progress", "", false),
        ];

        // A wrapped row's minimum width is the sum of its children, so the
        // tiles live inside a bounded scroll area (see the card fix).
        let strip_w = ui.available_width();
        egui::ScrollArea::both()
            .id_salt("kpi_headline_scroll")
            .max_width(strip_w)
            .max_height(170.0)
            .show(ui, |ui| {
                ui.set_max_width(strip_w);
                ui.horizontal_wrapped(|ui| {
                    for (label, key, lower_better) in tiles.iter().copied() {
                        let (value, delta_pct, color) = if key.is_empty() {
                            // Progress is a count, not a trend metric.
                            let v = run.records.len() as f64;
                            (
                                Self::fmt_count(v),
                                None,
                                egui::Color32::from_rgb(120, 180, 255),
                            )
                        } else {
                            let latest = run.latest(key);
                            let recent = run.recent_mean(key, LOOKBACK);
                            let prior = run.prior_mean(key, LOOKBACK);
                            let delta = match (recent, prior) {
                                (Some(r), Some(p)) if p.is_finite() && p.abs() > 1e-9 => {
                                    Some((r - p) / p.abs() * 100.0)
                                }
                                _ => None,
                            };
                            let v = match latest {
                                Some(v) => v,
                                None => {
                                    ui.colored_label(
                                        egui::Color32::GRAY,
                                        egui::RichText::new(format!(
                                            "{label}\nno data for {key}"
                                        )),
                                    );
                                    continue;
                                }
                            };
                            // Colour follows "is this good news", which is not
                            // the same as "is this going up".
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
                            let c = if improving {
                                egui::Color32::from_rgb(115, 217, 134)
                            } else if worsening {
                                egui::Color32::from_rgb(242, 115, 102)
                            } else {
                                egui::Color32::from_gray(220)
                            };
                            let value = if key == "crash_rate" {
                                format!("{:.1}%", v * 100.0)
                            } else {
                                fmt(v)
                            };
                            (value, delta, c)
                        };

                        let resp = egui::Frame::group(ui.style())
                            .fill(CARD_FILL)
                            .stroke(egui::Stroke::new(1.0, CARD_BORDER))
                            .inner_margin(10.0)
                            .show(ui, |ui| {
                                ui.set_min_width(150.0);
                                ui.set_max_width(230.0);
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new(label)
                                            .small()
                                            .color(egui::Color32::from_rgb(160, 175, 195)),
                                    );
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(&value).strong().monospace(),
                                        );
                                        // Delta is the drilldown affordance's
                                        // context: trend, not just level.
                                        if let Some(d) = delta_pct {
                                            let (arrow, dc) = if d >= 0.0 {
                                                ("▲", egui::Color32::from_rgb(115, 217, 134))
                                            } else {
                                                ("▼", egui::Color32::from_rgb(242, 115, 102))
                                            };
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{arrow} {:.1}%",
                                                    d.abs()
                                                ))
                                                .small()
                                                .color(dc),
                                            );
                                        }
                                    });
                                    if !key.is_empty() {
                                        let sp = run.sparkline(key, 24);
                                        if sp.len() > 1 {
                                            let minv =
                                                sp.iter().fold(f64::INFINITY, |a, b| a.min(*b));
                                            let maxv = sp
                                                .iter()
                                                .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                                            let span = (maxv - minv).max(1e-9);
                                            let (rect, _) = ui.allocate_exact_size(
                                                egui::vec2(100.0, 14.0),
                                                egui::Sense::hover(),
                                            );
                                            let p = ui.painter();
                                            for i in 0..sp.len() - 1 {
                                                let x1 = rect.left()
                                                    + (i as f32 / (sp.len() - 1) as f32)
                                                        * rect.width();
                                                let x2 = rect.left()
                                                    + ((i + 1) as f32 / (sp.len() - 1) as f32)
                                                        * rect.width();
                                                let y1 = rect.bottom()
                                                    - ((sp[i] - minv) / span) as f32
                                                        * rect.height();
                                                let y2 = rect.bottom()
                                                    - ((sp[i + 1] - minv) / span) as f32
                                                        * rect.height();
                                                p.line_segment(
                                                    [egui::pos2(x1, y1), egui::pos2(x2, y2)],
                                                    egui::Stroke::new(1.5, color),
                                                );
                                            }
                                        }
                                    }
                                });
                            })
                            .response
                            .on_hover_text(format!(
                                "{label} · {} \nrecent mean vs the {} iterations before it (Δ)\nclick to open its chart",
                                source_pid, LOOKBACK
                            ));
                        // Drilldown: a summary tile opens its own chart.
                        if resp.clicked() && !key.is_empty() {
                            if let Some(idx) =
                                crate::METRICS.iter().position(|(k, _)| *k == key)
                            {
                                self.metric = idx;
                                self.view = crate::model::ViewMode::Detail;
                            }
                        }
                    }
                });
            });

        // Short printed note, full definition on hover.
        let _ = Self::card_title(ui, "Executive summary", Some("Δ = last 20 vs the 20 before"))
            .on_hover_text(format!(
                "Δ compares the mean of the last {LOOKBACK} iterations with the {LOOKBACK} before them · source run {source_pid}"
            ));
    }

    /// Alerts, computed from each metric's own baseline rather than fixed
    /// cutoffs.
    ///
    /// A static threshold fires forever once a metric drifts and the operator
    /// learns to ignore the panel; comparing against the rolling mean and
    /// standard deviation only fires on a real change. The thresholds are
    /// written on the card so the calculation is never hidden.
    fn alerts_panel(&mut self, ui: &mut egui::Ui) {
        let alerts = self.training_alerts();
        if alerts.is_empty() {
            ui.label(
                egui::RichText::new("No visible run — nothing to check yet.").weak(),
            );
            return;
        }
        let h = ui.available_height().min(240.0);
        egui::ScrollArea::vertical()
            .id_salt("alerts_scroll")
            .max_height(h)
            .show(ui, |ui| {
                for alert in &alerts {
                    let color = match alert.severity {
                        AlertSeverity::Bad => egui::Color32::from_rgb(242, 115, 102),
                        AlertSeverity::Warn => egui::Color32::from_rgb(242, 204, 77),
                        AlertSeverity::Ok => egui::Color32::from_rgb(115, 217, 134),
                    };
                    ui.horizontal(|ui| {
                        ui.colored_label(color, "●");
                        ui.vertical(|ui| {
                            ui.label(egui::RichText::new(&alert.title).strong());
                            ui.label(egui::RichText::new(&alert.detail).small().weak());
                        });
                    });
                    ui.add_space(4.0);
                }
            });
        let _ = Self::card_title(ui, "Alerts", Some("2σ from each run's own mean"))
            .on_hover_text(
                "each metric is compared with its own rolling mean and standard deviation, so a fixed cutoff that fires forever never appears",
            );
    }

    /// Build the alert feed for the newest selected run, worst first.
    ///
    /// Deliberately separate from the drawing: the rules are the part worth
    /// testing, and they need to be assertable without a GUI.
    pub(crate) fn training_alerts(&self) -> Vec<Alert> {
        let Some(pid) = self
            .runs
            .iter()
            .rev()
            .find(|(id, run)| self.run_is_selected(id, run))
            .map(|(id, _)| id.clone())
        else {
            return Vec::new();
        };
        let Some(run) = self.runs.get(&pid) else {
            return Vec::new();
        };

        let mut alerts: Vec<Alert> = Vec::new();
        let iters = run.records.len();

        // The single most common "why is my dashboard frozen" cause.
        let fresh_secs = self
            .last_update
            .get(&pid)
            .map(|t| t.elapsed().as_secs())
            .unwrap_or(u64::MAX);
        if run.is_live() && fresh_secs > 30 {
            alerts.push(Alert {
                severity: AlertSeverity::Bad,
                title: "Trainer stopped writing".into(),
                detail: format!("live run, no new telemetry for {fresh_secs}s"),
            });
        }

        if iters < MIN_ALERT_ITERATIONS {
            alerts.push(Alert {
                severity: AlertSeverity::Ok,
                title: "Too early to judge".into(),
                detail: format!("{iters} iterations logged — alerts need ≥ {MIN_ALERT_ITERATIONS}"),
            });
            return alerts;
        }

        // Each metric is judged against its own baseline: a value further than
        // two standard deviations from the run's rolling mean.
        for rule in ALERT_RULES {
            let Some((mean, sd)) = run.rolling_stats(rule.key) else {
                continue;
            };
            let Some(latest) = run.latest(rule.key) else {
                continue;
            };
            if !latest.is_finite() || !mean.is_finite() || sd <= 1e-9 {
                continue; // no spread yet: a flat series has no baseline
            }
            let off = (latest - mean) / sd;
            let bad = if rule.lower_better { off > 2.0 } else { off < -2.0 };
            if bad {
                alerts.push(Alert {
                    severity: AlertSeverity::Warn,
                    title: rule.title.into(),
                    detail: format!(
                        "{} = {} vs rolling mean {} ± {} ({} fell outside 2σ)",
                        rule.key,
                        fmt(latest),
                        fmt(mean),
                        fmt(sd),
                        rule.key
                    ),
                });
            }
        }

        // Eval regression is absolute: the best result is the one that matters,
        // so any later drop earns a line however the series is distributed.
        if let (Some(latest_eval), Some(best_eval)) = (run.latest("eval_reward"), run.best("eval_reward")) {
            if latest_eval.is_finite() && best_eval.is_finite() && latest_eval < best_eval {
                let gap = best_eval - latest_eval;
                let severity = if best_eval.abs() > 1e-9 && gap > best_eval.abs() * 0.25 {
                    AlertSeverity::Warn
                } else {
                    AlertSeverity::Ok
                };
                alerts.push(Alert {
                    severity,
                    title: "Eval below best".into(),
                    detail: format!(
                        "latest eval {} vs best {} (−{})",
                        fmt(latest_eval),
                        fmt(best_eval),
                        fmt(gap)
                    ),
                });
            }
        }

        if alerts
            .iter()
            .all(|a| a.severity == AlertSeverity::Ok && a.title != "Trainer stopped writing")
        {
            alerts.push(Alert {
                severity: AlertSeverity::Ok,
                title: "All clear".into(),
                detail: format!("no metric beyond 2σ of its own rolling mean over {iters} iterations"),
            });
        }
        alerts.sort_by(|a, b| b.severity.cmp(&a.severity));
        alerts
    }

    pub(crate) fn kpi_strip(&mut self, ui: &mut egui::Ui) {
        // Find primary run (newest selected run inside the active tab)
        let mut primary_id: Option<String> = None;
        for (id, run) in self.runs.iter().rev() {
            if self.run_is_selected(id, run) {
                primary_id = Some(id.clone());
                break;
            }
        }
        let Some(pid) = primary_id else {
            ui.label(egui::RichText::new("No visible runs for KPIs").weak());
            return;
        };
        let Some(run) = self.runs.get(&pid) else {
            return;
        };
        let stale_secs = self
            .last_update
            .get(&pid)
            .map(|t| t.elapsed().as_secs())
            .unwrap_or(u64::MAX);
        let is_stale = run.is_live() && stale_secs > 30;

        ui.label(egui::RichText::new(format!("Source run: {pid}")).small().weak());
        ui.add_space(4.0);
        // A wrapped row's minimum width is the sum of its children, so the KPI
        // cards sit inside a bounded scroll area; otherwise thirteen tiles
        // demand thirteen widths and grow the dashboard off screen.
        let strip_w = ui.available_width();
        egui::ScrollArea::both()
            .id_salt("kpi_strip_scroll")
            .max_width(strip_w)
            .max_height(170.0)
            .show(ui, |ui| {
                ui.set_max_width(strip_w);
                ui.horizontal_wrapped(|ui| {
                        let kpis = vec![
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
                    for (label, key, mode) in kpis {
                        let (val_str, color) = match mode {
                            "iters" => (run.records.len().to_string(), egui::Color32::from_gray(200)),
                            "steps" => (
                                run.total_env_steps()
                                    .map(|v| format!("{:.1}M", v / 1e6))
                                    .or_else(|| run.total_env_steps().map(|v| format!("{:.0}k", v / 1e3)))
                                    .unwrap_or_else(|| "—".into()),
                                egui::Color32::from_gray(200),
                            ),
                            "sps" => (
                                run.mean_sps().map(fmt).unwrap_or_else(|| "—".into()),
                                egui::Color32::from_gray(200),
                            ),
                            "wall" => (
                                fmt_duration(run.last_elapsed()),
                                egui::Color32::from_gray(200),
                            ),
                            "best" => {
                                if let Some(v) = run.best(key) {
                                    (
                                        fmt(v),
                                        if v >= 0.0 { egui::Color32::from_rgb(115, 217, 134) } else { egui::Color32::from_rgb(242, 154, 51) },
                                    )
                                } else { ("—".into(), egui::Color32::GRAY) }
                            }
                            _ => {
                                if let Some(v) = run.latest(key) {
                                    let c = if key == "crash_rate" {
                                        if v > 0.1 { egui::Color32::from_rgb(242, 115, 102) } else if v > 0.05 { egui::Color32::from_rgb(242, 204, 77) } else { egui::Color32::from_rgb(115, 217, 134) }
                                    } else if key == "mean_reward_per_step" || key == "eval_reward" {
                                        if v >= 0.0 { egui::Color32::from_rgb(115, 217, 134) } else { egui::Color32::from_rgb(242, 154, 51) }
                                    } else { egui::Color32::from_gray(220) };
                                    if key == "crash_rate" { (format!("{:.1}%", v * 100.0), c) } else { (fmt(v), c) }
                                } else { ("—".into(), egui::Color32::GRAY) }
                            }
                        };
                        egui::Frame::group(ui.style()).inner_margin(8.0).show(ui, |ui| {
                            ui.set_min_width(118.0);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(label).small().weak());
                                    if is_stale && label.contains("Reward") {
                                        ui.label(egui::RichText::new("STALE").small().color(egui::Color32::YELLOW));
                                    }
                                });
                                ui.label(egui::RichText::new(&val_str).strong().monospace().color(color));
                                if !key.is_empty() && mode != "best" {
                                    let sp = run.sparkline(key, 20);
                                    if !sp.is_empty() {
                                        let minv = sp.iter().copied().fold(f64::INFINITY, f64::min);
                                        let maxv = sp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                        let span = (maxv - minv).max(1e-9);
                                        let (rect, _) = ui.allocate_exact_size(egui::vec2(96.0, 14.0), egui::Sense::hover());
                                        let painter = ui.painter();
                                        for i in 0..sp.len().saturating_sub(1) {
                                            let x1 = rect.left() + (i as f32 / (sp.len() - 1).max(1) as f32) * rect.width();
                                            let x2 = rect.left() + ((i + 1) as f32 / (sp.len() - 1).max(1) as f32) * rect.width();
                                            let y1 = rect.bottom() - ((sp[i] - minv) / span) as f32 * rect.height();
                                            let y2 = rect.bottom() - ((sp[i + 1] - minv) / span) as f32 * rect.height();
                                            painter.line_segment([egui::pos2(x1, y1), egui::pos2(x2, y2)], egui::Stroke::new(1.0, color));
                                        }
                                    }
                                }
                            });
                        });
                }
            });
        });
        if let Some(exp) = &self.kpi_expanded.clone() {
            ui.separator();
            egui::CollapsingHeader::new(format!("KPI Detail: {}", exp)).id_salt(("kpi_detail", exp.clone())).show(ui, |ui| {
                if let Some(r) = self.runs.get(&pid) {
                    let series = r.series_for(exp, XMode::Iteration);
                    if !series.is_empty() {
                        ui.label(format!(
                            "Points: {} | Min: {} | Max: {} | Last: {}",
                            series.len(),
                            fmt(series.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)),
                            fmt(series
                                .iter()
                                .map(|p| p[1])
                                .fold(f64::NEG_INFINITY, f64::max)),
                            fmt(series.last().map(|p| p[1]).unwrap_or(0.0))
                        ));
                    } else {
                        ui.label("No data");
                    }
                }
            });
        }
    }

    pub(crate) fn table_panel(&mut self, ui: &mut egui::Ui) {
        let key = self.metric_key();
        let label = self.metric_label();
        ui.heading(format!("Metrics table — {}", label));
        ui.separator();
        egui::ScrollArea::both().id_salt(("metrics_table_scroll", self.metric_key())).show(ui, |ui| {
            egui::Grid::new(("metrics_table", self.metric_key()))
                .striped(true)
                .spacing([16.0, 4.0])
                .show(ui, |ui| {
                    for h in [
                        "run",
                        "status",
                        "iters",
                        "latest",
                        "best",
                        "final",
                        "wall",
                        "env steps",
                        "avg SPS",
                    ] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    let rows: Vec<String> = self.runs.keys().cloned().collect();
                    for id in rows {
                        let Some(run) = self.runs.get(&id) else {
                            continue;
                        };
                        if !self.run_is_selected(&id, run) {
                            continue;
                        }
                        let series = run.series_for(key, XMode::Iteration);
                        let latest = series.last().map(|p| p[1]);
                        let best = series.iter().map(|p| p[1]).fold(f64::NAN, f64::max);
                        let best_v = if best.is_nan() { None } else { Some(best) };
                        ui.monospace(friendly_run_short(&id));
                        ui.label(run.status());
                        ui.label(run.records.len().to_string());
                        ui.label(latest.map(fmt).unwrap_or_else(|| "—".into()));
                        ui.label(best_v.map(fmt).unwrap_or_else(|| "—".into()));
                        ui.label(latest.map(fmt).unwrap_or_else(|| "—".into()));
                        ui.label(fmt_duration(run.last_elapsed()));
                        ui.label(
                            run.total_env_steps()
                                .map(|v| format!("{v:.0}"))
                                .unwrap_or_else(|| "—".into()),
                        );
                        ui.label(
                            run.mean_sps()
                                .map(|v| format!("{v:.0}"))
                                .unwrap_or_else(|| "—".into()),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    pub(crate) fn bar_panel(&mut self, ui: &mut egui::Ui) {
        let key = self.metric_key();
        let label = self.metric_label();
        ui.heading(format!("Bar chart — {}", label));
        ui.separator();
        let mut bars: Vec<(String, f64, egui::Color32)> = Vec::new();
        let mut i = 0;
        for (id, run) in self.runs.iter() {
            if !self.run_is_selected(id, run) {
                continue;
            }
            let series = run.series_for(key, XMode::Iteration);
            if let Some(last) = series.last() {
                bars.push((id.clone(), last[1], PALETTE[i % PALETTE.len()]));
                i += 1;
            }
        }
        if bars.is_empty() {
            ui.label(egui::RichText::new("No data").weak());
            return;
        }
        let max_v = bars
            .iter()
            .map(|(_, v, _)| v.abs())
            .fold(0.0f64, f64::max)
            .max(1e-9);
        egui::ScrollArea::vertical().id_salt(("bar_scroll", self.metric_key())).show(ui, |ui| {
            for (name, val, color) in &bars {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(Self::short_id(&friendly_run_short(name))).monospace().small());
                    let w = ui.available_width() * 0.6;
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(w, 18.0), egui::Sense::hover());
                    let painter = ui.painter();
                    let pct = ((val.abs() / max_v) as f32).clamp(0.0, 1.0);
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            rect.min,
                            egui::vec2(rect.width() * pct, rect.height()),
                        ),
                        4.0,
                        *color,
                    );
                    painter.text(
                        rect.right_center() + egui::vec2(4.0, 0.0),
                        egui::Align2::LEFT_CENTER,
                        fmt(*val),
                        egui::FontId::proportional(11.0),
                        egui::Color32::from_gray(200),
                    );
                });
            }
        });
    }

    pub(crate) fn scatter_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Scatter");
            ui.label(egui::RichText::new("Latest Reward vs Env Steps").weak());
        });
        ui.separator();
        let mut pts: Vec<(f64, f64, String, egui::Color32)> = Vec::new();
        let mut i = 0;
        for (id, run) in self.runs.iter() {
            if !self.run_is_selected(id, run) {
                continue;
            }
            let steps = run.total_env_steps().unwrap_or(0.0);
            let reward = run
                .series_for("mean_reward_per_step", XMode::Iteration)
                .last()
                .map(|p| p[1])
                .unwrap_or(0.0);
            pts.push((steps, reward, id.clone(), PALETTE[i % PALETTE.len()]));
            i += 1;
        }
        if pts.is_empty() {
            ui.label(egui::RichText::new("No data").weak());
            return;
        }
        let mut hover: Option<egui_plot::PlotPoint> = None;
        Plot::new(("scatter_plot", self.metric_key()))
            .legend(Legend::default())
            .x_axis_label("Env steps")
            .y_axis_label("Reward / step")
            .show(ui, |plot_ui| {
                for (x, y, name, color) in &pts {
                    plot_ui.points(
                        Points::new(name.clone(), PlotPoints::new(vec![[*x, *y]]))
                            .color(*color)
                            .radius(7.0)
                            .filled(true),
                    );
                }
                hover = plot_ui.pointer_coordinate();
            });
        if let Some(p) = hover {
            ui.label(
                egui::RichText::new(format!("cursor → steps {} · reward {}", fmt(p.x), fmt(p.y)))
                    .monospace()
                    .weak(),
            );
        }
    }
}
