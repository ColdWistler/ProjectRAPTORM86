use std::collections::BTreeMap;

use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Line, LineStyle, Plot, PlotPoints, Points, Polygon, VLine};

use crate::app::DashApp;
use crate::model::*;
use crate::{best_so_far, fmt, fmt_duration, log10_pts, lower_is_better, smooth, value_color, CKPT_MARKER, EVAL_MARKER, METRICS, PALETTE};

impl DashApp {
    pub(crate) fn plot_panel(&mut self, ui: &mut egui::Ui) {
        let key = self.metric_key();
        let label = self.metric_label();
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
            items.push(SeriesItem {
                name: id.clone(),
                color,
                pts,
                dashed: false,
                width: 2.0,
            });
            if self.show_best && !best.is_empty() {
                items.push(SeriesItem {
                    name: format!("{id} best-so-far"),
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
                    items.push(SeriesItem {
                        name: mid.clone(),
                        color,
                        pts,
                        dashed: false,
                        width: 2.0,
                    });
                    if self.show_best && !best.is_empty() {
                        items.push(SeriesItem {
                            name: format!("{mid} best-so-far"),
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

        if self.show_summary {
            self.summary_table(ui);
            ui.separator();
        }

        ui.horizontal(|ui| {
            ui.heading(label);
            let total = items.len() + bands.len();
            if total == 0 {
                ui.label(
                    egui::RichText::new("  no visible data — tick a run on the left (or train!)")
                        .weak(),
                );
            } else {
                ui.label(
                    egui::RichText::new(format!("  {} item(s) · x = {}", total, mode.label()))
                        .weak(),
                );
            }
        });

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
        let _plot_resp = Plot::new("metrics")
            .legend(Legend::default())
            .x_axis_label(mode.label())
            .y_axis_label(y_axis_label)
            .show(ui, |plot_ui| {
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
                        Points::new(format!("{id} eval"), PlotPoints::from(pts))
                            .color(*color)
                            .radius(4.0)
                            .filled(true),
                    );
                }
                hover = plot_ui.pointer_coordinate();
            });

        if let Some(p) = hover {
            ui.label(
                egui::RichText::new(format!("Crosshair @ {} × {}", fmt(p.x), fmt(p.y)))
                    .monospace()
                    .weak(),
            );
            egui::ScrollArea::vertical()
                .max_height(150.0)
                .show(ui, |ui| {
                    egui::Grid::new("crosshair_values")
                        .striped(true)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            ui.strong("Series");
                            ui.strong("Value");
                            ui.end_row();
                            for (name, color, pts) in &all_series_for_hover {
                                // Find nearest point by x
                                if let Some(best) = pts.iter().min_by(|a, b| {
                                    ((a[0] - p.x).abs())
                                        .partial_cmp(&((b[0] - p.x).abs()))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                }) {
                                    ui.colored_label(*color, name);
                                    ui.label(fmt(best[1]));
                                    ui.end_row();
                                }
                            }
                        });
                });
        } else {
            ui.label(
                egui::RichText::new(
                    "Hover for crosshair values across all series • drag to pan • scroll to zoom",
                )
                .weak()
                .small(),
            );
        }

        // Latest-value strip for the visible runs.
        if !shown_runs.is_empty() {
            ui.separator();
            ui.label(egui::RichText::new("Latest values").strong());
            ui.horizontal_wrapped(|ui| {
                for (id, color, v) in &shown_runs {
                    ui.colored_label(*color, format!("{id}: {}", fmt(*v)));
                }
            });
        }

        // Run details for the first visible run (its manifest).
        if let Some((id, _, _)) = shown_runs.first() {
            if let Some(run) = self.runs.get(id) {
                if let Some(m) = &run.manifest {
                    ui.separator();
                    ui.collapsing(format!("Details · {id}"), |ui| {
                        ui.monospace(format!(
                            "status    {}\nstarted   {}\nended     {}\nalgo      {}\nbackend   {}\ngit       {}",
                            m.status.as_deref().unwrap_or("?"),
                            m.started_utc.as_deref().unwrap_or("?"),
                            m.ended_utc.as_deref().unwrap_or("—"),
                            m.algo.as_deref().unwrap_or("?"),
                            m.backend.as_deref().unwrap_or("?"),
                            m.git_commit.as_deref().unwrap_or("—"),
                        ));
                    });
                }
            }
        }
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

        egui::CollapsingHeader::new("Run summary")
            .default_open(true)
            .show(ui, |ui| {
                egui::Grid::new("run_summary")
                    .striped(true)
                    .spacing([14.0, 4.0])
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

                            ui.monospace(id);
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

        egui::ScrollArea::both().show(ui, |ui| {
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
                                if v >= 0.0 {
                                    egui::Color32::from_rgb(115, 217, 134)
                                } else {
                                    egui::Color32::from_rgb(242, 154, 51)
                                },
                            )
                        } else {
                            ("—".into(), egui::Color32::GRAY)
                        }
                    }
                    _ => {
                        if let Some(v) = run.latest(key) {
                            let c = if key == "crash_rate" {
                                if v > 0.1 {
                                    egui::Color32::from_rgb(242, 115, 102)
                                } else if v > 0.05 {
                                    egui::Color32::from_rgb(242, 204, 77)
                                } else {
                                    egui::Color32::from_rgb(115, 217, 134)
                                }
                            } else if key == "mean_reward_per_step" || key == "eval_reward" {
                                if v >= 0.0 {
                                    egui::Color32::from_rgb(115, 217, 134)
                                } else {
                                    egui::Color32::from_rgb(242, 154, 51)
                                }
                            } else {
                                egui::Color32::from_gray(220)
                            };
                            if key == "crash_rate" {
                                (format!("{:.1}%", v * 100.0), c)
                            } else {
                                (fmt(v), c)
                            }
                        } else {
                            ("—".into(), egui::Color32::GRAY)
                        }
                    }
                };
                let frame = egui::Frame::group(ui.style()).inner_margin(6.0);
                frame.show(ui, |ui| {
                    ui.set_min_width(110.0);
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(label).small().weak());
                            if is_stale && label.contains("Reward") {
                                ui.label(
                                    egui::RichText::new("STALE")
                                        .small()
                                        .color(egui::Color32::YELLOW),
                                );
                            }
                        });
                        ui.label(
                            egui::RichText::new(&val_str)
                                .strong()
                                .monospace()
                                .color(color),
                        );
                        // mini sparkline
                        if !key.is_empty() && mode != "best" {
                            let sp = run.sparkline(key, 20);
                            if !sp.is_empty() {
                                let minv = sp.iter().copied().fold(f64::INFINITY, f64::min);
                                let maxv = sp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                let span = (maxv - minv).max(1e-9);
                                let w = 90.0f32;
                                let h = 16.0f32;
                                let (rect, _) =
                                    ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
                                let painter = ui.painter();
                                for i in 0..sp.len().saturating_sub(1) {
                                    let x1 = rect.left()
                                        + (i as f32 / (sp.len() - 1).max(1) as f32) * rect.width();
                                    let x2 = rect.left()
                                        + ((i + 1) as f32 / (sp.len() - 1).max(1) as f32)
                                            * rect.width();
                                    let y1 = rect.bottom()
                                        - ((sp[i] - minv) / span) as f32 * rect.height();
                                    let y2 = rect.bottom()
                                        - ((sp[i + 1] - minv) / span) as f32 * rect.height();
                                    painter.line_segment(
                                        [egui::pos2(x1, y1), egui::pos2(x2, y2)],
                                        egui::Stroke::new(1.0, color),
                                    );
                                }
                            }
                        }
                    });
                });
                ui.add_space(2.0);
            }
            ui.label(egui::RichText::new(format!("· {}", pid)).small().weak());
        });
        if let Some(exp) = &self.kpi_expanded.clone() {
            ui.separator();
            ui.collapsing(format!("KPI Detail: {}", exp), |ui| {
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
        egui::ScrollArea::both().show(ui, |ui| {
            egui::Grid::new("metrics_table")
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
                        ui.monospace(&id);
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
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (name, val, color) in &bars {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(name).monospace().small());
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
        Plot::new("scatter")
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
