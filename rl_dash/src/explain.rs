//! Explain tab for rl_dash — decision trace rationale, attribution heatmaps,
//! counterfactuals, and conformance violations.

pub mod charts;
pub mod episode;
pub mod tree_view;

use crate::flight::obs;
use crate::flight::reader::{self, EpisodeMeta};
use crate::flight::wire::Sample;
use crate::model::{MetricsRecord, RunModel};
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};
use std::sync::mpsc;

/// Human names of the action dimensions, in the order `action_to_avionics`
/// applies them. A policy with more than four dimensions gets a generic
/// suffix rather than a wrong name.
const ACTION_LABELS: [&str; 4] = ["Roll", "Pitch", "Yaw", "Throttle"];

/// How many notable decisions the timeline shows.
const NOTABLE_TOP_N: usize = 5;

/// Explain tab state and UI.
pub struct ExplainTab {
    /// Checkpoint directory path. Seeded from the run's manifest on first
    /// display; the user's own edit wins from then on.
    checkpoint_dir: String,
    checkpoint_dir_edited: bool,
    /// Record index holding the decision trace being explained.
    selected_iteration: Option<usize>,
    /// Episode whose replay file is exported / explained.
    selected_episode: Option<u32>,
    /// Selected action dimension (0=roll, 1=pitch, 2=yaw, 3=throttle).
    action_dim: usize,
    /// IG steps for heatmap computation.
    ig_steps: usize,
    /// Outcome of the last export, shown next to the button.
    status: Option<String>,
    /// Pending heatmap computation results.
    heatmap_rx: Option<mpsc::Receiver<HeatmapMsg>>,
    /// Last heatmap failure, shown in the panel.
    heatmap_error: Option<String>,
    /// Observation the counterfactual patches are applied to (normalized).
    counterfactual_base: Option<Vec<f32>>,
    /// Policy mean before the patches, for a before/after comparison.
    counterfactual_before: Option<Vec<f32>>,
    /// Counterfactual failure reason.
    counterfactual_error: Option<String>,
    /// Run directory the current selection belongs to.
    active_run_dir: Option<std::path::PathBuf>,
    /// Memoized `heatmap_blocked_reason` for the current selection.
    blocked_cache: BlockedReasonCache,
    /// Currently computing heatmap.
    computing_heatmap: bool,
    /// Heatmap data cache.
    heatmap_data: Option<HeatmapData>,
    /// Counterfactual patches (channel index -> value).
    counterfactual_patches: Vec<(usize, f64)>,
    /// Counterfactual result cache.
    counterfactual_result: Option<Vec<f32>>,
    /// Ontology file path; `"embedded"` (or empty) selects the built-in one.
    ontology_path: String,
    /// Last ontology binding failure, shown in the header.
    ontology_error: Option<String>,
    /// Ontology bound to the current run's feature set.
    bound_ontology: Option<rl_agent::ontology::BoundOntology>,
    /// `(ontology_path, feature_names)` the current binding was computed for.
    bound_key: Option<(String, Vec<String>)>,
    /// Selected heatmap cell `(row, action dim)`; cleared on a new
    /// computation, when the episode changes, and on a fresh result.
    selected_cell: Option<(usize, usize)>,
    /// Collapsed tree node ids in the decision tree panel.
    tree_collapsed: std::collections::BTreeSet<String>,
    /// Replay frames of the card's episode, loaded once and keyed by
    /// episode: `(episode, frames)`.
    card_frames: Option<(u32, Vec<Sample>)>,
}

/// Result of a heatmap computation, passed from the worker thread.
///
/// The engine is loaded inside the worker because Burn tensors are not `Send`,
/// so a `Result` message is the only thing that crosses the thread boundary.
enum HeatmapMsg {
    Ok {
        /// One row per observation, one summed IG cell per action dimension.
        data: Vec<Vec<f32>>,
        /// Full per-channel IG attribution, `[step][dim][channel]`.
        full: Vec<Vec<Vec<f32>>>,
        /// Channel names, the order of `full`'s last axis.
        feature_names: Vec<String>,
        /// Episode the attribution was computed for.
        episode: u32,
        /// IG integration steps used.
        ig_steps: usize,
        /// Action-dimension labels, index-aligned with each row.
        action_labels: Vec<String>,
        /// Episode step of each row, so the grid can label them.
        row_steps: Vec<u32>,
    },
    Err(String),
}

/// Heatmap data for rendering: one summed-IG cell per (step, action dim),
/// plus the full per-channel vectors the summed cells were collapsed from.
#[derive(Clone)]
pub(crate) struct HeatmapData {
    pub(crate) data: Vec<Vec<f32>>,
    /// `[step][dim][channel]` full IG attributions.
    pub(crate) full: Vec<Vec<Vec<f32>>>,
    /// Channel order of `full`'s last axis.
    pub(crate) feature_names: Vec<String>,
    pub(crate) episode: u32,
    pub(crate) ig_steps: usize,
    /// Column labels, index-aligned with each row.
    pub(crate) action_labels: Vec<String>,
    /// Row labels, index-aligned with `data`.
    pub(crate) row_steps: Vec<u32>,
}

impl ExplainTab {
    pub fn new() -> Self {
        Self {
            checkpoint_dir: "checkpoints".to_string(),
            checkpoint_dir_edited: false,
            selected_iteration: None,
            selected_episode: None,
            action_dim: 1, // pitch by default
            ig_steps: 20,
            status: None,
            heatmap_rx: None,
            heatmap_error: None,
            counterfactual_base: None,
            counterfactual_before: None,
            counterfactual_error: None,
            active_run_dir: None,
            blocked_cache: BlockedReasonCache::default(),
            computing_heatmap: false,
            heatmap_data: None,
            counterfactual_patches: Vec::new(),
            counterfactual_result: None,
            ontology_path: "embedded".into(),
            ontology_error: None,
            bound_ontology: None,
            bound_key: None,
            selected_cell: None,
            tree_collapsed: std::collections::BTreeSet::new(),
            card_frames: None,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        self.sync_selection(run);
        self.sync_ontology(run);
        egui::ScrollArea::vertical().show(ui, |ui| {
            self.render_header(ui, run);
            ui.separator();
            self.render_overview(ui, run);
            ui.separator();
            // Main area: heatmap and decision tree side by side if wide enough.
            let available = ui.available_width();
            if available >= 1000.0 {
                ui.columns(2, |cols| {
                    self.render_heatmap(&mut cols[0], run);
                    self.render_decision_tree(&mut cols[1], run);
                });
            } else {
                self.render_heatmap(ui, run);
                self.render_decision_tree(ui, run);
            }
            self.render_timeline(ui, run);
            self.render_details(ui, run);
        });
    }

    /// Seed the selections the UI shows from the run itself.
    ///
    /// A trace's own indices and the episodes on disk are the source of truth;
    /// holding `None` until the user picks explicitly means the tab starts on
    /// the newest available trace and the first stored episode.
    fn sync_selection(&mut self, run: Option<&RunModel>) {
        let new_dir = run.map(|r| r.dir.clone());
        if self.active_run_dir != new_dir {
            // Another run's episode files must not back the decision card.
            self.card_frames = None;
        }
        self.active_run_dir = new_dir;
        if self.selected_iteration.is_none() {
            self.selected_iteration = run.and_then(latest_trace_index);
        }
        if self.selected_episode.is_none() {
            self.selected_episode = run
                .and_then(episodes_of)
                .and_then(|eps| eps.first().map(|e| e.episode));
        }
        if !self.checkpoint_dir_edited {
            if let Some(dir) = run.and_then(default_checkpoint_dir) {
                self.checkpoint_dir = dir;
            }
        }
    }

    /// Bind the ontology to the current run's feature set, once per
    /// `(ontology_path, names)` pair.
    ///
    /// No run clears everything; empty names keep the flat channel list and
    /// say why; a binding failure stores the message and clears the tree —
    /// the UI never falls back to a guessed tree.
    fn sync_ontology(&mut self, run: Option<&RunModel>) {
        let Some(run) = run else {
            self.bound_ontology = None;
            self.bound_key = None;
            self.ontology_error = None;
            return;
        };
        let names = feature_names_for_run(run, &self.checkpoint_dir);
        if names.is_empty() {
            self.bound_ontology = None;
            self.bound_key = None;
            self.ontology_error =
                Some("no feature names in this run; showing flat channels".to_string());
            return;
        }
        let key = (self.ontology_path.clone(), names.clone());
        if self.bound_key.as_ref() == Some(&key) {
            return;
        }
        match bind_ontology_for_path(&self.ontology_path, &names) {
            Ok(bound) => {
                self.bound_ontology = Some(bound);
                self.ontology_error = None;
            }
            Err(e) => {
                self.bound_ontology = None;
                self.ontology_error = Some(e);
            }
        }
        self.bound_key = Some(key);
    }

    /// Set the focused cell, sync the action dimension, and clear collapse state.
    fn set_focus(&mut self, row: usize, dim: usize) {
        self.selected_cell = Some((row, dim));
        self.action_dim = dim;
        self.tree_collapsed.clear();
    }

    /// Index of the trace sample to show in Quick Rationale.
    ///
    /// If a heatmap cell is focused, match its rollout step to the trace's
    /// `sample_steps`; otherwise return the newest available sample.
    fn focused_sample_index(&self, trace: &crate::model::DecisionTrace) -> Option<usize> {
        if let Some((row, _)) = self.selected_cell {
            if let Some(h) = &self.heatmap_data {
                if let Some(&step) = h.row_steps.get(row) {
                    return trace
                        .sample_steps
                        .iter()
                        .position(|&s| s == u64::from(step));
                }
            }
        }
        trace
            .sample_steps
            .len()
            .min(trace.topk_features.len())
            .checked_sub(1)
    }

    fn render_header(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.horizontal_wrapped(|ui| {
            let label = run
                .and_then(|r| r.manifest.as_ref())
                .and_then(|m| m.run_id.clone())
                .or_else(|| run.map(|r| r.dir.display().to_string()))
                .unwrap_or_else(|| "no run selected".to_string());
            ui.label(format!("Run: {label}"));
            ui.separator();

            ui.label("Checkpoint dir:");
            let resp = ui.text_edit_singleline(&mut self.checkpoint_dir);
            if resp.changed() {
                self.checkpoint_dir_edited = true;
            }
            ui.separator();

            ui.label("Ontology:");
            ui.text_edit_singleline(&mut self.ontology_path);
            ui.separator();

            if let Some(run) = run {
                let records: Vec<usize> = run
                    .records
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.decision_trace.is_some())
                    .map(|(i, _)| i)
                    .collect();
                if records.is_empty() {
                    ui.label("Decision trace: none in this run");
                } else {
                    let iters: Vec<String> = records
                        .iter()
                        .map(|&i| format!("iteration {}", run.records[i].iteration))
                        .collect();
                    let chosen = self.selected_iteration.unwrap_or(*records.last().unwrap());
                    egui::ComboBox::from_id_salt("explain_iteration")
                        .selected_text(
                            records
                                .iter()
                                .position(|&i| i == chosen)
                                .map(|p| iters[p].clone())
                                .unwrap_or_else(|| "select".to_string()),
                        )
                        .show_ui(ui, |ui| {
                            for (pos, &idx) in records.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.selected_iteration,
                                    Some(idx),
                                    &iters[pos],
                                );
                            }
                        });
                }
                ui.separator();

                let episodes = episodes_of(run).unwrap_or_default();
                if !episodes.is_empty() {
                    let episode_before = self.selected_episode;
                    egui::ComboBox::from_id_salt("explain_episode")
                        .selected_text(format!("Episode {}", self.selected_episode.unwrap_or(0)))
                        .show_ui(ui, |ui| {
                            for meta in &episodes {
                                ui.selectable_value(
                                    &mut self.selected_episode,
                                    Some(meta.episode),
                                    format!("Episode {} ({} steps)", meta.episode, meta.steps),
                                );
                            }
                        });
                    // A different episode invalidates the selected cell: it
                    // pointed into the old episode's grid.
                    if self.selected_episode != episode_before {
                        self.selected_cell = None;
                    }
                    ui.separator();
                }
            }

            ui.label("Action dim:");
            let labels = action_labels_for(self.heatmap_data.as_ref());
            let selected_text = labels
                .get(self.action_dim)
                .cloned()
                .unwrap_or_else(|| action_label(self.action_dim));
            let has_focused_row = self.selected_cell.map(|(r, _)| r).is_some();
            egui::ComboBox::from_id_salt("explain_action_dim")
                .selected_text(selected_text)
                .show_ui(ui, |ui| {
                    for (dim, label) in labels.iter().enumerate() {
                        if ui.selectable_label(self.action_dim == dim, label).clicked() {
                            if has_focused_row {
                                if let Some((row, _)) = self.selected_cell {
                                    self.set_focus(row, dim);
                                }
                            } else {
                                self.action_dim = dim;
                                self.selected_cell = None;
                                self.tree_collapsed.clear();
                            }
                        }
                    }
                });
            ui.separator();

            ui.label("IG steps:");
            ui.add(
                egui::DragValue::new(&mut self.ig_steps)
                    .range(10..=100)
                    .speed(1),
            );
            ui.separator();

            // Heavy attribution needs both the checkpoint and the stored
            // observations. Saying why the button is off beats a run that
            // silently produces nothing.
            let blocked = self.blocked_reason(run);
            let enabled = blocked.is_none() && !self.computing_heatmap;
            let button = egui::Button::new(if self.computing_heatmap {
                "Computing..."
            } else {
                "Compute Heatmap"
            });
            if ui.add_enabled(enabled, button).clicked() {
                self.spawn_heatmap_computation();
            }
            if let Some(reason) = blocked {
                ui.colored_label(egui::Color32::GRAY, reason);
            }

            if ui.button("Export Report").clicked() {
                self.export_report(ui.ctx(), run);
            }
            if let Some(status) = &self.status {
                ui.label(status);
            }
        });

        if let Some(bound) = &self.bound_ontology {
            ui.label(format!(
                "Ontology bound: {} ({} channels)",
                bound.version(),
                bound.channel_count()
            ));
        } else if let Some(err) = &self.ontology_error {
            ui.colored_label(egui::Color32::LIGHT_RED, format!("Ontology: {err}"));
        }
    }

    fn render_overview(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.heading("Episode Overview");
        let Some(run) = run else {
            ui.label("No run selected.");
            return;
        };
        let Some(episode) = self.selected_episode else {
            ui.label("Select an episode.");
            return;
        };
        self.ensure_card_frames(run, episode);
        let Some((_, frames)) = &self.card_frames else {
            ui.label(format!("no replay frames for episode {episode}"));
            return;
        };
        if frames.is_empty() {
            ui.label(format!("no replay frames for episode {episode}"));
            return;
        }

        let overview = crate::explain::episode::episode_overview(frames);
        ui.label(format!(
            "{} steps · {:.1} s · {} · phases {}/{}/{}",
            overview.steps,
            overview.duration_s,
            overview.outcome.label(),
            overview.phase_counts[0],
            overview.phase_counts[1],
            overview.phase_counts[2]
        ));

        // Violations
        let violations = episode_violations(run, episode, frames);
        if violations.is_empty() {
            ui.label("no violations in this episode");
        } else {
            let mut counts: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for (_, rule) in violations {
                *counts.entry(rule).or_insert(0) += 1;
            }
            let counts_vec: Vec<(String, usize)> = counts.into_iter().collect();
            let n = counts_vec.len();
            let bars = charts::violation_bars(&counts_vec);
            ui.label(format!("violations in this episode ({n})"));
            charts::draw_bars(ui, "overview_violations", &bars, ui.available_width());
        }

        // Concept reliance trend (moved from quick rationale)
        if let Some(bound) = &self.bound_ontology {
            let names = feature_names_for_run(run, &self.checkpoint_dir);
            let trends = crate::explain::concept_trend(run, bound, &names);
            if trends.is_empty() {
                ui.label("no decision traces in this run");
            } else {
                ui.collapsing(
                    "Concept reliance — top-k trace, taken action (all dims) — partial",
                    |ui| {
                        let plot_id = egui::Id::new("concept_trend_plot");
                        egui_plot::Plot::new(plot_id).show(ui, |plot_ui| {
                            for trend in &trends {
                                plot_ui.line(
                                    egui_plot::Line::new(
                                        &trend.concept,
                                        egui_plot::PlotPoints::new(trend.points.clone()),
                                    )
                                    .name(&trend.concept),
                                );
                            }
                        });
                    },
                );
            }
        }
    }

    fn render_quick_rationale(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.collapsing("Quick Rationale (from telemetry)", |ui| {
            let trace = run
                .and_then(|r| self.selected_iteration.and_then(|i| r.records.get(i)))
                .and_then(|r| r.decision_trace.as_ref());
            let Some(trace) = trace else {
                ui.label("Select an iteration with a decision trace to see top features.");
                return;
            };
            // The trace's top-k is PARTIAL and JOINT: it ranks the taken
            // action's log-prob summed over all dims, so only the top-k
            // channels appear. IG below is the COMPLETE per-dim attribution;
            // the two are never rendered as each other.
            ui.label("top-k trace, taken action (all dims) — partial");
            let names = run
                .map(|r| feature_names_for_run(r, &self.checkpoint_dir))
                .unwrap_or_default();
            let bound = self.bound_ontology.as_ref();
            let sample_idx = self.focused_sample_index(trace);
            let Some(sample_idx) = sample_idx else {
                ui.label("Select an iteration with a decision trace to see top features.");
                return;
            };
            let step = trace
                .sample_steps
                .get(sample_idx)
                .copied()
                .unwrap_or_default();
            ui.label(format!("Step {step}"));
            if let (Some(bound), Some(rows)) = (bound, trace.topk_features.get(sample_idx)) {
                let tree = ontology_view::sample_tree(bound, &names, rows);
                for line in ontology_view::ranked_concept_lines(&tree, 3) {
                    ui.label(format!("  concept: {line}"));
                }
            }
            let topk = trace
                .topk_features
                .get(sample_idx)
                .cloned()
                .unwrap_or_default();
            let mut rows = charts::trace_driver_bars(&topk, &names, 5);
            if let Some(bound) = bound {
                for (k, row) in rows.iter_mut().enumerate() {
                    if let Some((idx, _)) = topk.get(k) {
                        row.note =
                            format!("  [{}]", ontology_view::driver_path(bound, &names, *idx));
                    }
                }
            }
            charts::draw_bars(ui, "quick_rationale_bars", &rows, ui.available_width());
            if let Some(&h) = trace.entropy_per_step.get(sample_idx) {
                ui.label(format!("  entropy {h:.2}"));
            }
            // Gaussian policies log [μ(4), log σ(4)]; label both halves so
            // a number is never printed under the wrong name.
            if let Some(stats) = trace.action_stats.get(sample_idx) {
                let mean: Vec<String> = stats.iter().take(4).map(|v| format!("{v:+.2}")).collect();
                ui.label(format!("  μ [{}]", mean.join(", ")));
                if stats.len() > 4 {
                    let log_sigma: Vec<String> = stats
                        .iter()
                        .skip(4)
                        .take(4)
                        .map(|v| format!("{v:+.2}"))
                        .collect();
                    ui.label(format!("  log σ [{}]", log_sigma.join(", ")));
                }
            }
        });
    }

    fn render_heatmap(&mut self, ui: &mut egui::Ui, _run: Option<&RunModel>) {
        ui.collapsing("Attribution Heatmap (Integrated Gradients)", |ui| {
            if let Some(err) = &self.heatmap_error {
                ui.colored_label(egui::Color32::LIGHT_RED, err);
            }
            // Borrow heatmap data for rendering; track clicked cell to call set_focus after the borrow ends.
            let mut clicked_cell: Option<(usize, usize)> = None;
            if let Some(h) = self.heatmap_data.as_ref() {
                // Name the episode the grid belongs to; a stale grid after
                // an episode switch is visible instead of silent.
                ui.label(format!(
                    "Heatmap for episode {} ({} steps).",
                    h.episode,
                    h.row_steps.len()
                ));
                // One cell per (episode step, action dim): the summed IG
                // attribution of that step for that action.
                let max = h
                    .data
                    .iter()
                    .flatten()
                    .fold(0.0f32, |a, &b| a.max(b.abs()))
                    .max(1e-6);
                let bound = self.bound_ontology.as_ref();
                let action_dim = self.action_dim;
                egui::Grid::new("attribution_heatmap").show(ui, |ui| {
                    // Column header: the action dimension each cell is for.
                    ui.label("step");
                    for label in &h.action_labels {
                        ui.label(egui::RichText::new(label).small().weak());
                    }
                    ui.end_row();
                    for (i, row) in h.data.iter().enumerate() {
                        // Rows are episode steps, not features: `data[i][d]`
                        // is step `row_steps[i]` summarized over features for
                        // action dimension `d`.
                        let step = h
                            .row_steps
                            .get(i)
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("{i}"));
                        ui.label(egui::RichText::new(&step).small().weak());
                        for (d, &v) in row.iter().enumerate() {
                            let t = (v / max).clamp(-1.0, 1.0);
                            let color = if t >= 0.0 {
                                egui::Color32::from_rgb(40, (40.0 + 180.0 * t) as u8, 40)
                            } else {
                                egui::Color32::from_rgb((40.0 + 180.0 * -t) as u8, 40, 40)
                            };
                            let (rect, resp) =
                                ui.allocate_exact_size(egui::vec2(36.0, 16.0), egui::Sense::click());
                            ui.painter().rect_filled(rect, 2.0, color);
                            if self.selected_cell == Some((i, d)) {
                                ui.painter().rect_stroke(
                                    rect,
                                    2.0,
                                    egui::Stroke::new(2.0, egui::Color32::WHITE),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if resp.clicked() {
                                clicked_cell = Some((i, d));
                            }
                            // The tooltip reads only stored values: the cell's
                            // own sum, and the concept roll-up of the full
                            // per-channel vector when an ontology is bound.
                            resp.on_hover_ui(|ui| {
                                let action = h
                                    .action_labels
                                    .get(d)
                                    .cloned()
                                    .unwrap_or_else(|| format!("dim {d}"));
                                ui.label(format!("step {step}, {action}: {v:+.3}"));
                                if let Some(bound) = bound {
                                    if let Some(tree) = ontology_view::card_tree(h, i, d, bound) {
                                        ui.label(format!(
                                            "concepts  net {:+.2}  magnitude {:.2}",
                                            tree.root.net, tree.root.magnitude
                                        ));
                                    }
                                }
                            });
                        }
                        ui.end_row();
                    }
                });
                // Episode-level concept summary bars for the selected action dim.
                // IG here is COMPLETE per action dimension (unlike the
                // partial, joint trace top-k above), so the line says so.
                if let Some(bound) = bound {
                    if let Some(tree) = ontology_view::episode_summary(h, action_dim, bound) {
                        let action = h
                            .action_labels
                            .get(action_dim)
                            .cloned()
                            .unwrap_or_else(|| format!("dim {action_dim}"));
                        ui.label(format!(
                            "integrated gradients, {} steps, episode-mean baseline — {action} command, complete",
                            h.ig_steps
                        ));
                        let total = tree.root.children.len();
                        let bars = charts::concept_bars(&tree, 5);
                        charts::draw_bars(ui, "concept_summary_bars", &bars, ui.available_width());
                        if total > bars.len() {
                            ui.collapsing(
                                format!("+{} more concepts", total - bars.len()),
                                |ui| {
                                    let more_bars = charts::concept_bars(&tree, total);
                                    charts::draw_bars(ui, "concept_summary_bars_more", &more_bars[5..], ui.available_width());
                                },
                            );
                        }
                        if !tree.unmapped.is_empty() {
                            let names: Vec<&str> = tree
                                .unmapped
                                .iter()
                                .map(|(name, _)| name.as_str())
                                .collect();
                            ui.colored_label(
                                egui::Color32::LIGHT_YELLOW,
                                format!("unmapped (not in ontology): {}", names.join(", ")),
                            );
                        }
                    }
                }
            } else if self.computing_heatmap {
                ui.spinner();
                ui.label("Computing attribution…");
            } else {
                ui.label("Select an episode with an obs sidecar, then click Compute Heatmap.");
            }
            // Call set_focus after the immutable borrow of heatmap_data ends.
            if let Some((i, d)) = clicked_cell {
                self.set_focus(i, d);
            }
        });
    }

    fn render_counterfactual(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("Counterfactual Explorer", |ui| {
            let names = self.counterfactual_names();
            ui.horizontal_wrapped(|ui| {
                if ui.button("Zero control surface deflections").clicked() {
                    self.apply_preset(
                        &names,
                        &[
                            "actual_elevator_deg",
                            "actual_aileron_deg",
                            "actual_rudder_deg",
                        ],
                        false,
                    );
                }
                if ui.button("Zero mission features").clicked() {
                    self.apply_preset(&names, &[], true);
                }
                if ui.button("Reset").clicked() {
                    self.counterfactual_patches.clear();
                    self.counterfactual_result = None;
                    self.counterfactual_before = None;
                }
            });

            if let Some(base) = &self.counterfactual_base {
                ui.label("Observation from the obs sidecar:");
                ui.horizontal_wrapped(|ui| {
                    for (i, &v) in base.iter().take(6).enumerate() {
                        ui.label(format!(
                            "{}: {:.2}",
                            names.get(i).cloned().unwrap_or_else(|| format!("f{i}")),
                            v
                        ));
                    }
                });
            }

            for (label, values) in [
                ("before", &self.counterfactual_before),
                ("after", &self.counterfactual_result),
            ] {
                if let Some(values) = values {
                    ui.horizontal(|ui| {
                        ui.label(format!("μ {label}:"));
                        for (i, &v) in values.iter().enumerate() {
                            ui.label(format!(
                                "{} {:.3}",
                                ["roll", "pitch", "yaw", "throttle"][i],
                                v
                            ));
                        }
                    });
                }
            }
            if let Some(e) = &self.counterfactual_error {
                ui.colored_label(egui::Color32::LIGHT_RED, e);
            }
        });
    }

    /// Feature names of the loaded episode's observation.
    fn counterfactual_names(&self) -> Vec<String> {
        self.counterfactual_base
            .as_ref()
            .map(|v| v.len())
            .map(rl_agent::contracts::feature_names_for)
            .unwrap_or_default()
    }

    /// Set the patch set for a preset and recompute the policy mean.
    fn apply_preset(&mut self, names: &[String], targets: &[&str], zero_mission: bool) {
        if names.is_empty() {
            self.counterfactual_error = Some("no stored observation selected".to_string());
            return;
        }
        let mut patches = Vec::new();
        if zero_mission {
            let first_mission = rl_agent::contracts::AVIONICS_CHANNELS;
            if names.len() <= first_mission {
                // An avionics run has no mission channels to zero; saying so
                // beats silently comparing the policy against itself.
                self.counterfactual_error = Some(format!(
                    "this run has no mission channels ({first_mission} feature names, all avionics)"
                ));
                return;
            }
            for i in first_mission..names.len() {
                patches.push((i, 0.0));
            }
        } else {
            for target in targets {
                if let Some(i) = names.iter().position(|n| n == target) {
                    patches.push((i, 0.0));
                }
            }
        }
        self.counterfactual_patches = patches;
        let Some(base) = self.counterfactual_base.clone() else {
            self.counterfactual_error = Some("no stored observation selected".to_string());
            return;
        };
        match self.run_counterfactual(&base) {
            Ok((before, after)) => {
                self.counterfactual_before = Some(before);
                self.counterfactual_result = Some(after);
            }
            Err(e) => self.counterfactual_error = Some(e),
        }
    }

    /// Load the policy once and return both the unpatched and patched means.
    ///
    /// A counterfactual is only meaningful against what the policy would have
    /// done anyway, so both means come from the same engine in one pass.
    fn run_counterfactual(&mut self, base: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let patches: Vec<(usize, f32)> = self
            .counterfactual_patches
            .iter()
            .map(|(i, v)| (*i, *v as f32))
            .collect();
        // The engine is loaded on the calling thread: Burn tensors are not
        // `Send`, so a counterfactual cannot run on the heatmap worker.
        let device = rl_agent::backend::cpu_device();
        let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu>::load(
            std::path::Path::new(&self.checkpoint_dir),
            &device,
            0,
        )
        .map_err(|e| e.to_string())?;
        let before = counterfactual_for(&mut engine, base, &[])?;
        let after = counterfactual_for(&mut engine, base, &patches)?;
        Ok((before, after))
    }

    fn spawn_heatmap_computation(&mut self) {
        let Some((run_dir, episode)) = self.current_run_and_episode() else {
            self.heatmap_error = Some("select a run and an episode first".to_string());
            return;
        };
        let records = match crate::flight::obs::load_obs_episode(&run_dir, episode) {
            Ok(r) if !r.is_empty() => r,
            Ok(_) => {
                self.heatmap_error =
                    Some("the obs sidecar has no records for this episode".to_string());
                return;
            }
            Err(e) => {
                self.heatmap_error = Some(e);
                return;
            }
        };
        let baseline = mean_values(&records);
        // Keep the step of each record next to its values so the grid can
        // label its rows with the observation they came from.
        let row_steps: Vec<u32> = records.iter().map(|r| r.step).collect();
        let obs: Vec<Vec<f32>> = records.iter().map(|r| r.values.clone()).collect();
        self.heatmap_error = None;
        self.heatmap_data = None;
        self.selected_cell = None;
        // The counterfactual works on one observation, so the first record of
        // the episode is the natural base.
        self.counterfactual_base = obs.first().cloned();
        self.counterfactual_patches.clear();
        self.counterfactual_result = None;
        self.counterfactual_before = None;
        self.spawn_heatmap_job(
            std::path::PathBuf::from(&self.checkpoint_dir),
            obs,
            baseline,
            row_steps,
            self.ig_steps,
            episode,
        );
    }

    /// The run directory and episode a heatmap job is being started for.
    fn current_run_and_episode(&self) -> Option<(std::path::PathBuf, u32)> {
        // Set by `sync_selection` when the UI renders; the button and the
        // render share `self`, so this is always populated before use.
        self.active_run_dir.clone().zip(self.selected_episode)
    }

    fn spawn_heatmap_job(
        &mut self,
        checkpoint_dir: std::path::PathBuf,
        obs: Vec<Vec<f32>>,
        baseline: Vec<f32>,
        row_steps: Vec<u32>,
        steps: usize,
        episode: u32,
    ) {
        let (tx, rx) = mpsc::channel();
        self.heatmap_rx = Some(rx);
        self.computing_heatmap = true;
        std::thread::spawn(move || {
            let result = (|| -> Result<HeatmapMsg, String> {
                let device = rl_agent::backend::cpu_device();
                let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu>::load(
                    &checkpoint_dir,
                    &device,
                    0,
                )
                .map_err(|e| e.to_string())?;
                // Every action dimension is attributed: the UI selector picks
                // which one the counterfactual and tooltips focus on, and
                // silently clipping it would drop the dimension the user asked
                // for. Responding with the policy's full width keeps the grid
                // complete and lets the caller report the clamp.
                let action_dim = engine.agent.net_config().action_dim;
                if action_dim == 0 {
                    return Err("policy has no action dimensions".to_string());
                }
                let action_labels = ACTION_LABELS
                    .iter()
                    .chain(std::iter::repeat(&"action"))
                    .take(action_dim)
                    .map(|s| s.to_string())
                    .collect();
                let feature_names = engine.feature_names.clone();
                let mut data = Vec::with_capacity(obs.len());
                let mut full = Vec::with_capacity(obs.len());
                for o in &obs {
                    if o.len() != engine.obs_dim {
                        return Err(format!(
                            "stored observation is {} wide, policy expects {}",
                            o.len(),
                            engine.obs_dim
                        ));
                    }
                    let mut row = Vec::with_capacity(action_dim);
                    // The full per-channel vector is retained alongside its
                    // per-dim sum, so concept roll-ups never lose information
                    // the grid collapsed away.
                    let mut row_full = Vec::with_capacity(action_dim);
                    for d in 0..action_dim {
                        let attr = engine
                            .normalized_ig(o, d, steps, &baseline)
                            .map_err(|e| e.to_string())?;
                        row.push(attr.iter().sum::<f32>());
                        row_full.push(attr);
                    }
                    data.push(row);
                    full.push(row_full);
                }
                Ok(HeatmapMsg::Ok {
                    data,
                    full,
                    feature_names,
                    episode,
                    ig_steps: steps,
                    action_labels,
                    row_steps,
                })
            })();
            let msg = result.unwrap_or_else(HeatmapMsg::Err);
            let _ = tx.send(msg);
        });
    }

    pub fn poll_results(&mut self) {
        let Some(rx) = &self.heatmap_rx else {
            return;
        };
        // Always clears `computing_heatmap`: a job that reports a failure must
        // not leave the button wedged forever.
        match rx.try_recv() {
            Ok(HeatmapMsg::Ok {
                data,
                full,
                feature_names,
                episode,
                ig_steps,
                action_labels,
                row_steps,
            }) => {
                self.heatmap_data = Some(HeatmapData {
                    data,
                    full,
                    feature_names,
                    episode,
                    ig_steps,
                    action_labels,
                    row_steps,
                });
                self.heatmap_error = None;
                self.computing_heatmap = false;
                self.heatmap_rx = None;
                // The fresh grid has no selection yet.
                self.selected_cell = None;
            }
            Ok(HeatmapMsg::Err(e)) => {
                self.heatmap_error = Some(e);
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.heatmap_error = Some("heatmap worker stopped unexpectedly".to_string());
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
        }
    }
}

/// Mean observation over an episode, the IG baseline for a single rollout.
///
/// The zero vector would also satisfy IG's axioms, but the mean is a null
/// input the policy actually saw, which makes attributions readable.
fn mean_values(records: &[crate::flight::obs::ObsRecordOwned]) -> Vec<f32> {
    let width = records.first().map(|r| r.values.len()).unwrap_or(0);
    let mut acc = vec![0.0f32; width];
    for r in records {
        for (i, &v) in r.values.iter().enumerate() {
            acc[i] += v;
        }
    }
    let n = records.len().max(1) as f32;
    for v in &mut acc {
        *v /= n;
    }
    acc
}

/// Testable wrapper around [`rl_agent::explain::Engine::normalized_counterfactual`].
///
/// Patches are in normalized units, which is the space the sidecar stores.
fn counterfactual_for(
    engine: &mut rl_agent::explain::Engine<rl_agent::backend::Cpu>,
    obs_norm: &[f32],
    patches: &[(usize, f32)],
) -> Result<Vec<f32>, String> {
    engine.normalized_counterfactual(obs_norm, patches)
}

impl ExplainTab {
    /// Load the episode's replay frames once, keyed by episode, for the
    /// decision card and the violation joins. `None` when the episode has
    /// no readable replay file.
    fn ensure_card_frames(&mut self, run: &RunModel, episode: u32) {
        if self
            .card_frames
            .as_ref()
            .is_some_and(|(ep, _)| *ep == episode)
        {
            return;
        }
        self.card_frames = reader::load_episode(&run.dir, episode)
            .ok()
            .filter(|f| !f.is_empty())
            .map(|f| (episode, f));
    }

    /// Notable-decision timeline above the heatmap. A placeable entry is a
    /// button that selects the matching heatmap cell (and thereby opens the
    /// card); an unplaced one renders as a weak label with its iteration and
    /// step, since no frame in this episode matches it.
    fn render_timeline(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.collapsing("Notable Decisions (top 5)", |ui| {
            let Some(run) = run else {
                ui.label("No run selected.");
                return;
            };
            let Some(episode) = self.selected_episode else {
                ui.label("Select an episode.");
                return;
            };
            self.ensure_card_frames(run, episode);
            let frames: &[Sample] = self
                .card_frames
                .as_ref()
                .map(|(_, f)| f.as_slice())
                .unwrap_or(&[]);
            let entries = notable_decisions(
                run,
                self.selected_iteration,
                episode,
                frames,
                self.heatmap_data.as_ref(),
                self.action_dim,
                self.bound_ontology.as_ref(),
                NOTABLE_TOP_N,
            );
            if entries.is_empty() {
                ui.label("No notable decisions for this episode.");
                return;
            }
            let heatmap_for_timeline = self.heatmap_data.as_ref().map(|h| charts::HeatmapData {
                data: h.data.clone(),
                full: h.full.clone(),
                feature_names: h.feature_names.clone(),
                episode: h.episode,
                ig_steps: h.ig_steps,
                action_labels: h.action_labels.clone(),
                row_steps: h.row_steps.clone(),
            });
            let markers = charts::timeline_markers(&entries, heatmap_for_timeline.as_ref());
            let max_step = self
                .heatmap_data
                .as_ref()
                .map(|h| *h.row_steps.iter().max().unwrap_or(&1))
                .unwrap_or_else(|| entries.iter().map(|e| e.step).max().unwrap_or(1))
                .max(1);
            let selected = charts::draw_timeline(ui, &markers, max_step);
            if let Some(idx) = selected {
                if idx < markers.len() {
                    let m = &markers[idx];
                    if m.placeable {
                        if let Some(row) = m.row {
                            self.set_focus(row, self.action_dim);
                        }
                    }
                }
            }
            ui.collapsing("entries", |ui| {
                for e in &entries {
                    if e.placeable {
                        if let Some(h) = &self.heatmap_data {
                            if let Some(row) = h.row_steps.iter().position(|&s| s == e.step) {
                                if ui.button(notable_label(e)).clicked() {
                                    self.set_focus(row, self.action_dim);
                                }
                                continue;
                            }
                        }
                    }
                    ui.label(egui::RichText::new(notable_label(e)).weak());
                }
            });
        });
    }

    /// Details panel: quick rationale, counterfactual, violations, export status.
    fn render_details(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.collapsing("Details", |ui| {
            self.render_quick_rationale(ui, run);
            self.render_counterfactual(ui);
            self.render_violations(ui, run);
            if let Some(status) = &self.status {
                ui.separator();
                ui.label(status);
            }
        });
    }

    /// Decision tree panel for the selected heatmap cell. Replaces the old
    /// collapsing text card with an interactive ontology tree, dimension
    /// switcher, and fallback views.
    fn render_decision_tree(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        let Some((row, dim)) = self.selected_cell else {
            ui.label("Click a heatmap cell to explain a decision.");
            return;
        };
        let Some(run) = run else {
            return;
        };
        let Some(episode) = self.selected_episode else {
            return;
        };
        self.ensure_card_frames(run, episode);
        let Some(step) = self
            .heatmap_data
            .as_ref()
            .and_then(|h| h.row_steps.get(row).copied())
        else {
            return;
        };
        // Borrow heatmap data; extract small owned values we need before any closure mutates self.
        let Some(heatmap) = self.heatmap_data.as_ref() else {
            ui.label("Compute the heatmap to see the attribution tree.");
            return;
        };
        let action = heatmap
            .action_labels
            .get(dim)
            .cloned()
            .unwrap_or_else(|| format!("dim {dim}"));
        // For fallback 2 (no ontology): clone only the needed row's channel vector + feature names.
        let fallback_channel_vec: Option<Vec<f32>> = if self.bound_ontology.is_none() {
            heatmap.full.get(row).and_then(|r| r.get(dim)).cloned()
        } else {
            None
        };
        let fallback_feature_names: Option<Vec<String>> = if self.bound_ontology.is_none() {
            Some(heatmap.feature_names.clone())
        } else {
            None
        };
        // For the tree path: compute card_tree up front (returns owned AttributionTree).
        let tree_opt = self
            .bound_ontology
            .as_ref()
            .and_then(|b| ontology_view::card_tree(heatmap, row, dim, b));
        // Action labels for the dimension switcher.
        let dim_labels = action_labels_for(Some(heatmap));

        let frame = self.card_frames.as_ref().and_then(|(_, fs)| {
            fs.iter()
                .find(|f| f.episode == episode && f.step == step)
                .cloned()
        });
        let trace = self
            .selected_iteration
            .and_then(|i| run.records.get(i))
            .and_then(|r| r.decision_trace.as_ref());
        let policy = card_policy_stats(trace, episode, step, dim);
        let rules = {
            let frames: &[Sample] = self
                .card_frames
                .as_ref()
                .map(|(_, f)| f.as_slice())
                .unwrap_or(&[]);
            decision_violations(run, episode, frames, step)
        };
        // The rule catalog is identical across iterations, so the newest
        // record that has one is the run's catalog.
        let catalog: Vec<crate::model::RuleMeta> = run
            .records
            .iter()
            .rev()
            .find_map(|r| {
                r.conformance
                    .as_ref()
                    .filter(|c| !c.rules.is_empty())
                    .map(|c| c.rules.clone())
            })
            .unwrap_or_default();

        // Header
        ui.heading(format!(
            "Decision — episode {episode}, step {step}, {action} command"
        ));
        let phase = match frame.as_ref().map(|f| f.phase) {
            Some(crate::flight::wire::PHASE_NONE) => "phase none".to_string(),
            Some(p) => format!("phase {p}"),
            None => "phase unknown (no replay frame)".to_string(),
        };
        ui.label(format!(
            "episode {episode} · rollout step {step} · {action} command · {phase}"
        ));
        ui.label(format!("source: IG, {action} command: complete"));
        match policy {
            Some((entropy, mu)) => {
                ui.label(format!(
                    "policy: entropy {entropy:.3} · μ[{action}] {mu:+.3}"
                ));
            }
            None => {
                ui.label("policy: not traced");
            }
        }

        // Conformance
        if rules.is_empty() {
            ui.label("conformance: no violations at this step");
        }
        for rule in &rules {
            match catalog.iter().find(|m| &m.id == rule) {
                Some(m) => {
                    ui.label(format!(
                        "violation: {} [{}] {}",
                        m.id, m.severity, m.description
                    ));
                }
                None => {
                    ui.label(format!("violation: {rule}"));
                }
            }
        }

        ui.separator();

        // Dimension switcher
        ui.horizontal_wrapped(|ui| {
            ui.label("Dimension:");
            for (d, label) in dim_labels.iter().enumerate() {
                if ui.selectable_label(self.action_dim == d, label).clicked() {
                    self.set_focus(row, d);
                }
            }
        });

        ui.separator();

        // Tree area with fallbacks
        let max_height = 460.0;
        egui::ScrollArea::vertical()
            .max_height(max_height)
            .show(ui, |ui| {
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    // Fallback 2: no ontology bound but row exists -> flat bars
                    if self.bound_ontology.is_none() {
                        if let (Some(channel_vec), Some(feature_names)) = (fallback_channel_vec.as_ref(), fallback_feature_names.as_ref()) {
                            let bars = charts::channel_bars(feature_names, channel_vec, 10);
                            charts::draw_bars(ui, &format!("decision_tree_bars_dim_{dim}"), &bars, ui.available_width());
                            ui.label(
                                "no ontology bound — flat channel attribution (IG, complete per dim)",
                            );
                        }
                        return;
                    }

                    // Fallback 3: card_tree is None
                    let Some(tree) = tree_opt else {
                        ui.label("no stored attribution for this cell");
                        return;
                    };

                    // Render the tree
                    let scene = tree_view::layout_tree(
                        &tree.root,
                        &self.tree_collapsed,
                        &tree_view::TreeConstraints::default(),
                    );
                    let hit = tree_view::draw_tree(ui, "decision_tree", scene.clone());

                    // Handle click to toggle collapse
                    if let Some(id) = hit.clicked {
                        if self.tree_collapsed.contains(&id) {
                            self.tree_collapsed.remove(&id);
                        } else {
                            self.tree_collapsed.insert(id);
                        }
                    }

                    // Show "Show all" button when there are collapsed branches
                    if !self.tree_collapsed.is_empty() {
                        ui.horizontal(|ui| {
                            if ui.button("Show all").clicked() {
                                self.tree_collapsed.clear();
                            }
                        });
                    }

                    // Show hidden count
                    if scene.hidden > 0 {
                        ui.label(format!("{} hidden by collapsed branches", scene.hidden));
                    }

                    // Show hovered node details (so hover data is readable without tooltip)
                    if let Some(hovered_id) = hit.hovered {
                        if let Some(node) = scene.nodes.iter().find(|n| n.id == hovered_id) {
                            ui.separator();
                            ui.label(format!("Node: {}", node.full_label));
                            ui.label(format!("  net: {:+.3}", node.net));
                            ui.label(format!("  magnitude: {:.3}", node.magnitude));
                            if !node.coverage.is_empty() {
                                ui.label(format!("  coverage: {}", node.coverage));
                            }
                        }
                    }
                });
            });
    }

    fn render_violations(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.collapsing("Conformance Violations", |ui| {
            let Some(run) = run else {
                ui.label("No run selected.");
                return;
            };
            // Sorted so the panel renders identically across runs.
            let rules: std::collections::BTreeSet<String> = run
                .records
                .iter()
                .filter_map(|r| r.conformance.as_ref())
                .flat_map(|c| c.violations_per_rule.iter().map(|(id, _)| id.clone()))
                .collect();
            if rules.is_empty() {
                ui.label("No conformance data in this run.");
                return;
            }
            for rule in &rules {
                let points = run.violations_trend(rule);
                ui.label(rule);
                Plot::new(format!("violations_{rule}"))
                    .view_aspect(4.0)
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(rule, PlotPoints::new(points)).name(rule));
                    });
            }
        });
    }

    /// Write the markdown + HTML decision audit for the selected episode.
    fn export_report(&mut self, _ctx: &egui::Context, run: Option<&RunModel>) {
        let Some(run) = run else {
            self.status = Some("Export: no run selected".to_string());
            return;
        };
        let Some(episode) = self.selected_episode else {
            self.status = Some("Export: no episode selected".to_string());
            return;
        };
        let frames = reader::load_episode(&run.dir, episode);
        let frames = match frames {
            Ok(f) if !f.is_empty() => f,
            Ok(_) => {
                self.status = Some(format!("Export: episode {episode} has no replay frames"));
                return;
            }
            Err(e) => {
                self.status = Some(format!("Export: {e}"));
                return;
            }
        };
        let names = feature_names_for_run(run, &self.checkpoint_dir);
        let trace = self
            .selected_iteration
            .and_then(|i| run.records.get(i))
            .and_then(|r| r.decision_trace.as_ref());
        // Violations joined to this episode's frames on (iteration, step);
        // flattening every record would attribute other episodes' steps.
        let violations = episode_violations(run, episode, &frames);
        // The rule catalog is identical across iterations, so the newest
        // record that has one is the run's catalog.
        let catalog: Vec<crate::model::RuleMeta> = run
            .records
            .iter()
            .rev()
            .find_map(|r| r.conformance.as_ref().filter(|c| !c.rules.is_empty()))
            .map(|c| c.rules.clone())
            .unwrap_or_default();
        let title = format!("Episode {episode}");

        // Full per-channel IG vectors for the selected action dimension,
        // one per heatmap row, sorted by step. IG is COMPLETE per action
        // dim; the trace top-k is PARTIAL and JOINT and is never substituted.
        let attributions: Vec<(u32, Vec<f32>)> = match &self.heatmap_data {
            Some(h) if self.action_dim < h.action_labels.len() => {
                let mut a: Vec<(u32, Vec<f32>)> = Vec::new();
                for (i, &step) in h.row_steps.iter().enumerate() {
                    if let Some(vec) = h.full.get(i).and_then(|row| row.get(self.action_dim)) {
                        a.push((step, vec.clone()));
                    }
                }
                a.sort_by_key(|(step, _)| *step);
                a
            }
            _ => Vec::new(),
        };

        let bound = self.bound_ontology.as_ref();
        let run_id = run
            .manifest
            .as_ref()
            .and_then(|m| m.run_id.clone())
            .unwrap_or_else(|| {
                run.dir
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
        let (ontology_version, ontology_digest) = match bound {
            Some(b) => (
                b.version().to_string(),
                format!("{:016x}", b.content_hash()),
            ),
            None => ("none".to_string(), "none".to_string()),
        };
        // The action dim is only provenance-worthy when attributions exist.
        let action_dim = if attributions.is_empty() {
            None
        } else {
            Some(self.action_dim)
        };

        let mut sources = Vec::new();
        if let Some(t) = trace {
            // The trace top-k is PARTIAL and JOINT: it ranks the taken
            // action summed over all dims, so only the top-k channels appear.
            let total = bound.map(|b| b.channel_count()).unwrap_or(t.obs_dim);
            let present = t
                .topk_features
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0)
                .min(total);
            sources.push(provenance::SourceProvenance {
                source: provenance::SourceKind::Trace,
                method: if t.method.is_empty() {
                    "none".to_string()
                } else {
                    t.method.clone()
                },
                ig_steps: None,
                baseline: provenance::BaselineKind::Absent,
                coverage: rl_agent::ontology::Coverage::Partial { present, total },
                scope: "taken action (all dims), top-k".to_string(),
            });
        }
        if !attributions.is_empty() {
            if let Some(h) = &self.heatmap_data {
                let action = h
                    .action_labels
                    .get(self.action_dim)
                    .cloned()
                    .unwrap_or_else(|| action_label(self.action_dim));
                sources.push(provenance::SourceProvenance {
                    source: provenance::SourceKind::IntegratedGradients,
                    method: "integrated_gradients".to_string(),
                    ig_steps: Some(h.ig_steps),
                    baseline: provenance::BaselineKind::EpisodeMean,
                    coverage: rl_agent::ontology::Coverage::Complete,
                    scope: format!("{action} command, full"),
                });
            }
        }

        let provenance = provenance::Provenance {
            run_id,
            git_commit: run.manifest.as_ref().and_then(|m| m.git_commit.clone()),
            checkpoint_dir: self.checkpoint_dir.clone(),
            checkpoint_digest: provenance::checkpoint_digest(std::path::Path::new(
                &self.checkpoint_dir,
            )),
            ontology_version,
            ontology_digest,
            episode,
            action_dim,
            sources,
        };

        let ctx = narrative::ReportContext {
            run_dir: &run.dir,
            title: &title,
            frames: &frames,
            feature_names: &names,
            trace,
            violations: &violations,
            catalog: &catalog,
            attributions: &attributions,
            action_dim,
            ontology: bound,
            provenance: &provenance,
        };
        match write_episode_reports(&ctx) {
            Ok((md, html)) => {
                self.status = Some(format!("Wrote {} and {}", md.display(), html.display()));
            }
            Err(e) => self.status = Some(format!("Export failed: {e}")),
        }
    }
}

/// Index of the newest record carrying a decision trace.
///
/// Iterations near the end of a trace-enabled run may omit it (a rollout that
/// yielded no samples), so "the last record" is not a safe default.
pub fn latest_trace_index(run: &RunModel) -> Option<usize> {
    run.records.iter().rposition(|r| r.decision_trace.is_some())
}

/// Episode metas of a run in stored order.
fn episodes_of(run: &RunModel) -> Option<Vec<EpisodeMeta>> {
    // Read once. The `then(...)` form re-read the file, and this runs on
    // every rendered frame.
    let episodes = reader::list_episodes(&run.dir);
    (!episodes.is_empty()).then_some(episodes)
}

/// Checkpoint directory advertised by the run's `run.json` trainer block.
fn default_checkpoint_dir(run: &RunModel) -> Option<String> {
    run.manifest
        .as_ref()
        .and_then(|m| m.trainer.as_ref())
        .and_then(|t| t.get("checkpoint_dir"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// `Some(reason)` when heavy attribution cannot run, `None` when it can.
///
/// Both inputs are cheap to check: the checkpoint must exist and the run must
/// have stored observations. Reporting the reason keeps the tab honest instead
/// of showing a button that does nothing.
/// `Some(reason)` when heavy attribution cannot run, `None` when it can.
///
/// The inputs are checked once per (run, checkpoint, episode) rather than on
/// every rendered frame: `render_header` runs this each frame, and reading
/// `stream.json` plus a whole episode's observations 60×/s is megabytes of
/// disk traffic to answer a yes/no question.
fn heatmap_blocked_reason(
    run: Option<&RunModel>,
    checkpoint_dir: &str,
    episode: Option<u32>,
) -> Option<String> {
    let run = run?;
    if checkpoint_dir.trim().is_empty() || !std::path::Path::new(checkpoint_dir).is_dir() {
        return Some(format!("heatmap: no checkpoint at {checkpoint_dir}"));
    }
    let episode = episode?;
    match obs::load_obs_episode(&run.dir, episode) {
        Ok(r) if r.is_empty() => Some(format!(
            "heatmap: obs sidecar has no records for episode {episode}"
        )),
        Ok(_) => None,
        Err(e) => Some(format!("heatmap: {e}")),
    }
}

/// Cache of the last computed blocked-reason, keyed by the inputs it depends on.
///
/// Without it, every `egui` frame re-read the manifest and a whole episode
/// file to decide whether the button is enabled.
#[derive(Default)]
struct BlockedReasonCache {
    key: Option<(std::path::PathBuf, String, u32)>,
    value: Option<String>,
}

impl ExplainTab {
    /// The blocked reason for the current selection, cached per frame.
    fn blocked_reason(&mut self, run: Option<&RunModel>) -> Option<String> {
        let Some(run) = run else {
            self.blocked_cache = BlockedReasonCache::default();
            return None;
        };
        let Some(episode) = self.selected_episode else {
            self.blocked_cache = BlockedReasonCache::default();
            return None;
        };
        let key = (run.dir.clone(), self.checkpoint_dir.clone(), episode);
        if self.blocked_cache.key.as_ref() != Some(&key) {
            self.blocked_cache = BlockedReasonCache {
                value: heatmap_blocked_reason(Some(run), &self.checkpoint_dir, Some(episode)),
                key: Some(key),
            };
        }
        self.blocked_cache.value.clone()
    }
}

/// Human label for an action dimension; `action` beyond the known four, so a
/// wider policy is named generically rather than mislabelled. This matches the
/// heatmap's own fallback so provenance scope and report headers agree.
pub(crate) fn action_label(dim: usize) -> String {
    ACTION_LABELS
        .get(dim)
        .map(|s| s.to_string())
        .unwrap_or_else(|| "action".to_string())
}

/// Labels for the action-dimension switcher. When a heatmap exists with a
/// non-empty `action_labels`, those are used; otherwise the default
/// `ACTION_LABELS` via `action_label`.
pub(crate) fn action_labels_for(heatmap: Option<&HeatmapData>) -> Vec<String> {
    heatmap
        .and_then(|h| {
            if h.action_labels.is_empty() {
                None
            } else {
                Some(h.action_labels.clone())
            }
        })
        .unwrap_or_else(|| (0..ACTION_LABELS.len()).map(action_label).collect())
}

/// Feature names for a run: a non-empty manifest list wins; otherwise the
/// checkpoint's `net.json` gives the observation width for the checked
/// contract names; otherwise empty. Never invents generic `f0..` names here.
pub fn feature_names_for_run(run: &RunModel, checkpoint_dir: &str) -> Vec<String> {
    if let Some(names) = run
        .manifest
        .as_ref()
        .and_then(|m| m.feature_names.as_ref())
        .filter(|names| !names.is_empty())
    {
        return names.clone();
    }
    let net_json = std::path::Path::new(checkpoint_dir).join("net.json");
    let Ok(text) = std::fs::read_to_string(net_json) else {
        return Vec::new();
    };
    let Ok(cfg) = serde_json::from_str::<rl_agent::net::NetConfig>(&text) else {
        return Vec::new();
    };
    rl_agent::contracts::feature_names_for_checked(cfg.obs_dim).unwrap_or_default()
}

/// Bind an ontology to a feature set. Empty or `"embedded"` selects the
/// built-in ontology; anything else is loaded from that file, and load errors
/// carry the path so the UI can show which file failed.
pub fn bind_ontology_for_path(
    path: &str,
    feature_names: &[String],
) -> Result<rl_agent::ontology::BoundOntology, String> {
    let trimmed = path.trim();
    let ontology = if trimmed.is_empty() || trimmed == "embedded" {
        rl_agent::ontology::Ontology::embedded()?
    } else {
        let p = std::path::Path::new(trimmed);
        rl_agent::ontology::Ontology::load(p).map_err(|e| format!("{}: {e}", p.display()))?
    };
    ontology.bind(feature_names)
}

/// Signed attribution labels for one trace sample, in stored order.
///
/// Out-of-range feature indices are named `f<idx>` rather than dropped: the
/// trace says the policy used that channel, so hiding it would be a lie.
#[allow(dead_code)]
pub fn top_driver_labels(
    trace: &crate::model::DecisionTrace,
    feature_names: &[String],
    sample: usize,
) -> Vec<String> {
    trace
        .topk_features
        .get(sample)
        .map(|rows| {
            rows.iter()
                .take(3)
                .map(|(idx, attr)| {
                    let name = feature_names
                        .get(*idx)
                        .cloned()
                        .unwrap_or_else(|| format!("f{idx}"));
                    format!("{name} ({attr:+.2})")
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Violations of one episode, joined to frames on `(iteration, step)`.
///
/// The same rollout step recurs in every iteration, so matching on step
/// alone would attribute another iteration's violation to this episode.
/// A record whose iteration is negative has no frame counterpart and is
/// skipped (checked cast, not a wrapping `as`). Frames passed in are already
/// episode-scoped; the frame's own episode is checked anyway as a guard.
/// Result is sorted by step then rule and deduplicated.
pub fn episode_violations(run: &RunModel, episode: u32, frames: &[Sample]) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = Vec::new();
    for record in &run.records {
        let Ok(iteration) = u32::try_from(record.iteration) else {
            continue;
        };
        let Some(conf) = record.conformance.as_ref() else {
            continue;
        };
        for (step, rule) in &conf.violating_steps {
            let Ok(step) = u32::try_from(*step) else {
                continue;
            };
            let matched = frames
                .iter()
                .any(|f| f.episode == episode && f.iteration == iteration && f.step == step);
            if matched {
                out.push((step, rule.clone()));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Rule ids violated at one rollout step of an episode (subset of
/// [`episode_violations`]).
pub fn decision_violations(
    run: &RunModel,
    episode: u32,
    frames: &[Sample],
    step: u32,
) -> Vec<String> {
    episode_violations(run, episode, frames)
        .into_iter()
        .filter(|&(s, _)| s == step)
        .map(|(_, rule)| rule)
        .collect()
}

/// What makes a decision notable on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub enum NotableKind {
    /// Trace entropy above twice the episode-filtered mean.
    EntropySpike { ratio: f32 },
    /// A conformance rule violated at this step.
    Conformance { rule: String },
    /// One of the top-`n` heatmap rows by concept magnitude.
    Magnitude { magnitude: f32 },
}

/// One entry of the notable-decisions timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct NotableDecision {
    pub kind: NotableKind,
    /// The record iteration the entry came from. `None` when no stored
    /// record backs the entry (e.g. a magnitude row with no matching
    /// frame): the UI must not invent an iteration for it.
    pub iteration: Option<i64>,
    pub step: u32,
    pub episode: u32,
    /// `true` when a heatmap row exists for `step`, so the entry can be
    /// placed on (and click through to) the grid.
    pub placeable: bool,
}

/// Sort rank of a [`NotableKind`]: spikes, then violations, then magnitude.
fn kind_rank(kind: &NotableKind) -> u8 {
    match kind {
        NotableKind::EntropySpike { .. } => 0,
        NotableKind::Conformance { .. } => 1,
        NotableKind::Magnitude { .. } => 2,
    }
}

/// The rule id a kind carries, for dedup keys and sort ties.
fn kind_rule(kind: &NotableKind) -> &str {
    match kind {
        NotableKind::Conformance { rule } => rule,
        _ => "",
    }
}

/// The source/rule part of a timeline label.
fn notable_detail(kind: &NotableKind) -> String {
    match kind {
        NotableKind::EntropySpike { ratio } => format!("entropy spike ×{ratio:.1}"),
        NotableKind::Conformance { rule } => format!("violation {rule}"),
        // IG is the COMPLETE per-dim attribution, unlike the partial joint
        // trace top-k; the label says which is which.
        NotableKind::Magnitude { magnitude } => {
            format!("IG magnitude {magnitude:.2} (complete per dim)")
        }
    }
}

/// Display label for one timeline entry. The iteration appears only when
/// the entry actually carries one — a magnitude entry without a matching
/// frame renders without an iteration rather than inventing `iteration 0`.
fn notable_label(e: &NotableDecision) -> String {
    let detail = notable_detail(&e.kind);
    let iter = |e: &NotableDecision| match e.iteration {
        Some(it) => format!("iteration {it}, "),
        None => String::new(),
    };
    if e.placeable {
        match e.iteration {
            Some(it) => format!("step {} — {detail} (iteration {it})", e.step),
            None => format!("step {} — {detail}", e.step),
        }
    } else {
        // The conformance unplaced format stays exactly
        // `unplaced (iteration 7, step 9) — …`.
        format!("unplaced ({}step {}) — {detail}", iter(e), e.step)
    }
}

/// Notable decisions of one episode: entropy spikes from the selected trace
/// (filtered to this episode), conformance violations joined to frames on
/// `(iteration, step)`, and the top heatmap rows by concept magnitude.
///
/// Deduplicated by `(kind, iteration, step, rule)`, sorted by step, then kind
/// rank, then iteration (tiebreaker before rule so `dedup_by` sees equal keys
/// adjacent), then rule; capped at 20. An entry is placeable only when the
/// heatmap has a row with its step; a violation with no matching frame stays
/// in the list as unplaced so it is reported rather than dropped.
#[allow(clippy::too_many_arguments)]
pub fn notable_decisions(
    run: &RunModel,
    iteration_index: Option<usize>,
    episode: u32,
    frames: &[Sample],
    heatmap: Option<&HeatmapData>,
    action_dim: usize,
    bound: Option<&rl_agent::ontology::BoundOntology>,
    top_n: usize,
) -> Vec<NotableDecision> {
    let row_has_step = |step: u32| heatmap.is_some_and(|h| h.row_steps.contains(&step));
    let mut out: Vec<NotableDecision> = Vec::new();

    // Entropy spikes: only the selected trace's samples of THIS episode.
    if let Some(record) = iteration_index.and_then(|i| run.records.get(i)) {
        if let Some(trace) = record.decision_trace.as_ref() {
            let mut vals: Vec<(u64, f64)> = Vec::new();
            for i in 0..trace.sample_episodes.len() {
                if trace.sample_episodes[i] == episode {
                    if let (Some(&step), Some(&e)) =
                        (trace.sample_steps.get(i), trace.entropy_per_step.get(i))
                    {
                        vals.push((step, e));
                    }
                }
            }
            let mean = if vals.is_empty() {
                0.0
            } else {
                vals.iter().map(|(_, e)| e).sum::<f64>() / vals.len() as f64
            };
            if mean > 0.0 {
                for &(step, e) in &vals {
                    if e > 2.0 * mean {
                        // The join key is the rollout step; the trace stores
                        // it as u64, the grid as u32.
                        let Ok(step) = u32::try_from(step) else {
                            continue;
                        };
                        out.push(NotableDecision {
                            kind: NotableKind::EntropySpike {
                                ratio: (e / mean) as f32,
                            },
                            iteration: Some(record.iteration),
                            step,
                            episode,
                            placeable: row_has_step(step),
                        });
                    }
                }
            }
        }
    }

    // Conformance: every record's violating steps. A frame matching
    // (iteration, step) places the entry in this episode; without one the
    // entry is kept but unplaceable.
    for record in &run.records {
        let Ok(iteration) = u32::try_from(record.iteration) else {
            continue;
        };
        let Some(conf) = record.conformance.as_ref() else {
            continue;
        };
        for (step, rule) in &conf.violating_steps {
            let Ok(step) = u32::try_from(*step) else {
                continue;
            };
            let matched = frames
                .iter()
                .any(|f| f.episode == episode && f.iteration == iteration && f.step == step);
            out.push(NotableDecision {
                kind: NotableKind::Conformance { rule: rule.clone() },
                iteration: Some(record.iteration),
                step,
                episode,
                placeable: matched && row_has_step(step),
            });
        }
    }

    // Magnitude: top heatmap rows by the concept roll-up of the full
    // per-channel IG vector for the selected action dimension. IG is the
    // COMPLETE per-dim attribution, so these are always placeable.
    if let (Some(h), Some(b)) = (heatmap, bound) {
        let mut rows: Vec<(f32, u32)> = Vec::new();
        for (i, &step) in h.row_steps.iter().enumerate() {
            if let Some(tree) = ontology_view::card_tree(h, i, action_dim, b) {
                rows.push((tree.root.magnitude, step));
            }
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (magnitude, step) in rows.into_iter().take(top_n) {
            // The heatmap carries no iteration; take it from the matching
            // frame when one exists, and leave it `None` otherwise rather
            // than inventing `iteration 0`.
            let iteration = frames
                .iter()
                .find(|f| f.episode == episode && f.step == step)
                .map(|f| i64::from(f.iteration));
            out.push(NotableDecision {
                kind: NotableKind::Magnitude { magnitude },
                iteration,
                step,
                episode,
                placeable: true,
            });
        }
    }

    // Sort key holds exactly the full dedup key (with iteration last, so the
    // required step/kind/rule display order is preserved) to make entries
    // equal on the dedup key adjacent for `dedup_by`.
    out.sort_by(|a, b| {
        (a.step, kind_rank(&a.kind), kind_rule(&a.kind), a.iteration).cmp(&(
            b.step,
            kind_rank(&b.kind),
            kind_rule(&b.kind),
            b.iteration,
        ))
    });
    out.dedup_by(|a, b| {
        kind_rank(&a.kind) == kind_rank(&b.kind)
            && a.iteration == b.iteration
            && a.step == b.step
            && kind_rule(&a.kind) == kind_rule(&b.kind)
    });
    out.truncate(20);
    out
}

/// Index of the trace sample taken at `(episode, step)`, if the trace has one.
pub fn trace_sample_at(
    trace: &crate::model::DecisionTrace,
    episode: u32,
    step: u32,
) -> Option<usize> {
    trace
        .sample_episodes
        .iter()
        .zip(&trace.sample_steps)
        .position(|(&ep, &st)| ep == episode && st == u64::from(step))
}

/// `(entropy, policy mean for action dim)` of the traced decision at
/// `(episode, step)`. `None` when the trace has no such sample.
pub fn card_policy_stats(
    trace: Option<&crate::model::DecisionTrace>,
    episode: u32,
    step: u32,
    dim: usize,
) -> Option<(f32, f32)> {
    let trace = trace?;
    let i = trace_sample_at(trace, episode, step)?;
    let entropy = trace.entropy_per_step.get(i)?;
    let mean = trace.action_stats.get(i)?.get(dim)?;
    Some((*entropy as f32, *mean as f32))
}

/// Write the markdown and HTML decision audit for one episode.
///
/// Both files land in `<run_dir>/explain/`; returning their paths lets the
/// caller show exactly what was written.
pub fn write_episode_reports(
    ctx: &narrative::ReportContext<'_>,
) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let out_dir = ctx.run_dir.join("explain");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let episode = ctx.frames.first().map(|f| f.episode).unwrap_or(0);

    let markdown = narrative::build_episode_report(ctx).markdown;
    let html = export::to_html(&markdown, ctx.title);

    let md_path = out_dir.join(format!("ep_{episode:06}.md"));
    let html_path = out_dir.join(format!("ep_{episode:06}.html"));
    std::fs::write(&md_path, &markdown).map_err(|e| format!("write {}: {e}", md_path.display()))?;
    std::fs::write(&html_path, &html).map_err(|e| format!("write {}: {e}", html_path.display()))?;
    Ok((md_path, html_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heatmap_failure_clears_the_computing_flag_and_reports_the_error() {
        let dir = std::env::temp_dir().join(format!("explain_missing_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut tab = ExplainTab::new();
        tab.spawn_heatmap_job(
            dir.clone(),
            vec![vec![0.0; 19]],
            vec![0.0; 19],
            vec![0],
            4,
            0,
        );
        assert!(tab.computing_heatmap);

        let start = std::time::Instant::now();
        while tab.computing_heatmap && start.elapsed() < std::time::Duration::from_secs(10) {
            tab.poll_results();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!tab.computing_heatmap, "the flag must clear on failure");
        let err = tab.heatmap_error.clone().expect("error shown");
        assert!(err.contains("net.json"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_clears_the_flag_on_success() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut tab = ExplainTab::new();
        tab.computing_heatmap = true;
        tab.heatmap_rx = Some(rx);
        let full = vec![vec![vec![0.1, 0.2, 0.3, 0.4]; 4]; 19];
        tx.send(HeatmapMsg::Ok {
            data: vec![vec![0.1; 4]; 19],
            full: full.clone(),
            feature_names: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            episode: 7,
            ig_steps: 20,
            action_labels: ACTION_LABELS.iter().map(|s| s.to_string()).collect(),
            row_steps: (0..19u32).collect(),
        })
        .unwrap();
        tab.poll_results();
        assert!(!tab.computing_heatmap);
        let h = tab.heatmap_data.as_ref().expect("heatmap stored");
        assert_eq!(h.episode, 7);
        assert_eq!(h.ig_steps, 20);
        assert_eq!(h.full, full);
        assert_eq!(h.action_labels[1], "Pitch");
        assert_eq!(h.row_steps[3], 3);
        assert_eq!(h.data.len(), 19, "one row per observation");
    }

    #[test]
    fn the_heatmap_labelling_matches_its_data_shape() {
        // `data` is indexed [observation index][action dimension], so the
        // labels must be the same length as those axes — never feature names,
        // which describe the columns the sum collapsed.
        let data: Vec<Vec<f32>> = (0..5).map(|s| vec![0.1 * s as f32; 4]).collect();
        let labels: Vec<String> = ACTION_LABELS.iter().map(|s| s.to_string()).collect();
        let row_steps: Vec<u32> = (10..15).collect();
        assert_eq!(labels.len(), data[0].len());
        assert_eq!(row_steps.len(), data.len());
        assert_eq!(row_steps, vec![10, 11, 12, 13, 14]);
    }

    #[test]
    fn counterfactual_rejects_an_out_of_range_patch() {
        let device = rl_agent::backend::cpu_device();
        let ncfg = rl_agent::net::NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        let spec = rl_agent::algo::AlgoSpec::Ppo {
            config: Default::default(),
        };
        let agent = rl_agent::algo::make_algorithm(&spec, &ncfg, 1, &device);
        let normalizer = rl_agent::normalize::RunningNormalizer::new(19);
        let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu> {
            agent,
            normalizer,
            feature_names: rl_agent::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let err = counterfactual_for(&mut engine, &[0.0; 19], &[(99, 0.0)]).unwrap_err();
        assert!(err.contains("99"), "{err}");
    }

    #[test]
    fn latest_trace_index_picks_the_newest_record_with_a_trace() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![
            crate::model::MetricsRecord {
                iteration: 1,
                ..Default::default()
            },
            crate::model::MetricsRecord {
                iteration: 2,
                decision_trace: Some(crate::model::DecisionTrace::default()),
                ..Default::default()
            },
            crate::model::MetricsRecord {
                iteration: 3,
                ..Default::default()
            },
        ];
        assert_eq!(latest_trace_index(&run), Some(1));
    }

    #[test]
    fn top_driver_labels_use_feature_names_and_tolerate_short_names() {
        let trace = crate::model::DecisionTrace {
            topk_features: vec![vec![(0, 0.5), (99, -0.2)]],
            ..Default::default()
        };
        let labels = top_driver_labels(&trace, &["alpha".into()], 0);
        assert_eq!(labels, vec!["alpha (+0.50)", "f99 (-0.20)"]);
    }

    #[test]
    fn feature_names_prefer_the_manifest_then_the_checkpoint() {
        let dir = std::env::temp_dir().join(format!("onto_names_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut run = crate::model::RunModel::new(dir.clone());
        run.manifest = Some(crate::model::RunManifest {
            feature_names: Some(vec!["manifest_name".into()]),
            ..Default::default()
        });
        assert_eq!(
            feature_names_for_run(&run, dir.to_str().unwrap()),
            vec!["manifest_name"]
        );

        run.manifest = Some(crate::model::RunManifest::default());
        let cfg = rl_agent::net::NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        std::fs::write(dir.join("net.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(feature_names_for_run(&run, dir.to_str().unwrap()).len(), 19);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bind_ontology_for_path_uses_embedded_default_and_reports_bad_paths() {
        let names = rl_agent::contracts::feature_names_for(35);
        let bound = bind_ontology_for_path("embedded", &names).unwrap();
        assert_eq!(bound.channel_count(), 35);
        let err = bind_ontology_for_path("/definitely/not/here.toml", &names).unwrap_err();
        assert!(err.contains("not/here.toml"), "{err}");
    }

    #[test]
    fn export_writes_markdown_and_html() {
        let dir = std::env::temp_dir().join(format!("explain_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = vec!["alpha".into()];
        let provenance = provenance::Provenance {
            run_id: "export-test".into(),
            git_commit: None,
            checkpoint_dir: "checkpoints".into(),
            checkpoint_digest: None,
            ontology_version: "none".into(),
            ontology_digest: "none".into(),
            episode: 1,
            action_dim: None,
            sources: vec![],
        };
        let ctx = narrative::ReportContext {
            run_dir: &dir,
            title: "Episode 1",
            frames: &[],
            feature_names: &names,
            trace: None,
            violations: &[],
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &provenance,
        };
        let (md, html) = write_episode_reports(&ctx).unwrap();
        assert!(md.exists() && html.exists());
        assert!(std::fs::read_to_string(md).unwrap().contains("# Episode 1"));
        assert!(std::fs::read_to_string(html).unwrap().contains("<html>"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn action_labels_come_from_the_heatmap_past_four_dims() {
        let heatmap = HeatmapData {
            data: vec![],
            full: vec![],
            feature_names: vec![],
            episode: 1,
            ig_steps: 20,
            action_labels: (0..6).map(|i| format!("action {i}")).collect(),
            row_steps: vec![],
        };
        let labels = action_labels_for(Some(&heatmap));
        assert_eq!(labels.len(), 6);
        assert_eq!(labels[4], "action 4");
        let fallback = action_labels_for(None);
        assert_eq!(fallback, vec!["Roll", "Pitch", "Yaw", "Throttle"]);
    }

    #[test]
    fn focusing_a_cell_syncs_the_action_dim_and_clears_collapse() {
        let mut tab = ExplainTab::new();
        tab.tree_collapsed.insert("a".into());
        tab.set_focus(3, 2);
        assert_eq!(tab.selected_cell, Some((3, 2)));
        assert_eq!(tab.action_dim, 2);
        assert!(tab.tree_collapsed.is_empty());
    }

    #[test]
    fn episode_violations_join_on_iteration_not_step_alone() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let rec = |iteration: i64, rule: &str| crate::model::MetricsRecord {
            iteration,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, rule.to_string())],
                ..Default::default()
            }),
            ..Default::default()
        };
        run.records = vec![rec(1, "rule-a"), rec(2, "rule-b")];

        let frames_ep4 = vec![Sample {
            iteration: 2,
            ..Sample::test_frame(4, 5)
        }];
        assert_eq!(
            episode_violations(&run, 4, &frames_ep4),
            vec![(5, "rule-b".to_string())]
        );

        let frames_ep3 = vec![Sample {
            iteration: 1,
            ..Sample::test_frame(3, 5)
        }];
        assert_eq!(
            episode_violations(&run, 3, &frames_ep3),
            vec![(5, "rule-a".to_string())]
        );
    }

    #[test]
    fn entropy_spikes_are_filtered_to_the_selected_episode() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 1,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0, 1, 2, 3],
                sample_episodes: vec![3, 3, 3, 4],
                entropy_per_step: vec![10.0, 1.0, 1.0, 1.0],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![Sample::test_frame(4, 3)];
        let entries = notable_decisions(&run, Some(0), 4, &frames, None, 0, None, 5);
        assert!(
            entries
                .iter()
                .all(|e| !matches!(e.kind, NotableKind::EntropySpike { .. })),
            "{entries:?}"
        );

        let frames3 = vec![Sample::test_frame(3, 0)];
        let entries3 = notable_decisions(&run, Some(0), 3, &frames3, None, 0, None, 5);
        assert!(entries3
            .iter()
            .any(|e| matches!(e.kind, NotableKind::EntropySpike { .. })));
    }

    #[test]
    fn unplaceable_violations_are_reported_without_a_frame() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 7,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(9, "no-frame".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let v = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Conformance { .. }))
            .expect("unplaced violation kept");
        assert!(!v.placeable);
        assert_eq!(v.step, 9);
    }

    #[test]
    fn decision_violations_keeps_only_the_requested_step() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 3,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(4, "rule-a".into()), (6, "rule-b".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![
            Sample {
                iteration: 3,
                ..Sample::test_frame(2, 4)
            },
            Sample {
                iteration: 3,
                ..Sample::test_frame(2, 6)
            },
        ];
        assert_eq!(
            decision_violations(&run, 2, &frames, 6),
            vec!["rule-b".to_string()]
        );
        assert!(decision_violations(&run, 2, &frames, 5).is_empty());
    }

    #[test]
    fn negative_record_iterations_are_skipped_in_the_join() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: -1,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, "rule-neg".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![Sample::test_frame(1, 5)];
        assert!(episode_violations(&run, 1, &frames).is_empty());
    }

    #[test]
    fn trace_sample_at_and_card_policy_stats_join_on_episode_and_step() {
        let trace = crate::model::DecisionTrace {
            sample_steps: vec![0, 7],
            sample_episodes: vec![3, 4],
            entropy_per_step: vec![1.5, 2.5],
            action_stats: vec![vec![0.1, 0.2, 0.3, 0.4], vec![1.1, 1.2, 1.3, 1.4]],
            ..Default::default()
        };
        assert_eq!(trace_sample_at(&trace, 4, 7), Some(1));
        assert_eq!(trace_sample_at(&trace, 3, 7), None);
        assert_eq!(trace_sample_at(&trace, 4, 0), None);
        assert_eq!(card_policy_stats(Some(&trace), 4, 7, 1), Some((2.5, 1.2)));
        assert_eq!(card_policy_stats(Some(&trace), 3, 0, 9), None);
        assert_eq!(card_policy_stats(None, 3, 0, 0), None);
    }

    #[test]
    fn magnitude_entries_rank_by_card_tree_magnitude_and_are_placeable() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let h = crate::explain::tests_support::heatmap(names);
        let run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let frames = vec![Sample::test_frame(1, 10), Sample::test_frame(1, 11)];
        let entries = notable_decisions(&run, None, 1, &frames, Some(&h), 0, Some(&bound), 1);
        assert_eq!(entries.len(), 1);
        let e = &entries[0];
        assert!(matches!(e.kind, NotableKind::Magnitude { .. }));
        assert!(e.placeable);
        // Row 1 (step 11) has the larger dim-0 magnitude: 3.0 per channel vs 1.0.
        assert_eq!(e.step, 11);
    }

    #[test]
    fn notable_decisions_dedups_sorts_by_step_and_caps_at_20() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let violating_steps: Vec<(u64, String)> =
            (0..25u64).rev().map(|s| (s, format!("r{s:02}"))).collect();
        run.records = vec![
            crate::model::MetricsRecord {
                iteration: 1,
                conformance: Some(crate::model::ConformanceSummary {
                    violating_steps,
                    ..Default::default()
                }),
                ..Default::default()
            },
            // Same (iteration, step, rule) again: must dedup, not double-count.
            crate::model::MetricsRecord {
                iteration: 1,
                conformance: Some(crate::model::ConformanceSummary {
                    violating_steps: vec![(0, "r00".into())],
                    ..Default::default()
                }),
                ..Default::default()
            },
        ];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        assert_eq!(entries.len(), 20, "capped at 20");
        assert!(
            entries.windows(2).all(|w| w[0].step <= w[1].step),
            "{entries:?}"
        );
        assert_eq!(
            entries.iter().filter(|e| e.step == 0).count(),
            1,
            "dedup by (kind, iteration, step, rule)"
        );
    }

    #[test]
    fn dedup_catches_a_repeated_iteration_in_pathological_order() {
        // The same (kind, iteration, step, rule) appearing as 1, 2, 1 must
        // collapse the two iteration-1 entries; iteration is in the sort key
        // so equal dedup keys land adjacent.
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let rec = |iteration: i64| crate::model::MetricsRecord {
            iteration,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, "rule-a".to_string())],
                ..Default::default()
            }),
            ..Default::default()
        };
        run.records = vec![rec(1), rec(2), rec(1)];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let step5: Vec<&NotableDecision> = entries.iter().filter(|e| e.step == 5).collect();
        assert_eq!(step5.len(), 2, "iterations 1 and 2, not 1,2,1: {entries:?}");
        assert_eq!(step5[0].iteration, Some(1));
        assert_eq!(step5[1].iteration, Some(2));
    }

    #[test]
    fn magnitude_entry_without_a_frame_carries_no_invented_iteration() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let h = crate::explain::tests_support::heatmap(names);
        let run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        // No frames: the magnitude entry must not claim `iteration 0`.
        let entries = notable_decisions(&run, None, 1, &[], Some(&h), 0, Some(&bound), 5);
        let m = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Magnitude { .. }))
            .expect("magnitude entry");
        assert_eq!(m.iteration, None, "{entries:?}");
        assert!(
            entries
                .iter()
                .any(|e| e.step == 11 && e.iteration.is_none()),
            "{entries:?}"
        );
        let label = notable_label(m);
        assert!(!label.contains("iteration"), "{label}");
        assert!(label.contains("step 10"), "{label}");

        // With a matching frame, the frame's stored iteration is used.
        let frames = vec![Sample {
            iteration: 42,
            ..Sample::test_frame(1, 11)
        }];
        let entries = notable_decisions(&run, None, 1, &frames, Some(&h), 0, Some(&bound), 5);
        let m = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Magnitude { .. }) && e.step == 11)
            .unwrap();
        assert_eq!(m.iteration, Some(42));
        assert!(notable_label(m).contains("(iteration 42)"));
    }

    #[test]
    fn unplaced_conformance_label_keeps_the_required_format() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 7,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(9, "no-frame".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let v = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Conformance { .. }))
            .unwrap();
        let label = notable_label(v);
        assert!(
            label.starts_with("unplaced (iteration 7, step 9)"),
            "{label}"
        );
    }

    #[test]
    fn focused_sample_prefers_the_focused_rollout_step_then_the_newest() {
        let mut tab = ExplainTab::new();
        let trace = crate::model::DecisionTrace {
            sample_steps: vec![10, 42, 99],
            topk_features: vec![vec![], vec![], vec![]],
            ..Default::default()
        };
        tab.selected_cell = Some((1, 0));
        tab.heatmap_data = Some(HeatmapData {
            data: vec![vec![0.0], vec![0.0], vec![0.0]],
            full: vec![vec![vec![0.0]]; 3],
            feature_names: vec![],
            episode: 1,
            ig_steps: 20,
            action_labels: vec!["Roll".into()],
            row_steps: vec![10, 42, 99],
        });
        assert_eq!(tab.focused_sample_index(&trace), Some(1));
        tab.selected_cell = None;
        assert_eq!(tab.focused_sample_index(&trace), Some(2));
    }

    #[test]
    fn the_timeline_and_the_fallback_list_use_the_same_entries() {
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
        let markers = charts::timeline_markers(&entries, None);
        assert_eq!(markers.len(), entries.len());
    }
}

/// Shared builders for tests in sibling modules (`ontology_view`, ...).
#[cfg(test)]
pub(crate) mod tests_support {
    use super::HeatmapData;

    /// Two rows x two dims x `names.len()` channels: `full[0][0] = 1.0`,
    /// `full[1][0] = 3.0`, `full[0][1] = 2.0`, `full[1][1] = 4.0`, each value
    /// repeated across every channel; `data` holds the per-row per-dim sums.
    pub(crate) fn heatmap(names: Vec<String>) -> HeatmapData {
        let ch = names.len();
        let full: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![1.0; ch], vec![2.0; ch]],
            vec![vec![3.0; ch], vec![4.0; ch]],
        ];
        let data: Vec<Vec<f32>> = full
            .iter()
            .map(|row| row.iter().map(|dim| dim.iter().sum::<f32>()).collect())
            .collect();
        HeatmapData {
            data,
            full,
            feature_names: names,
            episode: 1,
            ig_steps: 20,
            action_labels: vec!["Roll".into(), "Pitch".into()],
            row_steps: vec![10, 11],
        }
    }
}

#[test]
fn concept_trend_averages_per_sample_and_skips_records_without_traces() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![
        crate::model::MetricsRecord {
            iteration: 1,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![3],
                topk_features: vec![vec![(0, 1.0), (10, 2.0)]],
                ..Default::default()
            }),
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 2,
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 3,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![4],
                topk_features: vec![vec![(0, 0.5)]],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded()
        .unwrap()
        .bind(&names)
        .unwrap();
    let trends = concept_trend(&run, &bound, &names);
    let vehicle = trends
        .iter()
        .find(|t| t.concept == "Vehicle state")
        .unwrap();
    assert_eq!(vehicle.points, vec![[1.0, 3.0], [3.0, 0.5]]);
}

/// A run-level concept reliance trend: a concept name and its mean-magnitude
/// points across trace records.
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptTrend {
    pub concept: String,
    pub points: Vec<[f64; 2]>, // [iteration, mean magnitude over the trace samples]
}

/// Compute per-record mean magnitude for each root-child concept active in
/// the bound ontology, across all records that carry a decision trace.
pub fn concept_trend(
    run: &RunModel,
    bound: &rl_agent::ontology::BoundOntology,
    feature_names: &[String],
) -> Vec<ConceptTrend> {
    let records_with_trace: Vec<(usize, &MetricsRecord)> = run
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.decision_trace.is_some())
        .collect();

    if records_with_trace.is_empty() {
        return Vec::new();
    }

    // First pass: collect all unique root-child labels that appear in any tree.
    let mut all_labels = std::collections::HashSet::new();
    for (_, record) in &records_with_trace {
        let trace = record.decision_trace.as_ref().unwrap();
        for sample_idx in 0..trace.sample_steps.len() {
            if sample_idx < trace.topk_features.len() {
                let tree = ontology_view::sample_tree(
                    bound,
                    feature_names,
                    &trace.topk_features[sample_idx],
                );
                for child in &tree.root.children {
                    all_labels.insert(child.label.clone());
                }
            }
        }
    }

    let mut labels: Vec<String> = all_labels.into_iter().collect();
    labels.sort(); // deterministic order

    let mut trends = Vec::new();

    for label in &labels {
        let mut points = Vec::new();

        for (_, record) in &records_with_trace {
            let trace = record.decision_trace.as_ref().unwrap();

            if trace.sample_steps.is_empty() {
                // skip records with zero samples
                continue;
            }

            // Trace arrays are parallel by contract; use the shorter one so a
            // truncated trace still divides by the samples actually summed.
            let num_samples = trace.sample_steps.len().min(trace.topk_features.len());
            if num_samples == 0 {
                continue;
            }
            let mut magnitude_sum = 0.0f32;

            for sample in trace.topk_features.iter().take(num_samples) {
                let tree = ontology_view::sample_tree(bound, feature_names, sample);

                if let Some(child) = tree.root.children.iter().find(|c| c.label == *label) {
                    magnitude_sum += child.magnitude;
                }
            }

            let mean_magnitude = magnitude_sum / num_samples as f32;
            points.push([record.iteration as f64, mean_magnitude as f64]);
        }

        trends.push(ConceptTrend {
            concept: label.clone(),
            points,
        });
    }

    trends
}

pub mod export;
pub mod narrative;
pub mod ontology_view;
pub mod provenance;
