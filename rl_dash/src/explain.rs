//! Explain tab for rl_dash — decision trace rationale, attribution heatmaps,
//! counterfactuals, and conformance violations.

use crate::flight::obs;
use crate::flight::reader::{self, EpisodeMeta};
use crate::flight::wire::Sample;
use crate::model::RunModel;
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};
use std::sync::mpsc;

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
    heatmap_rx: Option<mpsc::Receiver<HeatmapResult>>,
    /// Currently computing heatmap.
    computing_heatmap: bool,
    /// Heatmap data cache.
    heatmap_data: Option<HeatmapData>,
    /// Counterfactual patches (channel index -> value).
    counterfactual_patches: Vec<(usize, f64)>,
    /// Counterfactual result cache.
    counterfactual_result: Option<Vec<f32>>,
    /// Guidelines rules for retroactive conformance.
    /// Not yet wired into the UI, hence allow dead_code.
    #[allow(dead_code)]
    guidelines_rules: Option<String>,
}

/// Result of a heatmap computation.
#[allow(dead_code)]
struct HeatmapResult {
    action_dim: usize,
    data: Vec<Vec<f32>>, // [obs_dim][action_dim]
}

/// Heatmap data for rendering.
#[allow(dead_code)]
struct HeatmapData {
    data: Vec<Vec<f32>>, // [obs_dim][action_dim]
    feature_names: Vec<String>,
    action_dim: usize,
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
            computing_heatmap: false,
            heatmap_data: None,
            counterfactual_patches: Vec::new(),
            counterfactual_result: None,
            guidelines_rules: None,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        self.sync_selection(run);
        self.render_header(ui, run);
        ui.separator();
        self.render_quick_rationale(ui, run);
        self.render_heatmap(ui, run);
        self.render_counterfactual(ui);
        self.render_violations(ui, run);
    }

    /// Seed the selections the UI shows from the run itself.
    ///
    /// A trace's own indices and the episodes on disk are the source of truth;
    /// holding `None` until the user picks explicitly means the tab starts on
    /// the newest available trace and the first stored episode.
    fn sync_selection(&mut self, run: Option<&RunModel>) {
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
                    ui.separator();
                }
            }

            ui.label("Action dim:");
            egui::ComboBox::from_id_salt("explain_action_dim")
                .selected_text(match self.action_dim {
                    0 => "Roll",
                    1 => "Pitch",
                    2 => "Yaw",
                    3 => "Throttle",
                    _ => "Unknown",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.action_dim, 0, "Roll");
                    ui.selectable_value(&mut self.action_dim, 1, "Pitch");
                    ui.selectable_value(&mut self.action_dim, 2, "Yaw");
                    ui.selectable_value(&mut self.action_dim, 3, "Throttle");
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
            let blocked = heatmap_blocked_reason(run, &self.checkpoint_dir);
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
            let names = run
                .and_then(|r| r.manifest.as_ref())
                .and_then(|m| m.feature_names.clone())
                .unwrap_or_default();
            let n = trace
                .sample_steps
                .len()
                .min(trace.topk_features.len())
                .min(5);
            for i in 0..n {
                let step = trace.sample_steps.get(i).copied().unwrap_or_default();
                ui.label(format!("Step {step}"));
                for label in top_driver_labels(trace, &names, i) {
                    ui.label(format!("  {label}"));
                }
                if let Some(&h) = trace.entropy_per_step.get(i) {
                    ui.label(format!("  entropy {h:.2}"));
                }
                // Gaussian policies log [μ(4), log σ(4)]; label both halves so
                // a number is never printed under the wrong name.
                if let Some(stats) = trace.action_stats.get(i) {
                    let mean: Vec<String> =
                        stats.iter().take(4).map(|v| format!("{v:+.2}")).collect();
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
            }
        });
    }

    fn render_heatmap(&mut self, ui: &mut egui::Ui, run: Option<&RunModel>) {
        ui.collapsing("Attribution Heatmap (Integrated Gradients)", |ui| {
            // Disabled with an explicit reason until the inputs exist.
            if let Some(reason) = heatmap_blocked_reason(run, &self.checkpoint_dir) {
                ui.label(reason);
                return;
            }
            if let Some(heatmap) = &self.heatmap_data {
                let points: Vec<PlotPoints> = heatmap
                    .data
                    .iter()
                    .map(|row| {
                        PlotPoints::new(
                            row.iter()
                                .enumerate()
                                .map(|(j, &v)| [j as f64, v as f64])
                                .collect(),
                        )
                    })
                    .collect();

                Plot::new("attribution_heatmap")
                    .view_aspect(2.0)
                    .show(ui, |plot_ui| {
                        for (i, pts) in points.iter().enumerate() {
                            let name = match i {
                                0 => "Roll",
                                1 => "Pitch",
                                2 => "Yaw",
                                3 => "Throttle",
                                _ => "Unknown",
                            };
                            let color = match i {
                                0 => egui::Color32::RED,
                                1 => egui::Color32::GREEN,
                                2 => egui::Color32::BLUE,
                                3 => egui::Color32::YELLOW,
                                _ => egui::Color32::WHITE,
                            };
                            let pts_owned: PlotPoints =
                                (*pts).points().iter().map(|p| [p.x, p.y]).collect();
                            plot_ui.line(Line::new(name, pts_owned).color(color));
                        }
                    });
            } else if self.computing_heatmap {
                ui.label("Computing heatmap...");
            } else {
                ui.label("Click 'Compute Heatmap' to generate attribution heatmap.");
            }
        });
    }

    fn render_counterfactual(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("Counterfactual Explorer", |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Zero Wind").clicked() {
                    self.counterfactual_patches.clear();
                    self.counterfactual_result = None;
                }
                if ui.button("Zero AoA").clicked() {
                    self.counterfactual_patches.clear();
                    self.counterfactual_result = None;
                }
                if ui.button("Nominal").clicked() {
                    self.counterfactual_patches.clear();
                    self.counterfactual_result = None;
                }
            });

            if let Some(result) = &self.counterfactual_result {
                ui.label("Policy mean after patches:");
                ui.horizontal(|ui| {
                    for (i, &v) in result.iter().enumerate() {
                        ui.label(format!(
                            "{}: {:.3}",
                            ["Roll", "Pitch", "Yaw", "Throttle"][i],
                            v
                        ));
                    }
                });
            } else {
                ui.label("Apply patches to see before/after policy mean.");
            }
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
        let names = run
            .manifest
            .as_ref()
            .and_then(|m| m.feature_names.clone())
            .unwrap_or_default();
        let trace = self
            .selected_iteration
            .and_then(|i| run.records.get(i))
            .and_then(|r| r.decision_trace.as_ref());
        let violations: Vec<(u32, String)> = run
            .records
            .iter()
            .filter_map(|r| r.conformance.as_ref())
            .flat_map(|c| c.violating_steps.iter())
            .map(|(step, rule)| (*step as u32, rule.clone()))
            .collect();
        let title = format!("Episode {episode}");
        match write_episode_reports(&run.dir, &title, &frames, &names, trace, &violations, &[]) {
            Ok((md, html)) => {
                self.status = Some(format!("Wrote {} and {}", md.display(), html.display()));
            }
            Err(e) => self.status = Some(format!("Export failed: {e}")),
        }
    }

    fn spawn_heatmap_computation(&mut self) {
        // The background computation itself lands with the heatmap panel; the
        // button is gated on its inputs already being present.
        self.computing_heatmap = true;
        self.status = Some("Heatmap: inputs ready, computation not yet wired".to_string());
    }

    pub fn poll_results(&mut self) {
        // Poll for heatmap computation results
        if let Some(rx) = &self.heatmap_rx {
            if let Ok(result) = rx.try_recv() {
                self.heatmap_data = Some(HeatmapData {
                    data: result.data,
                    feature_names: Vec::new(),
                    action_dim: result.action_dim,
                });
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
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
    (!reader::list_episodes(&run.dir).is_empty()).then(|| reader::list_episodes(&run.dir))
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
fn heatmap_blocked_reason(run: Option<&RunModel>, checkpoint_dir: &str) -> Option<String> {
    let run = run?;
    if checkpoint_dir.trim().is_empty() || !std::path::Path::new(checkpoint_dir).is_dir() {
        return Some(format!("heatmap: no checkpoint at {checkpoint_dir}"));
    }
    match obs::read_obs_manifest(&run.dir) {
        Ok(_) => {
            if obs::load_obs_episode(&run.dir, 0).is_err() {
                Some("heatmap: no stored observations for episode 0".to_string())
            } else {
                None
            }
        }
        Err(e) => Some(format!("heatmap: {e}")),
    }
}

/// Signed attribution labels for one trace sample, in stored order.
///
/// Out-of-range feature indices are named `f<idx>` rather than dropped: the
/// trace says the policy used that channel, so hiding it would be a lie.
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

/// Write the markdown and HTML decision audit for one episode.
///
/// Both files land in `<run_dir>/explain/`; returning their paths lets the
/// caller show exactly what was written.
pub fn write_episode_reports(
    run_dir: &std::path::Path,
    title: &str,
    frames: &[Sample],
    feature_names: &[String],
    trace: Option<&crate::model::DecisionTrace>,
    violations: &[(u32, String)],
    attributions: &[(u32, Vec<f32>)],
) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let out_dir = run_dir.join("explain");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let episode = frames.first().map(|f| f.episode).unwrap_or(0);

    let markdown = super::explain::narrative::build_episode_report(
        title,
        frames,
        feature_names,
        trace,
        violations,
        attributions,
    )
    .markdown;
    let html = super::explain::export::to_html(&markdown, title);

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
    fn export_writes_markdown_and_html() {
        let dir = std::env::temp_dir().join(format!("explain_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (md, html) =
            write_episode_reports(&dir, "Episode 1", &[], &["alpha".into()], None, &[], &[])
                .unwrap();
        assert!(md.exists() && html.exists());
        assert!(std::fs::read_to_string(md).unwrap().contains("# Episode 1"));
        assert!(std::fs::read_to_string(html).unwrap().contains("<html>"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

pub mod export;
pub mod narrative;
