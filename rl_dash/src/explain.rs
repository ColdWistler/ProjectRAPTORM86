//! Explain tab for rl_dash — decision trace rationale, attribution heatmaps,
//! counterfactuals, and conformance violations.

use crate::flight::wire::Sample;
use crate::model::RunModel;
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};
use std::sync::mpsc;

/// Explain tab state and UI.
pub struct ExplainTab {
    /// Checkpoint directory path.
    checkpoint_dir: String,
    /// Selected episode index.
    selected_episode: usize,
    /// Selected action dimension (0=roll, 1=pitch, 2=yaw, 3=throttle).
    action_dim: usize,
    /// IG steps for heatmap computation.
    ig_steps: usize,
    /// Pending heatmap computation results.
    heatmap_rx: Option<mpsc::Receiver<HeatmapResult>>,
    /// Currently computing heatmap.
    computing_heatmap: bool,
    /// Heatmap data cache.
    heatmap_data: Option<HeatmapData>,
    /// Counterfactual patches (channel index -> raw value).
    counterfactual_patches: Vec<(usize, f64)>,
    /// Counterfactual result cache.
    counterfactual_result: Option<Vec<f32>>,
    /// Guidelines rules for retroactive conformance.
    /// Not yet wired into the UI (stub), hence allow dead_code.
    #[allow(dead_code)]
    guidelines_rules: Option<String>,
}

/// Result of a heatmap computation.
struct HeatmapResult {
    action_dim: usize,
    data: Vec<Vec<f32>>, // [obs_dim][action_dim]
}

/// Heatmap data for rendering.
struct HeatmapData {
    data: Vec<Vec<f32>>, // [obs_dim][action_dim]
    /// Not yet wired into the UI rendering (stub), hence allow dead_code.
    #[allow(dead_code)]
    feature_names: Vec<String>,
    /// Not yet wired into the UI rendering (stub), hence allow dead_code.
    #[allow(dead_code)]
    action_dim: usize,
}

impl ExplainTab {
    pub fn new() -> Self {
        Self {
            checkpoint_dir: "checkpoints".to_string(),
            selected_episode: 0,
            action_dim: 1, // pitch by default
            ig_steps: 20,
            heatmap_rx: None,
            computing_heatmap: false,
            heatmap_data: None,
            counterfactual_patches: Vec::new(),
            counterfactual_result: None,
            guidelines_rules: None,
        }
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        run: Option<&RunModel>,
        _run_dir: Option<&std::path::Path>,
        _frames: &[Sample],
    ) {
        // Input row
        ui.horizontal_wrapped(|ui| {
            ui.label("Checkpoint dir:");
            ui.text_edit_singleline(&mut self.checkpoint_dir);
            ui.separator();

            if let Some(run) = run {
                ui.label("Episode:");
                egui::ComboBox::from_id_salt("explain_episode")
                    .selected_text(format!("Episode {}", self.selected_episode))
                    .show_ui(ui, |ui| {
                        for (i, _) in run.records.iter().enumerate().take(10) {
                            ui.selectable_value(
                                &mut self.selected_episode,
                                i,
                                format!("Episode {}", i),
                            );
                        }
                    });
                ui.separator();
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

            if ui
                .button(if self.computing_heatmap {
                    "Computing..."
                } else {
                    "Compute Heatmap"
                })
                .clicked()
                && !self.computing_heatmap
            {
                self.spawn_heatmap_computation();
            }
        });

        ui.separator();

        // Quick Rationale panel
        ui.collapsing("Quick Rationale (from telemetry)", |ui| {
            self.render_quick_rationale(ui);
        });

        // Attribution Heatmap panel
        ui.collapsing("Attribution Heatmap (Integrated Gradients)", |ui| {
            self.render_heatmap(ui);
        });

        // Counterfactual panel
        ui.collapsing("Counterfactual Explorer", |ui| {
            self.render_counterfactual(ui);
        });

        // Violations panel
        ui.collapsing("Conformance Violations", |ui| {
            self.render_violations(ui);
        });
    }

    fn spawn_heatmap_computation(&mut self) {
        // This would be implemented to spawn a background thread
        // For now, just mark as computing
        self.computing_heatmap = true;
        // TODO: Implement actual background computation
    }

    fn render_quick_rationale(&mut self, ui: &mut egui::Ui) {
        ui.label("Select an iteration with a decision trace to see top features.");
        ui.label("Top features shown with signed attribution (grad × input).");
    }

    fn render_heatmap(&mut self, ui: &mut egui::Ui) {
        if let Some(heatmap) = &self.heatmap_data {
            // Render heatmap using egui_plot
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
                        // PlotPoints doesn't implement Clone, reconstruct from points
                        let pts_owned: PlotPoints =
                            (*pts).points().iter().map(|p| [p.x, p.y]).collect();
                        plot_ui.line(Line::new(name, pts_owned).color(color));
                    }
                });
        } else if self.computing_heatmap {
            ui.label("Computing heatmap... (spinner)");
        } else {
            ui.label("Click 'Compute Heatmap' to generate attribution heatmap.");
        }
    }

    fn render_counterfactual(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Zero Wind").clicked() {
                self.counterfactual_patches.clear();
                // Would set wind channels to 0
            }
            if ui.button("Zero AoA").clicked() {
                self.counterfactual_patches.clear();
                // Would set AoA channel to 0
            }
            if ui.button("Nominal").clicked() {
                self.counterfactual_patches.clear();
                // Would set all to nominal values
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
    }

    fn render_violations(&mut self, ui: &mut egui::Ui) {
        ui.label("Per-rule violation counts across iterations:");
        ui.separator();
        // Would show egui_plot line chart per rule
        ui.label("(Violation trend charts would appear here)");
    }

    pub fn poll_results(&mut self) {
        // Poll for heatmap computation results
        if let Some(rx) = &self.heatmap_rx {
            if let Ok(result) = rx.try_recv() {
                self.heatmap_data = Some(HeatmapData {
                    data: result.data,
                    feature_names: Vec::new(), // Would be populated
                    action_dim: result.action_dim,
                });
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
        }
    }
}

pub mod export;
pub mod narrative;
