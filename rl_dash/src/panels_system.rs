use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

use crate::app::DashApp;
use crate::{history_points, PALETTE, SYS_SAMPLE_SECS};

impl DashApp {
    pub(crate) fn system_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("System Resources");
            ui.label(
                egui::RichText::new(format!(
                    "Real-time resource monitoring ({:.0}s history)",
                    SYS_SAMPLE_SECS * 150.0
                ))
                .weak(),
            );
        });
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 12.0;

            self.system_cpu_section(ui);
            ui.separator();
            self.system_memory_section(ui);
            ui.separator();
            self.system_disk_section(ui);
            ui.separator();
            self.system_network_section(ui);
            ui.separator();
            self.system_processes_section(ui);
        });
    }

    pub(crate) fn system_cpu_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("CPU");
            ui.label(
                egui::RichText::new(format!("{} logical cores", self.sys_cpu_history.len())).weak(),
            );
        });

        // Per-core bars
        ui.horizontal_wrapped(|ui| {
            for (i, cpu) in self.sys.cpus().iter().enumerate() {
                let usage = cpu.cpu_usage();
                let color = if usage > 80.0 {
                    egui::Color32::from_rgb(230, 80, 56)
                } else if usage > 50.0 {
                    egui::Color32::from_rgb(240, 200, 80)
                } else {
                    egui::Color32::from_rgb(115, 217, 134)
                };
                let pb = egui::ProgressBar::new(usage / 100.0)
                    .text(format!("Core {}: {:.0}%", i, usage))
                    .fill(color);
                ui.add_sized([120.0, 18.0], pb);
            }
        });

        // CPU history plot
        if !self.sys_cpu_history.is_empty() {
            let plot = Plot::new("cpu_history")
                .height(150.0)
                .show_axes([true, true])
                .x_axis_label("Elapsed (s)")
                .y_axis_label("CPU %")
                .include_y(0.0)
                .include_y(100.0)
                .legend(Legend::default());

            plot.show(ui, |plot_ui| {
                for (core_idx, history) in self.sys_cpu_history.iter().enumerate() {
                    if history.is_empty() {
                        continue;
                    }
                    let color = PALETTE[core_idx % PALETTE.len()];
                    let points = history_points(history, SYS_SAMPLE_SECS);
                    plot_ui.line(
                        Line::new(format!("Core {}", core_idx), points)
                            .color(color)
                            .width(1.5),
                    );
                }
            });
        }
    }

    pub(crate) fn system_memory_section(&mut self, ui: &mut egui::Ui) {
        let total = self.sys.total_memory();
        let used = total.saturating_sub(self.sys.available_memory());
        let ram_pct = if total > 0 {
            used as f32 / total as f32
        } else {
            0.0
        };
        let total_swap = self.sys.total_swap();
        let swap_pct = if total_swap > 0 {
            self.sys.used_swap() as f32 / total_swap as f32
        } else {
            0.0
        };

        ui.horizontal(|ui| {
            ui.strong("Memory");
            ui.label(
                egui::RichText::new(format!(
                    "Used: {} MB / {} MB ({:.1}%)",
                    used / 1024 / 1024,
                    total / 1024 / 1024,
                    ram_pct * 100.0
                ))
                .weak(),
            );
        });

        // RAM + Swap bars
        ui.horizontal(|ui| {
            ui.add_sized(
                [200.0, 18.0],
                egui::ProgressBar::new(ram_pct)
                    .text(format!("RAM {:.0}%", ram_pct * 100.0))
                    .fill(egui::Color32::from_rgb(77, 166, 242)),
            );

            let swap_color = if swap_pct > 0.5 {
                egui::Color32::from_rgb(230, 80, 56)
            } else {
                egui::Color32::from_rgb(240, 200, 80)
            };
            ui.add_sized(
                [200.0, 18.0],
                egui::ProgressBar::new(swap_pct)
                    .text(format!("Swap {:.0}%", swap_pct * 100.0))
                    .fill(swap_color),
            );
        });

        // Memory history plot
        if !self.sys_mem_history.is_empty() {
            let plot = Plot::new("mem_history")
                .height(120.0)
                .show_axes([true, true])
                .x_axis_label("Elapsed (s)")
                .y_axis_label("%")
                .include_y(0.0)
                .include_y(100.0)
                .legend(Legend::default());

            plot.show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "RAM %",
                        history_points(&self.sys_mem_history, SYS_SAMPLE_SECS),
                    )
                    .color(egui::Color32::from_rgb(77, 166, 242))
                    .width(2.0),
                );
                if !self.sys_swap_history.is_empty() {
                    plot_ui.line(
                        Line::new(
                            "Swap %",
                            history_points(&self.sys_swap_history, SYS_SAMPLE_SECS),
                        )
                        .color(egui::Color32::from_rgb(240, 200, 80))
                        .width(2.0)
                        .style(LineStyle::dashed_dense()),
                    );
                }
            });
        }
    }

    pub(crate) fn system_disk_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Disk (runs directory)");
            for disk in self.sys_disks.list() {
                if self.runs_root.starts_with(disk.mount_point()) {
                    let total = disk.total_space();
                    let avail = disk.available_space();
                    let used = total.saturating_sub(avail);
                    if total > 0 {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {} GB free ({:.1}% used)",
                                avail / 1024 / 1024 / 1024,
                                total / 1024 / 1024 / 1024,
                                used as f64 / total as f64 * 100.0
                            ))
                            .weak(),
                        );
                    }
                    break;
                }
            }
        });

        // Disk usage bar
        if self.sys_disk_total > 0 {
            for disk in self.sys_disks.list() {
                if self.runs_root.starts_with(disk.mount_point()) {
                    let total = disk.total_space();
                    let avail = disk.available_space();
                    let used = total.saturating_sub(avail);
                    let pct = if total > 0 {
                        used as f32 / total as f32
                    } else {
                        0.0
                    };
                    let color = if pct > 0.9 {
                        egui::Color32::from_rgb(230, 80, 56)
                    } else if pct > 0.7 {
                        egui::Color32::from_rgb(240, 200, 80)
                    } else {
                        egui::Color32::from_rgb(140, 217, 115)
                    };
                    ui.add_sized(
                        [400.0, 18.0],
                        egui::ProgressBar::new(pct)
                            .text(format!("{:.1}% used", pct * 100.0))
                            .fill(color),
                    );
                    break;
                }
            }
        }

        // Disk history plot
        if !self.sys_disk_history.is_empty() {
            let plot = Plot::new("disk_history")
                .height(100.0)
                .show_axes([true, true])
                .x_axis_label("Elapsed (s)")
                .y_axis_label("Disk %")
                .include_y(0.0)
                .include_y(100.0);

            plot.show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Disk %",
                        history_points(&self.sys_disk_history, SYS_SAMPLE_SECS),
                    )
                    .color(egui::Color32::from_rgb(191, 115, 242))
                    .width(2.0),
                );
            });
        }
    }

    pub(crate) fn system_network_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Network");
            let rx_latest = self.sys_net_rx_history.last().copied().unwrap_or(0.0);
            let tx_latest = self.sys_net_tx_history.last().copied().unwrap_or(0.0);
            ui.label(
                egui::RichText::new(format!(
                    "↓ {:.1} KB/s  ↑ {:.1} KB/s",
                    rx_latest / 1024.0,
                    tx_latest / 1024.0
                ))
                .weak()
                .monospace(),
            );
        });

        // Network history plot
        if !self.sys_net_rx_history.is_empty() || !self.sys_net_tx_history.is_empty() {
            let plot = Plot::new("net_history")
                .height(100.0)
                .show_axes([true, true])
                .x_axis_label("Elapsed (s)")
                .y_axis_label("KB/s")
                .legend(Legend::default());

            plot.show(ui, |plot_ui| {
                if !self.sys_net_rx_history.is_empty() {
                    let points: Vec<[f64; 2]> =
                        history_points(&self.sys_net_rx_history, SYS_SAMPLE_SECS)
                            .into_iter()
                            .map(|[x, v]| [x, v / 1024.0])
                            .collect();
                    plot_ui.line(
                        Line::new("RX KB/s", points)
                            .color(egui::Color32::from_rgb(77, 217, 217))
                            .width(2.0),
                    );
                }

                if !self.sys_net_tx_history.is_empty() {
                    let points: Vec<[f64; 2]> =
                        history_points(&self.sys_net_tx_history, SYS_SAMPLE_SECS)
                            .into_iter()
                            .map(|[x, v]| [x, v / 1024.0])
                            .collect();
                    plot_ui.line(
                        Line::new("TX KB/s", points)
                            .color(egui::Color32::from_rgb(242, 154, 51))
                            .width(2.0),
                    );
                }
            });
        }
    }

    pub(crate) fn system_processes_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Tracked Processes (rl_agent / rl_dash)");
        });

        if self.sys_processes.is_empty() {
            ui.label(
                egui::RichText::new("No rl_agent or rl_dash processes found")
                    .weak()
                    .small(),
            );
            return;
        }

        egui::Grid::new("process_table")
            .striped(true)
            .min_col_width(80.0)
            .show(ui, |ui| {
                ui.strong("PID");
                ui.strong("Name");
                ui.strong("CPU %");
                ui.strong("RSS");
                ui.end_row();

                for proc in &self.sys_processes {
                    ui.label(proc.pid.to_string());
                    ui.label(&proc.name);
                    ui.label(format!("{:.1}", proc.cpu_percent));
                    ui.label(format!(
                        "{:.1} MB",
                        proc.memory_bytes as f64 / 1024.0 / 1024.0
                    ));
                    ui.end_row();
                }
            });
    }
}
