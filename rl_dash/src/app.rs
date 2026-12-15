use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui;
use sysinfo::{Disks, Networks, System};

use crate::flight;
use crate::model::*;
use crate::{friendly_run_label, short_run_label, METRICS, POLL_MS, RESCAN_EVERY_POLLS};

pub(crate) struct DashApp {
    pub(crate) runs_root: PathBuf,
    /// keyed by run id, kept sorted (BTreeMap iterates in run-id/time order)
    pub(crate) runs: BTreeMap<String, RunModel>,
    pub(crate) visible: BTreeMap<String, bool>,
    pub(crate) metric: usize,
    pub(crate) window: u32,
    pub(crate) follow_live: bool,
    pub(crate) banner: Option<String>,
    /// Polls since the last runs-dir rescan (auto-discovery of new runs).
    pub(crate) polls_since_rescan: u8,
    /// Layout + chart switches (see the side panel).
    pub(crate) view: ViewMode,
    pub(crate) detail_tab: DetailTab,
    /// 3D flight-path viewport and its run/source selection.
    pub(crate) flight_tab: flight::FlightTab,
    /// Explain tab — decision trace rationale, attribution heatmaps, counterfactuals, violations.
    pub(crate) explain_tab: Option<crate::explain::ExplainTab>,
    /// Tab grouping mode and selected group (`None` = the All tab).
    pub(crate) group_mode: GroupMode,
    pub(crate) active_group: Option<String>,
    pub(crate) x_mode: XMode,
    pub(crate) log_y: bool,
    pub(crate) show_best: bool,
    pub(crate) show_evals: bool,
    pub(crate) show_checkpoints: bool,
    pub(crate) seed_bands: bool,
    pub(crate) show_summary: bool,
    /// Last time we polled (for status bar)
    pub(crate) last_poll: Instant,
    /// Track last modification time per run for staleness detection
    pub(crate) last_update: BTreeMap<String, Instant>,
    /// Run list sorting
    pub(crate) sort_by: SortKey,
    pub(crate) sort_desc: bool,
    /// Filters
    pub(crate) filter_text: String,
    pub(crate) hide_completed: bool,
    pub(crate) hide_interrupted: bool,
    /// KPI strip
    pub(crate) show_kpi: bool,
    pub(crate) kpi_expanded: Option<String>,
    /// Left control panel visibility.
    pub(crate) left_panel_open: bool,
    /// System resource monitor
    pub(crate) sys: System,
    pub(crate) sys_disks: Disks,
    pub(crate) sys_networks: Networks,
    pub(crate) sys_cpu_history: Vec<Vec<f32>>, // per-core CPU % history
    pub(crate) sys_mem_history: Vec<f32>,      // RAM used % history
    pub(crate) sys_swap_history: Vec<f32>,     // Swap used % history
    pub(crate) sys_disk_history: Vec<f32>,     // Runs dir used % history
    pub(crate) sys_net_rx_history: Vec<f64>,   // Network RX bytes/sec
    pub(crate) sys_net_tx_history: Vec<f64>,   // Network TX bytes/sec
    pub(crate) sys_last_net: (u64, u64),       // Last net counters for delta (rx, tx)
    pub(crate) sys_disk_total: u64,            // Runs dir total bytes
    pub(crate) sys_processes: Vec<ProcessInfo>, // Tracked processes
}

#[derive(Debug, Clone)]
pub(crate) struct ProcessInfo {
    pub(crate) pid: u32,
    pub(crate) name: String,
    pub(crate) cpu_percent: f32,
    pub(crate) memory_bytes: u64,
}

/// Sort key for run list
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SortKey {
    Name,
    Iters,
    LatestReward,
    Status,
}

impl DashApp {
    pub(crate) fn new(runs_root: PathBuf, metric: usize) -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu();
        sys.refresh_memory();
        let sys_disks = Disks::new_with_refreshed_list();
        let sys_networks = Networks::new_with_refreshed_list();

        let mut app = Self {
            runs_root,
            runs: BTreeMap::new(),
            visible: BTreeMap::new(),
            metric,
            window: 0,
            follow_live: true,
            banner: None,
            polls_since_rescan: 0,
            view: ViewMode::Main,
            detail_tab: DetailTab::Chart,
            flight_tab: flight::FlightTab::new(),
            explain_tab: None,
            group_mode: GroupMode::Model,
            active_group: None,
            x_mode: XMode::Iteration,
            log_y: false,
            show_best: false,
            show_evals: false,
            show_checkpoints: false,
            seed_bands: false,
            show_summary: true,
            last_poll: Instant::now(),
            last_update: BTreeMap::new(),
            sort_by: SortKey::Name,
            sort_desc: false,
            filter_text: String::new(),
            hide_completed: false,
            hide_interrupted: false,
            show_kpi: true,
            kpi_expanded: None,
            left_panel_open: true,
            sys,
            sys_disks,
            sys_networks,
            sys_cpu_history: Vec::new(),
            sys_mem_history: Vec::new(),
            sys_swap_history: Vec::new(),
            sys_disk_history: Vec::new(),
            sys_net_rx_history: Vec::new(),
            sys_net_tx_history: Vec::new(),
            sys_last_net: (0, 0),
            sys_disk_total: 0,
            sys_processes: Vec::new(),
        };
        app.rescan();
        // Initialize network baseline
        {
            let mut rx = 0u64;
            let mut tx = 0u64;
            for (_, net) in &app.sys_networks {
                rx += net.received();
                tx += net.transmitted();
            }
            app.sys_last_net = (rx, tx);
        }
        app
    }

    pub(crate) fn rescan(&mut self) {
        let dirs = discover_runs(&self.runs_root);
        if dirs.is_empty() {
            self.banner = Some(format!(
                "No runs found in {} — start training (rl_agent) or pass --runs <dir>.",
                self.runs_root.display()
            ));
        } else {
            self.banner = None;
        }

        // Keep existing models (their loaded records survive), add new ones,
        // and refresh manifests so a finished run's status shows up.
        let mut seen = BTreeMap::new();
        let mut new_ids: Vec<String> = Vec::new();
        for dir in dirs {
            let id = dir
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| dir.to_string_lossy().into_owned());
            seen.insert(id.clone(), ());
            if !self.runs.contains_key(&id) {
                self.visible.insert(id.clone(), true);
                self.runs.insert(id.clone(), RunModel::new(dir));
                new_ids.push(id);
            }
        }
        for (id, run) in self.runs.iter_mut() {
            if seen.contains_key(id) {
                run.reload_manifest();
            }
        }

        // Poll runs that appeared on this scan immediately. Waiting for the
        // next UI tick made a run that had already written records look empty
        // on the tick it was discovered.
        for id in &new_ids {
            let has_records = if let Some(run) = self.runs.get_mut(id) {
                run.poll();
                !run.records.is_empty()
            } else {
                false
            };
            if has_records {
                self.last_update.insert(id.clone(), Instant::now());
            }
        }

        // Drop runs that disappeared from disk.
        let gone: Vec<String> = self
            .runs
            .keys()
            .filter(|k| !seen.contains_key(*k))
            .cloned()
            .collect();
        for k in gone {
            self.runs.remove(&k);
            self.visible.remove(&k);
        }
    }

    pub(crate) fn poll_all(&mut self) {
        let sample_dt = self.last_poll.elapsed().as_secs_f64();
        for (id, run) in self.runs.iter_mut() {
            let before = run.records.len();
            run.poll();
            if run.records.len() != before {
                self.last_update.insert(id.clone(), Instant::now());
            }
        }
        // Discover runs that landed after launch (the RL tab's trainer spawns
        // its run dir within the first second or two) without a manual click.
        self.polls_since_rescan += 1;
        if self.polls_since_rescan >= RESCAN_EVERY_POLLS {
            self.polls_since_rescan = 0;
            self.rescan();
        }
        if self.follow_live {
            if let Some(newest) = self.active_run_ids().last().cloned() {
                self.visible.insert(newest, true);
            }
        }
        self.poll_system(sample_dt);
        self.last_poll = Instant::now();
    }

    /// Collect system resource metrics and maintain rolling history
    /// (`HISTORY_LEN` samples at [`POLL_MS`] ≈ 30 s).
    pub(crate) fn poll_system(&mut self, sample_dt: f64) {
        const HISTORY_LEN: usize = 150;

        let sys = &mut self.sys;

        // Refresh all subsystems
        sys.refresh_cpu();
        sys.refresh_memory();
        // disks and networks are refreshed on access in sysinfo 0.30
        sys.refresh_processes();

        // --- CPU per-core ---
        let cpus = sys.cpus();
        if self.sys_cpu_history.is_empty() && !cpus.is_empty() {
            // Initialize history vectors for each core
            self.sys_cpu_history = vec![Vec::with_capacity(HISTORY_LEN); cpus.len()];
        }
        for (i, cpu) in cpus.iter().enumerate() {
            if i < self.sys_cpu_history.len() {
                let usage = cpu.cpu_usage();
                self.sys_cpu_history[i].push(usage);
                if self.sys_cpu_history[i].len() > HISTORY_LEN {
                    self.sys_cpu_history[i].remove(0);
                }
            }
        }

        // --- Memory ---
        let total_mem = sys.total_memory() as f64;
        let used_mem = (sys.total_memory() - sys.available_memory()) as f64;
        let mem_pct = if total_mem > 0.0 {
            (used_mem / total_mem * 100.0) as f32
        } else {
            0.0
        };
        self.sys_mem_history.push(mem_pct);
        if self.sys_mem_history.len() > HISTORY_LEN {
            self.sys_mem_history.remove(0);
        }

        // --- Swap ---
        let total_swap = sys.total_swap() as f64;
        let used_swap = sys.used_swap() as f64;
        let swap_pct = if total_swap > 0.0 {
            (used_swap / total_swap * 100.0) as f32
        } else {
            0.0
        };
        self.sys_swap_history.push(swap_pct);
        if self.sys_swap_history.len() > HISTORY_LEN {
            self.sys_swap_history.remove(0);
        }

        // --- Disk (runs directory) ---
        // Refresh disks list and data
        self.sys_disks.refresh_list();
        self.sys_disks.refresh();
        // Use the first disk that contains our runs_root, or the first disk
        let mut disk_pct = 0.0f32;
        let mut disk_total = 0u64;
        for disk in self.sys_disks.list() {
            // Check if this disk contains our runs_root
            let mount_point = disk.mount_point();
            if self.runs_root.starts_with(mount_point) || disk_total == 0 {
                let total = disk.total_space();
                let available = disk.available_space();
                if total > 0 {
                    disk_total = total;
                    let used = total - available;
                    disk_pct = (used as f64 / total as f64 * 100.0) as f32;
                }
            }
        }
        self.sys_disk_total = disk_total;
        self.sys_disk_history.push(disk_pct);
        if self.sys_disk_history.len() > HISTORY_LEN {
            self.sys_disk_history.remove(0);
        }

        // --- Network ---
        // Refresh networks list and data
        self.sys_networks.refresh_list();
        self.sys_networks.refresh();
        let mut rx_total = 0u64;
        let mut tx_total = 0u64;
        for (_, net) in &self.sys_networks {
            rx_total += net.received();
            tx_total += net.transmitted();
        }
        let (last_rx, last_tx) = self.sys_last_net;
        // Use the measured interval rather than assuming POLL_MS: the first
        // sample after launch (and any manual poll) has a shorter gap. Below
        // 50 ms the delta is too small to divide reliably, so carry the last
        // rate forward instead.
        let dt = sample_dt;
        let carry_rx = self.sys_net_rx_history.last().copied().unwrap_or(0.0);
        let carry_tx = self.sys_net_tx_history.last().copied().unwrap_or(0.0);
        let rx_rate = if dt >= 0.05 && rx_total >= last_rx {
            (rx_total - last_rx) as f64 / dt // bytes/sec
        } else {
            carry_rx
        };
        let tx_rate = if dt >= 0.05 && tx_total >= last_tx {
            (tx_total - last_tx) as f64 / dt
        } else {
            carry_tx
        };
        self.sys_last_net = (rx_total, tx_total);
        self.sys_net_rx_history.push(rx_rate);
        self.sys_net_tx_history.push(tx_rate);
        if self.sys_net_rx_history.len() > HISTORY_LEN {
            self.sys_net_rx_history.remove(0);
        }
        if self.sys_net_tx_history.len() > HISTORY_LEN {
            self.sys_net_tx_history.remove(0);
        }

        // --- Processes (track rl_agent, rl_dash) ---
        self.sys_processes.clear();
        for (pid, process) in sys.processes() {
            let name = process.name();
            let lower = name.to_ascii_lowercase();
            if lower.contains("rl_agent") || lower.contains("rl_dash") {
                self.sys_processes.push(ProcessInfo {
                    pid: pid.as_u32(),
                    name: name.to_string(),
                    cpu_percent: process.cpu_usage(),
                    memory_bytes: process.memory(),
                });
            }
        }
        // Sort by CPU usage descending
        self.sys_processes.sort_by(|a, b| {
            b.cpu_percent
                .partial_cmp(&a.cpu_percent)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    pub(crate) fn newest_id(&self) -> Option<String> {
        self.active_run_ids().last().cloned()
    }

    /// True when a run belongs to the active tab (checkboxes are applied too).
    pub(crate) fn run_in_active_group(&self, run: &RunModel) -> bool {
        self.active_group
            .as_deref()
            .is_none_or(|group| run.tab_key(self.group_mode) == group)
    }

    /// Checked *and* inside the active tab — the filter every view uses.
    pub(crate) fn run_is_selected(&self, id: &str, run: &RunModel) -> bool {
        self.visible.get(id).copied().unwrap_or(false) && self.run_in_active_group(run)
    }

    /// Run ids inside the active tab, in chronological (BTreeMap) order.
    pub(crate) fn active_run_ids(&self) -> Vec<String> {
        self.runs
            .iter()
            .filter(|(_, run)| self.run_in_active_group(run))
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Tabs for the current grouping mode, ordered by each group's first run.
    pub(crate) fn group_tabs(&self) -> Vec<GroupTab> {
        let mut tabs: Vec<GroupTab> = Vec::new();
        let mut index: BTreeMap<String, usize> = BTreeMap::new();
        for (id, run) in self.runs.iter() {
            let key = run.tab_key(self.group_mode);
            let label = match self.group_mode {
                GroupMode::Run => short_run_label(id),
                _ => key.clone(),
            };
            if let Some(&i) = index.get(&key) {
                tabs[i].count += 1;
                tabs[i].live |= run.is_live();
            } else {
                index.insert(key.clone(), tabs.len());
                tabs.push(GroupTab {
                    key,
                    label,
                    count: 1,
                    live: run.is_live(),
                });
            }
        }
        tabs
    }

    /// Fall back to the All tab when a rescan removes the selected group.
    pub(crate) fn ensure_active_group(&mut self) {
        let Some(group) = self.active_group.clone() else {
            return;
        };
        if !self
            .runs
            .values()
            .any(|run| run.tab_key(self.group_mode) == group)
        {
            self.active_group = None;
        }
    }

    pub(crate) fn metric_key(&self) -> &'static str {
        METRICS[self.metric].0
    }

    pub(crate) fn metric_label(&self) -> &'static str {
        METRICS[self.metric].1
    }

    /// Runs available to the 3D view as `(id, directory, is_active)`.
    ///
    /// `is_active` means "the writer is probably still appending frames", used
    /// only to label the run and pick a default. A run whose status says
    /// running but whose telemetry has not moved in a while is stale, so it is
    /// not offered as active.
    pub(crate) fn flight_runs(&self) -> Vec<(String, PathBuf, bool)> {
        let now = Instant::now();
        self.runs
            .iter()
            .map(|(id, run)| {
                let fresh = self
                    .last_update
                    .get(id)
                    .is_some_and(|t| now.duration_since(*t) < Duration::from_secs(5));
                (id.clone(), run.dir.clone(), run.is_live() && fresh)
            })
            .collect()
    }

    /// The 3D flight-path tab. It owns its own run selector because a run with
    /// a frame stream is not necessarily one of the checked telemetry runs.
    pub(crate) fn flight_panel(&mut self, ui: &mut egui::Ui) {
        let runs = self.flight_runs();
        self.flight_tab.ui(ui, &runs);
    }

    /// Explain tab — decision trace rationale, attribution heatmaps, counterfactuals, violations.
    pub(crate) fn explain_panel(&mut self, ui: &mut egui::Ui) {
        // `active_group` is a model label (the default grouping mode is
        // Model), which is not a run id — resolving a run through it left the
        // Explain tab empty for most users. The visible run is the newest one
        // in the active group.
        let active_id = self.active_run_ids().last().cloned();
        let run = active_id.as_ref().and_then(|id| self.runs.get(id));

        if self.explain_tab.is_none() {
            self.explain_tab = Some(crate::explain::ExplainTab::new());
        }

        if let Some(explain_tab) = &mut self.explain_tab {
            explain_tab.ui(ui, run);
            explain_tab.poll_results();
        }
    }
}

impl eframe::App for DashApp {
    // egui ≥0.35 hands the app a root `Ui` instead of a bare `Context`.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(18, 24, 34);
        visuals.window_fill = egui::Color32::from_rgb(18, 24, 34);
        visuals.extreme_bg_color = egui::Color32::from_rgb(12, 16, 24);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(35, 45, 62);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(50, 70, 100);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(60, 120, 190);
        visuals.selection.bg_fill = egui::Color32::from_rgb(45, 110, 180);
        visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(170, 220, 255));
        visuals.hyperlink_color = egui::Color32::from_rgb(120, 190, 255);
        visuals.warn_fg_color = egui::Color32::from_rgb(242, 204, 77);
        visuals.error_fg_color = egui::Color32::from_rgb(242, 115, 102);
        ctx.set_visuals(visuals);
        // egui may repaint more often than the poll cadence (input, animations),
        // so gate the file/system I/O on wall-clock time instead of frame count.
        if self.last_poll.elapsed() >= Duration::from_millis(POLL_MS) {
            self.poll_all();
        }
        self.ensure_active_group();
        ctx.request_repaint_after(Duration::from_millis(POLL_MS));

        // Keyboard shortcuts
        if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            self.follow_live = !self.follow_live;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.rescan();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::H)) {
            self.view = match self.view {
                ViewMode::Main => ViewMode::Detail,
                ViewMode::Detail => ViewMode::Main,
            };
        }
        if ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft)) {
            if self.metric == 0 {
                self.metric = METRICS.len() - 1;
            } else {
                self.metric -= 1;
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) {
            self.metric = (self.metric + 1) % METRICS.len();
        }

        if self.left_panel_open {
            egui::Panel::left("runs")
                .resizable(true)
                .default_size(320.0)
                .show(ui, |ui| self.side_panel(ui));
        }

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                // System resource monitor (CPU / RAM)
                let mut sys = System::new_all();
                sys.refresh_memory();
                let cpu_usage = if let Some(c) = sys.cpus().first() { c.cpu_usage() } else { 0.0 };
                let ram_used = sys.total_memory() - sys.available_memory();
                let ram_total = sys.total_memory();
                ui.add(egui::ProgressBar::new((cpu_usage / 100.0).clamp(0.0,1.0)).fill(egui::Color32::from_rgb(77, 166, 242)).text(format!("CPU {:.0}%", cpu_usage)));
                ui.add(egui::ProgressBar::new((ram_used as f32 / ram_total.max(1) as f32).clamp(0.0,1.0)).fill(egui::Color32::from_rgb(140, 217, 115)).text(format!("RAM {:.0}MB / {:.0}MB", ram_used / 1024 / 1024, ram_total / 1024 / 1024)));

                let tab_ids = self.active_run_ids();
                let tab_total = tab_ids.len();
                let tab_checked = tab_ids
                    .iter()
                    .filter(|id| self.visible.get(*id).copied().unwrap_or(false))
                    .count();
                let checked_total = self.visible.values().filter(|&&v| v).count();
                let total = self.runs.len();
                let scope = self.active_group.as_deref().unwrap_or("All");
                ui.label(
                    egui::RichText::new(format!(
                        "Runs: {tab_checked}/{tab_total} in tab • {checked_total} checked / {total} total • Tab: {scope} • Last poll: {}ms ago",
                        self.last_poll.elapsed().as_millis()
                    ))
                    .small()
                    .weak(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new("Space=follow • R=rescan • H=Main/Detail • ←/→=metric")
                            .small()
                            .weak(),
                    );
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                self.group_tab_bar(ui);
                ui.separator();
                ui.horizontal(|ui| {
                    let panel_label = if self.left_panel_open { "◀ Hide controls" } else { "▶ Show controls" };
                    if ui.selectable_label(self.left_panel_open, panel_label).clicked() {
                        self.left_panel_open = !self.left_panel_open;
                    }
                    ui.separator();
                    ui.selectable_value(&mut self.view, ViewMode::Main, "Main Dashboard");
                    ui.selectable_value(&mut self.view, ViewMode::Detail, "Detailed Analysis");
                });
                ui.separator();
                if self.view == ViewMode::Main {
                    self.command_center_panel(ui);
                } else {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Chart, "Chart");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Heatmap, "Heatmap");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Table, "Table");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Bar, "Bar");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Scatter, "Scatter");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::System, "System");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Flight, "3D Flight");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Explain, "Explain");
                });
                ui.separator();
                match self.detail_tab {
                    DetailTab::Chart => self.plot_panel(ui),
                    DetailTab::Heatmap => self.heatmap_panel(ui),
                    DetailTab::Table => self.table_panel(ui),
                    DetailTab::Bar => self.bar_panel(ui),
                    DetailTab::Scatter => self.scatter_panel(ui),
                    DetailTab::System => self.system_panel(ui),
                    DetailTab::Flight => self.flight_panel(ui),
                    DetailTab::Explain => self.explain_panel(ui),
                }
            }
            });
        });
    }
}

impl DashApp {
    /// Horizontal tab bar: All + one tab per group in the selected mode.
    pub(crate) fn group_tab_bar(&mut self, ui: &mut egui::Ui) {
        let tabs = self.group_tabs();
        let active = self.active_group.clone();
        let total = self.runs.len();
        let mut pick: Option<Option<String>> = None;
        let mut mode = self.group_mode;

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Tabs").small().weak());
            egui::ComboBox::from_id_salt("group_mode")
                .selected_text(mode.label())
                .width(120.0)
                .show_ui(ui, |ui| {
                    for m in GroupMode::ALL {
                        ui.selectable_value(&mut mode, m, m.label())
                            .on_hover_text(m.hint());
                    }
                });
            ui.separator();
            if ui
                .selectable_label(active.is_none(), format!("All ({total})"))
                .on_hover_text("Show every checked run")
                .clicked()
            {
                pick = Some(None);
            }
            egui::ScrollArea::horizontal()
                .id_salt("group_tabs")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        for tab in &tabs {
                            let selected = active.as_deref() == Some(tab.key.as_str());
                            let text = if tab.live {
                                format!("● {} ({})", tab.label, tab.count)
                            } else {
                                format!("{} ({})", tab.label, tab.count)
                            };
                            if ui
                                .selectable_label(selected, text)
                                .on_hover_text(format!(
                                    "{} · {} run(s) · grouped by {}",
                                    tab.label,
                                    tab.count,
                                    mode.label().to_lowercase()
                                ))
                                .clicked()
                            {
                                pick = Some(Some(tab.key.clone()));
                            }
                        }
                    });
                });
        });

        if mode != self.group_mode {
            self.group_mode = mode;
            self.active_group = None;
        } else if let Some(sel) = pick {
            self.active_group = sel;
        }
    }

    pub(crate) fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading("rl_dash");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Hide").clicked() { self.left_panel_open = false; }
            });
        });
        ui.label(
            egui::RichText::new(format!("runs: {}", self.runs_root.display()))
                .weak()
                .small(),
        );
        ui.separator();

        egui::ComboBox::from_label("Metric")
            .selected_text(self.metric_label())
            .width(260.0)
            .show_ui(ui, |ui| {
                for (i, (_, label)) in METRICS.iter().enumerate() {
                    ui.selectable_value(&mut self.metric, i, *label);
                }
            });

        ui.horizontal(|ui| {
            ui.label("View:");
            ui.selectable_value(&mut self.view, ViewMode::Main, "Main");
            ui.selectable_value(&mut self.view, ViewMode::Detail, "Detail");
        });

        egui::ComboBox::from_label("X-axis")
            .selected_text(match self.x_mode {
                XMode::Iteration => "Iteration",
                XMode::Steps => "Env steps",
                XMode::Elapsed => "Wall clock",
            })
            .width(260.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.x_mode, XMode::Iteration, "Iteration");
                ui.selectable_value(&mut self.x_mode, XMode::Steps, "Env steps");
                ui.selectable_value(&mut self.x_mode, XMode::Elapsed, "Wall clock");
            });

        let smooth_label = if self.window == 0 {
            "Smoothing: off".to_string()
        } else {
            format!("Smoothing: window {}", self.window)
        };
        ui.add(egui::Slider::new(&mut self.window, 0..=50).text(smooth_label));

        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show_best, "Best-so-far");
            ui.checkbox(&mut self.log_y, "Log y");
            ui.checkbox(&mut self.show_evals, "Evaluations");
            ui.checkbox(&mut self.show_checkpoints, "Checkpoints");
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.seed_bands, "Seed bands");
            ui.checkbox(&mut self.show_summary, "Run summary");
        });

        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.follow_live, "Follow live run");
            ui.checkbox(&mut self.show_kpi, "KPIs");
        });
        ui.horizontal_wrapped(|ui| {
            if ui.add(egui::Button::new("Rescan").fill(egui::Color32::from_rgb(45, 90, 140))).clicked() {
                self.rescan();
            }
            if ui.add(egui::Button::new("Select all").fill(egui::Color32::from_rgb(45, 110, 75))).clicked() {
                for id in self.active_run_ids() {
                    self.visible.insert(id, true);
                }
            }
            if ui.add(egui::Button::new("Uncheck all").fill(egui::Color32::from_rgb(90, 80, 45))).clicked() {
                for id in self.active_run_ids() {
                    self.visible.insert(id, false);
                }
            }
            if ui.add(egui::Button::new("Clear data").fill(egui::Color32::from_rgb(120, 55, 55))).clicked() {
                self.runs.clear();
                self.visible.clear();
                self.last_update.clear();
                self.active_group = None;
                self.banner =
                    Some("Data cleared. Click Rescan to reload runs from disk.".to_string());
            }
        });

        if let Some(banner) = self.banner.clone() {
            ui.colored_label(egui::Color32::YELLOW, banner);
        }

        ui.separator();
        egui::CollapsingHeader::new("Sort & Filter").id_salt("sort_filter_header").show(ui, |ui| {
            egui::ComboBox::from_label("Sort by")
                .selected_text(match self.sort_by {
                    SortKey::Name => "Name",
                    SortKey::Iters => "Iterations",
                    SortKey::LatestReward => "Latest reward",
                    SortKey::Status => "Status",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.sort_by, SortKey::Name, "Name");
                    ui.selectable_value(&mut self.sort_by, SortKey::Iters, "Iterations");
                    ui.selectable_value(&mut self.sort_by, SortKey::LatestReward, "Latest reward");
                    ui.selectable_value(&mut self.sort_by, SortKey::Status, "Status");
                });
            ui.checkbox(&mut self.sort_desc, "Descending");
            ui.text_edit_singleline(&mut self.filter_text);
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.hide_completed, "Hide completed");
                ui.checkbox(&mut self.hide_interrupted, "Hide interrupted");
            });
        });
        ui.separator();
        ui.label(egui::RichText::new("Runs").strong());
        if let Some(group) = &self.active_group {
            ui.label(egui::RichText::new(format!("tab: {group}")).small().weak());
        }

        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.runs.is_empty() {
                ui.label(
                    egui::RichText::new("No runs found.\n\nStart training with rl_agent or click Rescan.\nCheck the runs path above.")
                        .weak()
                        .small(),
                );
                return;
            }
            let newest = self.newest_id();
            let filter_lower = self.filter_text.to_lowercase();
            let mut ids: Vec<String> = self.runs.keys().cloned().collect();
            ids.retain(|id| {
                let Some(run) = self.runs.get(id) else {
                    return false;
                };
                if !self.run_in_active_group(run) {
                    return false;
                }
                if !self.filter_text.is_empty() && !id.to_lowercase().contains(&filter_lower) {
                    return false;
                }
                let status = run.status();
                if self.hide_completed && status == "completed" {
                    return false;
                }
                if self.hide_interrupted && status == "interrupted" {
                    return false;
                }
                true
            });
            ids.sort_by(|a, b| {
                let ord = match self.sort_by {
                    SortKey::Name => a.cmp(b),
                    SortKey::Iters => {
                        let la = self.runs.get(a).map(|r| r.records.len()).unwrap_or(0);
                        let lb = self.runs.get(b).map(|r| r.records.len()).unwrap_or(0);
                        la.cmp(&lb)
                    }
                    SortKey::LatestReward => {
                        let fa = self
                            .runs
                            .get(a)
                            .and_then(|r| r.series_for("mean_reward_per_step", XMode::Iteration).last().map(|p| p[1]))
                            .unwrap_or(f64::NEG_INFINITY);
                        let fb = self
                            .runs
                            .get(b)
                            .and_then(|r| r.series_for("mean_reward_per_step", XMode::Iteration).last().map(|p| p[1]))
                            .unwrap_or(f64::NEG_INFINITY);
                        fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
                    }
                    SortKey::Status => {
                        let sa = self.runs.get(a).map(|r| r.status()).unwrap_or("");
                        let sb = self.runs.get(b).map(|r| r.status()).unwrap_or("");
                        sa.cmp(sb)
                    }
                };
                if self.sort_desc { ord.reverse() } else { ord }
            });
            for id in ids {
                let run = &self.runs[&id];
                let status = run.status().to_string();
                let live = run.is_live();
                let stale_secs = self
                    .last_update
                    .get(&id)
                    .map(|t| t.elapsed().as_secs())
                    .unwrap_or(u64::MAX);
                let color = if live && stale_secs > 30 {
                    egui::Color32::from_rgb(242, 204, 77) // stale live
                } else if live {
                    egui::Color32::from_rgb(115, 217, 134)
                } else if status == "completed" {
                    egui::Color32::from_rgb(150, 170, 200)
                } else {
                    egui::Color32::from_rgb(242, 154, 51)
                };
                let is_newest = Some(id.clone()) == newest;
                let series_len = run.records.len();

                ui.horizontal(|ui| {
                    let vis = self.visible.entry(id.clone()).or_insert(true);
                    ui.checkbox(vis, "");
                    let display = friendly_run_label(&id);
                    let label = if is_newest { format!("{display}  ◀ latest") } else { display.clone() };
                    ui.colored_label(color, egui::RichText::new(label).strong());
                });
                ui.horizontal_wrapped(|ui| {
                    let status_text = if live && stale_secs > 30 {
                        "stale"
                    } else if live {
                        "live"
                    } else {
                        status.as_str()
                    };
                    ui.colored_label(color, egui::RichText::new(format!("● {status_text}")).small());
                    ui.label(egui::RichText::new(format!("{} pts", series_len)).small().weak());
                    if let Some(algo) = run.manifest.as_ref().and_then(|m| m.algo.clone()) {
                        ui.label(egui::RichText::new(algo).small().weak());
                    }
                    if live && stale_secs < u64::MAX {
                        ui.label(egui::RichText::new(format!("{}s ago", stale_secs)).small().weak());
                    }
                });
                ui.label(egui::RichText::new(format!("id: {}", short_run_label(&id))).small().weak().monospace());
                if let Some(err) = &run.error {
                    ui.label(egui::RichText::new(format!("    {err}")).weak().small());
                }
            }
        });
    }
}

pub(crate) fn parse_args() -> (PathBuf, usize) {
    let mut root = PathBuf::from("runs");
    let mut metric = 0usize;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--runs" => {
                if let Some(v) = it.next() {
                    root = PathBuf::from(v);
                }
            }
            "--metric" => {
                if let Some(v) = it.next() {
                    metric = METRICS.iter().position(|(k, _)| *k == v).unwrap_or(0);
                }
            }
            "--help" | "-h" => {
                println!(
                    "rl_dash — rl_agent training telemetry dashboard\n\n\
                     USAGE:\n  rl_dash [--runs DIR] [--metric KEY]\n\n\
                     METRICS:\n  {}",
                    METRICS
                        .iter()
                        .map(|(k, l)| format!("  {k:20} {l}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("rl_dash: unknown argument `{other}` (see --help)");
                std::process::exit(2);
            }
        }
    }
    (root, metric)
}
