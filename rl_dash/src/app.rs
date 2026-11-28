use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Points, Polygon, VLine};
use sysinfo::{Disks, Networks, System};

use crate::flight;
use crate::model::*;
use crate::{fmt, fmt_duration, history_points, log10_pts, lower_is_better, short_run_label, smooth, best_so_far, value_color, EVAL_MARKER, CKPT_MARKER, METRICS, PALETTE, POLL_MS, RESCAN_EVERY_POLLS, SYS_SAMPLE_SECS};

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
    /// System resource monitor
    pub(crate) sys: System,
    pub(crate) sys_disks: Disks,
    pub(crate) sys_networks: Networks,
    pub(crate) sys_cpu_history: Vec<Vec<f32>>,  // per-core CPU % history
    pub(crate) sys_mem_history: Vec<f32>,       // RAM used % history
    pub(crate) sys_swap_history: Vec<f32>,      // Swap used % history
    pub(crate) sys_disk_history: Vec<f32>,      // Runs dir used % history
    pub(crate) sys_net_rx_history: Vec<f64>,    // Network RX bytes/sec
    pub(crate) sys_net_tx_history: Vec<f64>,    // Network TX bytes/sec
    pub(crate) sys_last_net: (u64, u64),        // Last net counters for delta (rx, tx)
    pub(crate) sys_disk_total: u64,             // Runs dir total bytes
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
}

impl eframe::App for DashApp {
    // egui ≥0.35 hands the app a root `Ui` instead of a bare `Context`.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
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

        egui::Panel::left("runs")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| self.side_panel(ui));

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                // System resource monitor (CPU / RAM)
                let mut sys = System::new_all();
                sys.refresh_memory();
                let cpu_usage = if let Some(c) = sys.cpus().first() { c.cpu_usage() } else { 0.0 };
                let ram_used = sys.total_memory() - sys.available_memory();
                let ram_total = sys.total_memory();
                ui.add(egui::ProgressBar::new(cpu_usage / 100.0).text(format!("CPU {:.0}%", cpu_usage)));
                ui.add(egui::ProgressBar::new(ram_used as f32 / ram_total as f32).text(format!("RAM {:.0}MB / {:.0}MB", ram_used / 1024 / 1024, ram_total / 1024 / 1024)));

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
            self.group_tab_bar(ui);
            ui.separator();
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.view, ViewMode::Main, "Main Dashboard");
                ui.selectable_value(&mut self.view, ViewMode::Detail, "Detailed Analysis");
            });
            ui.separator();
            if self.show_kpi && self.view == ViewMode::Main {
                self.kpi_strip(ui);
                ui.separator();
            }
            if self.view == ViewMode::Main {
                // Main screen: compact overview - show chart + quick summaries
                ui.horizontal(|ui| {
                    ui.heading("Overview");
                    ui.label(
                        egui::RichText::new(
                            "Click 'Detailed Analysis' for Heatmap/Table/Bar/Scatter/System/3D Flight",
                        )
                        .small()
                        .weak(),
                    );
                });
                self.plot_panel(ui);
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Chart, "Chart");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Heatmap, "Heatmap");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Table, "Table");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Bar, "Bar");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Scatter, "Scatter");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::System, "System");
                    ui.selectable_value(&mut self.detail_tab, DetailTab::Flight, "3D Flight");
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
                }
            }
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
        ui.heading("rl_dash");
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
            let follow = &mut self.follow_live;
            ui.checkbox(follow, "Follow live run");
            ui.checkbox(&mut self.show_kpi, "KPIs");
            if ui.button("Rescan").clicked() {
                self.rescan();
            }
            if ui.button("Clear data").clicked() {
                self.runs.clear();
                self.visible.clear();
                self.last_update.clear();
                self.active_group = None;
                self.banner =
                    Some("Data cleared. Click Rescan to reload runs from disk.".to_string());
            }
            if ui.button("Select all").clicked() {
                for id in self.active_run_ids() {
                    self.visible.insert(id, true);
                }
            }
            if ui.button("Uncheck all").clicked() {
                for id in self.active_run_ids() {
                    self.visible.insert(id, false);
                }
            }
        });

        if let Some(banner) = self.banner.clone() {
            ui.colored_label(egui::Color32::YELLOW, banner);
        }

        ui.separator();
        ui.collapsing("Sort & Filter", |ui| {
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
                    let label = if is_newest {
                        format!("{id} ◀")
                    } else {
                        id.clone()
                    };
                    ui.label(egui::RichText::new(label).monospace());
                    let status_text = if live && stale_secs > 30 {
                        "● stale"
                    } else if live {
                        "● live"
                    } else {
                        status.as_str()
                    };
                    ui.colored_label(color, status_text);
                });
                if run.error.is_none() {
                    ui.label(
                        egui::RichText::new(format!(
                            "    {} · {} pts{}{}",
                            run.manifest
                                .as_ref()
                                .and_then(|m| m.algo.clone())
                                .unwrap_or_else(|| "?".into()),
                            series_len,
                            run.manifest
                                .as_ref()
                                .and_then(|m| m.git_commit.clone())
                                .map(|c| format!(" · {c}"))
                                .unwrap_or_default(),
                            if live && stale_secs < u64::MAX {
                                format!(" · {}s ago", stale_secs)
                            } else {
                                String::new()
                            }
                        ))
                        .weak()
                        .small(),
                    );
                } else if let Some(err) = &run.error {
                    ui.label(egui::RichText::new(format!("    {err}")).weak().small());
                }
            }
        });
    }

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
                            fmt(series.last().unwrap()[1])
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

// ── Entry point ──────────────────────────────────────────────────────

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

