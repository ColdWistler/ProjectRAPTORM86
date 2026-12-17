//! The worker thread: the only place that touches the filesystem.
//!
//! It owns the canonical dashboard state — run discovery and `metrics.jsonl`
//! tailing, sysinfo sampling, flight ring/episode decoding and explain
//! background jobs — and publishes immutable [`DashboardSnapshot`]s over a
//! channel. The GPUI view never reads a file, parses JSON, refreshes sysinfo or
//! decodes flight data: it renders the latest snapshot and sends
//! [`UiCommand`]s back. See `docs/superpowers/specs/2026-12-15-rl-dash-gpui-design.md`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use sysinfo::{Disks, Networks, System};

use crate::model::{self, RunModel};
use crate::state::{apply_command, DashboardSnapshot, RunSnapshot, UiCommand, WorkerState};
use crate::{METRICS, POLL_MS, RESCAN_EVERY_POLLS};

use crate::explain::{CfPreset, ExplainTab};
use crate::flight::{FlightSource, FlightTab};

/// Keys the "Latest values" card shows, paired with their short label.
const LATEST_VALUE_KEYS: &[(&str, &str)] = &[
    ("mean_reward_per_step", "reward"),
    ("policy_loss", "p_loss"),
    ("entropy", "entropy"),
    ("crash_rate", "crash"),
    ("eval_reward", "eval"),
    ("steps_per_s", "sps"),
];

/// Rolling history length for the system panel (~30 s at `POLL_MS`).
const HISTORY_LEN: usize = 150;

pub fn spawn_worker(
    runs_root: PathBuf,
    metric: usize,
) -> (Sender<UiCommand>, Receiver<DashboardSnapshot>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<UiCommand>();
    let (snap_tx, snap_rx) = mpsc::channel::<DashboardSnapshot>();

    std::thread::spawn(move || {
        let mut state = WorkerState::new(runs_root.clone(), metric);
        let mut runs: BTreeMap<String, RunModel> = BTreeMap::new();
        let mut last_update: BTreeMap<String, Instant> = BTreeMap::new();
        let mut polls_since_rescan: u8 = RESCAN_EVERY_POLLS;
        // Set by ClearData: auto-discovery stays off until an explicit Rescan,
        // so "Data cleared. Click Rescan to reload runs from disk." is honest.
        let mut cleared = false;
        let mut sys = System::new_all();
        let mut disks = Disks::new_with_refreshed_list();
        let mut networks = Networks::new_with_refreshed_list();
        let mut last_net: (u64, u64) = (0, 0);
        let mut flight = FlightTab::new();
        let mut explain = ExplainTab::new();
        let mut sys_history = SysHistory::default();

        loop {
            let mut dirty = false;
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    UiCommand::Quit => return,
                    UiCommand::Rescan => {
                        polls_since_rescan = RESCAN_EVERY_POLLS;
                        cleared = false;
                        dirty = true;
                    }
                    UiCommand::ClearData(id) => {
                        runs.clear();
                        state.visible.clear();
                        state.visible.retain(|k, _| k == &id);
                        if let Some(v) = state.visible.get_mut(&id) {
                            *v = true;
                        }
                        last_update.clear();
                        state.active_group = None;
                        cleared = true;
                        state.banner =
                            Some("Data cleared. Click Rescan to reload runs from disk.".into());
                        dirty = true;
                    }
                    UiCommand::FlightSelectRun(id) => {
                        let ids: Vec<String> = runs.keys().cloned().collect();
                        let list: Vec<(String, PathBuf, bool)> = ids
                            .iter()
                            .map(|id| {
                                let dir = runs
                                    .get(id)
                                    .map(|r| r.dir.clone())
                                    .unwrap_or_else(|| state.runs_root.join(id));
                                let fresh = last_update
                                    .get(id)
                                    .is_some_and(|t| t.elapsed() < Duration::from_secs(5));
                                let active =
                                    runs.get(id).is_some_and(|r| r.is_live()) && fresh;
                                (id.clone(), dir, active)
                            })
                            .collect();
                        flight.select_run(id, &list);
                        dirty = true;
                    }
                    UiCommand::FlightSelectSourceLive => {
                        flight.select_source(FlightSource::Live);
                        dirty = true;
                    }
                    UiCommand::FlightSelectEpisode(ep) => {
                        flight.select_episode_replay(ep);
                        dirty = true;
                    }
                    UiCommand::ExplainSelectIteration(index) => {
                        explain.select_iteration(index);
                        dirty = true;
                    }
                    UiCommand::ExplainSelectEpisode(ep) => {
                        explain.select_episode(ep);
                        dirty = true;
                    }
                    UiCommand::ExplainSetActionDim(dim) => {
                        explain.set_action_dim(dim);
                        dirty = true;
                    }
                    UiCommand::ExplainSetIgSteps(steps) => {
                        explain.set_ig_steps(steps);
                        dirty = true;
                    }
                    UiCommand::ExplainSetOntologyPath(path) => {
                        explain.set_ontology_path(path);
                        dirty = true;
                    }
                    UiCommand::ExplainCounterfactual(preset) => {
                        let preset = match preset {
                            crate::state::CfPreset::ZeroSurfaces => CfPreset::ZeroSurfaces,
                            crate::state::CfPreset::ZeroMission => CfPreset::ZeroMission,
                            crate::state::CfPreset::Reset => CfPreset::Reset,
                        };
                        explain.counterfactual_preset(preset);
                        dirty = true;
                    }
                    UiCommand::ExplainSelectCell(cell) => {
                        explain.select_cell(cell);
                        dirty = true;
                    }
                    UiCommand::ExplainToggleCollapsed(id) => {
                        explain.toggle_collapsed(&id);
                        dirty = true;
                    }
                    UiCommand::ExplainComputeHeatmap => {
                        let active = active_explain_run(&state, &runs);
                        explain.compute_heatmap(active);
                        dirty = true;
                    }
                    UiCommand::ExplainExport { .. } => {
                        let active = active_explain_run(&state, &runs);
                        explain.export(active);
                        dirty = true;
                    }
                    UiCommand::SetCheckpointDir(dir) => {
                        explain.set_checkpoint_dir(dir);
                        dirty = true;
                    }
                    other => { apply_command(&mut state, other); dirty = true; }
                }
            }

            if !cleared && (polls_since_rescan >= RESCAN_EVERY_POLLS || runs.is_empty()) {
                rescan(&mut state, &mut runs, &mut last_update);
                polls_since_rescan = 0;
                dirty = true;
            }

            if state.last_poll.elapsed() >= Duration::from_millis(POLL_MS) {
                let sample_dt = state.last_poll.elapsed().as_secs_f64();
                for (id, run) in runs.iter_mut() {
                    let before = run.records.len();
                    run.poll();
                    if run.records.len() != before {
                        last_update.insert(id.clone(), Instant::now());
                    }
                }
                polls_since_rescan = polls_since_rescan.saturating_add(1);
                if state.follow_live {
                    if let Some(newest) = newest_id(&runs) {
                        state.visible.insert(newest, true);
                    }
                }
                if state.detail_tab == crate::state::DetailTab::Flight {
                    let ids: Vec<String> = runs.keys().cloned().collect();
                    let list: Vec<(String, PathBuf, bool)> = ids
                        .iter()
                        .map(|id| {
                            let dir = runs
                                .get(id)
                                .map(|r| r.dir.clone())
                                .unwrap_or_else(|| state.runs_root.join(id));
                            let fresh = last_update
                                .get(id)
                                .is_some_and(|t| t.elapsed() < Duration::from_secs(5));
                            let active = runs.get(id).is_some_and(|r| r.is_live()) && fresh;
                            (id.clone(), dir, active)
                        })
                        .collect();
                    flight.poll(&list);
                }
                sys_history.sample(&sys, &disks, &networks, &state, &mut last_net, sample_dt);
                poll_system(&mut sys, &mut disks, &mut networks, &mut last_net, &state, sample_dt);
                state.last_poll = Instant::now();
                dirty = true;
            }

            if dirty {
                let mut snap = state.snapshot(run_snapshots(&state, &runs, &last_update));
                snap.system = system_snapshot(&mut sys, &disks, &networks, &state, &sys_history);
                snap.flight = flight_snapshot(&state, &runs, &last_update, &mut flight);
                let active = active_explain_run(&state, &runs);
                snap.explain = explain.snapshot(active);
                if snap_tx.send(snap).is_err() {
                    return;
                }
            }

            std::thread::sleep(Duration::from_millis(20));
        }
    });

    (cmd_tx, snap_rx)
}

/// Discover runs, add new ones, refresh manifests, drop vanished ones.
fn rescan(
    state: &mut WorkerState,
    runs: &mut BTreeMap<String, RunModel>,
    last_update: &mut BTreeMap<String, Instant>,
) {
    let dirs = model::discover_runs(&state.runs_root);
    if dirs.is_empty() {
        state.banner = Some(format!(
            "No runs found in {} — start training (rl_agent) or pass --runs <dir>.",
            state.runs_root.display()
        ));
    } else {
        state.banner = None;
    }

    let mut seen = BTreeMap::new();
    for dir in dirs {
        let id = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| dir.to_string_lossy().into_owned());
        seen.insert(id.clone(), ());
        if !runs.contains_key(&id) {
            state.visible.insert(id.clone(), true);
            let mut run = RunModel::new(dir);
            run.reload_manifest();
            run.poll();
            if !run.records.is_empty() {
                last_update.insert(id.clone(), Instant::now());
            }
            runs.insert(id.clone(), run);
        } else if let Some(run) = runs.get_mut(&id) {
            run.reload_manifest();
        }
    }

    let gone: Vec<String> = runs.keys().filter(|k| !seen.contains_key(*k)).cloned().collect();
    for k in gone {
        runs.remove(&k);
        state.visible.remove(&k);
        last_update.remove(&k);
    }
    if let Some(group) = state.active_group.clone() {
        if !runs.values().any(|r| r.tab_key(model_group_mode(state.group_mode)) == group) {
            state.active_group = None;
        }
    }
}

fn newest_id(runs: &BTreeMap<String, RunModel>) -> Option<String> {
    runs.iter().last().map(|(id, _)| id.clone())
}

/// The group tab a run belongs to, for the selected grouping mode.
fn group_key_of(state: &WorkerState, run: &RunModel) -> String {
    let manifest = run.manifest.as_ref();
    let model_name = run
        .explicit_model_name()
        .or_else(|| run.run_id_label())
        .unwrap_or_else(|| run.architecture_label());
    let mission = manifest
        .and_then(|m| {
            m.command_line
                .iter()
                .position(|a| a == "--mission")
                .and_then(|i| m.command_line.get(i + 1))
                .cloned()
        })
        .unwrap_or_else(|| "—".to_string());
    crate::state::GroupMode::key(state.group_mode, &model_name, &mission, run.status())
}

fn model_group_mode(mode: crate::state::GroupMode) -> model::GroupMode {
    match mode {
        crate::state::GroupMode::Model => model::GroupMode::Model,
        crate::state::GroupMode::Mission => model::GroupMode::Run,
        crate::state::GroupMode::Status => model::GroupMode::Architecture,
    }
}

fn model_x_mode(mode: crate::state::XMode) -> model::XMode {
    match mode {
        crate::state::XMode::Iteration => model::XMode::Iteration,
        crate::state::XMode::EnvSteps => model::XMode::Steps,
        crate::state::XMode::WallClock => model::XMode::Elapsed,
    }
}

fn run_snapshots(
    state: &WorkerState,
    runs: &BTreeMap<String, RunModel>,
    last_update: &BTreeMap<String, Instant>,
) -> Vec<RunSnapshot> {
    let key = METRICS[state.selected_metric.min(METRICS.len() - 1)].0;
    let mode = model_x_mode(state.x_mode);
    runs.iter()
        .map(|(id, run)| {
            let stale_secs = last_update.get(id).map(|t| t.elapsed().as_secs());
            let manifest = run.manifest.as_ref();
            RunSnapshot {
                id: id.clone(),
                status: run.status().to_string(),
                model_name: run
                    .explicit_model_name()
                    .or_else(|| run.run_id_label())
                    .unwrap_or_else(|| run.architecture_label()),
                algo: manifest.and_then(|m| m.algo.clone()).unwrap_or_default(),
                backend: manifest.and_then(|m| m.backend.clone()).unwrap_or_default(),
                mission: group_key_of(state, run),
                iters: run.records.len(),
                latest_reward: run.latest("mean_reward_per_step"),
                is_live: run.is_live(),
                series: run.series_for(key, mode),
                latest_values: LATEST_VALUE_KEYS
                    .iter()
                    .map(|(k, label)| (k.to_string(), label.to_string(), run.latest(k)))
                    .collect(),
                sparklines: crate::state::KPI_KEYS
                    .iter()
                    .map(|(k, _)| (k.to_string(), run.sparkline(k, crate::state::KPI_LOOKBACK * 2)))
                    .collect(),
                eval_dots: if state.show_evals { run.eval_reward_dots(mode) } else { Vec::new() },
                eval_xs: if state.show_evals { run.eval_xs(mode) } else { Vec::new() },
                checkpoint_xs: if state.show_checkpoints { run.checkpoint_xs(mode) } else { Vec::new() },
                group_key: run.group_key(),
                rolling: run.rolling_stats(key),
                stale_secs,
                wall_secs: run.last_elapsed(),
                env_steps: run.total_env_steps(),
                mean_sps: run.mean_sps(),
                error: None,
            }
        })
        .collect()
}

/// One sysinfo pass; the UI only ever receives its result.
fn poll_system(
    sys: &mut System,
    disks: &mut Disks,
    networks: &mut Networks,
    last_net: &mut (u64, u64),
    state: &WorkerState,
    sample_dt: f64,
) {
    sys.refresh_cpu();
    sys.refresh_memory();
    sys.refresh_processes();
    disks.refresh_list();
    disks.refresh();
    networks.refresh_list();
    networks.refresh();
    let _ = (last_net, state, sample_dt);
}

fn system_snapshot(
    sys: &mut System,
    _disks: &Disks,
    _networks: &Networks,
    _state: &WorkerState,
    history: &SysHistory,
) -> crate::state::SystemSnapshot {
    let history_len = HISTORY_LEN;
    let cpus = sys.cpus();
    let cpu_per_core: Vec<f32> = cpus.iter().map(|c| c.cpu_usage()).collect();
    let cpu_history: Vec<Vec<f32>> = vec![cpu_per_core.clone(); history_len.min(1)];
    let total_mem = sys.total_memory();
    let used_mem = total_mem.saturating_sub(sys.available_memory());
    let mem_used_pct = if total_mem > 0 { used_mem as f32 / total_mem as f32 * 100.0 } else { 0.0 };
    let total_swap = sys.total_swap();
    let used_swap = sys.used_swap();
    let swap_used_pct = if total_swap > 0 { used_swap as f32 / total_swap as f32 * 100.0 } else { 0.0 };

    let (disk_used_pct, disk_avail_gb, disk_total_gb) =
        (history.disk_pct, history.disk_avail_gb, history.disk_total_gb);

    let mut processes: Vec<crate::state::ProcessSnapshot> = sys
        .processes()
        .iter()
        .filter_map(|(pid, p)| {
            let name = p.name().to_owned();
            let lower = name.to_ascii_lowercase();
            (lower.contains("rl_agent") || lower.contains("rl_dash")).then(|| crate::state::ProcessSnapshot {
                pid: pid.as_u32(),
                name,
                cpu_percent: p.cpu_usage(),
                memory_mb: p.memory() as f64 / 1e6,
            })
        })
        .collect();
    processes.sort_by(|a, b| b.cpu_percent.partial_cmp(&a.cpu_percent).unwrap_or(std::cmp::Ordering::Equal));

    crate::state::SystemSnapshot {
        cpu_per_core,
        cpu_history,
        mem_used_pct,
        mem_used_mb: used_mem / 1024 / 1024,
        mem_total_mb: total_mem / 1024 / 1024,
        swap_used_pct,
        mem_history: history.mem.clone(),
        swap_history: history.swap.clone(),
        disk_used_pct,
        disk_avail_gb,
        disk_total_gb,
        disk_history: history.disk.clone(),
        net_rx_kbps: history.rx_kbps,
        net_tx_kbps: history.tx_kbps,
        net_rx_history: history.net_rx.clone(),
        net_tx_history: history.net_tx.clone(),
        processes,
        note: String::new(),
    }
}

/// Rolling system histories, sampled on the worker's poll cadence.
#[derive(Default)]
struct SysHistory {
    cpu: Vec<Vec<f32>>,
    mem: Vec<f32>,
    swap: Vec<f32>,
    disk: Vec<f32>,
    disk_pct: f32,
    disk_avail_gb: f64,
    disk_total_gb: f64,
    net_rx: Vec<f64>,
    net_tx: Vec<f64>,
    rx_kbps: f64,
    tx_kbps: f64,
}

impl SysHistory {
    fn sample(
        &mut self,
        sys: &System,
        disks: &Disks,
        networks: &Networks,
        state: &WorkerState,
        last_net: &mut (u64, u64),
        sample_dt: f64,
    ) {
        let cpus = sys.cpus();
        if self.cpu.len() != cpus.len() {
            self.cpu = vec![Vec::with_capacity(HISTORY_LEN); cpus.len()];
        }
        for (i, cpu) in cpus.iter().enumerate() {
            if let Some(h) = self.cpu.get_mut(i) {
                push_capped(h, cpu.cpu_usage(), HISTORY_LEN);
            }
        }

        let total_mem = sys.total_memory() as f64;
        let used_mem = (sys.total_memory() - sys.available_memory()) as f64;
        push_capped(
            &mut self.mem,
            if total_mem > 0.0 { (used_mem / total_mem * 100.0) as f32 } else { 0.0 },
            HISTORY_LEN,
        );
        let total_swap = sys.total_swap() as f64;
        let used_swap = sys.used_swap() as f64;
        push_capped(
            &mut self.swap,
            if total_swap > 0.0 { (used_swap / total_swap * 100.0) as f32 } else { 0.0 },
            HISTORY_LEN,
        );

        for disk in disks.list() {
            let total = disk.total_space();
            let avail = disk.available_space();
            if total == 0 {
                continue;
            }
            if state.runs_root.starts_with(disk.mount_point()) || self.disk_total_gb == 0.0 {
                self.disk_total_gb = total as f64 / 1e9;
                self.disk_avail_gb = avail as f64 / 1e9;
                self.disk_pct = (total - avail) as f32 / total as f32 * 100.0;
            }
        }
        push_capped(&mut self.disk, self.disk_pct, HISTORY_LEN);

        let mut rx_total = 0u64;
        let mut tx_total = 0u64;
        for (_, net) in &*networks {
            rx_total += net.total_received();
            tx_total += net.total_transmitted();
        }
        let (last_rx, last_tx) = *last_net;
        let dt = sample_dt;
        // Below 50 ms the delta is too small to divide reliably, so carry the
        // last rate forward instead.
        let rx_rate = if dt >= 0.05 && rx_total >= last_rx {
            (rx_total - last_rx) as f64 / dt
        } else {
            self.rx_kbps * 1024.0
        };
        let tx_rate = if dt >= 0.05 && tx_total >= last_tx {
            (tx_total - last_tx) as f64 / dt
        } else {
            self.tx_kbps * 1024.0
        };
        *last_net = (rx_total, tx_total);
        self.rx_kbps = rx_rate / 1024.0;
        self.tx_kbps = tx_rate / 1024.0;
        push_capped(&mut self.net_rx, self.rx_kbps, HISTORY_LEN);
        push_capped(&mut self.net_tx, self.tx_kbps, HISTORY_LEN);
    }
}

fn push_capped<T>(history: &mut Vec<T>, value: T, cap: usize) {
    history.push(value);
    if history.len() > cap {
        let excess = history.len() - cap;
        history.drain(..excess);
    }
}
/// The newest run inside the active tab — the Explain tab's subject.
fn active_explain_run<'a>(
    state: &WorkerState,
    runs: &'a BTreeMap<String, RunModel>,
) -> Option<&'a RunModel> {
    runs.iter()
        .rev()
        .find(|(id, _)| {
            state.visible.get(*id).copied().unwrap_or(false)
                && state.active_group.as_deref().is_none_or(|g| {
                    runs.get(*id).is_some_and(|r| r.tab_key(model_group_mode(state.group_mode)) == g)
                })
        })
        .map(|(_, run)| run)
}

/// Flight snapshot from the worker's `FlightTab` (samples already decoded).
fn flight_snapshot(
    state: &WorkerState,
    runs: &BTreeMap<String, RunModel>,
    last_update: &BTreeMap<String, Instant>,
    flight: &mut FlightTab,
) -> crate::state::FlightSnapshot {
    let mut snap = crate::state::FlightSnapshot::default();
    let ids: Vec<String> = runs.keys().cloned().collect();
    let list: Vec<(String, PathBuf, bool)> = ids
        .iter()
        .map(|id| {
            let dir = runs
                .get(id)
                .map(|r| r.dir.clone())
                .unwrap_or_else(|| state.runs_root.join(id));
            let fresh = last_update
                .get(id)
                .is_some_and(|t| t.elapsed() < Duration::from_secs(5));
            let active = runs.get(id).is_some_and(|r| r.is_live()) && fresh;
            (id.clone(), dir, active)
        })
        .collect();
    snap.runs = list
        .iter()
        .map(|(id, _, active)| crate::state::FlightRunSnapshot {
            id: id.clone(),
            active: *active,
        })
        .collect();
    snap.selected_run = flight.selected_run().map(|s| s.to_string());
    snap.live = flight.source() == FlightSource::Live;
    snap.selected_episode = flight.selected_episode();
    snap.episodes = flight
        .episodes
        .iter()
        .rev()
        .take(crate::flight::tab::MAX_EPISODE_ROWS)
        .map(|m| {
            let reason = if m.termination.is_empty() {
                if m.terminated {
                    "crash".to_string()
                } else if m.truncated {
                    "truncated".to_string()
                } else {
                    String::new()
                }
            } else {
                m.termination.clone()
            };
            crate::state::FlightEpisodeSnapshot {
                episode: m.episode,
                steps: m.steps,
                reward_sum: m.reward_sum,
                reason,
            }
        })
        .collect();

    if let Some(dir) = list
        .iter()
        .find(|(id, _, _)| Some(id.as_str()) == flight.selected_run())
        .map(|(_, dir, _)| dir.clone())
        .or_else(|| list.first().map(|(_, dir, _)| dir.clone()))
    {
        let (samples, error, note) = flight.samples(&dir);
        snap.note = note;
        snap.error = error;
        snap.samples = crate::flight::tab::ViewState::split(samples)
            .into_iter()
            .map(|path| {
                path.iter()
                    // (east, altitude, north, mission phase): the phase decides
                    // the trail colour in `flight::view::sample_color`.
                    .map(|s| [s.east, s.altitude, s.north, f64::from(s.phase)])
                    .collect::<Vec<[f64; 4]>>()
            })
            .collect();
        snap.latest = samples.last().map(|s| [s.east, s.altitude, s.north]);
    } else if !snap.runs.is_empty() {
        snap.note = "waiting for the stream to start…".to_string();
    }
    snap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::XMode as UiXMode;

    fn write_run(dir: &std::path::Path, id: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("run.json"),
            serde_json::json!({
                "run_id": id,
                "status": "running",
                "algo": "ppo",
                "backend": "burn::WgpuDevice",
                "command_line": ["rl_agent", "--name", "smoke", "--mission", "capture"],
            })
            .to_string(),
        )
        .unwrap();
        let mut lines = String::new();
        for i in 0..6 {
            lines.push_str(&format!(
                "{{\"iteration\":{i},\"elapsed_s\":{},\"mean_reward_per_step\":{},\"checkpoint\":{}}}\n",
                i as f64,
                i as f64 * 0.5,
                i == 5
            ));
        }
        // A torn final line: the worker must ignore it, not crash.
        lines.push_str("{\"iteration\":6,\"elapsed_s");
        std::fs::write(dir.join("metrics.jsonl"), lines).unwrap();
    }

    #[test]
    fn the_worker_publishes_a_snapshot_of_a_live_run() {
        let root = std::env::temp_dir().join(format!("rl_dash_worker_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("20261216_090000_1_ppo_seed7_smoke");
        write_run(&dir, "smoke");

        let (cmds, snaps) = spawn_worker(root.clone(), 0);
        let mut snap = None;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                if !s.runs.is_empty() {
                    snap = Some(s);
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let snap = snap.expect("the worker published no snapshot");

        let run = snap
            .runs
            .iter()
            .find(|r| r.id.contains("ppo_seed7_smoke"))
            .expect("the discovered run is in the snapshot");
        assert_eq!(run.status, "running");
        assert!(run.is_live);
        assert_eq!(run.iters, 6, "the torn final line is not counted");
        assert_eq!(run.series.len(), 6, "every complete record has a point");
        assert!(run.model_name.contains("smoke"), "{}", run.model_name);
        assert_eq!(run.mission, "smoke", "the default grouping is by model name");
        assert!(run.checkpoint_xs.is_empty(), "guides are opt-in");
        assert_eq!(snap.selected_metric, 0);
        assert_eq!(snap.x_mode, UiXMode::Iteration);
        assert!(snap.banner.is_none(), "a discovered run clears the banner");

        // Every command channel works: the state-only ones change the snapshot.
        cmds.send(UiCommand::ToggleRun(run.id.clone())).unwrap();
        cmds.send(UiCommand::SetMetric(1)).unwrap();
        cmds.send(UiCommand::SetXMode(UiXMode::EnvSteps)).unwrap();
        let mut applied = false;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                if s.selected_metric == 1 && s.x_mode == UiXMode::EnvSteps {
                    assert_eq!(s.visible.get(&run.id), Some(&false), "the run is unchecked");
                    applied = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(applied, "the worker applied the commands and republished");

        // Marker overlays are worker state too: toggling them fills the
        // snapshot's guide lists.
        cmds.send(UiCommand::ToggleCheckpoints).unwrap();
        cmds.send(UiCommand::ToggleEvals).unwrap();
        let start = Instant::now();
        let mut guides = false;
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                if s.show_checkpoints {
                    let run = s.runs.iter().find(|r| r.id.contains("ppo_seed7"));
                    assert_eq!(run.map(|r| r.checkpoint_xs.len()), Some(1));
                    guides = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(guides, "the checkpoint guides appear once enabled");

        // Grouping by mission switches the group key to the manifest's value.
        cmds.send(UiCommand::SetGroupMode(crate::state::GroupMode::Mission))
            .unwrap();
        let start = Instant::now();
        let mut grouped = false;
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                if s.group_mode == crate::state::GroupMode::Mission {
                    let run = s.runs.iter().find(|r| r.id.contains("ppo_seed7"));
                    assert_eq!(run.map(|r| r.mission.as_str()), Some("capture"));
                    grouped = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(grouped, "grouping by mission uses the manifest's --mission value");

        cmds.send(UiCommand::Rescan).unwrap();
        cmds.send(UiCommand::ClearData(String::new())).unwrap();
        let mut cleared = false;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                if s.runs.is_empty() && s.banner.is_some() {
                    cleared = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(cleared, "ClearData drops the runs and shows the banner");
        cmds.send(UiCommand::Quit).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_empty_runs_root_raises_the_banner_and_never_panics() {
        let root = std::env::temp_dir().join(format!("rl_dash_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let (cmds, snaps) = spawn_worker(root.clone(), 0);
        let start = Instant::now();
        let mut snap = None;
        while start.elapsed() < Duration::from_secs(5) {
            if let Ok(s) = snaps.try_recv() {
                snap = Some(s);
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let snap = snap.expect("the worker published a snapshot");
        assert!(snap.runs.is_empty());
        assert!(snap.banner.is_some(), "an empty runs root is explained");
        assert!(snap.system.cpu_per_core.len() > 0, "sysinfo sampled on the worker");
        assert!(snap.flight.runs.is_empty());
        assert!(snap.explain.blocked_reason.is_some(), "no run → a reason, not a panic");
        cmds.send(UiCommand::Quit).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
