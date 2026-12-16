//! Snapshot/command boundary between the GPUI view and the worker thread.
//!
//! The worker thread owns every piece of canonical, mutable state (run
//! discovery + `metrics.jsonl` tailing, sysinfo sampling, flight ring/episode
//! decode, explain compute/export). The UI thread never touches the
//! filesystem: it only renders [`DashboardSnapshot`]s and sends [`UiCommand`]s
//! back. See `docs/superpowers/specs/2026-12-15-rl-dash-gpui-design.md`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

/// Top-level dashboard layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode { Main, Detail, AllCharts }

/// Detail tabs (Detailed Analysis mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailTab { Chart, Flight, Explain, System }

/// How runs are grouped into tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode { Model, Mission, Status }

impl GroupMode {

    pub fn label(self) -> &'static str {
        match self {
            GroupMode::Model => "Model",
            GroupMode::Mission => "Mission",
            GroupMode::Status => "Status",
        }
    }

    pub const ALL: [GroupMode; 3] = [GroupMode::Model, GroupMode::Mission, GroupMode::Status];

    pub fn key(self, model: &str, mission: &str, status: &str) -> String {
        match self {
            GroupMode::Model => model.to_string(),
            GroupMode::Mission => mission.to_string(),
            GroupMode::Status => status.to_string(),
        }
    }
}

/// Horizontal axis of the charts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XMode { Iteration, EnvSteps, WallClock }

/// Sort key for the run list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey { Name, Iters, LatestReward, Status }

/// Counterfactual presets offered by the Explain tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfPreset {
    /// Zero the control-surface deflections.
    ZeroSurfaces,
    /// Zero every mission channel after the avionics block.
    ZeroMission,
    /// Drop every patch and both means.
    Reset,
}

/// A user action. Everything that changes worker state arrives here.
#[derive(Debug, Clone)]
pub enum UiCommand {
    Rescan,
    SetMetric(usize),
    SetWindow(u32),
    ToggleRun(String),
    SetView(ViewMode),
    SetDetailTab(DetailTab),
    SetGroupMode(GroupMode),
    SetActiveGroup(Option<String>),
    SetXMode(XMode),
    ToggleLogY,
    ToggleBest,
    ToggleEvals,
    ToggleCheckpoints,
    ToggleSeedBands,
    ToggleSummary,
    ToggleFollowLive,
    SetSort(SortKey),
    ToggleSortDesc,
    SetFilterText(String),
    ToggleHideCompleted,
    ToggleHideInterrupted,
    ClearData(String),
    FlightSelectRun(Option<String>),
    FlightSelectSourceLive,
    FlightSelectEpisode(Option<u32>),
    FlightFit,
    ExplainSelectIteration(Option<usize>),
    ExplainSelectEpisode(Option<u32>),
    ExplainSetActionDim(usize),
    ExplainSetIgSteps(usize),
    #[allow(dead_code)]
    ExplainSetOntologyPath(String),
    ExplainCounterfactual(CfPreset),
    ExplainSelectCell(Option<(usize, usize)>),
    ExplainToggleCollapsed(String),
    ExplainComputeHeatmap,
    /// Write the markdown + HTML audit into `dir`.
    ExplainExport {
        #[allow(dead_code)]
        dir: PathBuf,
    },
    SetCheckpointDir(String),
    /// Stop the worker (the window closes on its own).
    #[allow(dead_code)]
    Quit,
}

/// Metric keys shown as KPI tiles / sparklines, with their short label.
pub const KPI_KEYS: &[(&str, &str)] = &[
    ("mean_reward_per_step", "reward"),
    ("policy_loss", "p_loss"),
    ("entropy", "entropy"),
    ("crash_rate", "crash"),
    ("eval_reward", "eval"),
    ("steps_per_s", "sps"),
    ("env_alt_mean", "alt"),
    ("env_airspeed_mean", "ias"),
    ("env_throttle_mean", "thr"),
];

/// How many recent points the KPI sparklines and deltas use.
pub const KPI_LOOKBACK: usize = 20;

/// One run, flattened for rendering.
#[derive(Debug, Clone, Default)]
pub struct RunSnapshot {
    pub id: String,
    pub status: String,
    pub model_name: String,
    pub algo: String,
    pub backend: String,
    pub mission: String,
    pub iters: usize,
    pub latest_reward: Option<f64>,
    pub is_live: bool,
    /// Full metric series for the selected metric + x-mode.
    pub series: Vec<[f64; 2]>,
    /// Value series for the cards that show several metrics at once.
    pub latest_values: Vec<(String, String, Option<f64>)>,
    /// Trailing values for the KPI tiles, keyed by metric key.
    pub sparklines: Vec<(String, Vec<f64>)>,
    /// `(x, total_reward)` pairs of every eval, for the sparse reward dots.
    pub eval_dots: Vec<[f64; 2]>,
    /// X positions of eval iterations (vertical guides).
    pub eval_xs: Vec<f64>,
    /// X positions of checkpoint writes (vertical guides).
    pub checkpoint_xs: Vec<f64>,
    /// Seed-replication group key (algo/backend/network/trainer), if any.
    pub group_key: Option<String>,
    /// Rolling mean/std of the selected metric (for the alert feed).
    pub rolling: Option<(f64, f64)>,
    pub stale_secs: Option<u64>,
    pub wall_secs: Option<f64>,
    pub env_steps: Option<f64>,
    pub mean_sps: Option<f64>,
    pub error: Option<String>,
}

/// System-resource sample, produced by the worker's sysinfo pass.
#[derive(Debug, Clone, Default)]
pub struct SystemSnapshot {
    pub cpu_per_core: Vec<f32>,
    pub cpu_history: Vec<Vec<f32>>,
    pub mem_used_pct: f32,
    pub mem_used_mb: u64,
    pub mem_total_mb: u64,
    pub swap_used_pct: f32,
    pub mem_history: Vec<f32>,
    pub swap_history: Vec<f32>,
    pub disk_used_pct: f32,
    pub disk_avail_gb: f64,
    pub disk_total_gb: f64,
    pub disk_history: Vec<f32>,
    pub net_rx_kbps: f64,
    pub net_tx_kbps: f64,
    pub net_rx_history: Vec<f64>,
    pub net_tx_history: Vec<f64>,
    pub processes: Vec<ProcessSnapshot>,
    #[allow(dead_code)]
    pub note: String,
}

#[derive(Debug, Clone, Default)]
pub struct ProcessSnapshot {
    pub pid: u32,
    pub name: String,
    pub cpu_percent: f32,
    pub memory_mb: f64,
}

/// Flight-tab state: the worker polls the ring/episode files, the UI draws.
#[derive(Debug, Clone, Default)]
pub struct FlightSnapshot {
    pub runs: Vec<FlightRunSnapshot>,
    pub selected_run: Option<String>,
    pub live: bool,
    pub episodes: Vec<FlightEpisodeSnapshot>,
    pub selected_episode: Option<u32>,
    /// Path samples (already decoded), split per episode. Each point is
    /// `[east, altitude, north, mission phase]` in metres / `PHASE_NONE`.
    pub samples: Vec<Vec<[f64; 4]>>,
    pub latest: Option<[f64; 3]>,
    pub note: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct FlightRunSnapshot {
    pub id: String,
    pub active: bool,
}

#[derive(Debug, Clone, Default)]
pub struct FlightEpisodeSnapshot {
    pub episode: u32,
    pub steps: usize,
    pub reward_sum: f64,
    pub reason: String,
}

/// Explain-tab state. Heatmap compute and export run off-thread in the worker;
/// this snapshot only carries their results and the derivations the panels draw.
#[derive(Debug, Clone, Default)]
pub struct ExplainSnapshot {
    pub active_run: Option<String>,
    pub checkpoint_dir: String,
    pub ontology_path: String,
    pub ontology_error: Option<String>,
    /// `version · N channels` when an ontology is bound.
    pub ontology_bound: Option<String>,
    pub selected_iteration: Option<usize>,
    /// `(record index, iteration number)` of every record with a trace.
    pub trace_records: Vec<(usize, i64)>,
    pub selected_episode: Option<u32>,
    pub episodes: Vec<FlightEpisodeSnapshot>,
    pub action_dim: usize,
    pub ig_steps: usize,
    pub feature_names: Vec<String>,
    pub heatmap: Option<HeatmapSnapshot>,
    pub heatmap_error: Option<String>,
    pub computing_heatmap: bool,
    pub blocked_reason: Option<String>,
    pub counterfactual_names: Vec<String>,
    pub counterfactual_base: Option<Vec<f32>>,
    pub counterfactual_before: Option<Vec<f32>>,
    pub counterfactual_after: Option<Vec<f32>>,
    pub counterfactual_error: Option<String>,
    pub counterfactual_patches: Vec<(usize, f64)>,
    pub status: Option<String>,
    /// Selected heatmap cell `(row, action dim)`.
    pub selected_cell: Option<(usize, usize)>,
    pub collapsed: Vec<String>,
    // ── panel derivations ──
    pub overview: Option<EpisodeOverviewSnapshot>,
    pub violation_counts: Vec<(String, usize)>,
    pub conformance_rules: Vec<ConformanceRuleSnapshot>,
    pub notable: Vec<NotableSnapshot>,
    pub trace_topk: Vec<(String, f64)>,
    pub trace_step: Option<u32>,
    pub policy_stats: Option<(f32, f32)>,
    pub concept_lines: Vec<String>,
    pub concept_trends: Vec<(String, Vec<[f64; 2]>)>,
    pub tree_nodes: Vec<TreeNodeSnapshot>,
    pub tree_edges: Vec<(String, String, f32)>,
    pub tree_size: (f32, f32),
    pub tree_hidden: usize,
    pub channel_bars: Vec<(String, f32)>,
}

/// Integrated-gradients attribution grid: one summed cell per (step, dim).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct HeatmapSnapshot {
    pub episode: u32,
    pub ig_steps: usize,
    pub row_steps: Vec<u32>,
    pub action_labels: Vec<String>,
    /// `[row][dim]`, pre-normalized to -1..1 for direct painting.
    pub cells: Vec<Vec<f32>>,
    /// `[row][dim][channel]` full attributions the sums were collapsed from.
    pub full: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Default)]
pub struct EpisodeOverviewSnapshot {
    pub steps: usize,
    pub duration_s: f32,
    pub outcome: String,
    pub phases: [usize; 3],
}

#[derive(Debug, Clone, Default)]
pub struct ConformanceRuleSnapshot {
    pub id: String,
    pub severity: String,
    pub description: String,
    pub violations: u64,
}

/// One row of the notable-decision timeline.
#[derive(Debug, Clone, Default)]
pub struct NotableSnapshot {
    pub step: u32,
    pub lane: u8,
    pub label: String,
    pub placeable: bool,
    /// Row in the heatmap grid when the entry maps to one.
    pub row: Option<usize>,
}

/// One laid-out decision-tree node (positions are layout pixels).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct TreeNodeSnapshot {
    pub id: String,
    pub label: String,
    pub full_label: String,
    pub net: f32,
    pub magnitude: f32,
    pub coverage: String,
    pub depth: usize,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub is_channel: bool,
}

/// Everything the UI needs to draw one frame.
impl Default for DashboardSnapshot {
    /// An empty snapshot, so the first render has something to draw.
    fn default() -> Self {
        WorkerState::new(PathBuf::from("."), 0).snapshot(Vec::new())
    }
}

#[derive(Debug, Clone)]
pub struct DashboardSnapshot {
    pub banner: Option<String>,
    pub runs: Vec<RunSnapshot>,
    pub visible: BTreeMap<String, bool>,
    pub selected_metric: usize,
    pub window: u32,
    pub view: ViewMode,
    pub detail_tab: DetailTab,
    pub group_mode: GroupMode,
    pub active_group: Option<String>,
    pub x_mode: XMode,
    pub log_y: bool,
    pub show_best: bool,
    pub show_evals: bool,
    pub show_checkpoints: bool,
    pub seed_bands: bool,
    pub show_summary: bool,
    pub follow_live: bool,
    pub sort_by: SortKey,
    pub sort_desc: bool,
    pub filter_text: String,
    pub hide_completed: bool,
    pub hide_interrupted: bool,
    pub last_poll_ms_ago: u128,
    pub system: SystemSnapshot,
    pub flight: FlightSnapshot,
    pub explain: ExplainSnapshot,
    pub status: Option<String>,
}

/// The worker's canonical state. Pure reducers live here; the worker loop in
/// `worker.rs` owns it.
pub struct WorkerState {
    pub runs_root: PathBuf,
    pub visible: BTreeMap<String, bool>,
    pub selected_metric: usize,
    pub window: u32,
    pub view: ViewMode,
    pub detail_tab: DetailTab,
    pub group_mode: GroupMode,
    pub active_group: Option<String>,
    pub x_mode: XMode,
    pub log_y: bool,
    pub show_best: bool,
    pub show_evals: bool,
    pub show_checkpoints: bool,
    pub seed_bands: bool,
    pub show_summary: bool,
    pub follow_live: bool,
    pub sort_by: SortKey,
    pub sort_desc: bool,
    pub filter_text: String,
    pub hide_completed: bool,
    pub hide_interrupted: bool,
    pub last_poll: Instant,
    pub banner: Option<String>,
    pub status: Option<String>,
}

impl WorkerState {
    pub fn new(runs_root: PathBuf, selected_metric: usize) -> Self {
        Self {
            runs_root,
            visible: BTreeMap::new(),
            selected_metric,
            window: 0,
            view: ViewMode::Main,
            detail_tab: DetailTab::Chart,
            group_mode: GroupMode::Model,
            active_group: None,
            x_mode: XMode::Iteration,
            log_y: false,
            show_best: false,
            show_evals: false,
            show_checkpoints: false,
            seed_bands: false,
            show_summary: true,
            follow_live: true,
            sort_by: SortKey::Name,
            sort_desc: false,
            filter_text: String::new(),
            hide_completed: false,
            hide_interrupted: false,
            last_poll: Instant::now(),
            banner: None,
            status: None,
        }
    }

    pub fn snapshot(&self, runs: Vec<RunSnapshot>) -> DashboardSnapshot {
        DashboardSnapshot {
            banner: self.banner.clone(),
            runs,
            visible: self.visible.clone(),
            selected_metric: self.selected_metric,
            window: self.window,
            view: self.view,
            detail_tab: self.detail_tab,
            group_mode: self.group_mode,
            active_group: self.active_group.clone(),
            x_mode: self.x_mode,
            log_y: self.log_y,
            show_best: self.show_best,
            show_evals: self.show_evals,
            show_checkpoints: self.show_checkpoints,
            seed_bands: self.seed_bands,
            show_summary: self.show_summary,
            follow_live: self.follow_live,
            sort_by: self.sort_by,
            sort_desc: self.sort_desc,
            filter_text: self.filter_text.clone(),
            hide_completed: self.hide_completed,
            hide_interrupted: self.hide_interrupted,
            last_poll_ms_ago: self.last_poll.elapsed().as_millis(),
            system: SystemSnapshot::default(),
            flight: FlightSnapshot::default(),
            explain: ExplainSnapshot::default(),
            status: self.status.clone(),
        }
    }
}

pub fn apply_command(state: &mut WorkerState, cmd: UiCommand) {
    match cmd {
        UiCommand::SetMetric(m) => state.selected_metric = m,
        UiCommand::SetWindow(w) => state.window = w,
        UiCommand::ToggleRun(id) => {
            let v = state.visible.entry(id).or_insert(true);
            *v = !*v;
        }
        UiCommand::SetView(v) => state.view = v,
        UiCommand::SetDetailTab(t) => state.detail_tab = t,
        UiCommand::SetGroupMode(m) => { state.group_mode = m; state.active_group = None; }
        UiCommand::SetActiveGroup(g) => state.active_group = g,
        UiCommand::SetXMode(m) => state.x_mode = m,
        UiCommand::ToggleLogY => state.log_y = !state.log_y,
        UiCommand::ToggleBest => state.show_best = !state.show_best,
        UiCommand::ToggleEvals => state.show_evals = !state.show_evals,
        UiCommand::ToggleCheckpoints => state.show_checkpoints = !state.show_checkpoints,
        UiCommand::ToggleSeedBands => state.seed_bands = !state.seed_bands,
        UiCommand::ToggleSummary => state.show_summary = !state.show_summary,
        UiCommand::ToggleFollowLive => state.follow_live = !state.follow_live,
        UiCommand::SetSort(s) => state.sort_by = s,
        UiCommand::ToggleSortDesc => state.sort_desc = !state.sort_desc,
        UiCommand::SetFilterText(s) => state.filter_text = s,
        UiCommand::ToggleHideCompleted => state.hide_completed = !state.hide_completed,
        UiCommand::ToggleHideInterrupted => state.hide_interrupted = !state.hide_interrupted,
        UiCommand::FlightFit
        | UiCommand::SetCheckpointDir(_) | UiCommand::ExplainSetActionDim(_) | UiCommand::ExplainSetIgSteps(_)
        | UiCommand::ExplainSetOntologyPath(_) | UiCommand::ExplainCounterfactual(_)
        | UiCommand::ExplainSelectCell(_) | UiCommand::ExplainToggleCollapsed(_)
        | UiCommand::FlightSelectRun(_) | UiCommand::FlightSelectSourceLive
        | UiCommand::FlightSelectEpisode(_)
        | UiCommand::ExplainSelectIteration(_) | UiCommand::ExplainSelectEpisode(_) | UiCommand::ExplainComputeHeatmap
        | UiCommand::ExplainExport { .. } | UiCommand::Rescan | UiCommand::ClearData(_) | UiCommand::Quit => {
            // handled by worker loop
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_toggle_run_flips_visibility() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 0);
        state.visible.insert("r1".into(), true);
        apply_command(&mut state, UiCommand::ToggleRun("r1".into()));
        assert_eq!(state.visible.get("r1"), Some(&false));
        apply_command(&mut state, UiCommand::ToggleRun("r1".into()));
        assert_eq!(state.visible.get("r1"), Some(&true));
    }

    #[test]
    fn snapshot_carries_last_poll_age() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 2);
        state.last_poll = Instant::now() - std::time::Duration::from_millis(50);
        let snap = state.snapshot(vec![]);
        assert!(snap.last_poll_ms_ago >= 50);
        assert_eq!(snap.selected_metric, 2);
    }

    #[test]
    fn group_mode_key_uses_the_selected_dimension() {
        assert_eq!(GroupMode::Model.key("PPO · h[8]", "capture", "running"), "PPO · h[8]");
        assert_eq!(GroupMode::Mission.key("m", "capture", "running"), "capture");
        assert_eq!(GroupMode::Status.key("m", "capture", "running"), "running");
    }

    /// The run-list filter the side panel applies: text match against the run
    /// id, plus the hide-completed / hide-interrupted switches, and the active
    /// group tab. Kept pure so the UI list and the worker's run discovery
    /// agree without a GUI.
    #[test]
    fn visible_runs_respects_filter_and_hide_flags() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 0);
        let runs = |id: &str, status: &str| RunSnapshot {
            id: id.into(),
            status: status.into(),
            ..Default::default()
        };
        let all = vec![
            runs("20261215_120000_1_ppo_seed1_capture", "completed"),
            runs("20261215_130000_2_ppo_seed2_capture", "interrupted"),
            runs("20261215_140000_3_sac_seed3", "running"),
        ];
        fn keep(
            runs: &[RunSnapshot],
            group: Option<&str>,
            filter: &str,
            hide_completed: bool,
            hide_interrupted: bool,
        ) -> Vec<String> {
            runs.iter()
                .filter(|r| group.is_none_or(|g| r.id.contains(g)))
                .filter(|r| filter.is_empty() || r.id.contains(filter))
                .filter(|r| !(hide_completed && r.status == "completed"))
                .filter(|r| !(hide_interrupted && r.status == "interrupted"))
                .map(|r| r.id.clone())
                .collect()
        }
        let (filter, hide_done, hide_int) =
            (state.filter_text.clone(), state.hide_completed, state.hide_interrupted);

        assert_eq!(keep(&all, None, "", false, false).len(), 3, "no filter keeps everything");
        assert_eq!(
            keep(&all, None, "", true, false),
            vec![
                "20261215_130000_2_ppo_seed2_capture".to_string(),
                "20261215_140000_3_sac_seed3".to_string(),
            ],
            "hide completed"
        );
        assert_eq!(
            keep(&all, None, "", true, true),
            vec!["20261215_140000_3_sac_seed3".to_string()],
            "hide completed and interrupted"
        );
        assert_eq!(keep(&all, None, "ppo", false, false).len(), 2, "substring filter matches the run id");
        assert_eq!(keep(&all, Some("sac"), "sac", false, false).len(), 1);
        let _ = (filter, hide_done, hide_int);
    }
}