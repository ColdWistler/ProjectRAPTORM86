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
pub enum ViewMode {
    Main,
    Detail,
    AllCharts,
}

/// Detail tabs (Detailed Analysis mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailTab {
    Chart,
    Heatmap,
    Table,
    Bar,
    Scatter,
    System,
    Flight,
    Explain,
}

impl DetailTab {
    pub const ALL: [DetailTab; 8] = [
        DetailTab::Chart,
        DetailTab::Heatmap,
        DetailTab::Table,
        DetailTab::Bar,
        DetailTab::Scatter,
        DetailTab::System,
        DetailTab::Flight,
        DetailTab::Explain,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DetailTab::Chart => "Chart",
            DetailTab::Heatmap => "Heatmap",
            DetailTab::Table => "Table",
            DetailTab::Bar => "Bar",
            DetailTab::Scatter => "Scatter",
            DetailTab::System => "System",
            DetailTab::Flight => "3D Flight",
            DetailTab::Explain => "Explain",
        }
    }
}

/// How runs are grouped into tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode {
    Model,
    Mission,
    Status,
}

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
pub enum XMode {
    Iteration,
    EnvSteps,
    WallClock,
}

/// Sort key for the run list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey {
    Name,
    Iters,
    LatestReward,
    Status,
}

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
    /// Tick or untick every run in the active tab at once.
    SetVisibleAll(bool),
    /// Show or hide the "All metrics" KPI strip on the main dashboard.
    ToggleKpis,
    /// Drop every discovered run; discovery stays off until an explicit Rescan.
    ClearData,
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
    /// Write the markdown + HTML audit into the run's `explain/` directory.
    ExplainExport,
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

/// Metric keys whose all-time extremes the cards and KPI tiles show.
pub const SUMMARY_KEYS: &[&str] = &[
    "mean_reward_per_step",
    "policy_loss",
    "value_loss",
    "entropy",
    "crash_rate",
    "eval_reward",
    "steps_per_s",
    "env_alt_mean",
    "env_airspeed_mean",
    "env_throttle_mean",
];

/// All-time extremes of one metric's full series.
///
/// The worker computes these while it already walks the run's records, so a
/// card can answer "best ever" without scanning 150 k points on the UI thread
/// — and without depending on the drawn series, which is downsampled.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KeyStat {
    pub latest: Option<f64>,
    pub best: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// Number of logged points for the key.
    pub points: usize,
}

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
    /// All-time extremes of every [`SUMMARY_KEYS`] metric plus the selected
    /// one, from the *full* series (never the downsampled draw series).
    pub key_stats: Vec<(String, KeyStat)>,
    /// Seed-replication group key (algo/backend/network/trainer), if any.
    pub group_key: Option<String>,
    /// Rolling mean/std of the selected metric (for the alert feed).
    pub rolling: Option<(f64, f64)>,
    pub stale_secs: Option<u64>,
    pub wall_secs: Option<f64>,
    pub env_steps: Option<f64>,
    pub mean_sps: Option<f64>,
    pub error: Option<String>,
    /// Manifest provenance, for the hover note under every chart.
    pub started_utc: Option<String>,
    pub ended_utc: Option<String>,
    pub git_commit: Option<String>,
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
    /// Path samples (already decoded), split per episode.
    pub samples: Vec<Vec<FlightSample>>,
    /// Position of the newest frame, for follow and fit.
    pub latest: Option<[f64; 3]>,
    /// The newest frame's flight state, for the HUD and the markers.
    pub hud: Option<FlightHud>,
    /// `true` on the snapshot published right after a Fit request, so the
    /// view re-frames the path even if it already auto-fitted once.
    pub fit_requested: bool,
    pub note: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct FlightRunSnapshot {
    pub id: String,
    pub active: bool,
}

/// One decoded flight frame, flattened for the snapshot.
///
/// The worker does the decode; the view only projects. Everything the old egui
/// view drew — trail, heading glyph, HOME/PICKUP markers, crash dot and HUD —
/// is carried here.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlightSample {
    pub east: f64,
    pub altitude: f64,
    pub north: f64,
    /// Mission phase, `PHASE_NONE` when the run has no mission.
    pub phase: u32,
    pub yaw: f64,
    pub airspeed: f64,
    pub g_load: f64,
    pub agl: f64,
    pub home_east: f64,
    pub home_north: f64,
    pub target_east: f64,
    pub target_north: f64,
    pub target_altitude: f64,
    pub has_mission: bool,
    /// The pickup was captured at or before this frame.
    pub captured: bool,
    /// `true` on the frame that ends its episode (crash or step budget).
    pub episode_end: bool,
}

/// The newest frame's flight state, for the HUD and the mission markers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlightHud {
    pub east: f64,
    pub north: f64,
    pub altitude: f64,
    pub airspeed: f64,
    pub g_load: f64,
    pub agl: f64,
    pub phase: u32,
    pub yaw: f64,
    pub home_east: f64,
    pub home_north: f64,
    pub target_east: f64,
    pub target_north: f64,
    pub target_altitude: f64,
    pub has_mission: bool,
    pub captured: bool,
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
    pub show_kpis: bool,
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
    pub show_kpis: bool,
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
            show_kpis: true,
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
            show_kpis: self.show_kpis,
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

/// Apply a state-only command. Returns whether the worker state actually
/// changed, so the worker can skip republishing on a no-op keystroke.
pub fn apply_command(state: &mut WorkerState, cmd: UiCommand) -> bool {
    match cmd {
        UiCommand::SetMetric(m) => std::mem::replace(&mut state.selected_metric, m) != m,
        UiCommand::SetWindow(w) => std::mem::replace(&mut state.window, w) != w,
        UiCommand::ToggleRun(id) => {
            let v = state.visible.entry(id).or_insert(true);
            *v = !*v;
            true
        }
        UiCommand::SetView(v) => {
            if state.view == v {
                false
            } else {
                state.view = v;
                true
            }
        }
        UiCommand::SetDetailTab(t) => {
            if state.detail_tab == t {
                false
            } else {
                state.detail_tab = t;
                true
            }
        }
        UiCommand::SetGroupMode(m) => {
            if state.group_mode == m {
                false
            } else {
                state.group_mode = m;
                state.active_group = None;
                true
            }
        }
        UiCommand::SetActiveGroup(g) => {
            if state.active_group == g {
                false
            } else {
                state.active_group = g;
                true
            }
        }
        UiCommand::SetXMode(m) => {
            if state.x_mode == m {
                false
            } else {
                state.x_mode = m;
                true
            }
        }
        UiCommand::ToggleLogY => {
            state.log_y = !state.log_y;
            true
        }
        UiCommand::ToggleBest => {
            state.show_best = !state.show_best;
            true
        }
        UiCommand::ToggleEvals => {
            state.show_evals = !state.show_evals;
            true
        }
        UiCommand::ToggleCheckpoints => {
            state.show_checkpoints = !state.show_checkpoints;
            true
        }
        UiCommand::ToggleSeedBands => {
            state.seed_bands = !state.seed_bands;
            true
        }
        UiCommand::ToggleSummary => {
            state.show_summary = !state.show_summary;
            true
        }
        UiCommand::ToggleKpis => {
            state.show_kpis = !state.show_kpis;
            true
        }
        UiCommand::ToggleFollowLive => {
            state.follow_live = !state.follow_live;
            true
        }
        UiCommand::SetSort(s) => {
            if state.sort_by == s {
                false
            } else {
                state.sort_by = s;
                true
            }
        }
        UiCommand::ToggleSortDesc => {
            state.sort_desc = !state.sort_desc;
            true
        }
        UiCommand::SetFilterText(s) => {
            if state.filter_text == s {
                false
            } else {
                state.filter_text = s;
                true
            }
        }
        UiCommand::ToggleHideCompleted => {
            state.hide_completed = !state.hide_completed;
            true
        }
        UiCommand::ToggleHideInterrupted => {
            state.hide_interrupted = !state.hide_interrupted;
            true
        }
        UiCommand::SetVisibleAll(_) => {
            // The worker needs the run list to know which runs the active tab
            // holds; it is handled there.
            true
        }
        UiCommand::FlightFit
        | UiCommand::SetCheckpointDir(_)
        | UiCommand::ExplainSetActionDim(_)
        | UiCommand::ExplainSetIgSteps(_)
        | UiCommand::ExplainSetOntologyPath(_)
        | UiCommand::ExplainCounterfactual(_)
        | UiCommand::ExplainSelectCell(_)
        | UiCommand::ExplainToggleCollapsed(_)
        | UiCommand::FlightSelectRun(_)
        | UiCommand::FlightSelectSourceLive
        | UiCommand::FlightSelectEpisode(_)
        | UiCommand::ExplainSelectIteration(_)
        | UiCommand::ExplainSelectEpisode(_)
        | UiCommand::ExplainComputeHeatmap
        | UiCommand::ExplainExport
        | UiCommand::Rescan
        | UiCommand::ClearData
        | UiCommand::Quit => {
            // handled by worker loop
            true
        }
    }
}

/// Ids of the runs the side panel lists, in display order.
///
/// The filter is applied here — next to the snapshot it reads — rather than in
/// the view, so the list the user sees and the runs the worker keeps polling
/// agree on one predicate. Pure: it takes the snapshot and nothing else.
pub fn visible_run_ids(snap: &DashboardSnapshot) -> Vec<String> {
    let filter = snap.filter_text.to_lowercase();
    let mut ids: Vec<&RunSnapshot> = snap
        .runs
        .iter()
        .filter(|r| r.id.to_lowercase().contains(&filter))
        .filter(|r| !(snap.hide_completed && r.status == "completed"))
        .filter(|r| !(snap.hide_interrupted && r.status == "interrupted"))
        .filter(|r| snap.active_group.as_deref().is_none_or(|g| r.mission == g))
        .collect();
    ids.sort_by(|a, b| {
        let ord = match snap.sort_by {
            SortKey::Name => a.id.cmp(&b.id),
            SortKey::Iters => a.iters.cmp(&b.iters),
            SortKey::LatestReward => a
                .latest_reward
                .unwrap_or(f64::NEG_INFINITY)
                .partial_cmp(&b.latest_reward.unwrap_or(f64::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal),
            SortKey::Status => a.status.cmp(&b.status),
        };
        if snap.sort_desc {
            ord.reverse()
        } else {
            ord
        }
    });
    ids.into_iter().map(|r| r.id.clone()).collect()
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

    /// A command that changes nothing reports no change, so a burst of typing
    /// (one keystroke per command) does not rebuild the run snapshots.
    #[test]
    fn a_no_op_command_reports_no_change() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 0);
        // Setting a value that is already there is a no-op.
        assert!(!apply_command(
            &mut state,
            UiCommand::SetFilterText(String::new())
        ));
        assert!(!apply_command(&mut state, UiCommand::SetMetric(0)));
        assert!(!apply_command(
            &mut state,
            UiCommand::SetSort(SortKey::Name)
        ));
        assert!(!apply_command(
            &mut state,
            UiCommand::SetView(ViewMode::Main)
        ));
        assert!(!apply_command(
            &mut state,
            UiCommand::SetDetailTab(DetailTab::Chart)
        ));
        assert!(!apply_command(
            &mut state,
            UiCommand::SetGroupMode(GroupMode::Model)
        ));
        // A real change reports true.
        assert!(apply_command(
            &mut state,
            UiCommand::SetFilterText("ppo".into())
        ));
        assert!(apply_command(&mut state, UiCommand::SetMetric(1)));
        // Toggles always flip, so they always change.
        assert!(apply_command(&mut state, UiCommand::ToggleKpis));
        assert!(
            !state.show_kpis,
            "the strip starts visible, so one toggle hides it"
        );
        assert!(apply_command(&mut state, UiCommand::ToggleKpis));
        assert!(state.show_kpis);
    }

    #[test]
    fn group_mode_key_uses_the_selected_dimension() {
        assert_eq!(
            GroupMode::Model.key("PPO · h[8]", "capture", "running"),
            "PPO · h[8]"
        );
        assert_eq!(GroupMode::Mission.key("m", "capture", "running"), "capture");
        assert_eq!(GroupMode::Status.key("m", "capture", "running"), "running");
    }

    /// The run-list filter the side panel applies: text match against the run
    /// id, plus the hide-completed / hide-interrupted switches, and the active
    /// group tab. Exercised through the production `visible_run_ids` predicate
    /// so the test guards the code the UI actually calls.
    #[test]
    fn visible_runs_respects_filter_and_hide_flags() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 0);
        let runs = |id: &str, status: &str, mission: &str| RunSnapshot {
            id: id.into(),
            status: status.into(),
            mission: mission.into(),
            ..Default::default()
        };
        let all = vec![
            runs("20261215_120000_1_ppo_seed1_capture", "completed", "PPO"),
            runs("20261215_130000_2_ppo_seed2_capture", "interrupted", "PPO"),
            runs("20261215_140000_3_sac_seed3", "running", "SAC"),
        ];
        let snap_of = |runs: Vec<RunSnapshot>, state: &WorkerState| DashboardSnapshot {
            runs,
            visible: state.visible.clone(),
            filter_text: state.filter_text.clone(),
            hide_completed: state.hide_completed,
            hide_interrupted: state.hide_interrupted,
            active_group: state.active_group.clone(),
            sort_by: state.sort_by,
            sort_desc: state.sort_desc,
            ..Default::default()
        };
        let snap = snap_of(all, &state);
        assert_eq!(
            visible_run_ids(&snap).len(),
            3,
            "no filter keeps everything"
        );

        state.hide_completed = true;
        let snap = snap_of(
            vec![
                runs("20261215_120000_1_ppo_seed1_capture", "completed", "PPO"),
                runs("20261215_130000_2_ppo_seed2_capture", "interrupted", "PPO"),
                runs("20261215_140000_3_sac_seed3", "running", "SAC"),
            ],
            &state,
        );
        assert_eq!(
            visible_run_ids(&snap),
            vec![
                "20261215_130000_2_ppo_seed2_capture".to_string(),
                "20261215_140000_3_sac_seed3".to_string(),
            ],
            "hide completed"
        );

        state.hide_interrupted = true;
        let snap = snap_of(
            vec![
                runs("20261215_120000_1_ppo_seed1_capture", "completed", "PPO"),
                runs("20261215_130000_2_ppo_seed2_capture", "interrupted", "PPO"),
                runs("20261215_140000_3_sac_seed3", "running", "SAC"),
            ],
            &state,
        );
        assert_eq!(
            visible_run_ids(&snap),
            vec!["20261215_140000_3_sac_seed3".to_string()],
            "hide completed and interrupted"
        );

        // The substring filter matches the run id.
        state.hide_completed = false;
        state.hide_interrupted = false;
        state.filter_text = "ppo".into();
        let snap = snap_of(
            vec![
                runs("20261215_120000_1_ppo_seed1_capture", "completed", "PPO"),
                runs("20261215_130000_2_ppo_seed2_capture", "interrupted", "PPO"),
                runs("20261215_140000_3_sac_seed3", "running", "SAC"),
            ],
            &state,
        );
        assert_eq!(
            visible_run_ids(&snap).len(),
            2,
            "substring filter matches the run id"
        );

        // A group tab keeps only the runs whose key matches it.
        state.filter_text = String::new();
        state.active_group = Some("SAC".into());
        let snap = snap_of(
            vec![
                runs("20261215_120000_1_ppo_seed1_capture", "completed", "PPO"),
                runs("20261215_130000_2_ppo_seed2_capture", "interrupted", "PPO"),
                runs("20261215_140000_3_sac_seed3", "running", "SAC"),
            ],
            &state,
        );
        assert_eq!(
            visible_run_ids(&snap),
            vec!["20261215_140000_3_sac_seed3".to_string()]
        );
    }

    /// Sorting is part of the same predicate the list renders.
    #[test]
    fn visible_runs_sort_by_the_selected_key() {
        let mut state = WorkerState::new(PathBuf::from("runs"), 0);
        state.sort_by = SortKey::Iters;
        state.sort_desc = true;
        let snap = DashboardSnapshot {
            runs: vec![
                RunSnapshot {
                    id: "a".into(),
                    iters: 1,
                    ..Default::default()
                },
                RunSnapshot {
                    id: "b".into(),
                    iters: 9,
                    ..Default::default()
                },
                RunSnapshot {
                    id: "c".into(),
                    iters: 4,
                    ..Default::default()
                },
            ],
            sort_by: state.sort_by,
            sort_desc: state.sort_desc,
            ..Default::default()
        };
        assert_eq!(visible_run_ids(&snap), vec!["b", "c", "a"]);
    }
}
