use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode { Main, Detail, AllCharts }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailTab { Chart, Flight, Explain, System, Summary }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode { Model, Mission, Status }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XMode { Iteration, EnvSteps, WallClock }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey { Name, Iters, LatestReward, Status }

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
    FlightSelectEpisode(Option<u32>),
    ExplainSelectIteration(Option<usize>),
    ExplainSelectEpisode(Option<u32>),
    ExplainComputeHeatmap,
    ExplainExport { dir: PathBuf },
    SetCheckpointDir(String),
    Quit,
}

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
}

#[derive(Debug, Clone, Default)]
pub struct SystemSnapshot {
    pub note: String,
}

#[derive(Debug, Clone, Default)]
pub struct FlightSnapshot {
    pub note: String,
}

#[derive(Debug, Clone, Default)]
pub struct ExplainSnapshot {
    pub note: String,
}

#[derive(Debug, Clone)]
pub struct DashboardSnapshot {
    pub banner: Option<String>,
    pub status: Option<String>,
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
}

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
            status: self.status.clone(),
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
        UiCommand::SetCheckpointDir(_) | UiCommand::FlightSelectRun(_) | UiCommand::FlightSelectEpisode(_)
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
}
