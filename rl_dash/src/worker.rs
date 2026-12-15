use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use crate::model::{discover_runs, RunModel};
use crate::state::{apply_command, DashboardSnapshot, RunSnapshot, UiCommand, WorkerState};
use crate::POLL_MS;

pub fn spawn_worker(runs_root: PathBuf, metric: usize) -> (Sender<UiCommand>, Receiver<DashboardSnapshot>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<UiCommand>();
    let (snap_tx, snap_rx) = mpsc::channel::<DashboardSnapshot>();

    std::thread::spawn(move || {
        let mut state = WorkerState::new(runs_root.clone(), metric);
        let mut runs: std::collections::BTreeMap<String, RunModel> = std::collections::BTreeMap::new();
        let mut last_scan = Instant::now() - Duration::from_secs(10);
        loop {
            let mut dirty = false;
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    UiCommand::Quit => return,
                    UiCommand::Rescan => { last_scan = Instant::now() - Duration::from_secs(10); dirty = true; }
                    UiCommand::ClearData(_) => { state.status = Some("Clear data not yet implemented in GPUI port".into()); dirty = true; }
                    other => { apply_command(&mut state, other); dirty = true; }
                }
            }

            if last_scan.elapsed() >= Duration::from_millis(POLL_MS * 5) || runs.is_empty() {
                for dir in discover_runs(&state.runs_root) {
                    let id = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| dir.to_string_lossy().into_owned());
                    let run = runs.entry(id.clone()).or_insert_with(|| RunModel::new(dir));
                    run.reload_manifest();
                    state.visible.entry(id).or_insert(true);
                }
                last_scan = Instant::now();
                dirty = true;
            }

            if state.last_poll.elapsed() >= Duration::from_millis(POLL_MS) {
                for run in runs.values_mut() { run.poll(); }
                state.last_poll = Instant::now();
                dirty = true;
            }

            if dirty {
                let mut snaps: Vec<RunSnapshot> = runs.iter().map(|(id, run)| RunSnapshot {
                    id: id.clone(),
                    status: run.status().to_string(),
                    model_name: run
                        .explicit_model_name()
                        .or_else(|| run.run_id_label())
                        .unwrap_or_else(|| run.architecture_label()),
                    algo: run.manifest.as_ref().and_then(|m| m.algo.clone()).unwrap_or_default(),
                    backend: run.manifest.as_ref().and_then(|m| m.backend.clone()).unwrap_or_default(),
                    mission: "—".to_string(),
                    iters: run.records.len(),
                    latest_reward: run.latest("mean_reward_per_step"),
                    is_live: run.is_live(),
                }).collect();
                snaps.sort_by(|a,b| a.id.cmp(&b.id));
                if snap_tx.send(state.snapshot(snaps)).is_err() { return; }
            }

            std::thread::sleep(Duration::from_millis(20));
        }
    });

    (cmd_tx, snap_rx)
}
