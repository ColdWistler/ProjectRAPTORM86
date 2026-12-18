//! Explain tab for rl_dash — decision trace rationale, attribution heatmaps,
//! counterfactuals, and conformance violations.

pub mod charts;
pub mod episode;
pub mod export;
pub mod narrative;
pub mod ontology_view;
pub mod provenance;
pub mod tree_view;

use crate::flight::obs;
use crate::flight::reader::{self, EpisodeMeta};
use crate::flight::wire::Sample;
use crate::model::{MetricsRecord, RunModel};
use std::sync::mpsc;

/// Human names of the action dimensions, in the order `action_to_avionics`
/// applies them. A policy with more than four dimensions gets a generic
/// suffix rather than a wrong name.
const ACTION_LABELS: [&str; 4] = ["Roll", "Pitch", "Yaw", "Throttle"];

/// How many notable decisions the timeline shows.
const NOTABLE_TOP_N: usize = 5;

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
    heatmap_rx: Option<mpsc::Receiver<HeatmapMsg>>,
    /// Last heatmap failure, shown in the panel.
    heatmap_error: Option<String>,
    /// Observation the counterfactual patches are applied to (normalized).
    counterfactual_base: Option<Vec<f32>>,
    /// Policy mean before the patches, for a before/after comparison.
    counterfactual_before: Option<Vec<f32>>,
    /// Counterfactual failure reason.
    counterfactual_error: Option<String>,
    /// Run directory the current selection belongs to.
    active_run_dir: Option<std::path::PathBuf>,
    /// Memoized `heatmap_blocked_reason` for the current selection.
    blocked_cache: BlockedReasonCache,
    /// Currently computing heatmap.
    computing_heatmap: bool,
    /// Heatmap data cache.
    heatmap_data: Option<HeatmapData>,
    /// Counterfactual patches (channel index -> value).
    counterfactual_patches: Vec<(usize, f64)>,
    /// Counterfactual result cache.
    counterfactual_result: Option<Vec<f32>>,
    /// Ontology file path; `"embedded"` (or empty) selects the built-in one.
    ontology_path: String,
    /// Last ontology binding failure, shown in the header.
    ontology_error: Option<String>,
    /// Ontology bound to the current run's feature set.
    bound_ontology: Option<rl_agent::ontology::BoundOntology>,
    /// `(ontology_path, feature_names)` the current binding was computed for.
    bound_key: Option<(String, Vec<String>)>,
    /// Selected heatmap cell `(row, action dim)`; cleared on a new
    /// computation, when the episode changes, and on a fresh result.
    selected_cell: Option<(usize, usize)>,
    /// Collapsed tree node ids in the decision tree panel.
    tree_collapsed: std::collections::BTreeSet<String>,
    /// Replay frames of the card's episode, loaded once and keyed by
    /// episode: `(episode, frames)`.
    card_frames: Option<(u32, Vec<Sample>)>,
    /// Memoized episode-level concept roll-up, keyed by the run, the ontology
    /// and the number of records it was computed over.
    concept_cache: Option<ConceptTrendCache>,
}

/// One memoized `concept_trend` result.
struct ConceptTrendCache {
    key: (std::path::PathBuf, String, usize),
    trends: Vec<(String, Vec<[f64; 2]>)>,
}

/// Result of a heatmap computation, passed from the worker thread.
///
/// The engine is loaded inside the worker because Burn tensors are not `Send`,
/// so a `Result` message is the only thing that crosses the thread boundary.
enum HeatmapMsg {
    Ok {
        /// One row per observation, one summed IG cell per action dimension.
        data: Vec<Vec<f32>>,
        /// Full per-channel IG attribution, `[step][dim][channel]`.
        full: Vec<Vec<Vec<f32>>>,
        /// Channel names, the order of `full`'s last axis.
        feature_names: Vec<String>,
        /// Episode the attribution was computed for.
        episode: u32,
        /// IG integration steps used.
        ig_steps: usize,
        /// Action-dimension labels, index-aligned with each row.
        action_labels: Vec<String>,
        /// Episode step of each row, so the grid can label them.
        row_steps: Vec<u32>,
    },
    Err(String),
}

/// Counterfactual presets the Explain tab offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfPreset {
    /// Zero the control-surface deflections.
    ZeroSurfaces,
    /// Zero every mission channel after the avionics block.
    ZeroMission,
    /// Drop every patch and both means.
    Reset,
}

/// Heatmap data for rendering: one summed-IG cell per (step, action dim),
/// plus the full per-channel vectors the summed cells were collapsed from.
#[derive(Clone)]
pub(crate) struct HeatmapData {
    pub(crate) data: Vec<Vec<f32>>,
    /// `[step][dim][channel]` full IG attributions.
    pub(crate) full: Vec<Vec<Vec<f32>>>,
    /// Channel order of `full`'s last axis.
    pub(crate) feature_names: Vec<String>,
    pub(crate) episode: u32,
    pub(crate) ig_steps: usize,
    /// Column labels, index-aligned with each row.
    pub(crate) action_labels: Vec<String>,
    /// Row labels, index-aligned with `data`.
    pub(crate) row_steps: Vec<u32>,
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
            heatmap_error: None,
            counterfactual_base: None,
            counterfactual_before: None,
            counterfactual_error: None,
            active_run_dir: None,
            blocked_cache: BlockedReasonCache::default(),
            computing_heatmap: false,
            heatmap_data: None,
            counterfactual_patches: Vec::new(),
            counterfactual_result: None,
            ontology_path: "embedded".into(),
            ontology_error: None,
            bound_ontology: None,
            bound_key: None,
            selected_cell: None,
            tree_collapsed: std::collections::BTreeSet::new(),
            card_frames: None,
            concept_cache: None,
        }
    }

    /// Seed the selections the UI shows from the run itself.
    ///
    /// A trace's own indices and the episodes on disk are the source of truth;
    /// holding `None` until the user picks explicitly means the tab starts on
    /// the newest available trace and the first stored episode.
    fn sync_selection(&mut self, run: Option<&RunModel>) {
        let new_dir = run.map(|r| r.dir.clone());
        if self.active_run_dir != new_dir {
            // Another run's episode files must not back the decision card.
            self.card_frames = None;
        }
        self.active_run_dir = new_dir;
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

    /// Bind the ontology to the current run's feature set, once per
    /// `(ontology_path, names)` pair.
    ///
    /// No run clears everything; empty names keep the flat channel list and
    /// say why; a binding failure stores the message and clears the tree —
    /// the UI never falls back to a guessed tree.
    fn sync_ontology(&mut self, run: Option<&RunModel>) {
        let Some(run) = run else {
            self.bound_ontology = None;
            self.bound_key = None;
            self.ontology_error = None;
            return;
        };
        let names = feature_names_for_run(run, &self.checkpoint_dir);
        if names.is_empty() {
            self.bound_ontology = None;
            self.bound_key = None;
            self.ontology_error =
                Some("no feature names in this run; showing flat channels".to_string());
            return;
        }
        let key = (self.ontology_path.clone(), names.clone());
        if self.bound_key.as_ref() == Some(&key) {
            return;
        }
        match bind_ontology_for_path(&self.ontology_path, &names) {
            Ok(bound) => {
                self.bound_ontology = Some(bound);
                self.ontology_error = None;
            }
            Err(e) => {
                self.bound_ontology = None;
                self.ontology_error = Some(e);
            }
        }
        self.bound_key = Some(key);
    }

    /// Set the focused cell, sync the action dimension, and clear collapse state.
    fn set_focus(&mut self, row: usize, dim: usize) {
        self.selected_cell = Some((row, dim));
        self.action_dim = dim;
        self.tree_collapsed.clear();
    }

    /// Index of the trace sample to show in Quick Rationale.
    ///
    /// If a heatmap cell is focused, match its rollout step to the trace's
    /// `sample_steps`; otherwise return the newest available sample.
    fn focused_sample_index(&self, trace: &crate::model::DecisionTrace) -> Option<usize> {
        if let Some((row, _)) = self.selected_cell {
            if let Some(h) = &self.heatmap_data {
                if let Some(&step) = h.row_steps.get(row) {
                    return trace
                        .sample_steps
                        .iter()
                        .position(|&s| s == u64::from(step));
                }
            }
        }
        trace
            .sample_steps
            .len()
            .min(trace.topk_features.len())
            .checked_sub(1)
    }

    fn counterfactual_names(&self) -> Vec<String> {
        self.counterfactual_base
            .as_ref()
            .map(|v| v.len())
            .map(rl_agent::contracts::feature_names_for)
            .unwrap_or_default()
    }

    /// Set the patch set for a preset and recompute the policy mean.
    fn apply_preset(&mut self, names: &[String], targets: &[&str], zero_mission: bool) {
        if names.is_empty() {
            self.counterfactual_error = Some("no stored observation selected".to_string());
            return;
        }
        let mut patches = Vec::new();
        if zero_mission {
            let first_mission = rl_agent::contracts::AVIONICS_CHANNELS;
            if names.len() <= first_mission {
                // An avionics run has no mission channels to zero; saying so
                // beats silently comparing the policy against itself.
                self.counterfactual_error = Some(format!(
                    "this run has no mission channels ({first_mission} feature names, all avionics)"
                ));
                return;
            }
            for i in first_mission..names.len() {
                patches.push((i, 0.0));
            }
        } else {
            for target in targets {
                if let Some(i) = names.iter().position(|n| n == target) {
                    patches.push((i, 0.0));
                }
            }
        }
        self.counterfactual_patches = patches;
        let Some(base) = self.counterfactual_base.clone() else {
            self.counterfactual_error = Some("no stored observation selected".to_string());
            return;
        };
        match self.run_counterfactual(&base) {
            Ok((before, after)) => {
                self.counterfactual_before = Some(before);
                self.counterfactual_result = Some(after);
            }
            Err(e) => self.counterfactual_error = Some(e),
        }
    }

    /// Load the policy once and return both the unpatched and patched means.
    ///
    /// A counterfactual is only meaningful against what the policy would have
    /// done anyway, so both means come from the same engine in one pass.
    fn run_counterfactual(&mut self, base: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let patches: Vec<(usize, f32)> = self
            .counterfactual_patches
            .iter()
            .map(|(i, v)| (*i, *v as f32))
            .collect();
        // The engine is loaded on the calling thread: Burn tensors are not
        // `Send`, so a counterfactual cannot run on the heatmap worker.
        let device = rl_agent::backend::cpu_device();
        let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu>::load(
            std::path::Path::new(&self.checkpoint_dir),
            &device,
            0,
        )
        .map_err(|e| e.to_string())?;
        let before = counterfactual_for(&mut engine, base, &[])?;
        let after = counterfactual_for(&mut engine, base, &patches)?;
        Ok((before, after))
    }

    /// Compute the heatmap. `run` is the active run model (the worker owns it);
    /// `None` reports a status instead of panicking.
    pub fn spawn_heatmap_computation_from(&mut self, run: Option<&RunModel>) {
        let Some(run) = run else {
            self.heatmap_error = Some("no run selected".to_string());
            return;
        };
        let Some(episode) = self.selected_episode else {
            self.heatmap_error = Some("select an episode first".to_string());
            return;
        };
        let run_dir = run.dir.clone();
        let records = match crate::flight::obs::load_obs_episode(&run_dir, episode) {
            Ok(r) if !r.is_empty() => r,
            Ok(_) => {
                self.heatmap_error =
                    Some("the obs sidecar has no records for this episode".to_string());
                return;
            }
            Err(e) => {
                self.heatmap_error = Some(e);
                return;
            }
        };
        let baseline = mean_values(&records);
        // Keep the step of each record next to its values so the grid can
        // label its rows with the observation they came from.
        let row_steps: Vec<u32> = records.iter().map(|r| r.step).collect();
        let obs: Vec<Vec<f32>> = records.iter().map(|r| r.values.clone()).collect();
        self.heatmap_error = None;
        self.heatmap_data = None;
        self.selected_cell = None;
        // The counterfactual works on one observation, so the first record of
        // the episode is the natural base.
        self.counterfactual_base = obs.first().cloned();
        self.counterfactual_patches.clear();
        self.counterfactual_result = None;
        self.counterfactual_before = None;
        self.spawn_heatmap_job(
            std::path::PathBuf::from(&self.checkpoint_dir),
            obs,
            baseline,
            row_steps,
            self.ig_steps,
            episode,
        );
    }

    fn spawn_heatmap_job(
        &mut self,
        checkpoint_dir: std::path::PathBuf,
        obs: Vec<Vec<f32>>,
        baseline: Vec<f32>,
        row_steps: Vec<u32>,
        steps: usize,
        episode: u32,
    ) {
        let (tx, rx) = mpsc::channel();
        self.heatmap_rx = Some(rx);
        self.computing_heatmap = true;
        std::thread::spawn(move || {
            let result = (|| -> Result<HeatmapMsg, String> {
                let device = rl_agent::backend::cpu_device();
                let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu>::load(
                    &checkpoint_dir,
                    &device,
                    0,
                )
                .map_err(|e| e.to_string())?;
                // Every action dimension is attributed: the UI selector picks
                // which one the counterfactual and tooltips focus on, and
                // silently clipping it would drop the dimension the user asked
                // for. Responding with the policy's full width keeps the grid
                // complete and lets the caller report the clamp.
                let action_dim = engine.agent.net_config().action_dim;
                if action_dim == 0 {
                    return Err("policy has no action dimensions".to_string());
                }
                let action_labels: Vec<String> = (0..action_dim).map(action_label).collect();
                let feature_names = engine.feature_names.clone();
                let mut data = Vec::with_capacity(obs.len());
                let mut full = Vec::with_capacity(obs.len());
                for o in &obs {
                    if o.len() != engine.obs_dim {
                        return Err(format!(
                            "stored observation is {} wide, policy expects {}",
                            o.len(),
                            engine.obs_dim
                        ));
                    }
                    let mut row = Vec::with_capacity(action_dim);
                    // The full per-channel vector is retained alongside its
                    // per-dim sum, so concept roll-ups never lose information
                    // the grid collapsed away.
                    let mut row_full = Vec::with_capacity(action_dim);
                    for d in 0..action_dim {
                        let attr = engine
                            .normalized_ig(o, d, steps, &baseline)
                            .map_err(|e| e.to_string())?;
                        row.push(attr.iter().sum::<f32>());
                        row_full.push(attr);
                    }
                    data.push(row);
                    full.push(row_full);
                }
                Ok(HeatmapMsg::Ok {
                    data,
                    full,
                    feature_names,
                    episode,
                    ig_steps: steps,
                    action_labels,
                    row_steps,
                })
            })();
            let msg = result.unwrap_or_else(HeatmapMsg::Err);
            let _ = tx.send(msg);
        });
    }

    pub fn poll_results(&mut self) {
        let Some(rx) = &self.heatmap_rx else {
            return;
        };
        // Always clears `computing_heatmap`: a job that reports a failure must
        // not leave the button wedged forever.
        match rx.try_recv() {
            Ok(HeatmapMsg::Ok {
                data,
                full,
                feature_names,
                episode,
                ig_steps,
                action_labels,
                row_steps,
            }) => {
                self.heatmap_data = Some(HeatmapData {
                    data,
                    full,
                    feature_names,
                    episode,
                    ig_steps,
                    action_labels,
                    row_steps,
                });
                self.heatmap_error = None;
                self.computing_heatmap = false;
                self.heatmap_rx = None;
                // The fresh grid has no selection yet.
                self.selected_cell = None;
            }
            Ok(HeatmapMsg::Err(e)) => {
                self.heatmap_error = Some(e);
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.heatmap_error = Some("heatmap worker stopped unexpectedly".to_string());
                self.computing_heatmap = false;
                self.heatmap_rx = None;
            }
        }
    }
}

/// Mean observation over an episode, the IG baseline for a single rollout.
///
/// The zero vector would also satisfy IG's axioms, but the mean is a null
/// input the policy actually saw, which makes attributions readable.
fn mean_values(records: &[crate::flight::obs::ObsRecordOwned]) -> Vec<f32> {
    let width = records.first().map(|r| r.values.len()).unwrap_or(0);
    let mut acc = vec![0.0f32; width];
    for r in records {
        for (i, &v) in r.values.iter().enumerate() {
            acc[i] += v;
        }
    }
    let n = records.len().max(1) as f32;
    for v in &mut acc {
        *v /= n;
    }
    acc
}

/// Testable wrapper around [`rl_agent::explain::Engine::normalized_counterfactual`].
///
/// Patches are in normalized units, which is the space the sidecar stores.
fn counterfactual_for(
    engine: &mut rl_agent::explain::Engine<rl_agent::backend::Cpu>,
    obs_norm: &[f32],
    patches: &[(usize, f32)],
) -> Result<Vec<f32>, String> {
    engine.normalized_counterfactual(obs_norm, patches)
}

impl ExplainTab {
    /// Load the episode's replay frames once, keyed by episode, for the
    /// decision card and the violation joins. `None` when the episode has
    /// no readable replay file.
    fn ensure_card_frames(&mut self, run: &RunModel, episode: u32) {
        if self
            .card_frames
            .as_ref()
            .is_some_and(|(ep, _)| *ep == episode)
        {
            return;
        }
        self.card_frames = reader::load_episode(&run.dir, episode)
            .ok()
            .filter(|f| !f.is_empty())
            .map(|f| (episode, f));
    }

    /// Notable-decision timeline above the heatmap. A placeable entry is a
    /// marker that selects the matching heatmap cell (and thereby opens the
    /// tree); an unplaced one renders as a weak label with its iteration and
    /// step, since no frame in this episode matches it.
    fn export_report(&mut self, run: Option<&RunModel>) {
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
        let names = feature_names_for_run(run, &self.checkpoint_dir);
        let trace = self
            .selected_iteration
            .and_then(|i| run.records.get(i))
            .and_then(|r| r.decision_trace.as_ref());
        // Violations joined to this episode's frames on (iteration, step);
        // flattening every record would attribute other episodes' steps.
        let violations = episode_violations(run, episode, &frames);
        // The rule catalog is identical across iterations, so the newest
        // record that has one is the run's catalog.
        let catalog: Vec<crate::model::RuleMeta> = run
            .records
            .iter()
            .rev()
            .find_map(|r| r.conformance.as_ref().filter(|c| !c.rules.is_empty()))
            .map(|c| c.rules.clone())
            .unwrap_or_default();
        let title = format!("Episode {episode}");

        // Full per-channel IG vectors for the selected action dimension,
        // one per heatmap row, sorted by step. IG is COMPLETE per action
        // dim; the trace top-k is PARTIAL and JOINT and is never substituted.
        let attributions: Vec<(u32, Vec<f32>)> = match &self.heatmap_data {
            Some(h) if self.action_dim < h.action_labels.len() => {
                let mut a: Vec<(u32, Vec<f32>)> = Vec::new();
                for (i, &step) in h.row_steps.iter().enumerate() {
                    if let Some(vec) = h.full.get(i).and_then(|row| row.get(self.action_dim)) {
                        a.push((step, vec.clone()));
                    }
                }
                a.sort_by_key(|(step, _)| *step);
                a
            }
            _ => Vec::new(),
        };

        let bound = self.bound_ontology.as_ref();
        let run_id = run
            .manifest
            .as_ref()
            .and_then(|m| m.run_id.clone())
            .unwrap_or_else(|| {
                run.dir
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
        let (ontology_version, ontology_digest) = match bound {
            Some(b) => (
                b.version().to_string(),
                format!("{:016x}", b.content_hash()),
            ),
            None => ("none".to_string(), "none".to_string()),
        };
        // The action dim is only provenance-worthy when attributions exist.
        let action_dim = if attributions.is_empty() {
            None
        } else {
            Some(self.action_dim)
        };

        let mut sources = Vec::new();
        if let Some(t) = trace {
            // The trace top-k is PARTIAL and JOINT: it ranks the taken
            // action summed over all dims, so only the top-k channels appear.
            let total = bound.map(|b| b.channel_count()).unwrap_or(t.obs_dim);
            let present = t
                .topk_features
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0)
                .min(total);
            sources.push(provenance::SourceProvenance {
                source: provenance::SourceKind::Trace,
                method: if t.method.is_empty() {
                    "none".to_string()
                } else {
                    t.method.clone()
                },
                ig_steps: None,
                baseline: provenance::BaselineKind::Absent,
                coverage: rl_agent::ontology::Coverage::Partial { present, total },
                scope: "taken action (all dims), top-k".to_string(),
            });
        }
        if !attributions.is_empty() {
            if let Some(h) = &self.heatmap_data {
                let action = h
                    .action_labels
                    .get(self.action_dim)
                    .cloned()
                    .unwrap_or_else(|| action_label(self.action_dim));
                sources.push(provenance::SourceProvenance {
                    source: provenance::SourceKind::IntegratedGradients,
                    method: "integrated_gradients".to_string(),
                    ig_steps: Some(h.ig_steps),
                    baseline: provenance::BaselineKind::EpisodeMean,
                    coverage: rl_agent::ontology::Coverage::Complete,
                    scope: format!("{action} command, full"),
                });
            }
        }

        let provenance = provenance::Provenance {
            run_id,
            git_commit: run.manifest.as_ref().and_then(|m| m.git_commit.clone()),
            checkpoint_dir: self.checkpoint_dir.clone(),
            checkpoint_digest: provenance::checkpoint_digest(std::path::Path::new(
                &self.checkpoint_dir,
            )),
            ontology_version,
            ontology_digest,
            episode,
            action_dim,
            sources,
        };

        let ctx = narrative::ReportContext {
            run_dir: &run.dir,
            title: &title,
            frames: &frames,
            feature_names: &names,
            trace,
            violations: &violations,
            catalog: &catalog,
            attributions: &attributions,
            action_dim,
            ontology: bound,
            provenance: &provenance,
        };
        match write_episode_reports(&ctx) {
            Ok((md, html)) => {
                self.status = Some(format!("Wrote {} and {}", md.display(), html.display()));
            }
            Err(e) => self.status = Some(format!("Export failed: {e}")),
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
    // Read once. The `then(...)` form re-read the file, and this runs on
    // every rendered frame.
    let episodes = reader::list_episodes(&run.dir);
    (!episodes.is_empty()).then_some(episodes)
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
/// `Some(reason)` when heavy attribution cannot run, `None` when it can.
///
/// The inputs are checked once per (run, checkpoint, episode) rather than on
/// every rendered frame: `render_header` runs this each frame, and reading
/// `stream.json` plus a whole episode's observations 60×/s is megabytes of
/// disk traffic to answer a yes/no question.
fn heatmap_blocked_reason(
    run: Option<&RunModel>,
    checkpoint_dir: &str,
    episode: Option<u32>,
) -> Option<String> {
    let run = run?;
    if checkpoint_dir.trim().is_empty() || !std::path::Path::new(checkpoint_dir).is_dir() {
        return Some(format!("heatmap: no checkpoint at {checkpoint_dir}"));
    }
    let episode = episode?;
    match obs::load_obs_episode(&run.dir, episode) {
        Ok(r) if r.is_empty() => Some(format!(
            "heatmap: obs sidecar has no records for episode {episode}"
        )),
        Ok(_) => None,
        Err(e) => Some(format!("heatmap: {e}")),
    }
}

/// Cache of the last computed blocked-reason, keyed by the inputs it depends on.
///
/// Without it, every repaint re-read the manifest and a whole episode
/// file to decide whether the button is enabled.
#[derive(Default)]
struct BlockedReasonCache {
    key: Option<(std::path::PathBuf, String, u32)>,
    value: Option<String>,
}

impl ExplainTab {
    /// Headless update driven by the worker: sync the selection and ontology
    /// from the run, then drain any finished heatmap job.
    pub fn sync(&mut self, run: Option<&RunModel>) {
        self.sync_selection(run);
        self.sync_ontology(run);
        self.blocked_reason(run);
        self.poll_results();
    }

    pub fn select_iteration(&mut self, index: Option<usize>) {
        self.selected_iteration = index;
    }

    pub fn select_episode(&mut self, episode: Option<u32>) {
        if self.selected_episode != episode {
            self.selected_episode = episode;
            self.selected_cell = None;
        }
    }

    pub fn set_action_dim(&mut self, dim: usize) {
        self.action_dim = dim;
        if let Some((row, _)) = self.selected_cell {
            self.set_focus(row, dim);
        }
    }

    pub fn set_ig_steps(&mut self, steps: usize) {
        self.ig_steps = steps.clamp(10, 100);
    }

    pub fn set_checkpoint_dir(&mut self, dir: String) {
        self.checkpoint_dir = dir;
        self.checkpoint_dir_edited = true;
    }

    pub fn set_ontology_path(&mut self, path: String) {
        self.ontology_path = path;
    }

    pub fn select_cell(&mut self, cell: Option<(usize, usize)>) {
        match cell {
            Some((row, dim)) => self.set_focus(row, dim),
            None => self.selected_cell = None,
        }
    }

    pub fn toggle_collapsed(&mut self, id: &str) {
        if !self.tree_collapsed.remove(id) {
            self.tree_collapsed.insert(id.to_string());
        }
    }

    /// Compute the attribution heatmap on the worker thread.
    pub fn compute_heatmap(&mut self, run: Option<&RunModel>) {
        self.spawn_heatmap_computation_from(run);
    }

    /// Write the markdown + HTML decision audit for the selected episode.
    pub fn export(&mut self, run: Option<&RunModel>) {
        self.export_report(run);
    }

    /// Counterfactual presets, mirroring the egui buttons.
    pub fn counterfactual_preset(&mut self, preset: CfPreset) {
        let names = self.counterfactual_names();
        match preset {
            CfPreset::ZeroSurfaces => {
                self.apply_preset(
                    &names,
                    &[
                        "actual_elevator_deg",
                        "actual_aileron_deg",
                        "actual_rudder_deg",
                    ],
                    false,
                );
            }
            CfPreset::ZeroMission => self.apply_preset(&names, &[], true),
            CfPreset::Reset => {
                self.counterfactual_patches.clear();
                self.counterfactual_result = None;
                self.counterfactual_before = None;
                self.counterfactual_error = None;
            }
        }
    }

    /// The blocked reason for the current selection, cached per frame.
    fn blocked_reason(&mut self, run: Option<&RunModel>) -> Option<String> {
        let Some(run) = run else {
            self.blocked_cache = BlockedReasonCache::default();
            return None;
        };
        let Some(episode) = self.selected_episode else {
            self.blocked_cache = BlockedReasonCache::default();
            return None;
        };
        let key = (run.dir.clone(), self.checkpoint_dir.clone(), episode);
        if self.blocked_cache.key.as_ref() != Some(&key) {
            self.blocked_cache = BlockedReasonCache {
                value: heatmap_blocked_reason(Some(run), &self.checkpoint_dir, Some(episode)),
                key: Some(key),
            };
        }
        self.blocked_cache.value.clone()
    }
}

/// Human label for an action dimension; `action {n}` beyond the known four, so a
/// wider policy is named generically rather than mislabelled. This matches the
/// heatmap's own labels so provenance scope and report headers agree.
pub(crate) fn action_label(dim: usize) -> String {
    ACTION_LABELS
        .get(dim)
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("action {dim}"))
}

/// Labels for the action-dimension switcher. When a heatmap exists with a
/// non-empty `action_labels`, those are used; otherwise the default
/// `ACTION_LABELS` via `action_label`.
#[allow(dead_code)]
pub(crate) fn action_labels_for(heatmap: Option<&HeatmapData>) -> Vec<String> {
    heatmap
        .and_then(|h| {
            if h.action_labels.is_empty() {
                None
            } else {
                Some(h.action_labels.clone())
            }
        })
        .unwrap_or_else(|| (0..ACTION_LABELS.len()).map(action_label).collect())
}

/// Feature names for a run: a non-empty manifest list wins; otherwise the
/// checkpoint's `net.json` gives the observation width for the checked
/// contract names; otherwise empty. Never invents generic `f0..` names here.
pub fn feature_names_for_run(run: &RunModel, checkpoint_dir: &str) -> Vec<String> {
    if let Some(names) = run
        .manifest
        .as_ref()
        .and_then(|m| m.feature_names.as_ref())
        .filter(|names| !names.is_empty())
    {
        return names.clone();
    }
    let net_json = std::path::Path::new(checkpoint_dir).join("net.json");
    let Ok(text) = std::fs::read_to_string(net_json) else {
        return Vec::new();
    };
    let Ok(cfg) = serde_json::from_str::<rl_agent::net::NetConfig>(&text) else {
        return Vec::new();
    };
    rl_agent::contracts::feature_names_for_checked(cfg.obs_dim).unwrap_or_default()
}

/// Bind an ontology to a feature set. Empty or `"embedded"` selects the
/// built-in ontology; anything else is loaded from that file, and load errors
/// carry the path so the UI can show which file failed.
pub fn bind_ontology_for_path(
    path: &str,
    feature_names: &[String],
) -> Result<rl_agent::ontology::BoundOntology, String> {
    let trimmed = path.trim();
    let ontology = if trimmed.is_empty() || trimmed == "embedded" {
        rl_agent::ontology::Ontology::embedded()?
    } else {
        let p = std::path::Path::new(trimmed);
        rl_agent::ontology::Ontology::load(p).map_err(|e| format!("{}: {e}", p.display()))?
    };
    ontology.bind(feature_names)
}

/// Signed attribution labels for one trace sample, in stored order.
/// Violations of one episode, joined to frames on `(iteration, step)`.
///
/// The same rollout step recurs in every iteration, so matching on step
/// alone would attribute another iteration's violation to this episode.
/// A record whose iteration is negative has no frame counterpart and is
/// skipped (checked cast, not a wrapping `as`). Frames passed in are already
/// episode-scoped; the frame's own episode is checked anyway as a guard.
/// Result is sorted by step then rule and deduplicated.
pub fn episode_violations(run: &RunModel, episode: u32, frames: &[Sample]) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = Vec::new();
    for record in &run.records {
        let Ok(iteration) = u32::try_from(record.iteration) else {
            continue;
        };
        let Some(conf) = record.conformance.as_ref() else {
            continue;
        };
        for (step, rule) in &conf.violating_steps {
            let Ok(step) = u32::try_from(*step) else {
                continue;
            };
            let matched = frames
                .iter()
                .any(|f| f.episode == episode && f.iteration == iteration && f.step == step);
            if matched {
                out.push((step, rule.clone()));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Rule ids violated at one rollout step of an episode (subset of
/// [`episode_violations`]).
#[allow(dead_code)]
pub fn decision_violations(
    run: &RunModel,
    episode: u32,
    frames: &[Sample],
    step: u32,
) -> Vec<String> {
    episode_violations(run, episode, frames)
        .into_iter()
        .filter(|&(s, _)| s == step)
        .map(|(_, rule)| rule)
        .collect()
}

/// What makes a decision notable on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub enum NotableKind {
    /// Trace entropy above twice the episode-filtered mean.
    EntropySpike { ratio: f32 },
    /// A conformance rule violated at this step.
    Conformance { rule: String },
    /// One of the top-`n` heatmap rows by concept magnitude.
    Magnitude { magnitude: f32 },
}

/// One entry of the notable-decisions timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct NotableDecision {
    pub kind: NotableKind,
    /// The record iteration the entry came from. `None` when no stored
    /// record backs the entry (e.g. a magnitude row with no matching
    /// frame): the UI must not invent an iteration for it.
    pub iteration: Option<i64>,
    pub step: u32,
    pub episode: u32,
    /// `true` when a heatmap row exists for `step`, so the entry can be
    /// placed on (and click through to) the grid.
    pub placeable: bool,
}

/// Sort rank of a [`NotableKind`]: spikes, then violations, then magnitude.
fn kind_rank(kind: &NotableKind) -> u8 {
    match kind {
        NotableKind::EntropySpike { .. } => 0,
        NotableKind::Conformance { .. } => 1,
        NotableKind::Magnitude { .. } => 2,
    }
}

/// The rule id a kind carries, for dedup keys and sort ties.
fn kind_rule(kind: &NotableKind) -> &str {
    match kind {
        NotableKind::Conformance { rule } => rule,
        _ => "",
    }
}

/// The source/rule part of a timeline label.
fn notable_detail(kind: &NotableKind) -> String {
    match kind {
        NotableKind::EntropySpike { ratio } => format!("entropy spike ×{ratio:.1}"),
        NotableKind::Conformance { rule } => format!("violation {rule}"),
        // IG is the COMPLETE per-dim attribution, unlike the partial joint
        // trace top-k; the label says which is which.
        NotableKind::Magnitude { magnitude } => {
            format!("IG magnitude {magnitude:.2} (complete per dim)")
        }
    }
}

/// Display label for one timeline entry. The iteration appears only when
/// the entry actually carries one — a magnitude entry without a matching
/// frame renders without an iteration rather than inventing `iteration 0`.
fn notable_label(e: &NotableDecision) -> String {
    let detail = notable_detail(&e.kind);
    let iter = |e: &NotableDecision| match e.iteration {
        Some(it) => format!("iteration {it}, "),
        None => String::new(),
    };
    if e.placeable {
        match e.iteration {
            Some(it) => format!("step {} — {detail} (iteration {it})", e.step),
            None => format!("step {} — {detail}", e.step),
        }
    } else {
        // The conformance unplaced format stays exactly
        // `unplaced (iteration 7, step 9) — …`.
        format!("unplaced ({}step {}) — {detail}", iter(e), e.step)
    }
}

/// Notable decisions of one episode: entropy spikes from the selected trace
/// (filtered to this episode), conformance violations joined to frames on
/// `(iteration, step)`, and the top heatmap rows by concept magnitude.
///
/// Deduplicated by `(kind, iteration, step, rule)`, sorted by step, then kind
/// rank, then iteration (tiebreaker before rule so `dedup_by` sees equal keys
/// adjacent), then rule; capped at 20. An entry is placeable only when the
/// heatmap has a row with its step; a violation with no matching frame stays
/// in the list as unplaced so it is reported rather than dropped.
#[allow(clippy::too_many_arguments)]
pub fn notable_decisions(
    run: &RunModel,
    iteration_index: Option<usize>,
    episode: u32,
    frames: &[Sample],
    heatmap: Option<&HeatmapData>,
    action_dim: usize,
    bound: Option<&rl_agent::ontology::BoundOntology>,
    top_n: usize,
) -> Vec<NotableDecision> {
    let row_has_step = |step: u32| heatmap.is_some_and(|h| h.row_steps.contains(&step));
    let mut out: Vec<NotableDecision> = Vec::new();

    // Entropy spikes: only the selected trace's samples of THIS episode.
    if let Some(record) = iteration_index.and_then(|i| run.records.get(i)) {
        if let Some(trace) = record.decision_trace.as_ref() {
            let mut vals: Vec<(u64, f64)> = Vec::new();
            for i in 0..trace.sample_episodes.len() {
                if trace.sample_episodes[i] == episode {
                    if let (Some(&step), Some(&e)) =
                        (trace.sample_steps.get(i), trace.entropy_per_step.get(i))
                    {
                        vals.push((step, e));
                    }
                }
            }
            let mean = if vals.is_empty() {
                0.0
            } else {
                vals.iter().map(|(_, e)| e).sum::<f64>() / vals.len() as f64
            };
            if mean > 0.0 {
                for &(step, e) in &vals {
                    if e > 2.0 * mean {
                        // The join key is the rollout step; the trace stores
                        // it as u64, the grid as u32.
                        let Ok(step) = u32::try_from(step) else {
                            continue;
                        };
                        out.push(NotableDecision {
                            kind: NotableKind::EntropySpike {
                                ratio: (e / mean) as f32,
                            },
                            iteration: Some(record.iteration),
                            step,
                            episode,
                            placeable: row_has_step(step),
                        });
                    }
                }
            }
        }
    }

    // Conformance: every record's violating steps. A frame matching
    // (iteration, step) places the entry in this episode; without one the
    // entry is kept but unplaceable.
    for record in &run.records {
        let Ok(iteration) = u32::try_from(record.iteration) else {
            continue;
        };
        let Some(conf) = record.conformance.as_ref() else {
            continue;
        };
        for (step, rule) in &conf.violating_steps {
            let Ok(step) = u32::try_from(*step) else {
                continue;
            };
            let matched = frames
                .iter()
                .any(|f| f.episode == episode && f.iteration == iteration && f.step == step);
            out.push(NotableDecision {
                kind: NotableKind::Conformance { rule: rule.clone() },
                iteration: Some(record.iteration),
                step,
                episode,
                placeable: matched && row_has_step(step),
            });
        }
    }

    // Magnitude: top heatmap rows by the concept roll-up of the full
    // per-channel IG vector for the selected action dimension. IG is the
    // COMPLETE per-dim attribution, so these are always placeable.
    if let (Some(h), Some(b)) = (heatmap, bound) {
        let mut rows: Vec<(f32, u32)> = Vec::new();
        for (i, &step) in h.row_steps.iter().enumerate() {
            if let Some(tree) = ontology_view::card_tree(h, i, action_dim, b) {
                rows.push((tree.root.magnitude, step));
            }
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (magnitude, step) in rows.into_iter().take(top_n) {
            // The heatmap carries no iteration; take it from the matching
            // frame when one exists, and leave it `None` otherwise rather
            // than inventing `iteration 0`.
            let iteration = frames
                .iter()
                .find(|f| f.episode == episode && f.step == step)
                .map(|f| i64::from(f.iteration));
            out.push(NotableDecision {
                kind: NotableKind::Magnitude { magnitude },
                iteration,
                step,
                episode,
                placeable: true,
            });
        }
    }

    // Sort key holds exactly the full dedup key (with iteration last, so the
    // required step/kind/rule display order is preserved) to make entries
    // equal on the dedup key adjacent for `dedup_by`.
    out.sort_by(|a, b| {
        (a.step, kind_rank(&a.kind), kind_rule(&a.kind), a.iteration).cmp(&(
            b.step,
            kind_rank(&b.kind),
            kind_rule(&b.kind),
            b.iteration,
        ))
    });
    out.dedup_by(|a, b| {
        kind_rank(&a.kind) == kind_rank(&b.kind)
            && a.iteration == b.iteration
            && a.step == b.step
            && kind_rule(&a.kind) == kind_rule(&b.kind)
    });
    out.truncate(20);
    out
}

/// Index of the trace sample taken at `(episode, step)`, if the trace has one.
pub fn trace_sample_at(
    trace: &crate::model::DecisionTrace,
    episode: u32,
    step: u32,
) -> Option<usize> {
    trace
        .sample_episodes
        .iter()
        .zip(&trace.sample_steps)
        .position(|(&ep, &st)| ep == episode && st == u64::from(step))
}

/// `(entropy, policy mean for action dim)` of the traced decision at
/// `(episode, step)`. `None` when the trace has no such sample.
pub fn card_policy_stats(
    trace: Option<&crate::model::DecisionTrace>,
    episode: u32,
    step: u32,
    dim: usize,
) -> Option<(f32, f32)> {
    let trace = trace?;
    let i = trace_sample_at(trace, episode, step)?;
    let entropy = trace.entropy_per_step.get(i)?;
    let mean = trace.action_stats.get(i)?.get(dim)?;
    Some((*entropy as f32, *mean as f32))
}

/// Write the markdown and HTML decision audit for one episode.
///
/// Both files land in `<run_dir>/explain/`; returning their paths lets the
/// caller show exactly what was written.
pub fn write_episode_reports(
    ctx: &narrative::ReportContext<'_>,
) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let out_dir = ctx.run_dir.join("explain");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let episode = ctx.frames.first().map(|f| f.episode).unwrap_or(0);

    let markdown = narrative::build_episode_report(ctx).markdown;
    let html = export::to_html(&markdown, ctx.title);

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
    fn heatmap_failure_clears_the_computing_flag_and_reports_the_error() {
        let dir = std::env::temp_dir().join(format!("explain_missing_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut tab = ExplainTab::new();
        tab.spawn_heatmap_job(
            dir.clone(),
            vec![vec![0.0; 19]],
            vec![0.0; 19],
            vec![0],
            4,
            0,
        );
        assert!(tab.computing_heatmap);

        let start = std::time::Instant::now();
        while tab.computing_heatmap && start.elapsed() < std::time::Duration::from_secs(10) {
            tab.poll_results();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!tab.computing_heatmap, "the flag must clear on failure");
        let err = tab.heatmap_error.clone().expect("error shown");
        assert!(err.contains("net.json"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_clears_the_flag_on_success() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut tab = ExplainTab::new();
        tab.computing_heatmap = true;
        tab.heatmap_rx = Some(rx);
        let full = vec![vec![vec![0.1, 0.2, 0.3, 0.4]; 4]; 19];
        tx.send(HeatmapMsg::Ok {
            data: vec![vec![0.1; 4]; 19],
            full: full.clone(),
            feature_names: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            episode: 7,
            ig_steps: 20,
            action_labels: ACTION_LABELS.iter().map(|s| s.to_string()).collect(),
            row_steps: (0..19u32).collect(),
        })
        .unwrap();
        tab.poll_results();
        assert!(!tab.computing_heatmap);
        let h = tab.heatmap_data.as_ref().expect("heatmap stored");
        assert_eq!(h.episode, 7);
        assert_eq!(h.ig_steps, 20);
        assert_eq!(h.full, full);
        assert_eq!(h.action_labels[1], "Pitch");
        assert_eq!(h.row_steps[3], 3);
        assert_eq!(h.data.len(), 19, "one row per observation");
    }

    #[test]
    fn the_heatmap_labelling_matches_its_data_shape() {
        // `data` is indexed [observation index][action dimension], so the
        // labels must be the same length as those axes — never feature names,
        // which describe the columns the sum collapsed.
        let data: Vec<Vec<f32>> = (0..5).map(|s| vec![0.1 * s as f32; 4]).collect();
        let labels: Vec<String> = ACTION_LABELS.iter().map(|s| s.to_string()).collect();
        let row_steps: Vec<u32> = (10..15).collect();
        assert_eq!(labels.len(), data[0].len());
        assert_eq!(row_steps.len(), data.len());
        assert_eq!(row_steps, vec![10, 11, 12, 13, 14]);
    }

    #[test]
    fn counterfactual_rejects_an_out_of_range_patch() {
        let device = rl_agent::backend::cpu_device();
        let ncfg = rl_agent::net::NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        let spec = rl_agent::algo::AlgoSpec::Ppo {
            config: Default::default(),
        };
        let agent = rl_agent::algo::make_algorithm(&spec, &ncfg, 1, &device);
        let normalizer = rl_agent::normalize::RunningNormalizer::new(19);
        let mut engine = rl_agent::explain::Engine::<rl_agent::backend::Cpu> {
            agent,
            normalizer,
            feature_names: rl_agent::contracts::feature_names_for(19),
            obs_dim: 19,
        };
        let err = counterfactual_for(&mut engine, &[0.0; 19], &[(99, 0.0)]).unwrap_err();
        assert!(err.contains("99"), "{err}");
    }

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
    fn feature_names_prefer_the_manifest_then_the_checkpoint() {
        let dir = std::env::temp_dir().join(format!("onto_names_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut run = crate::model::RunModel::new(dir.clone());
        run.manifest = Some(crate::model::RunManifest {
            feature_names: Some(vec!["manifest_name".into()]),
            ..Default::default()
        });
        assert_eq!(
            feature_names_for_run(&run, dir.to_str().unwrap()),
            vec!["manifest_name"]
        );

        run.manifest = Some(crate::model::RunManifest::default());
        let cfg = rl_agent::net::NetConfig {
            obs_dim: 19,
            hidden: 8,
            action_dim: 4,
            log_std_init: -0.5,
        };
        std::fs::write(dir.join("net.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(feature_names_for_run(&run, dir.to_str().unwrap()).len(), 19);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bind_ontology_for_path_uses_embedded_default_and_reports_bad_paths() {
        let names = rl_agent::contracts::feature_names_for(35);
        let bound = bind_ontology_for_path("embedded", &names).unwrap();
        assert_eq!(bound.channel_count(), 35);
        let err = bind_ontology_for_path("/definitely/not/here.toml", &names).unwrap_err();
        assert!(err.contains("not/here.toml"), "{err}");
    }

    #[test]
    fn export_writes_markdown_and_html() {
        let dir = std::env::temp_dir().join(format!("explain_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = vec!["alpha".into()];
        let provenance = provenance::Provenance {
            run_id: "export-test".into(),
            git_commit: None,
            checkpoint_dir: "checkpoints".into(),
            checkpoint_digest: None,
            ontology_version: "none".into(),
            ontology_digest: "none".into(),
            episode: 1,
            action_dim: None,
            sources: vec![],
        };
        let ctx = narrative::ReportContext {
            run_dir: &dir,
            title: "Episode 1",
            frames: &[],
            feature_names: &names,
            trace: None,
            violations: &[],
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &provenance,
        };
        let (md, html) = write_episode_reports(&ctx).unwrap();
        assert!(md.exists() && html.exists());
        assert!(std::fs::read_to_string(md).unwrap().contains("# Episode 1"));
        assert!(std::fs::read_to_string(html).unwrap().contains("<html>"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn action_label_names_unknown_dimensions() {
        assert_eq!(action_label(0), "Roll");
        assert_eq!(action_label(4), "action 4");
        assert_eq!(action_label(7), "action 7");
    }

    #[test]
    fn action_labels_come_from_the_heatmap_past_four_dims() {
        let heatmap = HeatmapData {
            data: vec![],
            full: vec![],
            feature_names: vec![],
            episode: 1,
            ig_steps: 20,
            action_labels: (0..6).map(|i| format!("action {i}")).collect(),
            row_steps: vec![],
        };
        let labels = action_labels_for(Some(&heatmap));
        assert_eq!(labels.len(), 6);
        assert_eq!(labels[4], "action 4");
        let fallback = action_labels_for(None);
        assert_eq!(fallback, vec!["Roll", "Pitch", "Yaw", "Throttle"]);
    }

    #[test]
    fn focusing_a_cell_syncs_the_action_dim_and_clears_collapse() {
        let mut tab = ExplainTab::new();
        tab.tree_collapsed.insert("a".into());
        tab.set_focus(3, 2);
        assert_eq!(tab.selected_cell, Some((3, 2)));
        assert_eq!(tab.action_dim, 2);
        assert!(tab.tree_collapsed.is_empty());
    }

    #[test]
    fn episode_violations_join_on_iteration_not_step_alone() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let rec = |iteration: i64, rule: &str| crate::model::MetricsRecord {
            iteration,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, rule.to_string())],
                ..Default::default()
            }),
            ..Default::default()
        };
        run.records = vec![rec(1, "rule-a"), rec(2, "rule-b")];

        let frames_ep4 = vec![Sample {
            iteration: 2,
            ..Sample::test_frame(4, 5)
        }];
        assert_eq!(
            episode_violations(&run, 4, &frames_ep4),
            vec![(5, "rule-b".to_string())]
        );

        let frames_ep3 = vec![Sample {
            iteration: 1,
            ..Sample::test_frame(3, 5)
        }];
        assert_eq!(
            episode_violations(&run, 3, &frames_ep3),
            vec![(5, "rule-a".to_string())]
        );
    }

    #[test]
    fn entropy_spikes_are_filtered_to_the_selected_episode() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 1,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0, 1, 2, 3],
                sample_episodes: vec![3, 3, 3, 4],
                entropy_per_step: vec![10.0, 1.0, 1.0, 1.0],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![Sample::test_frame(4, 3)];
        let entries = notable_decisions(&run, Some(0), 4, &frames, None, 0, None, 5);
        assert!(
            entries
                .iter()
                .all(|e| !matches!(e.kind, NotableKind::EntropySpike { .. })),
            "{entries:?}"
        );

        let frames3 = vec![Sample::test_frame(3, 0)];
        let entries3 = notable_decisions(&run, Some(0), 3, &frames3, None, 0, None, 5);
        assert!(entries3
            .iter()
            .any(|e| matches!(e.kind, NotableKind::EntropySpike { .. })));
    }

    #[test]
    fn unplaceable_violations_are_reported_without_a_frame() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 7,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(9, "no-frame".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let v = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Conformance { .. }))
            .expect("unplaced violation kept");
        assert!(!v.placeable);
        assert_eq!(v.step, 9);
    }

    #[test]
    fn decision_violations_keeps_only_the_requested_step() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 3,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(4, "rule-a".into()), (6, "rule-b".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![
            Sample {
                iteration: 3,
                ..Sample::test_frame(2, 4)
            },
            Sample {
                iteration: 3,
                ..Sample::test_frame(2, 6)
            },
        ];
        assert_eq!(
            decision_violations(&run, 2, &frames, 6),
            vec!["rule-b".to_string()]
        );
        assert!(decision_violations(&run, 2, &frames, 5).is_empty());
    }

    #[test]
    fn negative_record_iterations_are_skipped_in_the_join() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: -1,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, "rule-neg".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let frames = vec![Sample::test_frame(1, 5)];
        assert!(episode_violations(&run, 1, &frames).is_empty());
    }

    #[test]
    fn trace_sample_at_and_card_policy_stats_join_on_episode_and_step() {
        let trace = crate::model::DecisionTrace {
            sample_steps: vec![0, 7],
            sample_episodes: vec![3, 4],
            entropy_per_step: vec![1.5, 2.5],
            action_stats: vec![vec![0.1, 0.2, 0.3, 0.4], vec![1.1, 1.2, 1.3, 1.4]],
            ..Default::default()
        };
        assert_eq!(trace_sample_at(&trace, 4, 7), Some(1));
        assert_eq!(trace_sample_at(&trace, 3, 7), None);
        assert_eq!(trace_sample_at(&trace, 4, 0), None);
        assert_eq!(card_policy_stats(Some(&trace), 4, 7, 1), Some((2.5, 1.2)));
        assert_eq!(card_policy_stats(Some(&trace), 3, 0, 9), None);
        assert_eq!(card_policy_stats(None, 3, 0, 0), None);
    }

    #[test]
    fn magnitude_entries_rank_by_card_tree_magnitude_and_are_placeable() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let h = crate::explain::tests_support::heatmap(names);
        let run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let frames = vec![Sample::test_frame(1, 10), Sample::test_frame(1, 11)];
        let entries = notable_decisions(&run, None, 1, &frames, Some(&h), 0, Some(&bound), 1);
        assert_eq!(entries.len(), 1);
        let e = &entries[0];
        assert!(matches!(e.kind, NotableKind::Magnitude { .. }));
        assert!(e.placeable);
        // Row 1 (step 11) has the larger dim-0 magnitude: 3.0 per channel vs 1.0.
        assert_eq!(e.step, 11);
    }

    #[test]
    fn notable_decisions_dedups_sorts_by_step_and_caps_at_20() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let violating_steps: Vec<(u64, String)> =
            (0..25u64).rev().map(|s| (s, format!("r{s:02}"))).collect();
        run.records = vec![
            crate::model::MetricsRecord {
                iteration: 1,
                conformance: Some(crate::model::ConformanceSummary {
                    violating_steps,
                    ..Default::default()
                }),
                ..Default::default()
            },
            // Same (iteration, step, rule) again: must dedup, not double-count.
            crate::model::MetricsRecord {
                iteration: 1,
                conformance: Some(crate::model::ConformanceSummary {
                    violating_steps: vec![(0, "r00".into())],
                    ..Default::default()
                }),
                ..Default::default()
            },
        ];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        assert_eq!(entries.len(), 20, "capped at 20");
        assert!(
            entries.windows(2).all(|w| w[0].step <= w[1].step),
            "{entries:?}"
        );
        assert_eq!(
            entries.iter().filter(|e| e.step == 0).count(),
            1,
            "dedup by (kind, iteration, step, rule)"
        );
    }

    #[test]
    fn dedup_catches_a_repeated_iteration_in_pathological_order() {
        // The same (kind, iteration, step, rule) appearing as 1, 2, 1 must
        // collapse the two iteration-1 entries; iteration is in the sort key
        // so equal dedup keys land adjacent.
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        let rec = |iteration: i64| crate::model::MetricsRecord {
            iteration,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(5, "rule-a".to_string())],
                ..Default::default()
            }),
            ..Default::default()
        };
        run.records = vec![rec(1), rec(2), rec(1)];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let step5: Vec<&NotableDecision> = entries.iter().filter(|e| e.step == 5).collect();
        assert_eq!(step5.len(), 2, "iterations 1 and 2, not 1,2,1: {entries:?}");
        assert_eq!(step5[0].iteration, Some(1));
        assert_eq!(step5[1].iteration, Some(2));
    }

    #[test]
    fn magnitude_entry_without_a_frame_carries_no_invented_iteration() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let h = crate::explain::tests_support::heatmap(names);
        let run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        // No frames: the magnitude entry must not claim `iteration 0`.
        let entries = notable_decisions(&run, None, 1, &[], Some(&h), 0, Some(&bound), 5);
        let m = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Magnitude { .. }))
            .expect("magnitude entry");
        assert_eq!(m.iteration, None, "{entries:?}");
        assert!(
            entries
                .iter()
                .any(|e| e.step == 11 && e.iteration.is_none()),
            "{entries:?}"
        );
        let label = notable_label(m);
        assert!(!label.contains("iteration"), "{label}");
        assert!(label.contains("step 10"), "{label}");

        // With a matching frame, the frame's stored iteration is used.
        let frames = vec![Sample {
            iteration: 42,
            ..Sample::test_frame(1, 11)
        }];
        let entries = notable_decisions(&run, None, 1, &frames, Some(&h), 0, Some(&bound), 5);
        let m = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Magnitude { .. }) && e.step == 11)
            .unwrap();
        assert_eq!(m.iteration, Some(42));
        assert!(notable_label(m).contains("(iteration 42)"));
    }

    #[test]
    fn unplaced_conformance_label_keeps_the_required_format() {
        let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
        run.records = vec![crate::model::MetricsRecord {
            iteration: 7,
            conformance: Some(crate::model::ConformanceSummary {
                violating_steps: vec![(9, "no-frame".into())],
                ..Default::default()
            }),
            ..Default::default()
        }];
        let entries = notable_decisions(&run, None, 4, &[], None, 0, None, 5);
        let v = entries
            .iter()
            .find(|e| matches!(e.kind, NotableKind::Conformance { .. }))
            .unwrap();
        let label = notable_label(v);
        assert!(
            label.starts_with("unplaced (iteration 7, step 9)"),
            "{label}"
        );
    }

    #[test]
    fn focused_sample_prefers_the_focused_rollout_step_then_the_newest() {
        let mut tab = ExplainTab::new();
        let trace = crate::model::DecisionTrace {
            sample_steps: vec![10, 42, 99],
            topk_features: vec![vec![], vec![], vec![]],
            ..Default::default()
        };
        tab.selected_cell = Some((1, 0));
        tab.heatmap_data = Some(HeatmapData {
            data: vec![vec![0.0], vec![0.0], vec![0.0]],
            full: vec![vec![vec![0.0]]; 3],
            feature_names: vec![],
            episode: 1,
            ig_steps: 20,
            action_labels: vec!["Roll".into()],
            row_steps: vec![10, 42, 99],
        });
        assert_eq!(tab.focused_sample_index(&trace), Some(1));
        tab.selected_cell = None;
        assert_eq!(tab.focused_sample_index(&trace), Some(2));
    }

    #[test]
    fn the_timeline_and_the_fallback_list_use_the_same_entries() {
        let entries = vec![
            NotableDecision {
                kind: NotableKind::Magnitude { magnitude: 1.0 },
                iteration: None,
                step: 20,
                episode: 1,
                placeable: true,
            },
            NotableDecision {
                kind: NotableKind::Conformance { rule: "r".into() },
                iteration: Some(7),
                step: 30,
                episode: 1,
                placeable: false,
            },
        ];
        let markers = charts::timeline_markers(&entries, None);
        assert_eq!(markers.len(), entries.len());
    }
    #[test]
    fn verify_explain_fixture_is_readable() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("runs");
        let dirs = crate::model::discover_runs(&root);
        let Some(dir) = dirs.iter().find(|d| {
            d.file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with("_explain"))
        }) else {
            eprintln!("no _explain fixture on disk — run scripts/make_explain_fixture.py");
            return;
        };
        let mut run = RunModel::new(dir.clone());
        run.poll();
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();

        // 1. decision trace
        let ti = latest_trace_index(&run).expect("a trace record exists");
        let trace = run.records[ti].decision_trace.as_ref().expect("trace");
        eprintln!(
            "{id}: trace at record {ti}, {} samples, obs_dim {}",
            trace.sample_steps.len(),
            trace.obs_dim
        );

        // 2. conformance
        let conf = run.records[ti].conformance.as_ref().expect("conformance");
        eprintln!(
            "{id}: {} rules, {} violating steps",
            conf.rules.len(),
            conf.violating_steps.len()
        );

        // 3. episodes + episodes.jsonl
        let eps = episodes_of(&run).expect("episodes listed");
        eprintln!(
            "{id}: {} episodes: {:?}",
            eps.len(),
            eps.iter()
                .map(|e| (e.episode, e.steps, e.termination.as_str()))
                .collect::<Vec<_>>()
        );

        // 4. feature names + ontology bind
        let ckpt = default_checkpoint_dir(&run).expect("checkpoint_dir advertised");
        let names = feature_names_for_run(&run, &ckpt);
        eprintln!(
            "{id}: {} feature names, first {:?}",
            names.len(),
            names.first()
        );
        let bound = bind_ontology_for_path("embedded", &names).expect("ontology binds");

        // 5. observation sidecar — what the heatmap attributes
        let obs = crate::flight::obs::load_obs_episode(&run.dir, eps[0].episode)
            .expect("obs sidecar loads");
        eprintln!(
            "{id}: episode {} has {} obs records, width {}",
            eps[0].episode,
            obs.len(),
            obs[0].values.len()
        );

        // 6. the heatmap must not be blocked
        let blocked = heatmap_blocked_reason(Some(&run), &ckpt, Some(eps[0].episode));
        eprintln!("{id}: heatmap blocked = {blocked:?}");
        assert!(blocked.is_none(), "heatmap should be runnable: {blocked:?}");

        // 7. episode violations joined from conformance
        let frames = crate::flight::reader::load_episode(&run.dir, eps[0].episode)
            .expect("episode frames load");
        eprintln!(
            "{id}: episode {} has {} frames",
            eps[0].episode,
            frames.len()
        );
        let viol = episode_violations(&run, eps[0].episode, &frames);
        eprintln!("{id}: {} (step, rule) violations joined", viol.len());
        assert!(!viol.is_empty(), "violations should join to the episode");

        // 8. decision card frames
        let paths = crate::flight::wire::split_by_episode(&frames);
        eprintln!("{id}: {} flight path(s) drawn", paths.len());
        assert!(!paths.is_empty());
        let _ = bound;
    }
}

/// Shared builders for tests in sibling modules (`ontology_view`, ...).
#[cfg(test)]
pub(crate) mod tests_support {
    use super::HeatmapData;

    /// Two rows x two dims x `names.len()` channels: `full[0][0] = 1.0`,
    /// `full[1][0] = 3.0`, `full[0][1] = 2.0`, `full[1][1] = 4.0`, each value
    /// repeated across every channel; `data` holds the per-row per-dim sums.
    pub(crate) fn heatmap(names: Vec<String>) -> HeatmapData {
        let ch = names.len();
        let full: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![1.0; ch], vec![2.0; ch]],
            vec![vec![3.0; ch], vec![4.0; ch]],
        ];
        let data: Vec<Vec<f32>> = full
            .iter()
            .map(|row| row.iter().map(|dim| dim.iter().sum::<f32>()).collect())
            .collect();
        HeatmapData {
            data,
            full,
            feature_names: names,
            episode: 1,
            ig_steps: 20,
            action_labels: vec!["Roll".into(), "Pitch".into()],
            row_steps: vec![10, 11],
        }
    }
}

#[test]
fn concept_trend_averages_per_sample_and_skips_records_without_traces() {
    let mut run = crate::model::RunModel::new(std::path::PathBuf::from("unused"));
    run.records = vec![
        crate::model::MetricsRecord {
            iteration: 1,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![3],
                topk_features: vec![vec![(0, 1.0), (10, 2.0)]],
                ..Default::default()
            }),
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 2,
            ..Default::default()
        },
        crate::model::MetricsRecord {
            iteration: 3,
            decision_trace: Some(crate::model::DecisionTrace {
                sample_steps: vec![0],
                sample_episodes: vec![4],
                topk_features: vec![vec![(0, 0.5)]],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];
    let names = rl_agent::contracts::feature_names_for(19);
    let bound = rl_agent::ontology::Ontology::embedded()
        .unwrap()
        .bind(&names)
        .unwrap();
    let trends = concept_trend(&run, &bound, &names);
    let vehicle = trends
        .iter()
        .find(|t| t.concept == "Vehicle state")
        .unwrap();
    assert_eq!(vehicle.points, vec![[1.0, 3.0], [3.0, 0.5]]);
}

/// A run-level concept reliance trend: a concept name and its mean-magnitude
/// points across trace records.
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptTrend {
    pub concept: String,
    pub points: Vec<[f64; 2]>, // [iteration, mean magnitude over the trace samples]
}

/// Compute per-record mean magnitude for each root-child concept active in
/// the bound ontology, across all records that carry a decision trace.
pub fn concept_trend(
    run: &RunModel,
    bound: &rl_agent::ontology::BoundOntology,
    feature_names: &[String],
) -> Vec<ConceptTrend> {
    let records_with_trace: Vec<(usize, &MetricsRecord)> = run
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.decision_trace.is_some())
        .collect();

    if records_with_trace.is_empty() {
        return Vec::new();
    }

    // First pass: collect all unique root-child labels that appear in any tree.
    let mut all_labels = std::collections::HashSet::new();
    for (_, record) in &records_with_trace {
        let trace = record.decision_trace.as_ref().unwrap();
        for sample_idx in 0..trace.sample_steps.len() {
            if sample_idx < trace.topk_features.len() {
                let tree = ontology_view::sample_tree(
                    bound,
                    feature_names,
                    &trace.topk_features[sample_idx],
                );
                for child in &tree.root.children {
                    all_labels.insert(child.label.clone());
                }
            }
        }
    }

    let mut labels: Vec<String> = all_labels.into_iter().collect();
    labels.sort(); // deterministic order

    let mut trends = Vec::new();

    for label in &labels {
        let mut points = Vec::new();

        for (_, record) in &records_with_trace {
            let trace = record.decision_trace.as_ref().unwrap();

            if trace.sample_steps.is_empty() {
                // skip records with zero samples
                continue;
            }

            // Trace arrays are parallel by contract; use the shorter one so a
            // truncated trace still divides by the samples actually summed.
            let num_samples = trace.sample_steps.len().min(trace.topk_features.len());
            if num_samples == 0 {
                continue;
            }
            let mut magnitude_sum = 0.0f32;

            for sample in trace.topk_features.iter().take(num_samples) {
                let tree = ontology_view::sample_tree(bound, feature_names, sample);

                if let Some(child) = tree.root.children.iter().find(|c| c.label == *label) {
                    magnitude_sum += child.magnitude;
                }
            }

            let mean_magnitude = magnitude_sum / num_samples as f32;
            points.push([record.iteration as f64, mean_magnitude as f64]);
        }

        trends.push(ConceptTrend {
            concept: label.clone(),
            points,
        });
    }

    trends
}

// ── snapshot construction (worker → UI) ─────────────────────────────────

use crate::state::{
    ConformanceRuleSnapshot, EpisodeOverviewSnapshot, ExplainSnapshot, HeatmapSnapshot,
    NotableSnapshot, TreeNodeSnapshot,
};

impl ExplainTab {
    /// Build the render snapshot for the Explain tab.
    ///
    /// Runs on the worker thread, so the file reads it performs (`list_episodes`,
    /// `load_episode`, `load_obs_episode`) never reach the UI.
    pub fn snapshot(&mut self, run: Option<&RunModel>) -> ExplainSnapshot {
        self.sync(run);
        let mut snap = ExplainSnapshot {
            active_run: run.map(|r| r.run_id()),
            checkpoint_dir: self.checkpoint_dir.clone(),
            ontology_path: self.ontology_path.clone(),
            ontology_error: self.ontology_error.clone(),
            ontology_bound: self
                .bound_ontology
                .as_ref()
                .map(|b| format!("{} · {} channels", b.version(), b.channel_count())),
            selected_iteration: self.selected_iteration,
            selected_episode: self.selected_episode,
            action_dim: self.action_dim,
            ig_steps: self.ig_steps,
            status: self.status.clone(),
            heatmap_error: self.heatmap_error.clone(),
            computing_heatmap: self.computing_heatmap,
            selected_cell: self.selected_cell,
            collapsed: self.tree_collapsed.iter().cloned().collect(),
            counterfactual_error: self.counterfactual_error.clone(),
            counterfactual_base: self.counterfactual_base.clone(),
            counterfactual_before: self.counterfactual_before.clone(),
            counterfactual_after: self.counterfactual_result.clone(),
            counterfactual_patches: self
                .counterfactual_patches
                .iter()
                .map(|(i, v)| (*i, *v))
                .collect(),
            ..Default::default()
        };

        let Some(run) = run else {
            snap.blocked_reason = Some("no run selected".to_string());
            return snap;
        };

        snap.trace_records = run
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.decision_trace.is_some())
            .map(|(i, r)| (i, r.iteration))
            .collect();
        snap.feature_names = feature_names_for_run(run, &self.checkpoint_dir);
        snap.counterfactual_names = self.counterfactual_names();
        snap.episodes = episodes_of(run)
            .unwrap_or_default()
            .iter()
            .map(|m| crate::state::FlightEpisodeSnapshot {
                episode: m.episode,
                steps: m.steps,
                reward_sum: m.reward_sum,
                reason: if m.termination.is_empty() {
                    if m.terminated {
                        "crash".into()
                    } else if m.truncated {
                        "truncated".into()
                    } else {
                        String::new()
                    }
                } else {
                    m.termination.clone()
                },
            })
            .collect();
        snap.blocked_reason = self.blocked_reason(Some(run));

        if let Some(h) = &self.heatmap_data {
            let max = h
                .data
                .iter()
                .flatten()
                .fold(0.0f32, |a, &b| a.max(b.abs()))
                .max(1e-6);
            snap.heatmap = Some(HeatmapSnapshot {
                episode: h.episode,
                ig_steps: h.ig_steps,
                row_steps: h.row_steps.clone(),
                action_labels: h.action_labels.clone(),
                cells: h
                    .data
                    .iter()
                    .map(|row| row.iter().map(|&v| (v / max).clamp(-1.0, 1.0)).collect())
                    .collect(),
                full: h.full.clone(),
            });
        }

        let episode = self.selected_episode;
        if let Some(episode) = episode {
            // Episode overview + violation counts joined to the replay frames.
            self.ensure_card_frames(run, episode);
            let frames = self
                .card_frames
                .as_ref()
                .map(|(_, f)| f.as_slice())
                .unwrap_or(&[]);
            if !frames.is_empty() {
                let overview = episode::episode_overview(frames);
                snap.overview = Some(EpisodeOverviewSnapshot {
                    steps: overview.steps,
                    duration_s: overview.duration_s as f32,
                    outcome: overview.outcome.label().to_string(),
                    phases: overview.phase_counts,
                });
                let violations = episode_violations(run, episode, frames);
                let mut counts: std::collections::BTreeMap<String, usize> =
                    std::collections::BTreeMap::new();
                for (_, rule) in violations {
                    *counts.entry(rule).or_insert(0) += 1;
                }
                snap.violation_counts = counts.into_iter().collect();
            }

            // Notable decisions + timeline markers.
            let entries = notable_decisions(
                run,
                self.selected_iteration,
                episode,
                frames,
                self.heatmap_data.as_ref(),
                self.action_dim,
                self.bound_ontology.as_ref(),
                NOTABLE_TOP_N,
            );
            let markers = charts::timeline_markers(&entries, self.heatmap_data.as_ref());
            snap.notable = markers
                .iter()
                .map(|m| NotableSnapshot {
                    step: m.step,
                    lane: m.lane,
                    label: m.label.clone(),
                    placeable: m.placeable,
                    row: m.row,
                })
                .collect();
        }

        // Trace top-k for the focused sample of the selected record.
        if let Some(record) = self.selected_iteration.and_then(|i| run.records.get(i)) {
            if let Some(trace) = &record.decision_trace {
                let names = snap.feature_names.clone();
                if let Some(sample_idx) = self.focused_sample_index(trace) {
                    snap.trace_step = trace.sample_steps.get(sample_idx).map(|s| *s as u32);
                    if let Some(rows) = trace.topk_features.get(sample_idx) {
                        let bound = self.bound_ontology.as_ref();
                        snap.concept_lines = bound
                            .map(|b| {
                                ontology_view::ranked_concept_lines(
                                    &ontology_view::sample_tree(b, &names, rows),
                                    3,
                                )
                            })
                            .unwrap_or_default();
                        let mut ranked: Vec<(String, f64)> = rows
                            .iter()
                            .map(|(idx, v)| {
                                let name = names
                                    .get(*idx)
                                    .cloned()
                                    .unwrap_or_else(|| format!("f{idx}"));
                                (name, *v)
                            })
                            .collect();
                        ranked.sort_by(|a, b| {
                            b.1.abs()
                                .partial_cmp(&a.1.abs())
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                        snap.trace_topk = ranked;
                    }
                    snap.policy_stats = card_policy_stats(
                        Some(trace),
                        episode.unwrap_or_default(),
                        snap.trace_step.unwrap_or_default(),
                        self.action_dim,
                    );
                }
            }
        }

        // Episode-level concept roll-up for the selected action dimension,
        // plus the decision tree for the focused cell.
        if let Some(bound) = &self.bound_ontology {
            let names = snap.feature_names.clone();
            // Building an ontology tree per traced sample over the whole run
            // is the most expensive derivation in the tab; it only changes
            // when the run, the ontology or the record count does, so it is
            // memoized and the snapshot clones the result.
            let cache_key = (
                run.dir.clone(),
                self.ontology_path.clone(),
                run.records.len(),
            );
            if self.concept_cache.as_ref().map(|c| &c.key) != Some(&cache_key) {
                let trends = concept_trend(run, bound, &names)
                    .into_iter()
                    .map(|t| (t.concept, t.points))
                    .collect();
                self.concept_cache = Some(ConceptTrendCache {
                    key: cache_key,
                    trends,
                });
            }
            snap.concept_trends = self
                .concept_cache
                .as_ref()
                .map(|c| c.trends.clone())
                .unwrap_or_default();
            if let (Some((row, dim)), Some(h)) = (self.selected_cell, &self.heatmap_data) {
                if let Some(tree) = ontology_view::card_tree(h, row, dim, bound) {
                    let bars = charts::concept_bars(&tree, 40);
                    snap.channel_bars = bars.iter().map(|b| (b.label.clone(), b.net)).collect();
                    let scene = tree_view::layout_tree(
                        &tree.root,
                        &self.tree_collapsed,
                        &tree_view::TreeConstraints::default(),
                    );
                    snap.tree_size = (scene.size.x, scene.size.y);
                    snap.tree_hidden = scene.hidden;
                    snap.tree_nodes = scene
                        .nodes
                        .iter()
                        .map(|n| TreeNodeSnapshot {
                            id: n.id.clone(),
                            label: n.label.clone(),
                            full_label: n.full_label.clone(),
                            net: n.net,
                            magnitude: n.magnitude,
                            coverage: n.coverage.clone(),
                            depth: n.depth,
                            x: n.pos.x,
                            y: n.pos.y,
                            w: n.size.x,
                            h: n.size.y,
                            is_channel: n.is_channel,
                        })
                        .collect();
                    snap.tree_edges = scene
                        .edges
                        .iter()
                        .map(|e| (e.from.clone(), e.to.clone(), e.width))
                        .collect();
                }
            }
        } else if let (Some((row, dim)), Some(h)) = (self.selected_cell, &self.heatmap_data) {
            // No ontology: fall back to the per-channel attributions of the cell.
            let names = snap.feature_names.clone();
            if let Some(vec) = h.full.get(row).and_then(|r| r.get(dim)) {
                let mut bars: Vec<(String, f32)> = vec
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (names.get(i).cloned().unwrap_or_else(|| format!("f{i}")), v))
                    .collect();
                bars.sort_by(|a, b| {
                    b.1.abs()
                        .partial_cmp(&a.1.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                snap.channel_bars = bars.into_iter().take(12).collect();
            }
        }

        // Conformance rule catalog with violation counts over the run.
        let mut catalog: std::collections::BTreeMap<String, ConformanceRuleSnapshot> =
            std::collections::BTreeMap::new();
        for record in &run.records {
            let Some(c) = &record.conformance else {
                continue;
            };
            for rule in &c.rules {
                let entry =
                    catalog
                        .entry(rule.id.clone())
                        .or_insert_with(|| ConformanceRuleSnapshot {
                            id: rule.id.clone(),
                            severity: rule.severity.clone(),
                            description: rule.description.clone(),
                            violations: 0,
                        });
                if let Some((_, count)) =
                    c.violations_per_rule.iter().find(|(id, _)| id == &rule.id)
                {
                    entry.violations += count;
                }
            }
        }
        snap.conformance_rules = catalog.into_values().collect();
        snap
    }
}
