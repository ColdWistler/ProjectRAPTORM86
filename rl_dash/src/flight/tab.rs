//! The "3D Flight" detail tab.
//!
//! Owns the run/source selectors and the polling that feeds [`ViewState`].
//! Two sources:
//!
//! * **Live** — the run's `frames.bin` ring, seeded with recent flight and
//!   then followed from the writer's cursor. This is the view you leave open
//!   while training.
//! * **Episode** — a finished `episodes/ep_NNNNNN.f32`, picked from
//!   `episodes.jsonl`, for replaying a specific attempt.
//!
//! Polling is gated on wall-clock time, not frame count: egui repaints for
//! cursor movement and animations far more often than new frames arrive.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::flight::reader::{
    list_episodes, EpisodeCache, EpisodeMeta, LiveRing, EPISODES_FILE, FRAMES_FILE, MANIFEST_FILE,
};
use crate::flight::view::{FlightMeta, ViewState};
use crate::flight::wire::{split_by_episode, Sample, FRAME_BYTES, RING_SLOTS};

/// Matches the dashboard's own poll cadence (`POLL_MS` in `main.rs`): the
/// writer flushes every 256 frames (~8 s at 30 Hz), so polling faster than
/// this would only re-read the same cursor.
const POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Cap on live history held in memory. At 30 Hz this is ~13 minutes of
/// flight; the ring itself holds two hours, but a path this long is already
/// unreadable and every point costs a projection per repaint.
const MAX_TRAIL: usize = 24_000;

/// How many recent episodes the picker lists. A long run can finish tens of
/// thousands; the useful ones are at the end.
const MAX_EPISODE_ROWS: usize = 250;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlightSource {
    Live,
    Episode,
}

/// Run/source selection plus the data currently on screen.
pub struct FlightTab {
    /// Run id chosen in the selector; `None` until the first run appears.
    selected_run: Option<String>,
    source: FlightSource,
    selected_episode: Option<u32>,

    /// Open ring reader once the run's manifest validates.
    live: Option<LiveRing>,
    live_samples: Vec<Sample>,
    /// Why the live stream could not be opened (schema mismatch, missing
    /// file). `None` while the stream is healthy or still starting.
    attach_error: Option<String>,
    /// Status line under the HUD (frame counts, skipped frames).
    note: String,

    episodes: Vec<EpisodeMeta>,
    /// Byte length of `episodes.jsonl` at the last parse, so a 5 Hz poll does
    /// not re-read a file with tens of thousands of rows.
    episodes_len: u64,
    cache: EpisodeCache,

    view: ViewState,
    last_poll: Instant,
}

impl Default for FlightTab {
    fn default() -> Self {
        Self::new()
    }
}

impl FlightTab {
    pub fn new() -> Self {
        Self {
            selected_run: None,
            source: FlightSource::Live,
            selected_episode: None,
            live: None,
            live_samples: Vec::new(),
            attach_error: None,
            note: String::new(),
            episodes: Vec::new(),
            episodes_len: 0,
            cache: EpisodeCache::default(),
            view: ViewState::default(),
            last_poll: Instant::now(),
        }
    }

    /// Draw the tab. `runs` is `(id, directory, is_active)`, oldest first.
    pub fn ui(&mut self, ui: &mut egui::Ui, runs: &[(String, PathBuf, bool)]) {
        if runs.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label("No runs with telemetry yet. Start a run with --stream on.");
            });
            return;
        }

        self.ensure_selection(runs);
        self.controls(ui, runs);

        let Some(dir) = self.current_dir(runs) else {
            return;
        };
        if self.last_poll.elapsed() >= POLL_INTERVAL {
            self.refresh(&dir);
            self.last_poll = Instant::now();
        }

        let run_label = self.selected_run.clone().unwrap_or_default();
        let source_label = match (self.source, self.selected_episode) {
            (FlightSource::Live, _) => "live ring".to_string(),
            (FlightSource::Episode, Some(ep)) => format!("episode {ep:06}"),
            (FlightSource::Episode, None) => "episode".to_string(),
        };
        let live_note = self.note.clone();

        // Borrow the data source and the view state as disjoint fields so the
        // path slices can be drawn without copying the samples.
        let Self {
            cache,
            view,
            source,
            selected_episode,
            live_samples,
            attach_error,
            ..
        } = self;

        let (samples, error, note): (&[Sample], Option<String>, String) = match source {
            FlightSource::Live => (&live_samples[..], attach_error.clone(), live_note),
            FlightSource::Episode => match selected_episode {
                Some(ep) => match cache.load(&dir, *ep) {
                    Ok(samples) => (samples, None, format!("{} frames", samples.len())),
                    Err(e) => (&[][..], Some(e), String::new()),
                },
                None => (
                    &[][..],
                    None,
                    if self.episodes.is_empty() {
                        "no finished episodes yet".to_string()
                    } else {
                        "pick an episode".to_string()
                    },
                ),
            },
        };

        let paths = split_by_episode(samples);
        let latest = samples.last();
        let meta = FlightMeta {
            run: run_label,
            source: source_label,
            note,
            error,
        };
        view.draw(ui, &paths, latest, &meta);
    }

    // ── selection and polling ───────────────────────────────────────

    /// Keep `selected_run` pointing at something that still exists, preferring
    /// the newest active run on first paint.
    fn ensure_selection(&mut self, runs: &[(String, PathBuf, bool)]) {
        let present = self
            .selected_run
            .as_ref()
            .is_some_and(|id| runs.iter().any(|(run_id, _, _)| run_id == id));
        if present {
            return;
        }
        let pick = runs
            .iter()
            .rev()
            .find(|(_, _, active)| *active)
            .or_else(|| runs.last());
        if let Some((id, dir, _)) = pick {
            self.selected_run = Some(id.clone());
            self.attach(dir);
        }
    }

    fn current_dir(&self, runs: &[(String, PathBuf, bool)]) -> Option<PathBuf> {
        let id = self.selected_run.as_ref()?;
        runs.iter()
            .find(|(run_id, _, _)| run_id == id)
            .map(|(_, dir, _)| dir.clone())
    }

    /// Reset every cursor and reopen the stream for a newly selected run.
    fn attach(&mut self, dir: &Path) {
        self.live = None;
        self.live_samples.clear();
        self.cache = EpisodeCache::default();
        self.attach_error = None;
        self.note.clear();
        self.episodes.clear();
        self.episodes_len = 0;
        self.selected_episode = None;
        self.view.auto_fit = true;
        self.refresh(dir);
        self.last_poll = Instant::now();
    }

    /// Re-read the episode list and pull any frames the writer appended.
    fn refresh(&mut self, dir: &Path) {
        // Only re-parse the episode list when the writer appended to it. A
        // finished run's list is static, and a long run's can be large.
        let len = std::fs::metadata(dir.join(EPISODES_FILE))
            .map(|m| m.len())
            .unwrap_or(0);
        if len != self.episodes_len {
            self.episodes = list_episodes(dir);
            self.episodes_len = len;
            let selected_present = self
                .selected_episode
                .is_some_and(|ep| self.episodes.iter().any(|m| m.episode == ep));
            if !selected_present {
                self.selected_episode = self.episodes.last().map(|e| e.episode);
            }
        }

        if self.live.is_none() {
            match LiveRing::open(dir) {
                Ok(ring) => {
                    self.live = Some(ring);
                    self.attach_error = None;
                }
                Err(e) => {
                    // A run that just launched has no stream.json yet. That is
                    // normal; a manifest that exists but does not validate is
                    // the real error worth shouting about.
                    if dir.join(MANIFEST_FILE).exists() || dir.join(FRAMES_FILE).exists() {
                        self.attach_error = Some(e);
                    } else {
                        self.note = "waiting for the stream to start…".to_string();
                    }
                    return;
                }
            }
        }

        let Some(ring) = self.live.as_mut() else {
            return;
        };
        match ring.poll() {
            Ok(batch) => {
                if !batch.is_empty() {
                    self.live_samples.extend(batch);
                    let excess = self.live_samples.len().saturating_sub(MAX_TRAIL);
                    if excess > 0 {
                        self.live_samples.drain(..excess);
                    }
                }
                let recorded = ring.recorded().unwrap_or(0);
                let dropped = ring.dropped();
                self.note = if dropped > 0 {
                    format!("{recorded} frames • {dropped} skipped (viewer fell behind)")
                } else {
                    format!(
                        "{recorded} frames • ring {} MiB",
                        RING_SLOTS * FRAME_BYTES / (1024 * 1024)
                    )
                };
            }
            Err(e) => self.attach_error = Some(e),
        }
    }

    // ── controls ────────────────────────────────────────────────────

    fn controls(&mut self, ui: &mut egui::Ui, runs: &[(String, PathBuf, bool)]) {
        let mut pick_run: Option<String> = None;
        let mut pick_episode: Option<u32> = None;

        ui.horizontal_wrapped(|ui| {
            ui.label("Run");
            let selected = self.selected_run.clone().unwrap_or_else(|| "—".to_string());
            egui::ComboBox::from_id_salt("flight_run")
                .selected_text(selected)
                .width(280.0)
                .show_ui(ui, |ui| {
                    for (id, _, active) in runs.iter().rev() {
                        let label = if *active {
                            format!("{id}  • live")
                        } else {
                            id.clone()
                        };
                        if ui
                            .selectable_label(self.selected_run.as_deref() == Some(id), label)
                            .clicked()
                        {
                            pick_run = Some(id.clone());
                        }
                    }
                });

            ui.separator();
            ui.label("Source");
            let mut changed = false;
            changed |= ui
                .selectable_value(&mut self.source, FlightSource::Live, "Live")
                .changed();
            changed |= ui
                .selectable_value(&mut self.source, FlightSource::Episode, "Episode")
                .changed();
            if changed {
                self.view.auto_fit = true;
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Fit")
                .on_hover_text("Frame the whole path (turns off follow)")
                .clicked()
            {
                self.view.auto_fit = true;
                self.view.follow = false;
            }
            ui.checkbox(&mut self.view.follow, "Follow")
                .on_hover_text("Keep the camera on the newest frame");
            ui.checkbox(&mut self.view.show_grid, "Grid");
            ui.label(
                egui::RichText::new("drag = orbit • scroll = zoom • double-click = fit")
                    .small()
                    .weak(),
            );
        });

        if self.source == FlightSource::Episode {
            ui.horizontal_wrapped(|ui| {
                ui.label("Episode");
                let selected = self
                    .selected_episode
                    .map(|e| format!("#{e:06}"))
                    .unwrap_or_else(|| "—".to_string());
                egui::ComboBox::from_id_salt("flight_episode")
                    .selected_text(selected)
                    .width(320.0)
                    .show_ui(ui, |ui| {
                        if self.episodes.is_empty() {
                            ui.label("no finished episodes yet");
                        }
                        for meta in self.episodes.iter().rev().take(MAX_EPISODE_ROWS) {
                            let reason = if meta.termination.is_empty() {
                                if meta.terminated {
                                    "crash"
                                } else if meta.truncated {
                                    "truncated"
                                } else {
                                    ""
                                }
                            } else {
                                meta.termination.as_str()
                            };
                            let label = format!(
                                "#{:06}  {:>4} steps  r={:+.1}  {reason}",
                                meta.episode, meta.steps, meta.reward_sum,
                            );
                            if ui
                                .selectable_label(
                                    self.selected_episode == Some(meta.episode),
                                    label,
                                )
                                .clicked()
                            {
                                pick_episode = Some(meta.episode);
                            }
                        }
                    });
            });
        }

        if let Some(id) = pick_run {
            if self.selected_run.as_deref() != Some(id.as_str()) {
                if let Some((_, dir, _)) = runs.iter().find(|(run_id, _, _)| *run_id == id) {
                    self.selected_run = Some(id);
                    self.attach(dir);
                }
            }
        }
        if let Some(episode) = pick_episode {
            if self.selected_episode != Some(episode) {
                self.selected_episode = Some(episode);
                self.view.auto_fit = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::{encode_sample, FIELD_OFFSETS, FRAME_BYTES, RING_SLOTS};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("rl_dash_tab_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_manifest(dir: &Path, schema: &str) {
        let json = serde_json::json!({
            "schema": schema,
            "frame_bytes": FRAME_BYTES,
            "ring_slots": RING_SLOTS,
            "field_offsets": FIELD_OFFSETS.to_vec(),
        });
        std::fs::write(dir.join(MANIFEST_FILE), json.to_string()).unwrap();
    }

    fn setup_v2_run(tag: &str) -> PathBuf {
        let dir = tmp_dir(tag);
        write_manifest(&dir, crate::flight::wire::EXPECTED_SCHEMA);

        let file = std::fs::File::create(dir.join(FRAMES_FILE)).unwrap();
        file.set_len((RING_SLOTS * FRAME_BYTES) as u64).unwrap();

        let frames: Vec<Sample> = (0..12).map(|i| Sample::test_frame(3, i)).collect();
        let mut ring = std::fs::OpenOptions::new()
            .write(true)
            .open(dir.join(FRAMES_FILE))
            .unwrap();
        ring.seek(SeekFrom::Start(0)).unwrap();
        for frame in &frames {
            ring.write_all(&encode_sample(frame)).unwrap();
        }
        std::fs::write(
            dir.join("stream_head.bin"),
            (frames.len() as u64).to_le_bytes(),
        )
        .unwrap();

        let row = serde_json::json!({
            "episode": 3,
            "iteration": 1,
            "steps": 12,
            "duration_s": 0.6,
            "reward_sum": 4.5,
            "terminated": false,
            "truncated": true,
            "termination": "step_budget",
        });
        std::fs::write(dir.join("episodes.jsonl"), row.to_string()).unwrap();

        std::fs::create_dir_all(dir.join("episodes")).unwrap();
        let mut episode =
            std::fs::File::create(dir.join("episodes").join("ep_000003.f32")).unwrap();
        for frame in &frames {
            episode.write_all(&encode_sample(frame)).unwrap();
        }
        dir
    }

    #[test]
    fn attaches_to_a_v2_run_with_live_and_episode_data() {
        let dir = setup_v2_run("v2");
        let mut tab = FlightTab::new();
        tab.attach(&dir);

        assert!(!tab.live_samples.is_empty(), "live ring produced no frames");
        assert!(!tab.episodes.is_empty(), "episodes.jsonl was not listed");
        assert_eq!(tab.selected_episode, Some(3));
        assert!(tab.attach_error.is_none(), "{:?}", tab.attach_error);

        let samples = tab.cache.load(&dir, 3).unwrap();
        assert_eq!(samples.len(), 12);
        assert_eq!(samples[0].episode, 3);
    }

    #[test]
    fn a_v1_run_is_rejected_with_a_schema_error() {
        let dir = tmp_dir("v1");
        write_manifest(&dir, "rl_agent.stream.v1");
        let file = std::fs::File::create(dir.join(FRAMES_FILE)).unwrap();
        file.set_len((RING_SLOTS * FRAME_BYTES) as u64).unwrap();

        let mut tab = FlightTab::new();
        tab.attach(&dir);
        let err = tab.attach_error.expect("v1 run must be reported");
        assert!(err.contains("rl_agent.stream.v1"), "{err}");
        assert!(err.contains("rl_agent.stream.v2"), "{err}");
    }

    #[test]
    fn selecting_a_run_attaches_to_it() {
        let a = setup_v2_run("select_a");
        let b = setup_v2_run("select_b");
        let runs = vec![
            ("a".to_string(), a.clone(), false),
            ("b".to_string(), b.clone(), true),
        ];

        let mut tab = FlightTab::new();
        tab.ensure_selection(&runs);
        assert_eq!(tab.selected_run.as_deref(), Some("b"));
        assert_eq!(tab.live_samples.len(), 12);
    }

    #[test]
    fn a_run_that_has_not_started_streaming_yet_is_not_an_error() {
        let dir = tmp_dir("starting");
        let mut tab = FlightTab::new();
        tab.attach(&dir);
        assert!(tab.attach_error.is_none(), "{:?}", tab.attach_error);
        assert!(tab.note.contains("waiting"), "{}", tab.note);
    }

    fn count_segments(out: &egui::FullOutput) -> usize {
        out.shapes
            .iter()
            .filter(|c| matches!(c.shape, egui::Shape::LineSegment { .. }))
            .count()
    }

    #[test]
    fn draws_live_and_episode_paths_without_a_window() {
        let dir = setup_v2_run("draw");
        let runs = vec![("run".to_string(), dir, true)];
        let mut tab = FlightTab::new();

        let live = egui::Context::default().run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| tab.ui(ui, &runs));
        });
        assert!(
            count_segments(&live) > 0,
            "live flight view drew no path segments"
        );

        tab.source = FlightSource::Episode;
        tab.selected_episode = Some(3);
        let replay = egui::Context::default().run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| tab.ui(ui, &runs));
        });
        assert!(
            count_segments(&replay) > 0,
            "episode replay drew no path segments"
        );
    }
}
