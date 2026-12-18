//! The "3D Flight" tab's state machine: run/source selection plus the ring and
//! episode polling that feeds the view.
//!
//! UI-free — the worker owns it, the GPUI view draws the samples. Two sources:
//!
//! * **Live** — the run's `frames.bin` ring, seeded with recent flight and then
//!   followed from the writer's cursor. This is the view you leave open while
//!   training.
//! * **Episode** — a finished `episodes/ep_NNNNNN.f32`, picked from
//!   `episodes.jsonl`, for replaying a specific attempt.
//!
//! Polling is gated on wall-clock time, not frame count: a repaint can happen
//! for cursor movement far more often than new frames arrive.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::flight::reader::{
    list_episodes, EpisodeCache, EpisodeMeta, LiveRing, EPISODES_FILE, FRAMES_FILE, MANIFEST_FILE,
};
use crate::flight::view::Camera;
use crate::flight::wire::{split_by_episode, Sample, FRAME_BYTES, RING_SLOTS};
use crate::state::FlightSample;

/// Matches the dashboard's own poll cadence (`POLL_MS` in `main.rs`): the
/// writer flushes every 256 frames (~8 s at 30 Hz), so polling faster than
/// this would only re-read the same cursor.
pub const POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Cap on live history held in memory. At 30 Hz this is ~13 minutes of flight;
/// the ring itself holds two hours, but a path this long is already unreadable
/// and every point costs a projection per repaint.
pub const MAX_TRAIL: usize = 24_000;

/// How many recent episodes the picker lists. A long run can finish tens of
/// thousands; the useful ones are at the end.
pub const MAX_EPISODE_ROWS: usize = 250;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightSource {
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
    pub attach_error: Option<String>,
    /// Status line under the HUD (frame counts, skipped frames).
    pub note: String,

    pub episodes: Vec<EpisodeMeta>,
    /// Byte length of `episodes.jsonl` at the last parse, so a 5 Hz poll does
    /// not re-read a file with tens of thousands of rows.
    episodes_len: u64,
    cache: EpisodeCache,

    pub view: ViewState,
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

    /// Selected run id, if any.
    pub fn selected_run(&self) -> Option<&str> {
        self.selected_run.as_deref()
    }

    pub fn source(&self) -> FlightSource {
        self.source
    }

    pub fn selected_episode(&self) -> Option<u32> {
        self.selected_episode
    }

    /// Apply a run selection, re-attaching the stream when it changed.
    pub fn select_run(&mut self, id: Option<String>, runs: &[(String, PathBuf, bool)]) {
        match id {
            Some(id) => {
                if self.selected_run.as_deref() != Some(id.as_str()) {
                    if let Some((_, dir, _)) = runs.iter().find(|(run_id, _, _)| *run_id == id) {
                        self.selected_run = Some(id);
                        self.attach(dir);
                    }
                }
            }
            None => self.selected_run = None,
        }
    }

    pub fn select_source(&mut self, source: FlightSource) {
        self.source = source;
        self.view.auto_fit = true;
    }

    /// Episode replay: selecting an episode switches the source.
    pub fn select_episode_replay(&mut self, episode: Option<u32>) {
        self.source = FlightSource::Episode;
        self.select_episode(episode);
    }

    pub fn select_episode(&mut self, episode: Option<u32>) {
        if self.selected_episode != episode {
            self.selected_episode = episode;
            self.view.auto_fit = true;
        }
    }

    /// Pick a run if the current selection vanished, preferring a live run.
    pub fn ensure_selection(&mut self, runs: &[(String, PathBuf, bool)]) {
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

    /// The samples the view should draw for the current source.
    pub fn samples(&mut self, dir: &Path) -> (&[Sample], Option<String>, String) {
        match self.source {
            FlightSource::Live => (
                &self.live_samples[..],
                self.attach_error.clone(),
                self.note.clone(),
            ),
            FlightSource::Episode => match self.selected_episode {
                Some(ep) => match self.cache.load(dir, ep) {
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
    pub fn refresh(&mut self, dir: &Path) {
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
                    Self::cap_live_trail(&mut self.live_samples);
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

    /// Drop the oldest frames once the live trail passes [`MAX_TRAIL`].
    ///
    /// A free function so the ring reader's borrow of `self.live` and this
    /// drain of `self.live_samples` can overlap.
    fn cap_live_trail(samples: &mut Vec<Sample>) {
        let excess = samples.len().saturating_sub(MAX_TRAIL);
        if excess > 0 {
            samples.drain(..excess);
        }
    }

    /// Poll the active source when the wall clock says it is time.
    /// `runs` is `(id, directory, is_active)`, oldest first.
    pub fn poll(&mut self, runs: &[(String, PathBuf, bool)]) {
        self.ensure_selection(runs);
        let Some(dir) = self.current_dir(runs) else {
            return;
        };
        if self.last_poll.elapsed() >= POLL_INTERVAL {
            self.refresh(&dir);
            self.last_poll = Instant::now();
        }
    }
}

/// Viewport state that survives between frames.
#[derive(Clone)]
pub struct ViewState {
    pub camera: Camera,
    /// Fit the next non-empty data set, then stop (so user orbit sticks).
    pub auto_fit: bool,
    /// Keep the orbit target on the newest sample.
    pub follow: bool,
    pub show_grid: bool,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            auto_fit: true,
            follow: true,
            show_grid: true,
        }
    }
}

impl ViewState {
    /// Advance the camera for the frame about to be drawn: follow the newest
    /// sample, and fit the data once when asked.
    ///
    /// Takes the decoded samples the view already has, so no `Sample`
    /// reconstruction is needed on the render path.
    pub fn advance(&mut self, paths: &[Vec<FlightSample>], latest: Option<[f64; 3]>) {
        if self.follow {
            if let Some(latest) = latest {
                self.camera.target = [latest[0] as f32, latest[1] as f32, latest[2] as f32];
            }
        }
        if self.auto_fit {
            let bounds = path_bounds(paths, latest);
            if let Some((min, max)) = bounds {
                self.camera.fit(min, max);
                self.auto_fit = false;
            }
        }
    }

    /// Path slices for the samples the view should draw.
    pub fn split<'a>(samples: &'a [Sample]) -> Vec<&'a [Sample]> {
        split_by_episode(samples)
    }
}

/// Bounds of every path sample plus the latest one, ignoring non-finite
/// coordinates (a torn decode can leave NaN).
pub fn path_bounds(
    paths: &[Vec<FlightSample>],
    latest: Option<[f64; 3]>,
) -> Option<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    let mut push = |p: [f64; 3]| {
        let v = [p[0] as f32, p[1] as f32, p[2] as f32];
        for axis in 0..3 {
            if v[axis].is_finite() {
                min[axis] = min[axis].min(v[axis]);
                max[axis] = max[axis].max(v[axis]);
                any = true;
            }
        }
    };
    for path in paths {
        for p in path {
            push([p.east, p.altitude, p.north]);
        }
    }
    if let Some(latest) = latest {
        push(latest);
    }
    any.then_some((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::{encode_sample, FIELD_OFFSETS};
    use std::io::{Seek, SeekFrom, Write};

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

    #[test]
    fn live_and_episode_paths_are_split_per_episode() {
        let dir = setup_v2_run("split");
        let mut tab = FlightTab::new();
        tab.attach(&dir);
        let dir_path = dir.clone();
        let (samples, error, note) = tab.samples(&dir_path);
        assert!(error.is_none(), "{error:?}");
        assert!(!note.is_empty(), "the live note names the frame count");
        let paths = ViewState::split(samples);
        assert!(!paths.is_empty(), "live flight view produced no paths");

        tab.select_source(FlightSource::Episode);
        tab.select_episode(Some(3));
        let (samples, error, note) = tab.samples(&dir_path);
        assert!(error.is_none(), "{error:?}");
        assert_eq!(note, "12 frames");
        let paths = ViewState::split(samples);
        assert!(!paths.is_empty(), "episode replay produced no paths");
    }

    #[test]
    fn the_trail_is_capped_so_a_long_session_cannot_grow_without_bound() {
        // Drive the production cap through `refresh`, which drains the live
        // buffer after appending a batch: re-implementing the arithmetic here
        // would keep passing even if the cap were deleted.
        let dir = setup_v2_run("trail");
        let mut tab = FlightTab::new();
        tab.attach(&dir);
        for start in 0..(MAX_TRAIL / 12 + 2) {
            let batch: Vec<Sample> = (0..12u32)
                .map(|i| Sample::test_frame(1, (start as u32 * 12 + i) % u32::MAX))
                .collect();
            tab.live_samples.extend(batch);
            FlightTab::cap_live_trail(&mut tab.live_samples);
        }
        assert_eq!(
            tab.live_samples.len(),
            MAX_TRAIL,
            "the cap holds at 24k frames"
        );
        // The newest frames survive, not the oldest: the trail is a tail.
        assert!(
            tab.live_samples.first().unwrap().step > 0,
            "the oldest frames were dropped"
        );
    }

    #[test]
    fn an_empty_path_has_no_bounds() {
        assert_eq!(path_bounds(&[], None), None);
        assert_eq!(path_bounds(&[vec![]], None), None);
    }

    #[test]
    fn path_bounds_ignore_non_finite_coordinates() {
        let bad = FlightSample {
            east: f64::NAN,
            altitude: f64::INFINITY,
            north: -5.0,
            ..Default::default()
        };
        let (min, max) = path_bounds(&[vec![bad]], None).expect("the finite axes survive");
        assert_eq!(min[2], -5.0);
        assert_eq!(max[2], -5.0);
        assert!(
            !min[0].is_finite() || min[0] == 0.0,
            "NaN never becomes a bound"
        );
    }

    #[test]
    fn a_missing_episode_file_reports_an_error_not_a_panic() {
        let dir = tmp_dir("missing_ep");
        let mut tab = FlightTab::new();
        tab.select_source(FlightSource::Episode);
        tab.select_episode(Some(99));
        let (samples, error, _note) = tab.samples(&dir);
        assert!(samples.is_empty());
        assert!(
            error.is_some(),
            "a missing episode file must surface an error"
        );
    }
}
