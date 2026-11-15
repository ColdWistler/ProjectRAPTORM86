//! Readers for a run's live ring and finished episode files.

use crate::flight::wire::{decode, validate_manifest, Manifest, Sample, FRAME_BYTES, RING_SLOTS};
use serde::Deserialize;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Name of the live ring inside a run directory. Mirrors `rl_agent::stream`.
pub const FRAMES_FILE: &str = "frames.bin";
/// Name of the write-cursor sidecar.
pub const HEAD_FILE: &str = "stream_head.bin";
/// Name of the layout manifest.
pub const MANIFEST_FILE: &str = "stream.json";
/// Subdirectory holding finished episode replay files.
pub const EPISODES_DIR: &str = "episodes";
/// One JSON object per finished episode.
pub const EPISODES_FILE: &str = "episodes.jsonl";

/// Frames replayed when attaching to a run that is already flying.
///
/// Two thousand frames is ~66 s of flight at the trainer's 30 Hz: enough to
/// see the current pattern without replaying an hour of history.
pub const SEED_FRAMES: u64 = 2_048;

/// Ceiling on frames decoded in one poll.
///
/// A viewer that fell behind would otherwise stall the render thread trying
/// to catch up on the whole ring. Anything older is skipped and counted.
pub const MAX_CATCHUP: u64 = 4_096;

/// Read the writer's published frame cursor.
pub fn read_head(path: &Path) -> Option<u64> {
    let bytes = std::fs::read(path).ok()?;
    let arr: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

/// A live view of a run's frame ring.
///
/// Opening validates the manifest and starts at the current cursor minus
/// [`SEED_FRAMES`], so the first [`poll`](Self::poll) returns recent flight
/// rather than an empty screen. Each later poll returns only the frames the
/// writer appended since the previous one.
#[derive(Debug)]
pub struct LiveRing {
    file: File,
    head_path: PathBuf,
    /// Next absolute frame index this reader will consume.
    head: u64,
    dropped: u64,
}

impl LiveRing {
    /// Open a run directory, replaying up to [`SEED_FRAMES`] of recent flight.
    pub fn open(run_dir: &Path) -> Result<Self, String> {
        Self::open_with_history(run_dir, SEED_FRAMES)
    }

    /// Open with an explicit replay window. `0` starts at the live edge.
    pub fn open_with_history(run_dir: &Path, history: u64) -> Result<Self, String> {
        let manifest_path = run_dir.join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
        let manifest: Manifest = serde_json::from_str(&text)
            .map_err(|e| format!("{MANIFEST_FILE} is not valid JSON: {e}"))?;
        validate_manifest(&manifest)?;

        let ring_path = run_dir.join(FRAMES_FILE);
        let file = File::open(&ring_path)
            .map_err(|e| format!("cannot open {}: {e}", ring_path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {e}", ring_path.display()))?
            .len();
        let expected = (RING_SLOTS * FRAME_BYTES) as u64;
        if len < expected {
            return Err(format!(
                "{FRAMES_FILE} is {len} bytes, expected {expected} (run still starting?)"
            ));
        }

        let head_path = run_dir.join(HEAD_FILE);
        let cursor = read_head(&head_path).unwrap_or(0);
        Ok(Self {
            file,
            head_path,
            head: cursor.saturating_sub(history),
            dropped: 0,
        })
    }

    /// Decode every frame the writer appended since the previous poll.
    ///
    /// Returns frames oldest-first. A cursor that moved backwards means the
    /// writer restarted (or a different run took the directory); the reader
    /// resets to the new cursor instead of replaying stale slots.
    pub fn poll(&mut self) -> Result<Vec<Sample>, String> {
        let cursor = read_head(&self.head_path).unwrap_or(self.head);
        if cursor < self.head {
            self.head = cursor;
            return Ok(Vec::new());
        }
        if cursor == self.head {
            return Ok(Vec::new());
        }

        let mut first = self.head;
        if cursor - first > MAX_CATCHUP {
            first = cursor - MAX_CATCHUP;
            self.dropped += first - self.head;
        }

        let count = (cursor - first) as usize;
        let mut samples = Vec::with_capacity(count);
        let mut buf = [0u8; FRAME_BYTES];
        for index in first..cursor {
            let slot = index % RING_SLOTS as u64;
            self.file
                .seek(SeekFrom::Start(slot * FRAME_BYTES as u64))
                .map_err(|e| format!("cannot seek {FRAMES_FILE}: {e}"))?;
            self.file
                .read_exact(&mut buf)
                .map_err(|e| format!("cannot read {FRAMES_FILE}: {e}"))?;
            if let Some(sample) = decode(&buf) {
                samples.push(sample);
            }
        }
        self.head = cursor;
        Ok(samples)
    }

    /// Frames the writer has recorded, whether or not this reader has seen
    /// them. `None` before the head sidecar exists.
    pub fn recorded(&self) -> Option<u64> {
        read_head(&self.head_path)
    }

    /// Frames skipped because this reader fell more than [`MAX_CATCHUP`]
    /// behind. Zero on a healthy live view.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// Metadata for one finished episode, from `episodes.jsonl`.
///
/// Only the fields the dashboard displays are decoded; the writer's extra
/// keys (`iteration`, `duration_s`, `env`) are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct EpisodeMeta {
    pub episode: u32,
    pub steps: usize,
    pub reward_sum: f64,
    pub terminated: bool,
    pub truncated: bool,
    #[serde(default)]
    pub termination: String,
}

/// Parse every readable row of `episodes.jsonl`.
///
/// A malformed line is skipped rather than failing the whole list: the writer
/// appends rows while the dashboard polls, so a torn final line is normal.
pub fn list_episodes(run_dir: &Path) -> Vec<EpisodeMeta> {
    let Ok(text) = std::fs::read_to_string(run_dir.join(EPISODES_FILE)) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// Path of an episode's replay file.
pub fn episode_path(run_dir: &Path, episode: u32) -> PathBuf {
    run_dir
        .join(EPISODES_DIR)
        .join(format!("ep_{episode:06}.f32"))
}

/// Decode one episode's frames.
///
/// A trailing partial frame (the writer was mid-write when the file was read)
/// is dropped rather than decoded as garbage.
pub fn load_episode(run_dir: &Path, episode: u32) -> Result<Vec<Sample>, String> {
    let path = episode_path(run_dir, episode);
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut samples = Vec::with_capacity(bytes.len() / FRAME_BYTES);
    let (chunks, _tail) = bytes.as_chunks::<FRAME_BYTES>();
    for chunk in chunks {
        if let Some(sample) = decode(chunk) {
            samples.push(sample);
        }
    }
    Ok(samples)
}

/// One-episode cache so re-rendering a selected replay does not re-read it.
#[derive(Default)]
pub struct EpisodeCache {
    key: Option<(PathBuf, u32)>,
    samples: Vec<Sample>,
}

impl EpisodeCache {
    /// Samples for `episode`, loading only when the selection changes.
    pub fn load(&mut self, run_dir: &Path, episode: u32) -> Result<&[Sample], String> {
        let key = (run_dir.to_path_buf(), episode);
        if self.key.as_ref() != Some(&key) {
            self.samples = load_episode(run_dir, episode)?;
            self.key = Some(key);
        }
        Ok(&self.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::{
        encode_sample, Sample, EXPECTED_SCHEMA, FIELD_OFFSETS, FRAME_BYTES, RING_SLOTS,
    };
    use std::io::{Seek, SeekFrom, Write};
    use std::path::{Path, PathBuf};

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("rl_dash_flight_{tag}_{}", std::process::id()));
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

    fn create_ring(dir: &Path) {
        let f = std::fs::File::create(dir.join(FRAMES_FILE)).unwrap();
        f.set_len((RING_SLOTS * FRAME_BYTES) as u64).unwrap();
    }

    fn write_frames(dir: &Path, start: u64, frames: &[Sample]) {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(dir.join(FRAMES_FILE))
            .unwrap();
        for (k, sample) in frames.iter().enumerate() {
            let index = start + k as u64;
            f.seek(SeekFrom::Start(
                (index % RING_SLOTS as u64) * FRAME_BYTES as u64,
            ))
            .unwrap();
            f.write_all(&encode_sample(sample)).unwrap();
        }
    }

    fn set_head(dir: &Path, head: u64) {
        std::fs::write(dir.join(HEAD_FILE), head.to_le_bytes()).unwrap();
    }

    /// A valid run dir with `frames` at slots `0..n` and the cursor at `n`.
    fn setup(tag: &str, frames: &[Sample]) -> PathBuf {
        let dir = tmp_dir(tag);
        write_manifest(&dir, EXPECTED_SCHEMA);
        create_ring(&dir);
        write_frames(&dir, 0, frames);
        set_head(&dir, frames.len() as u64);
        dir
    }

    fn steps(samples: &[Sample]) -> Vec<u32> {
        samples.iter().map(|s| s.step).collect()
    }

    #[test]
    fn open_reports_a_missing_manifest() {
        let dir = tmp_dir("no_manifest");
        let err = LiveRing::open(&dir).unwrap_err();
        assert!(err.contains(MANIFEST_FILE), "{err}");
    }

    #[test]
    fn open_rejects_a_v1_manifest() {
        let dir = tmp_dir("v1");
        write_manifest(&dir, "rl_agent.stream.v1");
        create_ring(&dir);
        let err = LiveRing::open(&dir).unwrap_err();
        assert!(err.contains("rl_agent.stream.v1"), "{err}");
        assert!(err.contains("rl_agent.stream.v2"), "{err}");
    }

    #[test]
    fn open_reports_a_missing_ring_file() {
        let dir = tmp_dir("no_ring");
        write_manifest(&dir, EXPECTED_SCHEMA);
        let err = LiveRing::open(&dir).unwrap_err();
        assert!(err.contains(FRAMES_FILE), "{err}");
    }

    #[test]
    fn first_poll_seeds_recent_history_oldest_first() {
        let total = SEED_FRAMES as u32 + 5;
        let frames: Vec<Sample> = (0..total).map(|i| Sample::test_frame(0, i)).collect();
        let dir = setup("seed", &frames);

        let mut ring = LiveRing::open(&dir).unwrap();
        let got = ring.poll().unwrap();
        assert_eq!(got.len(), SEED_FRAMES as usize);
        assert_eq!(got.first().unwrap().step, 5);
        assert_eq!(got.last().unwrap().step, total - 1);
        assert_eq!(ring.recorded(), Some(u64::from(total)));
        assert_eq!(ring.dropped(), 0);
    }

    #[test]
    fn polls_only_new_frames() {
        let frames: Vec<Sample> = (0..5).map(|i| Sample::test_frame(0, i)).collect();
        let dir = setup("incremental", &frames);

        let mut ring = LiveRing::open(&dir).unwrap();
        assert_eq!(steps(&ring.poll().unwrap()), vec![0, 1, 2, 3, 4]);

        let more: Vec<Sample> = (5..8).map(|i| Sample::test_frame(0, i)).collect();
        write_frames(&dir, 5, &more);
        set_head(&dir, 8);

        assert_eq!(steps(&ring.poll().unwrap()), vec![5, 6, 7]);
        assert!(ring.poll().unwrap().is_empty());
    }

    #[test]
    fn polls_across_the_ring_wrap() {
        let dir = tmp_dir("wrap");
        write_manifest(&dir, EXPECTED_SCHEMA);
        create_ring(&dir);

        let start = RING_SLOTS as u64 - 2;
        let frames: Vec<Sample> = (0..4).map(|i| Sample::test_frame(0, i)).collect();
        write_frames(&dir, start, &frames);
        set_head(&dir, start + 4);

        let mut ring = LiveRing::open_with_history(&dir, 4).unwrap();
        assert_eq!(steps(&ring.poll().unwrap()), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_backwards_head_resets_the_cursor() {
        let frames: Vec<Sample> = (0..5).map(|i| Sample::test_frame(0, i)).collect();
        let dir = setup("reset", &frames);

        let mut ring = LiveRing::open(&dir).unwrap();
        assert_eq!(ring.poll().unwrap().len(), 5);

        // The writer restarted (or the run was replaced): the cursor moved
        // back, so frames this reader already consumed must not be missed.
        set_head(&dir, 2);
        assert!(ring.poll().unwrap().is_empty());

        let fresh: Vec<Sample> = (0..3).map(|i| Sample::test_frame(0, 10 + i)).collect();
        write_frames(&dir, 2, &fresh);
        set_head(&dir, 5);
        assert_eq!(steps(&ring.poll().unwrap()), vec![10, 11, 12]);
    }

    #[test]
    fn drifting_far_behind_skips_oldest_frames_and_counts_them() {
        let dir = tmp_dir("catchup");
        write_manifest(&dir, EXPECTED_SCHEMA);
        create_ring(&dir);
        set_head(&dir, 0);

        // Attach at the live edge, then let the writer run far ahead.
        let mut ring = LiveRing::open_with_history(&dir, 0).unwrap();

        let total = MAX_CATCHUP as u32 + 50;
        let frames: Vec<Sample> = (0..total).map(|i| Sample::test_frame(0, i)).collect();
        write_frames(&dir, 0, &frames);
        set_head(&dir, u64::from(total));

        let got = ring.poll().unwrap();
        assert_eq!(got.len(), MAX_CATCHUP as usize);
        assert_eq!(got.first().unwrap().step, 50);
        assert_eq!(ring.dropped(), 50);
    }

    #[test]
    fn list_episodes_reads_jsonl_and_skips_malformed_lines() {
        let dir = tmp_dir("episodes_jsonl");
        let jsonl = [
            r#"{"episode":0,"iteration":1,"steps":64,"duration_s":2.1,"reward_sum":12.5,"terminated":false,"truncated":true,"termination":"step_budget"}"#,
            "not json",
            r#"{"episode":1,"iteration":2,"steps":40,"duration_s":1.3,"reward_sum":-5.0,"terminated":true,"truncated":false,"termination":"ground_impact"}"#,
        ]
        .join("\n");
        std::fs::write(dir.join(EPISODES_FILE), jsonl).unwrap();

        let episodes = list_episodes(&dir);
        assert_eq!(episodes.len(), 2);
        assert_eq!(episodes[0].episode, 0);
        assert_eq!(episodes[0].steps, 64);
        assert!((episodes[0].reward_sum - 12.5).abs() < 1e-9);
        assert!(!episodes[0].terminated);
        assert!(episodes[0].truncated);
        assert_eq!(episodes[0].termination, "step_budget");
        assert!(episodes[1].terminated);
        assert_eq!(episodes[1].termination, "ground_impact");
    }

    #[test]
    fn list_episodes_is_empty_without_the_metadata_file() {
        let dir = tmp_dir("episodes_missing");
        assert!(list_episodes(&dir).is_empty());
    }

    #[test]
    fn load_episode_decodes_complete_frames_and_ignores_a_torn_tail() {
        let dir = tmp_dir("load_episode");
        std::fs::create_dir_all(dir.join(EPISODES_DIR)).unwrap();
        let frames: Vec<Sample> = (0..3).map(|i| Sample::test_frame(7, i)).collect();
        let mut bytes = Vec::new();
        for frame in &frames {
            bytes.extend_from_slice(&encode_sample(frame));
        }
        bytes.extend_from_slice(&[0u8; 17]); // torn tail from a mid-write read
        std::fs::write(episode_path(&dir, 7), bytes).unwrap();

        let got = load_episode(&dir, 7).unwrap();
        assert_eq!(steps(&got), vec![0, 1, 2]);
        assert!(got.iter().all(|s| s.episode == 7));
    }

    #[test]
    fn load_episode_reports_a_missing_file() {
        let dir = tmp_dir("load_missing");
        let err = load_episode(&dir, 9).unwrap_err();
        assert!(err.contains("ep_000009"), "{err}");
    }

    #[test]
    fn episode_cache_reuses_and_switches_episodes() {
        let dir = tmp_dir("cache");
        std::fs::create_dir_all(dir.join(EPISODES_DIR)).unwrap();
        let a: Vec<Sample> = (0..2).map(|i| Sample::test_frame(0, i)).collect();
        let b = vec![Sample::test_frame(1, 0)];
        for (episode, frames) in [(0u32, &a), (1, &b)] {
            let mut bytes = Vec::new();
            for frame in frames {
                bytes.extend_from_slice(&encode_sample(frame));
            }
            std::fs::write(episode_path(&dir, episode), bytes).unwrap();
        }

        let mut cache = EpisodeCache::default();
        assert_eq!(cache.load(&dir, 0).unwrap().len(), 2);
        assert_eq!(cache.load(&dir, 0).unwrap()[0].episode, 0);
        assert_eq!(cache.load(&dir, 1).unwrap().len(), 1);
        assert_eq!(cache.load(&dir, 1).unwrap()[0].episode, 1);
    }
}
