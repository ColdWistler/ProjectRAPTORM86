use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

type SeriesCache = std::cell::RefCell<std::collections::HashMap<(String, XMode), Vec<[f64; 2]>>>;

use serde::Deserialize;

pub const MAX_RECORDS: usize = 300_000;

/// Mean of a slice, ignoring NaN/inf and returning `None` for no usable data.
/// (`f64::NAN` is quieter to filter here than to sprinkle guards at call sites.)
fn mean_of(vals: &[f64]) -> Option<f64> {
    let usable: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if usable.is_empty() {
        return None;
    }
    Some(usable.iter().sum::<f64>() / usable.len() as f64)
}

/// Short human label for a burn backend path (`..::WgpuDevice` → `WgpuDevice`).
pub fn short_backend(backend: Option<&str>) -> &str {
    backend
        .and_then(|b| b.rsplit("::").next())
        .filter(|s| !s.is_empty())
        .unwrap_or("?")
}

// ── Telemetry schema (mirror of rl_agent::telemetry) ─────────────────

// Fields mirror `rl_agent::telemetry`; unread ones are kept so the schema
// stays recognizable next to the writer. `serde` ignores unknown fields, so
// extra writer fields never break the reader.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RunManifest {
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub started_utc: Option<String>,
    #[serde(default)]
    pub ended_utc: Option<String>,
    #[serde(default)]
    pub algo: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub git_commit: Option<String>,
    /// Original argv. The optional `--name` value is the human model label
    /// shown on the dashboard's model tabs.
    #[serde(default)]
    pub command_line: Vec<String>,
    /// Raw hyper-parameter blocks, retained so runs that share a config
    /// (same algo/backend/network/algorithm/trainer — seed excluded) can be
    /// grouped into mean±std seed-replication bands.
    #[serde(default)]
    pub trainer: Option<serde_json::Value>,
    #[serde(default)]
    pub network: Option<serde_json::Value>,
    #[serde(default)]
    pub algorithm: Option<serde_json::Value>,
    /// Feature names from the telemetry manifest (telemetry v2+).
    #[serde(default)]
    pub feature_names: Option<Vec<String>>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct EvalMetrics {
    #[serde(default)]
    pub alt_err: Option<f64>,
    #[serde(default)]
    pub spd_err: Option<f64>,
    #[serde(default)]
    pub total_reward: Option<f64>,
    #[serde(default)]
    pub crashes: Option<u64>,
    #[serde(default)]
    pub episodes: Option<u64>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MetricsRecord {
    pub iteration: i64,
    #[serde(default)]
    pub elapsed_s: Option<f64>,
    #[serde(default)]
    pub mean_reward_per_step: Option<f64>,
    #[serde(default)]
    pub policy_loss: Option<f64>,
    #[serde(default)]
    pub value_loss: Option<f64>,
    #[serde(default)]
    pub entropy: Option<f64>,
    #[serde(default)]
    pub advantage_mean: Option<f64>,
    #[serde(default)]
    pub steps_per_s: Option<f64>,
    #[serde(default)]
    pub crash_rate: Option<f64>,
    #[serde(default)]
    pub advantage_std: Option<f64>,
    #[serde(default)]
    pub mean_episode_steps: Option<f64>,
    /// Episodes completed *this iteration*; the dashboard accumulates it for
    /// the `episodes_completed` metric.
    #[serde(default)]
    pub episodes_completed: Option<u64>,
    /// Mission-mode counters. Absent on avionics runs, so they stay `None`.
    #[serde(default)]
    pub mission_captures: Option<f64>,
    #[serde(default)]
    pub mission_returns: Option<f64>,
    #[serde(default)]
    pub mission_successes: Option<f64>,
    #[serde(default)]
    pub checkpoint: bool,
    #[serde(default)]
    pub eval: Option<EvalMetrics>,
    /// Ground-truth flight-state summary over the rollout (`env` key in
    /// `metrics.jsonl`). Absent on runs recorded before env telemetry existed.
    #[serde(default)]
    pub env: Option<EnvSummary>,
    /// Lightweight decision trace (telemetry v2+).
    #[serde(default)]
    pub decision_trace: Option<DecisionTrace>,
    /// Conformance checker summary (telemetry v2+).
    #[serde(default)]
    pub conformance: Option<ConformanceSummary>,
}

/// The `env` block of an iteration record. Every field is optional so older
/// runs (or a schema change) degrade to "no data" instead of failing to parse.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct EnvSummary {
    #[serde(default)]
    pub alt_mean: Option<f64>,
    #[serde(default)]
    pub alt_min: Option<f64>,
    #[serde(default)]
    pub alt_max: Option<f64>,
    #[serde(default)]
    pub airspeed_mean: Option<f64>,
    #[serde(default)]
    pub climb_mean: Option<f64>,
    #[serde(default)]
    pub ground_speed_mean: Option<f64>,
    #[serde(default)]
    pub roll_abs_mean: Option<f64>,
    #[serde(default)]
    pub pitch_abs_mean: Option<f64>,
    #[serde(default)]
    pub aoa_mean: Option<f64>,
    #[serde(default)]
    pub wind_mean: Option<f64>,
    #[serde(default)]
    pub throttle_mean: Option<f64>,
    #[serde(default)]
    pub surface_effort_mean: Option<f64>,
    #[serde(default)]
    pub baro_err_abs_mean: Option<f64>,
    #[serde(default)]
    pub airspeed_err_abs_mean: Option<f64>,
    #[serde(default)]
    pub battery_pct_min: Option<f64>,
    #[serde(default)]
    pub weather: Option<WeatherSummary>,
}

/// The nested `env.weather` block, when the run had a weather system.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct WeatherSummary {
    #[serde(default)]
    pub wind_speed_mean: Option<f64>,
    #[serde(default)]
    pub gust_rms_mean: Option<f64>,
    #[serde(default)]
    pub gust_rms_max: Option<f64>,
    #[serde(default)]
    pub turbulence_mean: Option<f64>,
    #[serde(default)]
    pub severity_mean: Option<f64>,
    #[serde(default)]
    pub rain_mean: Option<f64>,
    #[serde(default)]
    pub visibility_min: Option<f64>,
    #[serde(default)]
    pub updraft_abs_mean: Option<f64>,
    #[serde(default)]
    pub shear_abs_mean: Option<f64>,
}

/// Decision trace from the trainer (telemetry v2).
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct DecisionTrace {
    #[serde(default)]
    pub sample_steps: Vec<u64>,
    #[serde(default)]
    pub sample_episodes: Vec<u32>,
    #[serde(default)]
    pub sample_episode_steps: Vec<u32>,
    #[serde(default)]
    pub topk_features: Vec<Vec<(usize, f64)>>,
    #[serde(default)]
    pub entropy_per_step: Vec<f64>,
    #[serde(default)]
    pub action_stats: Vec<Vec<f64>>,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub obs_dim: usize,
}

/// Conformance summary from the trainer (telemetry v2).
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ConformanceSummary {
    #[serde(default)]
    pub rules_checked: u64,
    #[serde(default)]
    pub violations_per_rule: Vec<(String, u64)>,
    #[serde(default)]
    pub violating_steps: Vec<(u64, String)>,
    /// Catalog of every rule checked (id, severity, description).
    #[serde(default)]
    pub rules: Vec<RuleMeta>,
}

/// One entry of the conformance rule catalog.
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct RuleMeta {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub severity: String,
    #[serde(default)]
    pub description: String,
}

impl MetricsRecord {
    /// Flatten a record into the value for one metric key (`None` = no data
    /// point, e.g. eval metrics on non-eval iterations).
    pub fn metric(&self, key: &str) -> Option<f64> {
        match key {
            "mean_reward_per_step" => self.mean_reward_per_step,
            "policy_loss" => self.policy_loss,
            "value_loss" => self.value_loss,
            "entropy" => self.entropy,
            "advantage_mean" => self.advantage_mean,
            "advantage_std" => self.advantage_std,
            "steps_per_s" => self.steps_per_s,
            "crash_rate" => self.crash_rate,
            "mean_episode_steps" => self.mean_episode_steps,
            "mission_captures" => self.mission_captures,
            "mission_returns" => self.mission_returns,
            "mission_successes" => self.mission_successes,
            "alt_err" => self.eval.as_ref().and_then(|e| e.alt_err),
            "spd_err" => self.eval.as_ref().and_then(|e| e.spd_err),
            "eval_reward" => self.eval.as_ref().and_then(|e| e.total_reward),
            // Ground-truth flight state (`env` block).
            "env_alt_mean" => self.env.as_ref().and_then(|e| e.alt_mean),
            "env_airspeed_mean" => self.env.as_ref().and_then(|e| e.airspeed_mean),
            "env_climb_mean" => self.env.as_ref().and_then(|e| e.climb_mean),
            "env_ground_speed_mean" => self.env.as_ref().and_then(|e| e.ground_speed_mean),
            "env_roll_abs_mean" => self.env.as_ref().and_then(|e| e.roll_abs_mean),
            "env_pitch_abs_mean" => self.env.as_ref().and_then(|e| e.pitch_abs_mean),
            "env_aoa_mean" => self.env.as_ref().and_then(|e| e.aoa_mean),
            "env_wind_mean" => self.env.as_ref().and_then(|e| e.wind_mean),
            "env_throttle_mean" => self.env.as_ref().and_then(|e| e.throttle_mean),
            "env_surface_effort_mean" => self.env.as_ref().and_then(|e| e.surface_effort_mean),
            "env_baro_err_abs_mean" => self.env.as_ref().and_then(|e| e.baro_err_abs_mean),
            "env_battery_pct_min" => self.env.as_ref().and_then(|e| e.battery_pct_min),
            // Weather (`env.weather` block, only when the run had a weather system).
            "weather_wind_speed_mean" => self
                .env
                .as_ref()
                .and_then(|e| e.weather.as_ref())
                .and_then(|w| w.wind_speed_mean),
            "weather_gust_rms_max" => self
                .env
                .as_ref()
                .and_then(|e| e.weather.as_ref())
                .and_then(|w| w.gust_rms_max),
            "weather_turbulence_mean" => self
                .env
                .as_ref()
                .and_then(|e| e.weather.as_ref())
                .and_then(|w| w.turbulence_mean),
            "weather_severity_mean" => self
                .env
                .as_ref()
                .and_then(|e| e.weather.as_ref())
                .and_then(|w| w.severity_mean),
            "weather_visibility_min" => self
                .env
                .as_ref()
                .and_then(|e| e.weather.as_ref())
                .and_then(|w| w.visibility_min),
            _ => None,
        }
    }
}

// ── Run model ────────────────────────────────────────────────────────


/// Horizontal axis of the chart: what each record's x-coordinate means.
///
/// The dashboard's own [`crate::state::XMode`] selects which one the UI asks
/// for; this enum is the model-side vocabulary the series cache is keyed on.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XMode {
    /// PPO iteration number (the index each telemetry row is stamped with).
    Iteration,
    /// Cumulative environment steps (sample-efficiency view).
    Steps,
    /// Wall-clock seconds since the run started.
    Elapsed,
}

impl XMode {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            XMode::Iteration => "iteration",
            XMode::Steps => "cumulative env steps",
            XMode::Elapsed => "wall clock (s)",
        }
    }
}

/// Top-level layout: main dashboard or detailed views.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Main,
    Detail,
}

#[allow(dead_code)]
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

/// How runs are grouped into the dashboard's tabs.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode {
    /// Human model name (`--name`), falling back to the architecture signature
    /// for runs trained before names were used.
    Model,
    /// One tab per `runs/<run_id>` directory.
    Run,
    /// Algorithm + network shape + backend.
    Architecture,
}

impl GroupMode {
    #[allow(dead_code)]
    pub const ALL: [GroupMode; 3] = [GroupMode::Model, GroupMode::Run, GroupMode::Architecture];

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            GroupMode::Model => "Model",
            GroupMode::Run => "Run",
            GroupMode::Architecture => "Architecture",
        }
    }

    #[allow(dead_code)]
    pub fn hint(self) -> &'static str {
        match self {
            GroupMode::Model => "One tab per --name label (unnamed runs group by architecture)",
            GroupMode::Run => "One tab per training run",
            GroupMode::Architecture => "One tab per algorithm + network shape + backend",
        }
    }
}

/// One selectable tab in the dashboard header.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct GroupTab {
    pub key: String,
    pub label: String,
    pub count: usize,
    pub live: bool,
}

pub struct RunModel {
    pub(crate) dir: PathBuf,
    pub(crate) manifest: Option<RunManifest>,
    pub(crate) records: Vec<MetricsRecord>,
    /// Byte offset of the last read in `metrics.jsonl` (incremental tail).
    pub(crate) file_len: u64,
    /// Inode of `metrics.jsonl` at the last read (Unix only). A different
    /// inode at the same path means a writer renamed a fresh file over it.
    pub(crate) file_ino: Option<u64>,
    /// Modification time of `metrics.jsonl` at the last read. Catches an
    /// in-place rewrite that keeps both the path and the length.
    pub(crate) file_mtime: Option<SystemTime>,
    pub(crate) error: Option<String>,
    x_cache: std::cell::RefCell<std::collections::HashMap<XMode, Vec<f64>>>,
    series_cache: SeriesCache,
}

/// Inode for replacement detection, on Unix only.
#[cfg(unix)]
fn inode_of(meta: &std::fs::Metadata) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    Some(meta.ino())
}

/// Non-Unix filesystems have no stable inode: rely on mtime alone.
#[cfg(not(unix))]
fn inode_of(_meta: &std::fs::Metadata) -> Option<u64> {
    None
}

/// Read + parse `run.json`; missing/unparseable → `None`.
fn read_manifest(dir: &Path) -> Option<RunManifest> {
    std::fs::read_to_string(dir.join("run.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<RunManifest>(&s).ok())
}

impl RunModel {
    pub fn new(dir: PathBuf) -> Self {
        let manifest = read_manifest(&dir);
        Self {
            dir,
            manifest,
            records: Vec::new(),
            file_len: 0,
            file_ino: None,
            file_mtime: None,
            error: None,
            x_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
            series_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
        }
    }

    /// Re-read `run.json` (status may have flipped to `completed` since we
    /// last looked) without touching the metrics we've already loaded.
    fn invalidate_cache(&self) {
        self.x_cache.borrow_mut().clear();
        self.series_cache.borrow_mut().clear();
    }

    pub fn reload_manifest(&mut self) {
        if let Some(m) = read_manifest(&self.dir) {
            self.manifest = Some(m);
        }
    }

    /// Append whatever is new since the last read. Truncation restarts from 0,
    /// as does a replaced or rewritten file (detected by inode/mtime).
    pub fn poll(&mut self) {
        let path = self.dir.join("metrics.jsonl");
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Brand-new run whose metrics.jsonl hasn't been created yet is
                // benign. If a previously-read file disappeared, keep existing
                // records but surface the state.
                if self.records.is_empty() {
                    self.error = None;
                } else {
                    self.error = Some("metrics.jsonl missing; keeping last loaded records".into());
                }
                return;
            }
            Err(e) => {
                self.error = Some(format!("metrics.jsonl unreadable: {e}"));
                return;
            }
        };
        let meta = match f.metadata() {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(format!("metrics.jsonl metadata unreadable: {e}"));
                return;
            }
        };
        let len = meta.len();
        let ino = inode_of(&meta);
        let mtime = meta.modified().ok();

        // A same-length file can still be a different file: a writer that
        // renames a fresh `metrics.jsonl` over the path, or rewrites it in
        // place, leaves `len == file_len`. The inode catches the rename and
        // the mtime catches the rewrite; a shortened file needs no detective
        // work. In all three cases the old rows are stale, so start over.
        let replaced = matches!((ino, self.file_ino), (Some(new), Some(old)) if new != old);
        let truncated = len < self.file_len;
        let rewritten = len == self.file_len && mtime != self.file_mtime;
        if replaced || truncated || rewritten {
            self.file_len = 0;
            self.records.clear();
            self.error = None;
            self.invalidate_cache();
        }
        self.file_ino = ino;
        self.file_mtime = mtime;
        if len == self.file_len {
            // Successful stat/open path with no new bytes: clear stale
            // transient read errors.
            if self
                .error
                .as_deref()
                .is_some_and(|e| e.contains("unreadable") || e.contains("failed to read"))
            {
                self.error = None;
            }
            return;
        }
        if let Err(e) = f.seek(SeekFrom::Start(self.file_len)) {
            self.error = Some(format!("failed to seek metrics.jsonl: {e}"));
            return;
        }
        let mut buf = String::new();
        if let Err(e) = f.read_to_string(&mut buf) {
            self.error = Some(format!("failed to read metrics.jsonl: {e}"));
            return;
        }
        // Only consume *complete* lines: a read can race a partially-flushed
        // write, and re-reading the tail next poll is free (seek + tiny read).
        let (complete, consumed) = if buf.ends_with('\n') {
            (buf.as_str(), buf.len())
        } else {
            match buf.rfind('\n') {
                Some(i) => (&buf[..=i], i + 1),
                None => ("", 0), // only a partial line so far — retry next poll
            }
        };
        if consumed > 0 {
            self.file_len += consumed as u64;
        }
        self.error = None;
        let mut added = false;
        for line in complete.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            match serde_json::from_str::<MetricsRecord>(line) {
                Ok(rec) => {
                    self.records.push(rec);
                    added = true;
                }
                Err(e) => {
                    self.error = Some(format!("failed to parse metrics.jsonl line: {e}"));
                }
            }
        }
        if self.records.len() > MAX_RECORDS {
            let drop = self.records.len() - MAX_RECORDS / 2;
            self.records.drain(..drop);
            added = true;
        }
        if added {
            self.invalidate_cache();
        }
    }

    /// Quick sparkline (last n points) for a metric in iteration mode
    pub fn sparkline(&self, key: &str, n: usize) -> Vec<f64> {
        let s = self.series_for(key, XMode::Iteration);
        let start = if s.len() > n { s.len() - n } else { 0 };
        s[start..].iter().map(|p| p[1]).collect()
    }

    /// Latest value for a metric
    pub fn latest(&self, key: &str) -> Option<f64> {
        self.series_for(key, XMode::Iteration).last().map(|p| p[1])
    }

    /// Best (max) value for a metric
    #[allow(dead_code)]
    pub fn best(&self, key: &str) -> Option<f64> {
        let s = self.series_for(key, XMode::Iteration);
        if s.is_empty() {
            None
        } else {
            Some(s.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max))
        }
    }

    /// Mean of the last `window` points, or `None` when there is no data.
    ///
    /// Used for the headline tiles' "recent" half of a delta: an isolated
    /// iteration is noise, an average over a window is a trend.
    #[allow(dead_code)]
    pub fn recent_mean(&self, key: &str, window: usize) -> Option<f64> {
        let sp = self.sparkline(key, window);
        mean_of(&sp)
    }

    /// Mean of the `window` points *before* the last `window` — the baseline a
    /// delta is measured against.
    #[allow(dead_code)]
    pub fn prior_mean(&self, key: &str, window: usize) -> Option<f64> {
        let s = self.series_for(key, XMode::Iteration);
        if window == 0 || s.len() < 2 * window {
            // Not enough history for two disjoint windows.
            return None;
        }
        // The `window` points immediately *before* the recent window, so the
        // two halves of the delta never overlap.
        let end = s.len() - window;
        let start = end - window;
        mean_of(&s[start..end].iter().map(|p| p[1]).collect::<Vec<_>>())
    }

    /// Rolling mean and standard deviation of the whole series.
    ///
    /// The alert thresholds are dynamic for the reason the dashboard-design
    /// guidance gives: a static cutoff fires constantly and gets ignored, while
    /// "further from the metric's own baseline than N sigmas" fires only on a
    /// real change.
    pub fn rolling_stats(&self, key: &str) -> Option<(f64, f64)> {
        let s = self.series_for(key, XMode::Iteration);
        let vals: Vec<f64> = s.iter().map(|p| p[1]).filter(|v| v.is_finite()).collect();
        let mean = mean_of(&vals)?;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
        Some((mean, var.sqrt()))
    }

    /// X-coordinate for every logged record under the selected axis mode.
    /// `Steps` reconstructs cumulative environment steps from the logged
    /// throughput × wall-clock deltas (the writer logs no per-iteration step
    /// counts); a missing clock/rate falls back to a 1 s slot.
    pub fn x_values(&self, mode: XMode) -> Vec<f64> {
        match mode {
            XMode::Iteration => self.records.iter().map(|r| r.iteration as f64).collect(),
            XMode::Elapsed => self
                .records
                .iter()
                .map(|r| r.elapsed_s.unwrap_or(r.iteration as f64))
                .collect(),
            XMode::Steps => {
                let mut cum = 0.0;
                let mut prev: Option<f64> = None;
                self.records
                    .iter()
                    .map(|r| {
                        let rate = r.steps_per_s.unwrap_or(0.0);
                        let dt = match (r.elapsed_s, prev) {
                            (Some(e), Some(p)) => (e - p).max(0.0),
                            (Some(e), None) => e,
                            _ => 1.0,
                        };
                        prev = r.elapsed_s;
                        cum += rate * dt;
                        cum
                    })
                    .collect()
            }
        }
    }

    /// Value series for one metric in the given axis mode. `episodes_completed`
    /// is cumulative across the run (the writer logs per-iteration counts).
    pub fn series_for(&self, key: &str, mode: XMode) -> Vec<[f64; 2]> {
        let cache_key = (key.to_string(), mode);
        if let Some(v) = self.series_cache.borrow().get(&cache_key) {
            return v.clone();
        }
        let xs = self.x_values(mode);
        let mut cum_episodes = 0.0;
        let v: Vec<[f64; 2]> = self
            .records
            .iter()
            .zip(&xs)
            .filter_map(|(r, &x)| {
                if key == "episodes_completed" {
                    let n = r.episodes_completed?;
                    cum_episodes += n as f64;
                    Some([x, cum_episodes])
                } else {
                    r.metric(key).map(|v| [x, v])
                }
            })
            .collect();
        self.series_cache.borrow_mut().insert(cache_key, v.clone());
        v
    }

    /// X positions (current mode) of every eval iteration (vertical guides).
    pub fn eval_xs(&self, mode: XMode) -> Vec<f64> {
        self.x_values(mode)
            .iter()
            .zip(&self.records)
            .filter(|(_, r)| r.eval.is_some())
            .map(|(&x, _)| x)
            .collect()
    }

    /// X positions (current mode) of every checkpoint write (vertical guides).
    pub fn checkpoint_xs(&self, mode: XMode) -> Vec<f64> {
        self.x_values(mode)
            .iter()
            .zip(&self.records)
            .filter(|(_, r)| r.checkpoint)
            .map(|(&x, _)| x)
            .collect()
    }

    /// `(x, total_reward)` for every eval — the sparse dots overlaid on the
    /// reward curve.
    pub fn eval_reward_dots(&self, mode: XMode) -> Vec<[f64; 2]> {
        self.x_values(mode)
            .iter()
            .zip(&self.records)
            .filter_map(|(&x, r)| r.eval.as_ref().and_then(|e| e.total_reward).map(|v| [x, v]))
            .collect()
    }

    /// Config identity for seed-replication grouping: algo, backend, network,
    /// algorithm, and trainer config (the `seed` value excluded). Runs sharing
    /// it are treated as replications of the same experiment. `None` for
    /// manifests that lack the config blocks (those stay individual lines).
    pub fn group_key(&self) -> Option<String> {
        let m = self.manifest.as_ref()?;
        let mut trainer = m.trainer.clone()?;
        if let Some(obj) = trainer.as_object_mut() {
            obj.remove("seed");
        }
        let algo = m.algo.clone().unwrap_or_default();
        let backend = m.backend.clone().unwrap_or_default();
        let network = m
            .network
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_default();
        let algorithm = m
            .algorithm
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_default();
        Some(format!("{algo}|{backend}|{network}|{algorithm}|{trainer}"))
    }

    /// Directory name (`runs/<run_id>`), the dashboard's stable run identity.
    pub fn run_id(&self) -> String {
        self.dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.dir.to_string_lossy().into_owned())
    }

    /// Human model label passed to `rl_agent --name`, if the manifest kept it.
    pub fn explicit_model_name(&self) -> Option<String> {
        let args = &self.manifest.as_ref()?.command_line;
        for (i, arg) in args.iter().enumerate() {
            let value = if arg == "--name" {
                args.get(i + 1).map(String::as_str)
            } else {
                arg.strip_prefix("--name=")
            };
            if let Some(v) = value {
                let v = v.trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
        None
    }

    /// Older manifests may not expose `--name` cleanly; the label is also the
    /// suffix of `..._<algo>_seed<digits>_<label>`.
    pub fn run_id_label(&self) -> Option<String> {
        let id = self.run_id();
        let after = &id[id.rfind("_seed")? + 5..];
        let digits = after.find(|c: char| !c.is_ascii_digit())?;
        let label = after[digits..].strip_prefix('_')?;
        (!label.is_empty()).then(|| label.to_string())
    }

    pub fn hidden_label(&self) -> Option<String> {
        match self.manifest.as_ref()?.network.as_ref()?.get("hidden")? {
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Array(layers) => Some(
                layers
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join("×"),
            ),
            _ => None,
        }
    }

    /// Compact config signature used when a run has no explicit name.
    pub fn architecture_label(&self) -> String {
        let m = self.manifest.as_ref();
        let algo = m.and_then(|m| m.algo.as_deref()).unwrap_or("unknown");
        let backend = short_backend(m.and_then(|m| m.backend.as_deref()));
        match self.hidden_label() {
            Some(h) => format!("{algo} · h{h} · {backend}"),
            None => format!("{algo} · {backend}"),
        }
    }

    /// Tab key for the selected grouping mode.
    pub fn tab_key(&self, mode: GroupMode) -> String {
        match mode {
            GroupMode::Model => self
                .explicit_model_name()
                .or_else(|| self.run_id_label())
                .unwrap_or_else(|| self.architecture_label()),
            GroupMode::Run => self.run_id(),
            GroupMode::Architecture => self.architecture_label(),
        }
    }

    /// Feature names from the telemetry manifest (telemetry v2+).
    /// Falls back to generic "f0", "f1", ... if not present in manifest.
    ///
    /// Not yet wired into the Explain tab UI (stub), hence allow dead_code.
    #[allow(dead_code)]
    pub fn feature_names(&self) -> Vec<String> {
        self.manifest
            .as_ref()
            .and_then(|m| m.feature_names.clone())
            .unwrap_or_else(|| {
                // Fallback: generic feature names based on observation dimension
                let obs_dim = self
                    .records
                    .first()
                    .map(|_r| {
                        // Estimate obs_dim from the first record's env summary if available
                        35 // default to mission obs dim; the exact value doesn't matter for generic names
                    })
                    .unwrap_or(35);
                (0..obs_dim).map(|i| format!("f{i}")).collect()
            })
    }

    /// Violation trend for a specific rule: x = iteration, y = violation count.
    ///
    /// Not yet wired into the Explain tab UI (stub), hence allow dead_code.
    #[allow(dead_code)]
    pub fn violations_trend(&self, rule_id: &str) -> Vec<[f64; 2]> {
        self.records
            .iter()
            .filter_map(|r| {
                r.conformance.as_ref().map(|c| {
                    let count = c
                        .violations_per_rule
                        .iter()
                        .find(|(id, _)| id == rule_id)
                        .map(|(_, count)| *count as f64)
                        .unwrap_or(0.0);
                    [r.iteration as f64, count]
                })
            })
            .collect()
    }

    /// Total wall-clock seconds at the last record (`None` when unlogged).
    pub fn last_elapsed(&self) -> Option<f64> {
        self.records.last().and_then(|r| r.elapsed_s)
    }

    /// Mean `steps_per_s` across records that carry the field.
    pub fn mean_sps(&self) -> Option<f64> {
        let vals: Vec<f64> = self.records.iter().filter_map(|r| r.steps_per_s).collect();
        if vals.is_empty() {
            None
        } else {
            Some(vals.iter().sum::<f64>() / vals.len() as f64)
        }
    }

    /// Cumulative environment steps at the last record (via [`Self::x_values`]).
    pub fn total_env_steps(&self) -> Option<f64> {
        self.x_values(XMode::Steps).last().copied()
    }

    pub fn status(&self) -> &str {
        self.manifest
            .as_ref()
            .and_then(|m| m.status.as_deref())
            .unwrap_or("unknown")
    }

    pub fn is_live(&self) -> bool {
        self.status() == "running"
    }
}

/// Run ids sort lexicographically by start time, so the last entry is the
/// current/most recent run (same convention the Godot panel uses).
pub fn discover_runs(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && (p.join("metrics.jsonl").exists() || p.join("run.json").exists()))
        .collect();
    dirs.sort_by(|a, b| {
        let an = a.file_name().unwrap_or_default().to_string_lossy();
        let bn = b.file_name().unwrap_or_default().to_string_lossy();
        an.cmp(&bn)
    });
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_record_with_trace_and_conformance_parses() {
        let json = r#"{"iteration":3,"decision_trace":{"sample_steps":[0,16],"topk_features":[[[5,0.42]],[[3,0.31]]],"entropy_per_step":[1.2,1.1],"action_stats":[[0,0,0,0,0.1,0.1,0.1,0.1]],"method":"grad_input","obs_dim":19},"conformance":{"rules_checked":2,"violations_per_rule":[["bank-near-terrain",7]],"violating_steps":[[3,"bank-near-terrain"]]}}"#;
        let rec: MetricsRecord = serde_json::from_str(json).unwrap();
        let trace = rec.decision_trace.as_ref().unwrap();
        assert_eq!(trace.topk_features[0][0].0, 5);

        let model = RunModel {
            dir: std::path::PathBuf::from("test"),
            manifest: None,
            records: vec![rec],
            file_len: 0,
            file_ino: None,
            file_mtime: None,
            error: None,
            x_cache: Default::default(),
            series_cache: Default::default(),
        };
        let trend = model.violations_trend("bank-near-terrain");
        assert_eq!(trend, vec![[3.0, 7.0]]);
    }

    #[test]
    fn v1_record_without_new_keys_still_parses() {
        // Reuse the existing SAMPLE json pattern from main.rs
        let json = r#"{"iteration":2,"elapsed_s":16.4,"steps_per_s":180.7,"policy_loss":-0.032,"value_loss":8.58,"entropy":3.67,"advantage_mean":-0.46,"advantage_std":2.88,"mean_reward_per_step":0.059,"mean_episode_steps":0.0,"crash_rate":0.0,"episodes_completed":0,"eval":{"alt_err":99.4,"spd_err":11.1,"total_reward":-4.26,"crashes":0,"episodes":1,"mean_steps":2000.0},"checkpoint":true,"env":{"samples":2048,"alt_mean":1200.5,"alt_min":1100.0,"alt_max":1300.0,"airspeed_mean":60.2,"climb_mean":0.4,"ground_speed_mean":61.0,"roll_abs_mean":0.1,"pitch_abs_mean":0.05,"aoa_mean":0.02,"wind_mean":4.5,"wind_max":9.0,"throttle_mean":0.55,"surface_effort_mean":2.5,"baro_err_abs_mean":0.8,"airspeed_err_abs_mean":0.3,"battery_pct_min":91.0,"weather":{"samples":2048,"wind_speed_mean":5.0,"gust_rms_mean":1.2,"gust_rms_max":3.4,"turbulence_mean":1.0,"severity_mean":1.0,"rain_mean":0.2,"visibility_min":5000.0,"updraft_abs_mean":0.4,"shear_abs_mean":0.01}}}"#;
        let rec: MetricsRecord = serde_json::from_str(json).unwrap();
        assert!(rec.decision_trace.is_none());
        assert!(rec.conformance.is_none());
    }

    #[test]
    fn manifest_feature_names_fall_back_to_generic() {
        let manifest = RunManifest {
            feature_names: None,
            ..Default::default()
        };
        let model = RunModel {
            dir: std::path::PathBuf::from("test"),
            manifest: Some(manifest),
            records: vec![],
            file_len: 0,
            file_ino: None,
            file_mtime: None,
            error: None,
            x_cache: Default::default(),
            series_cache: Default::default(),
        };
        let names = model.feature_names();
        assert_eq!(names.len(), 35);
        assert_eq!(names[0], "f0");
        assert_eq!(names[18], "f18");
        assert_eq!(names[34], "f34");
    }
}
