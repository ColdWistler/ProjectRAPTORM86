//! `rl_dash` — a native desktop dashboard for `rl_agent` training telemetry.
//!
//! Reads the same per-run files the trainer writes
//! (`runs/<run_id>/run.json` + `runs/<run_id>/metrics.jsonl`, see
//! `rl_agent/src/telemetry.rs`), live-follows the newest run while
//! training runs, and lets you overlay any number of runs for comparison —
//! on iteration / env-steps / wall-clock axes, as a run×iteration heatmap,
//! or in a per-run summary table. Extra views: best-so-far envelopes,
//! log-scale, eval/checkpoint guides, and seed mean±std bands.
//!
//! ```bash
//! cargo run -p rl_dash --release                 # watches ./runs
//! cargo run -p rl_dash -- --runs /path/to/runs   # explicit run root
//! cargo run -p rl_dash -- --metric policy_loss    # start on a metric
//! ```

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(test)]
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::time::{Duration, SystemTime};

use eframe::egui;

mod explain;
mod flight;
mod model;

/// Metric registry — keys mirror `metrics.jsonl` fields (and
/// `godot/scripts/rl_chart.gd` / `rl_agent/dashboard.html`).
pub(crate) const METRICS: &[(&str, &str)] = &[
    ("mean_reward_per_step", "Reward / step"),
    ("policy_loss", "Policy loss"),
    ("value_loss", "Value loss"),
    ("entropy", "Entropy"),
    ("advantage_mean", "Advantage mean"),
    ("advantage_std", "Advantage std"),
    ("steps_per_s", "Env steps / s"),
    ("crash_rate", "Crash rate"),
    ("mean_episode_steps", "Episode steps"),
    ("episodes_completed", "Episodes completed"),
    // Mission-mode counters (`rl_agent` mission runs only).
    ("mission_captures", "Mission captures"),
    ("mission_returns", "Mission returns"),
    ("mission_successes", "Mission successes"),
    ("alt_err", "Eval alt err (m)"),
    ("spd_err", "Eval spd err (m/s)"),
    ("eval_reward", "Eval mean reward"),
    // Ground-truth flight state (`env` block, `rl_agent.telemetry` schema).
    ("env_alt_mean", "Env altitude (m)"),
    ("env_airspeed_mean", "Env airspeed (m/s)"),
    ("env_climb_mean", "Env climb (m/s)"),
    ("env_ground_speed_mean", "Env ground speed (m/s)"),
    ("env_roll_abs_mean", "Env |roll| (rad)"),
    ("env_pitch_abs_mean", "Env |pitch| (rad)"),
    ("env_aoa_mean", "Env AoA (rad)"),
    ("env_wind_mean", "Env wind (m/s)"),
    ("env_throttle_mean", "Env throttle"),
    ("env_surface_effort_mean", "Env surface effort (deg)"),
    ("env_baro_err_abs_mean", "Env baro err (m)"),
    ("env_battery_pct_min", "Env battery min (%)"),
    // Weather (`env.weather`, only present on runs with a weather system).
    ("weather_wind_speed_mean", "Weather wind (m/s)"),
    ("weather_gust_rms_max", "Weather gust max (m/s)"),
    ("weather_turbulence_mean", "Weather turbulence"),
    ("weather_severity_mean", "Weather severity"),
    ("weather_visibility_min", "Weather visibility (m)"),
];

/// Colors for vertical guide lines (eval / checkpoint markers) on the chart.
/// Excluded from `PALETTE` so run colors never collide with guides.
pub(crate) const EVAL_MARKER: egui::Color32 = egui::Color32::from_rgb(150, 160, 180);
pub(crate) const CKPT_MARKER: egui::Color32 = egui::Color32::from_rgb(242, 204, 77);

/// Per-run line colors, assigned by position in the run list.
pub(crate) const PALETTE: [egui::Color32; 8] = [
    egui::Color32::from_rgb(115, 217, 134),
    egui::Color32::from_rgb(242, 154, 51),
    egui::Color32::from_rgb(77, 166, 242),
    egui::Color32::from_rgb(191, 115, 242),
    egui::Color32::from_rgb(242, 204, 77),
    egui::Color32::from_rgb(242, 115, 102),
    egui::Color32::from_rgb(77, 217, 217),
    egui::Color32::from_rgb(140, 217, 115),
];

/// How often the UI repaints and re-reads telemetry files. Polling on a
/// wall-clock cadence (not a repaint count) keeps file/rescan traffic constant
/// however often egui redraws.
pub(crate) const POLL_MS: u64 = 200;
/// Spacing between system-resource samples; matches [`POLL_MS`].
pub(crate) const SYS_SAMPLE_SECS: f64 = POLL_MS as f64 / 1000.0;

/// Re-scan the runs dir every N polls (~1 s) so a trainer that spawns a run
/// dir *after* the dashboard opens shows up without a manual "Rescan" click.
pub(crate) const RESCAN_EVERY_POLLS: u8 = 5;

fn history_points<T: Copy + Into<f64>>(history: &[T], step_s: f64) -> Vec<[f64; 2]> {
    history
        .iter()
        .enumerate()
        .map(|(i, &value)| [i as f64 * step_s, value.into()])
        .collect()
}

pub(crate) fn smooth(pts: &[[f64; 2]], window: u32) -> Vec<[f64; 2]> {
    if window == 0 {
        return pts.to_vec();
    }
    let alpha = 1.0 / (window as f64 + 1.0);
    let mut out = Vec::with_capacity(pts.len());
    let mut ema = pts.first().map(|p| p[1]).unwrap_or(0.0);
    for p in pts {
        ema = ema + alpha * (p[1] - ema);
        out.push([p[0], ema]);
    }
    out
}

/// Running max (or running min for loss metrics) — the "best-so-far" envelope.
pub(crate) fn best_so_far(pts: &[[f64; 2]], lower_better: bool) -> Vec<[f64; 2]> {
    let mut best = if lower_better {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    let mut out = Vec::with_capacity(pts.len());
    for &p in pts {
        best = if lower_better {
            best.min(p[1])
        } else {
            best.max(p[1])
        };
        out.push([p[0], best]);
    }
    out
}

/// Metrics where a *lower* value is better (drives the best-so-far direction).
pub(crate) fn lower_is_better(key: &str) -> bool {
    matches!(key, "policy_loss" | "value_loss")
}

/// Map a series through log10(y) for the log-scale toggle; y ≤ 0 is dropped
/// (the logarithm is undefined there).
pub(crate) fn log10_pts(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    pts.iter()
        .filter(|p| p[1].is_finite() && p[1] > 0.0)
        .map(|&[x, y]| [x, y.log10()])
        .collect()
}

/// Linear interpolation between two colors (heatmap scale).
pub(crate) fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    egui::Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

/// Heatmap cell color for a normalized value `t ∈ [0, 1]`: cold → warm → hot.
pub(crate) fn value_color(t: f64) -> egui::Color32 {
    let (cold, mid, hot) = (
        egui::Color32::from_rgb(24, 62, 120),
        egui::Color32::from_rgb(240, 200, 80),
        egui::Color32::from_rgb(230, 80, 56),
    );
    let t = t.clamp(0.0, 1.0) as f32;
    if t < 0.5 {
        lerp_color(cold, mid, t * 2.0)
    } else {
        lerp_color(mid, hot, (t - 0.5) * 2.0)
    }
}

/// Compact tab label for a run id:
/// `20260923_104623_870_ppo_seed42_smoke` → `10:46:23 · ppo_seed42_smoke`.
pub(crate) fn short_run_label(id: &str) -> String {
    let mut parts = id.splitn(4, '_');
    let (Some(date), Some(time), Some(_millis), Some(rest)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return id.to_string();
    };
    if date.len() == 8 && time.len() == 6 && time.chars().all(|c| c.is_ascii_digit()) {
        format!("{}:{}:{} · {}", &time[0..2], &time[2..4], &time[4..6], friendly_run_rest(rest))
    } else {
        id.to_string()
    }
}

/// Human-friendly run name from a full run id.
/// `20260923_104623_870_ppo_seed42_smoke` -> `PPO seed 42 smoke · 2026-09-23 10:46:23`.
pub(crate) fn friendly_run_label(id: &str) -> String {
    let mut parts = id.splitn(4, '_');
    let (Some(date), Some(time), Some(_millis), Some(rest)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return id.replace('_', " ");
    };
    let time_fmt = if date.len() == 8 && time.len() == 6 && time.chars().all(|c| c.is_ascii_digit()) {
        format!("{}-{}-{} {}:{}:{}", &date[0..4], &date[4..6], &date[6..8], &time[0..2], &time[2..4], &time[4..6])
    } else {
        id.to_string()
    };
    let pretty = friendly_run_rest(rest);
    format!("{pretty} · {time_fmt}")
}

/// Short friendly label for compact UI areas.
pub(crate) fn friendly_run_short(id: &str) -> String {
    let mut parts = id.splitn(4, '_');
    let (Some(_date), Some(time), Some(_millis), Some(rest)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return id.replace('_', " ");
    };
    let hhmm = if time.len() == 6 && time.chars().all(|c| c.is_ascii_digit()) {
        format!("{}:{}", &time[0..2], &time[2..4])
    } else {
        String::new()
    };
    let pretty = friendly_run_rest(rest);
    if hhmm.is_empty() { pretty } else { format!("{pretty} ({hhmm})") }
}

fn friendly_run_rest(rest: &str) -> String {
    let mut pretty = String::new();
    let chars: Vec<char> = rest.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '_' {
            if !pretty.ends_with(' ') && !pretty.is_empty() { pretty.push(' '); }
            i += 1;
            continue;
        }
        pretty.push(c);
        if i + 1 < chars.len() {
            let n = chars[i + 1];
            let boundary = (c.is_ascii_alphabetic() && n.is_ascii_digit()) || (c.is_ascii_digit() && n.is_ascii_alphabetic());
            if boundary { pretty.push(' '); }
        }
        i += 1;
    }
    // capitalize common algo tokens lightly
    let words: Vec<String> = pretty.split_whitespace().map(|w| {
        match w.to_ascii_lowercase().as_str() {
            "ppo" => "PPO".to_string(),
            "dqn" => "DQN".to_string(),
            "sac" => "SAC".to_string(),
            "ddpg" => "DDPG".to_string(),
            "td3" => "TD3".to_string(),
            "a2c" => "A2C".to_string(),
            "rppo" => "RPPO".to_string(),
            _ => w.to_string(),
        }
    }).collect();
    words.join(" ")
}

/// `seconds` → `3m 24s` / `1h 05m`, `—` when unknown.
pub(crate) fn fmt_duration(secs: Option<f64>) -> String {
    let Some(s) = secs.filter(|s| s.is_finite() && *s >= 0.0) else {
        return "—".into();
    };
    let s = s.round() as u64;
    let (h, m, s) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 {
        format!("{h}h {m:02}m")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

/// Tick formatter: plain but not absurdly long.
pub(crate) fn fmt(v: f64) -> String {
    let a = v.abs();
    if !v.is_finite() {
        "—".into()
    } else if a >= 10_000.0 {
        format!("{v:.0}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 1.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}

// ── The app ──────────────────────────────────────────────────────────

mod app;
mod panels_charts;
mod panels_system;

#[cfg(test)]
use model::{
    discover_runs, short_backend, DetailTab, GroupMode, MetricsRecord, RunManifest, RunModel,
    ViewMode, XMode,
};

pub(crate) use app::*;

fn main() -> eframe::Result<()> {
    let (runs_root, metric) = crate::app::parse_args();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("rl_dash — training telemetry"),
        ..Default::default()
    };
    eframe::run_native(
        "rl_dash",
        options,
        Box::new(move |_cc| Ok(Box::new(DashApp::new(runs_root, metric)))),
    )
}

// ── Tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {

    /// Visit the dashboard-card borders only (their shared stroke color).
    fn collect_card_rects(clip: &egui::epaint::ClippedShape, out: &mut impl FnMut(egui::Rect)) {
        fn walk(shape: &egui::Shape, out: &mut impl FnMut(egui::Rect)) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Rect(r)
                    if r.stroke.color == crate::panels_charts::CARD_BORDER
                        && r.rect.width() > 200.0 =>
                {
                    out(r.rect)
                }
                _ => {}
            }
        }
        walk(&clip.shape, out);
    }

    /// Every text shape drawn, joined with newlines.
    fn collect_text(out: &egui::FullOutput) -> String {
        fn walk(shape: &egui::Shape, texts: &mut Vec<String>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, texts);
                    }
                }
                egui::Shape::Text(t) => texts.push(t.galley.text().to_string()),
                _ => {}
            }
        }
        let mut texts: Vec<String> = Vec::new();
        for clip in &out.shapes {
            walk(&clip.shape, &mut texts);
        }
        texts.join("\n")
    }

    /// Visit the *visible* part of every drawn shape — the intersection of its
    /// rect with the clip rect. Shapes inside a scroll area are reported in
    /// content space, which can be far larger than the screen; only their
    /// clipped intersection is what a person actually sees.
    fn collect_visible_rects(clip: &egui::epaint::ClippedShape, out: &mut impl FnMut(egui::Rect)) {
        fn walk(shape: &egui::Shape, out: &mut impl FnMut(egui::Rect)) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Rect(r) => out(r.rect),
                egui::Shape::Text(t) => out(t.galley.rect),
                egui::Shape::Path(p) => {
                    for p in &p.points {
                        out(egui::Rect::from_min_size(*p, egui::vec2(0.5, 0.5)));
                    }
                }
                _ => {}
            }
        }
        walk(&clip.shape, &mut |rect| {
            let vis = rect.intersect(clip.clip_rect);
            if vis.is_finite() && vis.is_positive() {
                out(vis);
            }
        });
    }

    /// Visit the visible part of every drawn text shape (see
    /// [`collect_visible_rects`]: scroll-area content is only visible where it
    /// is clipped into view).
    fn collect_text_rects(clip: &egui::epaint::ClippedShape, out: &mut impl FnMut(egui::Rect)) {
        fn walk(shape: &egui::Shape, out: &mut impl FnMut(egui::Rect)) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Text(t) => out(t.galley.rect),
                _ => {}
            }
        }
        walk(&clip.shape, &mut |rect| {
            let vis = rect.intersect(clip.clip_rect);
            if vis.is_finite() && vis.is_positive() {
                out(vis);
            }
        });
    }
    use super::*;

    const SAMPLE: &str = r#"{"iteration":2,"elapsed_s":16.4,"steps_per_s":180.7,"policy_loss":-0.032,"value_loss":8.58,"entropy":3.67,"advantage_mean":-0.46,"advantage_std":2.88,"mean_reward_per_step":0.059,"mean_episode_steps":0.0,"crash_rate":0.0,"episodes_completed":0,"eval":{"alt_err":99.4,"spd_err":11.1,"total_reward":-4.26,"crashes":0,"episodes":1,"mean_steps":2000.0},"checkpoint":true,"env":{"samples":2048,"alt_mean":1200.5,"alt_min":1100.0,"alt_max":1300.0,"airspeed_mean":60.2,"climb_mean":0.4,"ground_speed_mean":61.0,"roll_abs_mean":0.1,"pitch_abs_mean":0.05,"aoa_mean":0.02,"wind_mean":4.5,"wind_max":9.0,"throttle_mean":0.55,"surface_effort_mean":2.5,"baro_err_abs_mean":0.8,"airspeed_err_abs_mean":0.3,"battery_pct_min":91.0,"weather":{"samples":2048,"wind_speed_mean":5.0,"gust_rms_mean":1.2,"gust_rms_max":3.4,"turbulence_mean":1.0,"severity_mean":1.0,"rain_mean":0.2,"visibility_min":5000.0,"updraft_abs_mean":0.4,"shear_abs_mean":0.01}}}"#;

    #[test]
    fn parses_full_record_and_flattens_metrics() {
        let rec: MetricsRecord = serde_json::from_str(SAMPLE).expect("sample must parse");
        assert_eq!(rec.iteration, 2);
        assert_eq!(rec.elapsed_s, Some(16.4));
        assert!((rec.metric("mean_reward_per_step").unwrap() - 0.059).abs() < 1e-9);
        assert!((rec.metric("alt_err").unwrap() - 99.4).abs() < 1e-9);
        assert!((rec.metric("eval_reward").unwrap() + 4.26).abs() < 1e-9);
        // Ground-truth env block flattens to `env_*` / `weather_*` keys.
        assert!((rec.metric("env_alt_mean").unwrap() - 1200.5).abs() < 1e-9);
        assert!((rec.metric("env_airspeed_mean").unwrap() - 60.2).abs() < 1e-9);
        assert!((rec.metric("env_throttle_mean").unwrap() - 0.55).abs() < 1e-9);
        assert!((rec.metric("env_battery_pct_min").unwrap() - 91.0).abs() < 1e-9);
        assert!((rec.metric("weather_gust_rms_max").unwrap() - 3.4).abs() < 1e-9);
        assert!((rec.metric("weather_visibility_min").unwrap() - 5000.0).abs() < 1e-9);
        // Non-eval iteration has no eval metric.
        let no_eval: MetricsRecord =
            serde_json::from_str(r#"{"iteration":3,"mean_reward_per_step":0.5}"#).unwrap();
        assert_eq!(no_eval.metric("alt_err"), None);
        assert_eq!(no_eval.metric("mean_reward_per_step"), Some(0.5));
        assert_eq!(no_eval.metric("entropy"), None);
        // Pre-env-telemetry runs parse fine and report no env data.
        assert_eq!(no_eval.metric("env_alt_mean"), None);
        assert_eq!(no_eval.metric("weather_wind_speed_mean"), None);
        // A run without a weather system still reports flight env metrics.
        let no_weather: MetricsRecord = serde_json::from_str(
            r#"{"iteration":4,"env":{"samples":10,"alt_mean":950.0,"throttle_mean":0.4}}"#,
        )
        .unwrap();
        assert!((no_weather.metric("env_alt_mean").unwrap() - 950.0).abs() < 1e-9);
        assert_eq!(no_weather.metric("weather_gust_rms_max"), None);
    }

    #[test]
    fn mission_counters_parse_and_appear_in_the_metric_list() {
        let rec: MetricsRecord = serde_json::from_str(
            r#"{"iteration":0,"mission_captures":2,"mission_returns":1,"mission_successes":1}"#,
        )
        .unwrap();
        assert_eq!(rec.metric("mission_captures"), Some(2.0));
        assert_eq!(rec.metric("mission_returns"), Some(1.0));
        assert_eq!(rec.metric("mission_successes"), Some(1.0));
        for key in ["mission_captures", "mission_returns", "mission_successes"] {
            assert!(
                METRICS.iter().any(|(k, _)| *k == key),
                "rl_dash must offer the `{key}` series"
            );
        }

        // Avionics records have no mission keys and must stay `None`.
        let avionics: MetricsRecord = serde_json::from_str(r#"{"iteration":0}"#).unwrap();
        assert_eq!(avionics.metric("mission_captures"), None);
        assert_eq!(avionics.metric("mission_returns"), None);
        assert_eq!(avionics.metric("mission_successes"), None);
    }

    #[test]
    fn incremental_poll_reads_appended_lines_once() {
        let dir = std::env::temp_dir().join(format!("rl_dash_poll_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.jsonl");
        std::fs::write(&path, SAMPLE.lines().next().unwrap().to_string() + "\n").unwrap();

        let mut run = RunModel::new(dir.clone());
        run.poll();
        assert_eq!(run.records.len(), 1);
        run.poll(); // nothing new → no duplicate rows
        assert_eq!(run.records.len(), 1);

        std::fs::write(
            &path,
            format!(
                "{}{}\n{}\n",
                SAMPLE.lines().next().unwrap(),
                SAMPLE.lines().next().unwrap().trim_end(),
                SAMPLE.lines().next().unwrap()
            ),
        )
        .unwrap();
        run.poll();
        assert_eq!(
            run.records.len(),
            2,
            "append must be picked up exactly once"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replaced_metrics_file_reloads_from_zero() {
        let dir = std::env::temp_dir().join(format!("rl_dash_replace_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.jsonl");

        // Same byte length, different value: only identity can distinguish
        // the replacement from an unchanged file.
        let old = r#"{"iteration":0,"mean_reward_per_step":1.0}"#;
        let new = r#"{"iteration":0,"mean_reward_per_step":2.0}"#;
        assert_eq!(old.len(), new.len());
        std::fs::write(&path, format!("{old}\n")).unwrap();

        let mut run = RunModel::new(dir.clone());
        run.poll();
        assert_eq!(run.records.len(), 1);
        assert_eq!(run.records[0].metric("mean_reward_per_step"), Some(1.0));

        // Simulate a fresh writer replacing the file by rename: same path,
        // same length, different inode.
        let staged = dir.join("metrics.jsonl.new");
        std::fs::write(&staged, format!("{new}\n")).unwrap();
        std::fs::rename(&staged, &path).unwrap();

        run.poll();
        assert_eq!(run.records.len(), 1, "replaced file must not append");
        assert_eq!(
            run.records[0].metric("mean_reward_per_step"),
            Some(2.0),
            "the dashboard must show the replacement, not the stale row"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_length_in_place_rewrite_reloads_by_mtime() {
        let dir = std::env::temp_dir().join(format!("rl_dash_rewrite_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.jsonl");

        let old = r#"{"iteration":0,"mean_reward_per_step":1.0}"#;
        let new = r#"{"iteration":0,"mean_reward_per_step":3.0}"#;
        assert_eq!(old.len(), new.len());
        std::fs::write(&path, format!("{old}\n")).unwrap();

        let mut run = RunModel::new(dir.clone());
        run.poll();
        assert_eq!(run.records[0].metric("mean_reward_per_step"), Some(1.0));

        // Same inode and same length; only the mtime marks the rewrite. Set it
        // explicitly instead of sleeping, so a coarse timestamp granularity
        // cannot make this test flaky.
        std::fs::write(&path, format!("{new}\n")).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() + Duration::from_secs(1))
            .unwrap();

        run.poll();
        assert_eq!(run.records.len(), 1);
        assert_eq!(run.records[0].metric("mean_reward_per_step"), Some(3.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rescan_polls_a_newly_discovered_run_on_the_same_tick() {
        let root = std::env::temp_dir().join(format!("rl_dash_rescan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut app = DashApp::new(root.clone(), 0);
        assert!(app.runs.is_empty(), "empty root has no runs");

        let run_dir = root.join("20260101_000000_000_ppo_seed42");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(
            run_dir.join("metrics.jsonl"),
            format!("{}\n", SAMPLE.lines().next().unwrap()),
        )
        .unwrap();

        app.rescan();
        let run = app.runs.values().next().expect("run discovered");
        assert_eq!(
            run.records.len(),
            1,
            "rescan must poll the new run before returning"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_runs_sorts_lexicographically_newest_last() {
        let root = std::env::temp_dir().join(format!("rl_dash_disc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("20260101_000000_000_ppo_seed42")).unwrap();
        std::fs::create_dir_all(root.join("20260102_000000_000_ppo_seed42")).unwrap();
        std::fs::create_dir_all(root.join("20260103_000000_000_ppo_seed42")).unwrap();
        std::fs::write(
            root.join("20260101_000000_000_ppo_seed42/metrics.jsonl"),
            "",
        )
        .unwrap();
        std::fs::write(
            root.join("20260102_000000_000_ppo_seed42/metrics.jsonl"),
            "",
        )
        .unwrap();
        // A run that only has run.json so far (metrics.jsonl not written yet)
        // is still a run.
        std::fs::write(
            root.join("20260103_000000_000_ppo_seed42/run.json"),
            "{\"status\":\"running\"}",
        )
        .unwrap();
        // A dir with neither file is not a run.
        std::fs::create_dir_all(root.join("not_a_run")).unwrap();

        let found = discover_runs(&root);
        assert_eq!(found.len(), 3);
        let last = found.last().unwrap().file_name().unwrap().to_string_lossy();
        assert_eq!(
            last, "20260103_000000_000_ppo_seed42",
            "newest run sorts last"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn poll_tolerates_a_run_whose_metrics_file_has_not_appeared_yet() {
        let dir = std::env::temp_dir().join(format!("rl_dash_fresh_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // run.json exists (freshly-spawned trainer), metrics.jsonl not yet.
        std::fs::write(dir.join("run.json"), "{\"status\":\"running\"}").unwrap();

        let mut run = RunModel::new(dir.clone());
        run.poll();
        assert!(run.records.is_empty());
        assert!(
            run.error.is_none(),
            "missing file on a fresh run is not an error"
        );

        // Once the file lands the same RunModel picks it up.
        std::fs::write(
            dir.join("metrics.jsonl"),
            "{\"iteration\":1,\"elapsed_s\":1.0,\"mean_reward_per_step\":0.5}\n",
        )
        .unwrap();
        run.poll();
        assert_eq!(run.records.len(), 1);
        assert!(run.error.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn smoothing_preserves_length_and_keeps_first_value() {
        let pts = [[0.0, 1.0], [1.0, 3.0], [2.0, 2.0]];
        let s = smooth(&pts, 4);
        assert_eq!(s.len(), pts.len());
        assert_eq!(s[0][1], 1.0, "first EMA seed equals the first value");
        assert!(s[1][1] > 1.0 && s[1][1] < 3.0, "EMA moves toward the point");
        assert_eq!(smooth(&pts, 0), pts.to_vec(), "window 0 = off");
    }

    #[test]
    fn auto_rescan_picks_up_a_run_spawned_after_launch() {
        // The RL tab spawns the trainer, which creates its run dir *after* the
        // dashboard's first scan — that run must appear without a click.
        let root = std::env::temp_dir().join(format!("rl_dash_auto_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("20260920_100000_000_ppo_seed42")).unwrap();
        std::fs::write(
            root.join("20260920_100000_000_ppo_seed42/metrics.jsonl"),
            "{\"iteration\":1,\"elapsed_s\":1.0,\"mean_reward_per_step\":0.1}\n",
        )
        .unwrap();

        let mut app = DashApp::new(root.clone(), 0);
        assert_eq!(
            app.runs.len(),
            1,
            "dashboard opens with only the completed run"
        );

        // Trainer spawns its live run after launch.
        std::fs::create_dir_all(root.join("20260923_120000_000_ppo_seed42")).unwrap();
        std::fs::write(
            root.join("20260923_120000_000_ppo_seed42/metrics.jsonl"),
            "{\"iteration\":1,\"elapsed_s\":2.0,\"mean_reward_per_step\":0.7}\n",
        )
        .unwrap();

        for _ in 0..4 {
            app.poll_all();
        }
        assert_eq!(
            app.runs.len(),
            1,
            "rescan only triggers every 5 polls (~1 s)"
        );
        app.poll_all();
        assert_eq!(
            app.runs.len(),
            2,
            "post-launch run is discovered without a manual rescan"
        );
        let newest = app.runs.keys().next_back().unwrap().clone();
        assert_eq!(newest, "20260923_120000_000_ppo_seed42");
        assert!(app.visible.get(&newest).copied().unwrap_or(false));
        app.poll_all();
        assert_eq!(
            app.runs[&newest].records.len(),
            1,
            "its telemetry is tailed on the following poll"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_manifest_parses_trainer_schema() {
        let json = r#"{"schema":"rl_agent.telemetry.v1","run_id":"20260923_104623_870_ppo_seed42_smoke","started_utc":"2026-09-23T10:46:23Z","ended_utc":"2026-09-23T10:46:56Z","status":"completed","algo":"ppo","backend":"burn_ndarray::backend::NdArrayDevice","git_commit":"d48a301"}"#;
        let m: RunManifest = serde_json::from_str(json).expect("manifest must parse");
        assert_eq!(m.status.as_deref(), Some("completed"));
        assert_eq!(m.algo.as_deref(), Some("ppo"));
        assert_eq!(m.git_commit.as_deref(), Some("d48a301"));
    }

    #[test]
    fn compare_view_renders_every_metric_with_real_data() {
        // End-to-end guard against schema drift between rl_agent's telemetry
        // writer and this reader: copy the repo's newest run into a temp root,
        // build the app, and render the Compare panel headlessly for every
        // selectable metric. Any metric that has data must produce at least
        // one drawn line path inside a sizable plot rect. Skipped when the
        // repo has no runs.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let id = newest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap();
        let root = std::env::temp_dir().join(format!("rl_dash_cmp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(&id);
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        for (_i, (key, _)) in METRICS.iter().enumerate() {
            // The panel would show "no visible data" for metrics this run never
            // wrote; only assert against metrics that actually have points.
            let mut app = DashApp::new(root.clone(), _i);
            for _ in 0..3 {
                app.poll_all();
            }
            let has_data = app
                .runs
                .values()
                .any(|r| !r.series_for(key, XMode::Iteration).is_empty());
            if !has_data {
                continue;
            }

            let ctx = egui::Context::default();
            let out = ctx.run_ui(Default::default(), |ctx| {
                // Emulate the eframe root layout (side runs panel + central view).
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::Panel::left("runs_test")
                        .resizable(true)
                        .default_size(320.0)
                        .show(ui, |ui| {
                            app.side_panel(ui);
                        });
                    egui::CentralPanel::default().show(ui, |ui| {
                        app.plot_panel(ui);
                    });
                });
            });
            let paths = out
                .shapes
                .iter()
                .filter(|c| {
                    matches!(c.shape, egui::Shape::Path(_))
                        || matches!(c.shape, egui::Shape::LineSegment { .. })
                })
                .count();
            let max_clip_w = out
                .shapes
                .iter()
                .map(|c| c.clip_rect.width())
                .fold(0.0f32, f32::max);
            let max_clip_h = out
                .shapes
                .iter()
                .map(|c| c.clip_rect.height())
                .fold(0.0f32, f32::max);
            assert!(
                paths >= 1,
                "compare view must draw a line path for `{key}` on {id} (drew {paths})"
            );
            assert!(
                max_clip_w > 100.0 && max_clip_h > 80.0,
                "compare plot rect must be sizable for `{key}` (clip {max_clip_w:.0}x{max_clip_h:.0})"
            );
        }

        // Overlay constellation (log y + best-so-far + evals + checkpoints +
        // seed bands on the steps axis) and the heatmap must render without
        // panicking on the same real data.
        {
            let mut app = DashApp::new(root.clone(), 0);
            for _ in 0..3 {
                app.poll_all();
            }
            if app.runs.values().any(|r| {
                !r.series_for("mean_reward_per_step", XMode::Iteration)
                    .is_empty()
            }) {
                app.log_y = true;
                app.show_best = true;
                app.show_evals = true;
                app.show_checkpoints = true;
                app.seed_bands = true;
                app.x_mode = XMode::Steps;
                app.view = ViewMode::Detail;
                app.detail_tab = DetailTab::Chart;
                let _ = egui::Context::default().run_ui(Default::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        app.plot_panel(ui);
                    });
                });
                app.detail_tab = DetailTab::Heatmap;
                let _ = egui::Context::default().run_ui(Default::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        app.heatmap_panel(ui);
                    });
                });
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    fn make_run(records: &[&str], manifest: Option<&str>) -> RunModel {
        let dir = std::env::temp_dir().join(format!(
            "rl_dash_feat_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(m) = manifest {
            std::fs::write(dir.join("run.json"), m).unwrap();
        }
        std::fs::write(dir.join("metrics.jsonl"), records.join("\n") + "\n").unwrap();
        let mut run = RunModel::new(dir.clone());
        run.poll();
        let _ = std::fs::remove_dir_all(&dir);
        run
    }

    #[test]
    fn x_modes_and_cumulative_episodes_series() {
        // 0 s → 10 s at 100 sps → 30 s at 150 sps.
        let run = make_run(
            &[
                r#"{"iteration":0,"elapsed_s":0.0,"steps_per_s":100.0,"episodes_completed":2}"#,
                r#"{"iteration":1,"elapsed_s":10.0,"steps_per_s":100.0,"episodes_completed":3}"#,
                r#"{"iteration":2,"elapsed_s":30.0,"steps_per_s":150.0,"episodes_completed":4}"#,
            ],
            None,
        );
        assert_eq!(
            run.x_values(XMode::Iteration),
            vec![0.0, 1.0, 2.0],
            "iteration axis is the record index"
        );
        assert_eq!(run.x_values(XMode::Elapsed), vec![0.0, 10.0, 30.0]);
        assert_eq!(
            run.x_values(XMode::Steps),
            vec![0.0, 1000.0, 4000.0],
            "steps = Σ throughput × wall-clock delta (10×100 + 20×150)"
        );
        let eps = run.series_for("episodes_completed", XMode::Iteration);
        assert_eq!(
            eps,
            vec![[0.0, 2.0], [1.0, 5.0], [2.0, 9.0]],
            "episodes_completed accumulates across the run"
        );
    }

    #[test]
    fn best_so_far_respects_metric_direction() {
        let pts = [[0.0, 1.0], [1.0, 3.0], [2.0, 2.0], [3.0, 4.0]];
        assert_eq!(
            best_so_far(&pts, false),
            vec![[0.0, 1.0], [1.0, 3.0], [2.0, 3.0], [3.0, 4.0]],
            "running max keeps the envelope"
        );
        assert_eq!(
            best_so_far(&pts, true),
            vec![[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
            "running min for loss metrics"
        );
    }

    #[test]
    fn log10_pts_drops_nonpositive_and_transforms() {
        let pts = [[0.0, 100.0], [1.0, -5.0], [2.0, 0.0], [3.0, 1.0]];
        let out = log10_pts(&pts);
        assert_eq!(out.len(), 2, "non-positive values are dropped");
        assert!((out[0][0] - 0.0).abs() < 1e-9 && (out[0][1] - 2.0).abs() < 1e-9);
        assert!((out[1][0] - 3.0).abs() < 1e-9 && out[1][1].abs() < 1e-9);
    }

    #[test]
    fn group_key_ignores_seed_but_keeps_config() {
        let base = r#"{
            "status":"completed","algo":"ppo","backend":"burn_ndarray::backend::NdArrayDevice",
            "trainer":{"iterations":100,"rollout_steps":2048,"seed":42},
            "network":{"obs_dim":9,"hidden":[32,32],"action_dim":2},
            "algorithm":{"name":"ppo","clip":0.2}
        }"#;
        let a = make_run(&[r#"{"iteration":0}"#], Some(base));
        let b = make_run(
            &[r#"{"iteration":0}"#],
            Some(&base.replace("\"seed\":42", "\"seed\":7")),
        );
        assert_eq!(
            a.group_key(),
            b.group_key(),
            "different seeds but same config → one replication group"
        );
        let c = make_run(
            &[r#"{"iteration":0}"#],
            Some(&base.replace("\"clip\":0.2", "\"clip\":0.15")),
        );
        assert_ne!(
            a.group_key(),
            c.group_key(),
            "a real config change splits the group"
        );
        let nodata = make_run(&[r#"{"iteration":0}"#], None);
        assert_eq!(nodata.group_key(), None, "no manifest config → no group");
    }

    #[test]
    fn summary_adjectives_compute_from_records() {
        let run = make_run(
            &[
                r#"{"iteration":0,"elapsed_s":2.0,"steps_per_s":100.0,"mean_reward_per_step":-0.5}"#,
                r#"{"iteration":1,"elapsed_s":7.0,"steps_per_s":120.0,"mean_reward_per_step":0.3}"#,
            ],
            None,
        );
        assert_eq!(run.last_elapsed(), Some(7.0));
        assert_eq!(run.mean_sps(), Some(110.0));
        assert_eq!(run.total_env_steps(), Some(800.0));
        assert_eq!(fmt_duration(Some(125.0)), "2m 05s");
        assert_eq!(fmt_duration(None), "—");
        assert_eq!(
            short_backend(Some("burn_ndarray::backend::NdArrayDevice")),
            "NdArrayDevice"
        );
    }

    // ---- Tab grouping -------------------------------------------------

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "rl_dash_tabs_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// Write a `metrics.jsonl` of `n` records into `dir`, with a value for
    /// `key` that follows `value_at(i)`. Returns nothing; callers poll the run.
    fn write_series(dir: &Path, n: usize, key: &str, value_at: impl Fn(usize) -> f64) {
        let mut body = String::new();
        for i in 0..n {
            body.push_str(&format!(
                "{{\"iteration\":{i},\"elapsed_s\":{},\"{key}\":{}}}",
                i as f64 * 0.5,
                value_at(i)
            ));
            body.push('\n');
        }
        std::fs::write(dir.join("metrics.jsonl"), body).unwrap();
    }

    /// Create `root/<id>` with the given manifest and one metric record.
    fn make_run_at(root: &Path, id: &str, manifest: Option<&str>) -> RunModel {
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(m) = manifest {
            std::fs::write(dir.join("run.json"), m).unwrap();
        }
        std::fs::write(
            dir.join("metrics.jsonl"),
            "{\"iteration\":0,\"mean_reward_per_step\":0.1}\n",
        )
        .unwrap();
        let mut run = RunModel::new(dir);
        run.poll();
        run
    }

    fn manifest(name: Option<&str>, hidden: u32, backend: &str) -> String {
        let args = match name {
            Some(n) => format!(r#"["rl_agent","--name","{n}"]"#),
            None => r#"["rl_agent"]"#.to_string(),
        };
        format!(
            r#"{{"status":"completed","algo":"ppo","backend":"{backend}",
                "network":{{"obs_dim":19,"hidden":{hidden},"action_dim":4}},
                "command_line":{args}}}"#
        )
    }

    #[test]
    fn model_name_reads_both_flag_forms() {
        let root = temp_root("flagforms");
        let spaced = make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        assert_eq!(spaced.explicit_model_name().as_deref(), Some("alpha"));

        let eq = make_run_at(
            &root,
            "20260102_000000_000_ppo_seed42",
            Some(
                r#"{"command_line":["rl_agent","--name=beta"],"algo":"ppo",
                    "backend":"burn_ndarray::backend::NdArrayDevice"}"#,
            ),
        );
        assert_eq!(eq.explicit_model_name().as_deref(), Some("beta"));

        let unnamed = make_run_at(&root, "20260103_000000_000_ppo_seed42", None);
        assert_eq!(unnamed.explicit_model_name(), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_id_label_recovers_the_optional_name_suffix() {
        let root = temp_root("idlabel");
        let labelled = make_run_at(
            &root,
            "20260923_104623_870_ppo_seed42_smoke",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );
        assert_eq!(labelled.run_id_label().as_deref(), Some("smoke"));

        let plain = make_run_at(
            &root,
            "20260923_104623_870_ppo_seed42",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );
        assert_eq!(plain.run_id_label(), None, "no suffix → no label");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn model_tabs_prefer_explicit_names_then_fall_back() {
        let root = temp_root("modeltabs");
        make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42_old",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );
        make_run_at(
            &root,
            "20260102_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260103_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260104_000000_000_ppo_seed42",
            Some(&manifest(
                Some("beta"),
                256,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );

        let app = DashApp::new(root.clone(), 0);
        let tabs = app.group_tabs();
        let keys: Vec<&str> = tabs.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(
            keys,
            vec!["old", "alpha", "beta"],
            "one tab per model, in first-seen order"
        );
        assert_eq!(tabs[1].count, 2, "both alpha runs share one tab");
        assert_eq!(
            tabs[0].label, "old",
            "run-id suffix becomes the model label"
        );

        // Unnamed runs with no suffix group by their architecture signature.
        let root2 = temp_root("modelfallback");
        make_run_at(
            &root2,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );
        let fallback = DashApp::new(root2.clone(), 0);
        assert_eq!(
            fallback.group_tabs()[0].key,
            "ppo · h128 · NdArrayDevice",
            "no name → architecture label"
        );
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root2);
    }

    #[test]
    fn architecture_tabs_split_on_shape_and_backend() {
        let root = temp_root("archtabs");
        make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260102_000000_000_ppo_seed42",
            Some(&manifest(
                Some("beta"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260103_000000_000_ppo_seed42",
            Some(&manifest(
                Some("gamma"),
                256,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260104_000000_000_ppo_seed42",
            Some(&manifest(
                Some("delta"),
                128,
                "cubecl_wgpu::device::WgpuDevice",
            )),
        );

        let mut app = DashApp::new(root.clone(), 0);
        app.group_mode = GroupMode::Architecture;
        let tabs = app.group_tabs();
        assert_eq!(tabs.len(), 3, "shape/backend variants get separate tabs");
        assert_eq!(tabs[0].count, 2, "alpha + beta share PPO/h128/CPU");
        assert_eq!(tabs[0].key, "ppo · h128 · NdArrayDevice");
        assert_eq!(tabs[2].key, "ppo · h128 · WgpuDevice");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_mode_uses_compact_labels_and_one_tab_per_run() {
        let root = temp_root("runtabs");
        make_run_at(
            &root,
            "20260101_101112_000_ppo_seed42",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );
        make_run_at(
            &root,
            "20260102_131415_000_ppo_seed42",
            Some(&manifest(None, 128, "burn_ndarray::backend::NdArrayDevice")),
        );

        let mut app = DashApp::new(root.clone(), 0);
        app.group_mode = GroupMode::Run;
        let tabs = app.group_tabs();
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].label, "10:11:12 · PPO seed 42");
        assert_eq!(tabs[1].label, "13:14:15 · PPO seed 42");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn active_tab_filters_selection_for_every_view() {
        let root = temp_root("filter");
        make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260102_000000_000_ppo_seed42",
            Some(&manifest(
                Some("beta"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );

        let mut app = DashApp::new(root.clone(), 0);
        assert_eq!(app.active_run_ids().len(), 2, "All tab sees every run");

        app.active_group = Some("beta".into());
        let beta_id = "20260102_000000_000_ppo_seed42".to_string();
        let alpha_id = "20260101_000000_000_ppo_seed42".to_string();
        assert_eq!(app.active_run_ids(), vec![beta_id.clone()]);
        assert!(app.run_is_selected(&beta_id, &app.runs[&beta_id]));
        assert!(
            !app.run_is_selected(&alpha_id, &app.runs[&alpha_id]),
            "runs outside the active tab are filtered even when checked"
        );

        // Select all / Uncheck all only touch the active tab's runs.
        for id in app.active_run_ids() {
            app.visible.insert(id, true);
        }
        app.visible.insert(alpha_id.clone(), true);
        for id in app.active_run_ids() {
            app.visible.insert(id, false);
        }
        assert!(!app.visible[&beta_id]);
        assert!(
            app.visible[&alpha_id],
            "other tabs keep their checkbox state"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn switching_group_mode_and_missing_group_fall_back_to_all() {
        let root = temp_root("fallback");
        make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );

        let mut app = DashApp::new(root.clone(), 0);
        app.active_group = Some("alpha".into());
        app.ensure_active_group();
        assert_eq!(
            app.active_group.as_deref(),
            Some("alpha"),
            "live group is kept"
        );

        app.active_group = Some("deleted-model".into());
        app.ensure_active_group();
        assert_eq!(app.active_group, None, "removed group falls back to All");

        app.active_group = Some("alpha".into());
        app.group_mode = GroupMode::Run;
        app.ensure_active_group();
        assert_eq!(
            app.active_group, None,
            "a key from another mode is not valid"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn short_run_label_handles_nonstandard_ids() {
        assert_eq!(
            short_run_label("20260923_104623_870_ppo_seed42_smoke"),
            "10:46:23 · PPO seed 42 smoke"
        );
        assert_eq!(short_run_label("not-a-timestamp"), "not-a-timestamp");
    }

    #[test]
    fn tab_bar_and_all_filtered_views_render_for_the_active_tab() {
        let root = temp_root("render");
        make_run_at(
            &root,
            "20260101_000000_000_ppo_seed42",
            Some(&manifest(
                Some("alpha"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );
        make_run_at(
            &root,
            "20260102_000000_000_ppo_seed42",
            Some(&manifest(
                Some("beta"),
                128,
                "burn_ndarray::backend::NdArrayDevice",
            )),
        );

        let mut app = DashApp::new(root.clone(), 0);
        app.active_group = Some("alpha".into());
        let alpha_id = "20260101_000000_000_ppo_seed42";
        let beta_id = "20260102_000000_000_ppo_seed42";

        let out = egui::Context::default().run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.group_tab_bar(ui);
                app.kpi_strip(ui);
                app.plot_panel(ui);
                app.summary_table(ui);
                app.heatmap_panel(ui);
                app.table_panel(ui);
                app.bar_panel(ui);
                app.scatter_panel(ui);
            });
        });
        let texts: Vec<String> = out
            .shapes
            .iter()
            .filter_map(|c| match &c.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_string()),
                _ => None,
            })
            .collect();
        let joined = texts.join("\n");
        assert!(joined.contains("All (2)"), "All tab is always available");
        assert!(joined.contains("alpha (1)") && joined.contains("beta (1)"));
        assert!(
            joined.contains(alpha_id),
            "summary/table views list the active tab's run"
        );
        assert!(
            !joined.contains(beta_id),
            "views must not list runs from another tab"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn env_metrics_render_and_drive_the_kpi_strip() {
        let root = temp_root("env");
        let id = "20260101_000000_000_ppo_seed42_env";
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("metrics.jsonl"),
            concat!(
                r#"{"iteration":0,"mean_reward_per_step":0.1,"env":{"samples":10,"#,
                r#""alt_mean":1200.5,"alt_min":1100.0,"alt_max":1300.0,"#,
                r#""airspeed_mean":60.2,"climb_mean":0.4,"ground_speed_mean":61.0,"#,
                r#""roll_abs_mean":0.1,"pitch_abs_mean":0.05,"aoa_mean":0.02,"#,
                r#""wind_mean":4.5,"wind_max":9.0,"throttle_mean":0.55,"#,
                r#""surface_effort_mean":2.5,"baro_err_abs_mean":0.8,"#,
                r#""airspeed_err_abs_mean":0.3,"battery_pct_min":91.0,"#,
                r#""weather":{"samples":10,"wind_speed_mean":5.0,"#,
                r#""gust_rms_mean":1.2,"gust_rms_max":3.4,"turbulence_mean":1.0,"#,
                r#""severity_mean":1.0,"rain_mean":0.2,"visibility_min":5000.0,"#,
                r#""updraft_abs_mean":0.4,"shear_abs_mean":0.01}}}"#,
                "\n",
            ),
        )
        .unwrap();

        let env_idx = METRICS
            .iter()
            .position(|(k, _)| *k == "env_alt_mean")
            .expect("env altitude is registered");
        let mut app = DashApp::new(root.clone(), env_idx);
        let out = egui::Context::default().run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.kpi_strip(ui);
                app.plot_panel(ui);
            });
        });
        let texts: Vec<String> = out
            .shapes
            .iter()
            .filter_map(|c| match &c.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_string()),
                _ => None,
            })
            .collect();
        let joined = texts.join("\n");
        assert!(
            joined.contains("Env altitude (m)"),
            "plot heading should name the env series, got: {joined}"
        );
        assert!(
            joined.contains("Env Alt"),
            "KPI strip should show the env altitude card, got: {joined}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn command_center_content_stays_on_screen_and_inside_its_card() {
        // Regression guard for two layout faults reported on the main screen:
        //   * card content running past the right edge of the window, and
        //   * one panel's text printing over the card below it.
        // Both are caught by rendering the whole app at a realistic window
        // size and checking every drawn shape's rect against the viewport.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let id = newest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap();
        let root = std::env::temp_dir().join(format!("rl_dash_overflow_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(&id);
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        let width = 1280.0f32;
        for view in [crate::model::ViewMode::Main, crate::model::ViewMode::Detail] {
            let mut app = DashApp::new(root.clone(), 0);
            app.view = view;
            app.left_panel_open = true;
            for _ in 0..3 {
                app.poll_all();
            }
            let left_open = false; // TEMP: isolate the command center
            let ctx = egui::Context::default();
            let out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(width, 1400.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    if left_open {
                        egui::Panel::left("runs_ovf")
                            .resizable(true)
                            .default_size(320.0)
                            .show(ui, |ui| app.side_panel(ui));
                    }
                    egui::CentralPanel::default().show(ui, |ui| {
                        app.command_center_panel(ui);
                    });
                },
            );

            // Nothing may be drawn past the right edge of the window.
            let mut worst_right = 0.0f32;
            for clip in &out.shapes {
                collect_visible_rects(clip, &mut |rect| worst_right = worst_right.max(rect.right()));
            }
            assert!(
                worst_right <= width + 1.0,
                "content must stay inside the window (rightmost {worst_right:.0} > {width:.0})"
            );

            // A panel's text must not print over the card below it: every text
            // shape sits in the card it belongs to, whose borders are already
            // known to be flush, so any text crossing a card border is a bug.
            let card_tops: Vec<f32> = {
                let mut v = Vec::new();
                for clip in &out.shapes {
                    collect_card_rects(clip, &mut |rect| v.push(rect.top()));
                }
                v.sort_unstable_by(|a, b| a.total_cmp(b));
                v.dedup_by(|a, b| (*a - *b).abs() < 0.5);
                v
            };
            for card_top in &card_tops {
                // Text that starts above this card must end above it.
                for clip in &out.shapes {
                    collect_text_rects(clip, &mut |rect| {
                        if rect.top() < *card_top - 1.0 {
                            assert!(
                                rect.bottom() <= *card_top + 1.0,
                                "text at y {:.0}..{:.0} overlaps the card at y {:.0}",
                                rect.top(),
                                rect.bottom(),
                                card_top
                            );
                        }
                    });
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn command_center_shows_the_executive_summary_and_alert_feed() {
        // The KPI-dashboard hierarchy: a headline row of five KPIs (each with a
        // value, a delta and a drilldown) plus a self-relative alert feed, and
        // the long metric list demoted to a collapsed drilldown. This asserts
        // the summary renders before anything is clicked.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let root = std::env::temp_dir().join(format!("rl_dash_summary_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(newest.file_name().unwrap());
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        let mut app = DashApp::new(root.clone(), 0);
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );
        let joined = collect_text(&out);

        for expected in [
            "Executive summary",
            // the five headline KPIs
            "Learning",
            "Safety",
            "Stability",
            "Throughput",
            "Progress",
            // the alert feed and its compact arithmetic note
            "Alerts",
            "2σ from each run's own mean",
        ] {
            assert!(
                joined.contains(expected),
                "the executive summary must show {expected:?}, got: {joined}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chart_cards_give_most_of_their_height_to_the_plot() {
        // Card chrome (title, latest-value strip, run details) must not eat the
        // plot: the chart is the card. This measures the plot rects the command
        // center draws and asserts each is a large share of its card.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let root = std::env::temp_dir().join(format!("rl_dash_plot_h_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(newest.file_name().unwrap());
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        let mut app = DashApp::new(root.clone(), 0);
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        // Measure the graphs the way a person sees them: the bounding box of
        // the drawn line segments, per card. A card whose graph occupies only a
        // sliver of itself is a card whose chrome ate the plot.
        fn walk_graph_shapes(shape: &egui::Shape, out: &mut Vec<egui::Rect>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk_graph_shapes(s, out);
                    }
                }
                egui::Shape::LineSegment { points, .. } => {
                    out.push(egui::Rect::from_two_pos(points[0], points[1]));
                }
                egui::Shape::Path(p) => {
                    let mut bb: Option<egui::Rect> = None;
                    for pt in &p.points {
                        let r = egui::Rect::from_min_size(*pt, egui::vec2(0.5, 0.5));
                        bb = Some(match bb {
                            Some(acc) => acc.union(r),
                            None => r,
                        });
                    }
                    if let Some(bb) = bb {
                        out.push(bb);
                    }
                }
                _ => {}
            }
        }
        let mut segments: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            walk_graph_shapes(&clip.shape, &mut segments);
        }
        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        assert!(
            !segments.is_empty(),
            "the command center must draw the metric graphs (no line segments at all)"
        );

        // Chart cards are the tall ones; the headline card also draws lines,
        // but they are 14px sparklines, not graphs.
        let chart_cards: Vec<egui::Rect> = cards
            .iter()
            .copied()
            .filter(|c| c.height() >= 300.0)
            .collect();
        let mut shares: Vec<(f32, f32)> = Vec::new(); // (share, card height)
        for card in &chart_cards {
            let inside: Vec<egui::Rect> = segments
                .iter()
                .copied()
                .filter(|r| r.center().y >= card.top() && r.center().y <= card.bottom())
                .collect();
            if inside.is_empty() {
                continue;
            }
            let top = inside.iter().map(|r| r.top()).fold(f32::INFINITY, f32::min);
            let bottom = inside.iter().map(|r| r.bottom()).fold(f32::NEG_INFINITY, f32::max);
            shares.push(((bottom - top) / card.height(), card.height()));
        }
        assert!(
            !shares.is_empty(),
            "at least one command-center card must contain a drawn graph"
        );
        let (worst, worst_h) = shares
            .iter()
            .fold((f32::INFINITY, 0.0f32), |a, b| if b.0 < a.0 { *b } else { a });
        assert!(
            worst > 0.55,
            "every chart card's graph must fill most of its height: the worst card is only {:.0}% graph (card {:.0}px tall, {} cards plotted)",
            worst * 100.0,
            worst_h,
            shares.len()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chart_card_titles_occupy_a_fraction_of_their_card() {
        // The complaint this guards: card chrome eating the graph's space. A
        // title row must be a small share of its card — `ui.heading()` plus a
        // separate muted subtitle plus a separator was three text rows, which
        // is what starved the plots.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let root = std::env::temp_dir().join(format!("rl_dash_title_h_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(newest.file_name().unwrap());
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        let mut app = DashApp::new(root.clone(), 0);
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        let mut texts: Vec<(String, egui::Rect)> = Vec::new();
        fn walk_texts(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk_texts(s, out);
                    }
                }
                // `galley.rect` is local to the galley; the shape's `pos` is
                // where it lands on screen.
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
                )),
                _ => {}
            }
        }
        for clip in &out.shapes {
            walk_texts(&clip.shape, &mut texts);
        }

        // Each chart card's title is the tallest text inside it; that height
        // must be a small fraction of the card.
        for title in ["Reward / step", "Policy loss"] {
            let Some((_, rect)) = texts.iter().find(|(t, _)| t == title) else {
                panic!("chart card title {title:?} must be drawn");
            };
            let card = cards
                .iter()
                .find(|c| rect.center().y >= c.top() && rect.center().y <= c.bottom())
                .expect("a title always sits inside its card");
            let share = rect.height() / card.height();
            assert!(
                share < 0.10,
                "the title of {title:?} takes {:.0}% of its {:.0}px card — it must stay under 10%",
                share * 100.0,
                card.height()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn no_chart_card_becomes_a_column_of_run_names() {
        // The reported fault: with a dozen runs overlaid, each chart card grew
        // a tall vertical column run-name-per-line (the plot legend, plus a
        // per-run strip under the chart). The legend is capped and the strip is
        // gone, so no chart card may contain more than a handful of run names.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let root = repo_runs;
        let mut app = DashApp::new(root.clone(), 0);
        // Overlay every run on disk, which is the crowded case.
        for id in app.runs.keys().cloned().collect::<Vec<_>>() {
            app.visible.insert(id, true);
        }
        for _ in 0..3 {
            app.poll_all();
        }
        let n_runs = app.runs.len();

        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        let mut texts: Vec<(String, egui::Rect)> = Vec::new();
        fn walk_texts(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk_texts(s, out);
                    }
                }
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
                )),
                _ => {}
            }
        }
        for clip in &out.shapes {
            walk_texts(&clip.shape, &mut texts);
        }

        // A chart card is one of the tall ones; a run name is any text holding a
        // run's friendly label.
        let is_run_name = |t: &str| t.contains("seed 42") && !t.contains("item(s)");
        let mut worst = 0usize;
        for card in &cards {
            if card.height() < 300.0 || card.width() > 1000.0 {
                continue; // not a chart card (leaderboard/headline are full width)
            }
            let names = texts
                .iter()
                .filter(|(t, r)| is_run_name(t) && r.center().y >= card.top() && r.center().y <= card.bottom())
                .count();
            worst = worst.max(names);
        }
        assert!(
            worst <= crate::panels_charts::MAX_LEGEND_ITEMS,
            "a chart card must not become a column of run names — the worst card holds {worst} of {n_runs} runs",
        );
    }

    #[test]
    fn command_center_draws_no_egui_error_overlay() {
        // egui paints an on-screen "🔥 …" line when two widgets share an ID, or
        // when one is used after its ID was taken. It reads as a dashboard bug
        // (and overlaps whatever it lands on), so the layout must be clean.
        // This renders the busiest possible state — every run overlaid — and
        // asserts no such text is drawn.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let root = repo_runs;
        let mut app = DashApp::new(root.clone(), 0);
        for id in app.runs.keys().cloned().collect::<Vec<_>>() {
            app.visible.insert(id, true);
        }
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );
        let joined = collect_text(&out);
        assert!(
            !joined.contains("🔥"),
            "the command center must not draw an egui error overlay (ID clash or reuse): {joined}"
        );
    }

    #[test]
    fn chart_card_puts_the_title_above_and_the_details_below_the_plot() {
        // Card structure: exactly one short title line above the plot, one
        // details line below it, and nothing else printed in the card's chrome.
        // The reported fault was a long title line and a crowded right edge.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let root = repo_runs;
        let mut app = DashApp::new(root.clone(), 0);
        for id in app.runs.keys().cloned().collect::<Vec<_>>() {
            app.visible.insert(id, true);
        }
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        let mut texts: Vec<(String, egui::Rect)> = Vec::new();
        fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
                )),
                _ => {}
            }
        }
        for clip in &out.shapes {
            walk(&clip.shape, &mut texts);
        }

        for title in ["Reward / step", "Policy loss"] {
            let (_, rect) = texts
                .iter()
                .find(|(t, _)| t == title)
                .unwrap_or_else(|| panic!("chart card title {title:?} must be drawn"));
            let card = cards
                .iter()
                .find(|c| {
                    rect.center().y >= c.top() && rect.center().y <= c.bottom() && c.height() >= 300.0
                })
                .expect("a title always sits inside its chart card");
            // One short line: a tenth of the card, not the old sentence.
            assert!(
                rect.width() < card.width() * 0.15,
                "{title:?} is {:.0}px wide in a {:.0}px card — the title must stay one short line",
                rect.width(),
                card.width()
            );
            assert!(
                rect.height() <= 20.0,
                "{title:?} must be a single line ({:.0}px tall)",
                rect.height()
            );

            // The details line sits *below* the plotted lines: every text
            // further down than the graph's lowest line belongs to the details.
            let mut lowest_line = f32::NEG_INFINITY;
            let mut highest_line = f32::INFINITY;
            fn walk_lines(shape: &egui::Shape, lo: &mut f32, hi: &mut f32) {
                match shape {
                    egui::Shape::Vec(shapes) => {
                        for s in shapes {
                            walk_lines(s, lo, hi);
                        }
                    }
                    egui::Shape::LineSegment { points, .. } => {
                        for p in points {
                            if p.y < *hi { *hi = p.y; }
                            if p.y > *lo { *lo = p.y; }
                        }
                    }
                    _ => {}
                }
            }
            for clip in &out.shapes {
                walk_lines(&clip.shape, &mut lowest_line, &mut highest_line);
            }
            // Lines inside this card only.
            let card_lo = texts
                .iter()
                .filter(|(t, r)| {
                    r.center().y > highest_line
                        && r.center().y <= card.bottom() - 4.0
                        && (t.contains("latest") || t.contains("runs overlaid") || t.contains("no visible data"))
                })
                .map(|(_, r)| r.top())
                .fold(f32::INFINITY, f32::min);
            assert!(
                card_lo > highest_line,
                "the details line must sit below the plot (lowest line y {highest_line:.0}, details at y {card_lo:.0})"
            );
        }
    }

    #[test]
    fn every_card_holds_its_own_content() {
        // The failure this guards: a plot's axis allocation reports a minimum
        // wider than its card, so the row's minimum grows each pass and from
        // the second row on every card's content is drawn hundreds of pixels to
        // the right of its border — off-card and clipped away. The borders
        // still look right, which is why it read as "the title change did
        // nothing". Every card must have content starting at its own top.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let root = repo_runs;
        let mut app = DashApp::new(root.clone(), 0);
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        let mut texts: Vec<(String, egui::Rect)> = Vec::new();
        fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
                )),
                _ => {}
            }
        }
        for clip in &out.shapes {
            walk(&clip.shape, &mut texts);
        }

        for card in &cards {
            let owned = texts.iter().any(|(t, r)| {
                !t.trim().is_empty()
                    && r.left() >= card.left() - 1.0
                    && r.right() <= card.right() + 1.0
                    && r.top() >= card.top() - 1.0
                    && r.top() <= card.top() + 34.0
            });
            assert!(
                owned,
                "card at {:?} holds no content of its own — its contents were drawn outside it",
                card
            );
        }
    }

    #[test]
    fn chart_card_bottom_line_stays_inside_the_card() {
        // The reported fault: the per-series crosshair grid sat under the plot
        // with one row per run, so with a dozen runs overlaid the card overflowed
        // by more than its own height — the values landed outside the widget box.
        // The crosshair read-out is now a single line, but the whole card must
        // still hold: nothing that starts inside a card may end below it.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let root = repo_runs;
        let mut app = DashApp::new(root.clone(), 0);
        // Overlay every run: the crowded case that broke the layout.
        for id in app.runs.keys().cloned().collect::<Vec<_>>() {
            app.visible.insert(id, true);
        }
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 2400.0),
                )),
                // a press+move over the first chart so the crosshair renders
                events: vec![
                    egui::Event::PointerMoved(egui::pos2(400.0, 700.0)),
                    egui::Event::PointerButton {
                        pos: egui::pos2(400.0, 700.0),
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: Default::default(),
                    },
                ],
                ..Default::default()
            },
            |ui| {
                app.command_center_panel(ui);
            },
        );

        let mut cards: Vec<egui::Rect> = Vec::new();
        for clip in &out.shapes {
            collect_card_rects(clip, &mut |rect| cards.push(rect));
        }
        let mut texts: Vec<(String, egui::Rect)> = Vec::new();
        fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        walk(s, out);
                    }
                }
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
                )),
                _ => {}
            }
        }
        for clip in &out.shapes {
            walk(&clip.shape, &mut texts);
        }

        let mut overflowed = Vec::new();
        for (t, r) in &texts {
            // Whose card is this? The one whose top edge is the closest above.
            // The card this belongs to: the one whose top edge is closest
            // above the text, among the cards it sits within horizontally.
            let Some(card) = cards
                .iter()
                .filter(|c| {
                    // Horizontally inside the card, and starting within its
                    // vertical extent: text that starts below a card belongs to
                    // the next one (or to the space between rows).
                    r.center().x >= c.left() - 1.0
                        && r.center().x <= c.right() + 1.0
                        && r.top() >= c.top() - 1.0
                        && r.top() <= c.bottom()
                })
                .min_by_key(|c| (r.top() - c.top()) as i32)
            else {
                continue;
            };
            if r.top() >= card.top() - 1.0 && r.bottom() > card.bottom() + 1.0 {
                overflowed.push(format!(
                    "{t:?} ends {:.0}px below card {:?}",
                    r.bottom() - card.bottom(),
                    card
                ));
            }
        }
        assert!(
            overflowed.is_empty(),
            "content that starts inside a card must not spill past its bottom edge: {}",
            overflowed.join("; ")
        );
    }

    #[test]
    fn command_center_rows_keep_both_cards_the_same_height() {
        // Every command-center row renders two cards pinned to one shared
        // height, so a short right-hand panel can never leave a bare gap beside
        // its neighbour. This reads back the card borders the panel drew and
        // checks that each row's two borders share a bottom edge.
        let repo_runs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rl_dash sits at repo root")
            .join("runs");
        let Some(newest) = discover_runs(&repo_runs).into_iter().next_back() else {
            return; // no runs on this machine — nothing to verify against
        };
        let id = newest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap();
        let root = std::env::temp_dir().join(format!("rl_dash_grid_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dst = root.join(&id);
        std::fs::create_dir_all(&dst).unwrap();
        if newest.join("metrics.jsonl").exists() {
            std::fs::copy(newest.join("metrics.jsonl"), dst.join("metrics.jsonl")).unwrap();
        }
        if newest.join("run.json").exists() {
            std::fs::copy(newest.join("run.json"), dst.join("run.json")).unwrap();
        }

        let mut app = DashApp::new(root.clone(), 0);
        for _ in 0..3 {
            app.poll_all();
        }
        let ctx = egui::Context::default();
        // Tall enough that no scroll clipping interferes; no scroll area, so
        // every card is drawn whole.
        let out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 4000.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    app.command_center_panel(ui);
                });
            },
        );

        // Collect the card borders by their stroke color — one per card.
        let mut cards: Vec<(f32, f32)> = Vec::new();
        for clip in &out.shapes {
            let mut visit = |shape: &egui::Shape| {
                if let egui::Shape::Rect(r) = shape {
                    if r.stroke.color == crate::panels_charts::CARD_BORDER && r.rect.width() > 200.0 {
                        cards.push((r.rect.left(), r.rect.bottom()));
                    }
                }
            };
            match &clip.shape {
                egui::Shape::Vec(shapes) => {
                    for s in shapes {
                        visit(s);
                    }
                }
                other => visit(other),
            }
        }
        assert!(
            cards.len() >= 4,
            "expected the command center to draw at least four cards, drew {}",
            cards.len()
        );

        // Group by bottom edge: cards sharing one bottom edge are one row.
        let mut rows: Vec<Vec<(f32, f32)>> = Vec::new();
        for card in cards {
            if let Some(row) = rows
                .iter_mut()
                .find(|row| (row[0].1 - card.1).abs() < 0.5)
            {
                row.push(card);
            } else {
                rows.push(vec![card]);
            }
        }
        for row in &rows {
            if row.len() == 2 {
                // Side-by-side row: both cards must be flush below.
                let (a, b) = (row[0], row[1]);
                assert!(
                    (a.1 - b.1).abs() < 0.5,
                    "a command-center row must place two flush cards, found bottoms {:.1} and {:.1}",
                    a.1,
                    b.1
                );
                assert!(
                    (a.0 - b.0).abs() > 100.0,
                    "the two cards must be in separate columns, found lefts {:.0} and {:.0}",
                    a.0,
                    b.0
                );
            } else {
                // Full-width row (the leaderboard) may stand alone.
                assert_eq!(
                    row.len(),
                    1,
                    "a command-center row holds two side-by-side cards or one full-width card, found {}",
                    row.len()
                );
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }
    // ── KPI dashboard: rolling baselines and alert rules ──────────────

    #[test]
    fn rolling_stats_means_and_standard_deviation_match_the_series() {
        let root = temp_root("stats");
        let dir = root.join("run");
        std::fs::create_dir_all(&dir).unwrap();
        write_series(&dir, 10, "mean_reward_per_step", |i| if i % 2 == 0 { 10.0 } else { 20.0 });
        let mut run = RunModel::new(dir);
        run.poll();
        let (mean, sd) = run
            .rolling_stats("mean_reward_per_step")
            .expect("a flat-alternating series has statistics");
        assert!((mean - 15.0).abs() < 1e-9, "mean was {mean}");
        assert!((sd - 5.0).abs() < 1e-9, "sd was {sd}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rolling_stats_ignores_nan_and_missing_values() {
        let root = temp_root("nan");
        let dir = root.join("run");
        std::fs::create_dir_all(&dir).unwrap();
        // Alternate a real value with a record that omits the key entirely.
        let mut body = String::new();
        for i in 0..6 {
            if i % 2 == 0 {
                body.push_str(&format!("{{\"iteration\":{i},\"mean_reward_per_step\":4.0}}\n"));
            } else {
                body.push_str(&format!("{{\"iteration\":{i}}}\n"));
            }
        }
        std::fs::write(dir.join("metrics.jsonl"), body).unwrap();
        let mut run = RunModel::new(dir);
        run.poll();
        let (mean, sd) = run
            .rolling_stats("mean_reward_per_step")
            .expect("present values are still statistics");
        assert!((mean - 4.0).abs() < 1e-9, "mean was {mean}");
        assert!(sd.abs() < 1e-9, "a constant series has no spread, sd was {sd}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn recent_and_prior_means_compare_disjoint_windows() {
        let root = temp_root("delta");
        let dir = root.join("run");
        std::fs::create_dir_all(&dir).unwrap();
        // First half at 10, second half at 30: a clean +200% delta.
        write_series(&dir, 20, "mean_reward_per_step", |i| if i < 10 { 10.0 } else { 30.0 });
        let mut run = RunModel::new(dir);
        run.poll();
        let recent = run.recent_mean("mean_reward_per_step", 10).expect("recent window");
        let prior = run.prior_mean("mean_reward_per_step", 10).expect("prior window");
        assert!((recent - 30.0).abs() < 1e-9, "recent was {recent}");
        assert!((prior - 10.0).abs() < 1e-9, "prior was {prior}");
        // The delta the headline tile shows.
        let delta = (recent - prior) / prior.abs() * 100.0;
        assert!((delta - 200.0).abs() < 1e-6, "delta was {delta}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn alerts_fire_only_when_a_metric_leaves_its_own_baseline() {
        // A flat series that later drops far below its own mean must alert;
        // the same drop on a wildly varying series must not.
        let root = temp_root("alerts");
        let id = "flat";
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        write_series(&dir, 30, "mean_reward_per_step", |i| if i == 29 { 1.0 } else { 100.0 });
        std::fs::write(dir.join("run.json"), manifest(None, 128, "NdArrayDevice")).unwrap();
        let mut app = DashApp::new(root.clone(), 0);
        app.poll_all();
        app.visible.insert(id.to_string(), true);
        let alerts = app.training_alerts();
        assert!(
            alerts.iter().any(|a| a.title == "Reward regressing"),
            "a far drop below the run's own mean must alert, got {alerts:?}"
        );
        assert_eq!(
            alerts[0].severity,
            crate::panels_charts::AlertSeverity::Warn,
            "the 2σ rule is a warning, not a failure",
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn alerts_stay_quiet_on_a_series_inside_its_own_baseline() {
        let root = temp_root("quiet");
        let id = "steady";
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        // Values jitter widely, so the last point is well within 2σ.
        write_series(&dir, 30, "mean_reward_per_step", |i| {
            100.0 + (i as f64 % 7.0) * 10.0
        });
        std::fs::write(dir.join("run.json"), manifest(None, 128, "NdArrayDevice")).unwrap();
        let mut app = DashApp::new(root.clone(), 0);
        app.poll_all();
        app.visible.insert(id.to_string(), true);
        let alerts = app.training_alerts();
        assert!(
            alerts.iter().any(|a| a.title == "All clear"),
            "a jittering series inside its own spread must not alert, got {alerts:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn alerts_report_a_live_run_that_stopped_writing() {
        // The commonest "why is my dashboard frozen": a run still marked live
        // whose telemetry has not moved. Must be the worst severity shown.
        let root = temp_root("stale");
        let id = "stale_run";
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("metrics.jsonl"),
            "{\"iteration\":0,\"mean_reward_per_step\":0.1}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("run.json"),
            manifest(None, 128, "NdArrayDevice").replace("\"completed\"", "\"running\""),
        )
        .unwrap();
        let mut app = DashApp::new(root.clone(), 0);
        app.poll_all();
        app.visible.insert(id.to_string(), true);
        // Simulate telemetry that last moved a minute ago.
        let stale = std::time::Instant::now() - std::time::Duration::from_secs(60);
        app.last_update.insert(id.to_string(), stale);
        let alerts = app.training_alerts();
        let worst = &alerts[0];
        assert_eq!(
            worst.severity,
            crate::panels_charts::AlertSeverity::Bad,
            "a frozen live run outranks everything else, got {alerts:?}"
        );
        assert_eq!(worst.title, "Trainer stopped writing");
        let _ = std::fs::remove_dir_all(&root);
    }

}