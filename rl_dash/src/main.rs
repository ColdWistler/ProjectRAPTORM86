//! `rl_dash` — a native desktop dashboard for `rl_agent` training telemetry.
//!
//! Reads the same per-run files the trainer writes
//! (`runs/<run_id>/run.json` + `runs/<run_id>/metrics.jsonl`, see
//! `rl_agent/src/telemetry.rs`), live-follows the newest run while
//! training runs, and lets you overlay any number of runs for comparison.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use gpui::{
    div, prelude::*, px, size, App, Application, Bounds, Context, Window, WindowBounds,
    WindowOptions,
};

#[cfg(test)]
use std::path::Path;
#[cfg(test)]
use std::time::{Duration, SystemTime};

// TODO(port, Task 2+): re-enable full UI modules after GPUI port.
// mod explain;
// mod flight;
mod model;
mod state;
mod worker;
// mod app;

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
    ("mission_captures", "Mission captures"),
    ("mission_returns", "Mission returns"),
    ("mission_successes", "Mission successes"),
    ("alt_err", "Eval alt err (m)"),
    ("spd_err", "Eval spd err (m/s)"),
    ("eval_reward", "Eval mean reward"),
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
    ("weather_wind_speed_mean", "Weather wind (m/s)"),
    ("weather_gust_rms_max", "Weather gust max (m/s)"),
    ("weather_turbulence_mean", "Weather turbulence"),
    ("weather_severity_mean", "Weather severity"),
    ("weather_visibility_min", "Weather visibility (m)"),
];

pub(crate) const POLL_MS: u64 = 200;
pub(crate) const SYS_SAMPLE_SECS: f64 = POLL_MS as f64 / 1000.0;
pub(crate) const RESCAN_EVERY_POLLS: u8 = 5;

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

pub(crate) fn best_so_far(pts: &[[f64; 2]], lower_better: bool) -> Vec<[f64; 2]> {
    let mut best = if lower_better { f64::INFINITY } else { f64::NEG_INFINITY };
    let mut out = Vec::with_capacity(pts.len());
    for &p in pts {
        best = if lower_better { best.min(p[1]) } else { best.max(p[1]) };
        out.push([p[0], best]);
    }
    out
}

pub(crate) fn lower_is_better(key: &str) -> bool {
    matches!(key, "policy_loss" | "value_loss")
}

pub(crate) fn log10_pts(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    pts.iter()
        .filter(|p| p[1].is_finite() && p[1] > 0.0)
        .map(|&[x, y]| [x, y.log10()])
        .collect()
}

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
    if hhmm.is_empty() { pretty } else { format!("{pretty} · {hhmm}") }
}

fn friendly_run_rest(rest: &str) -> String {
    let mut out = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '_' {
            out.push(' ');
            continue;
        }
        if ch.is_ascii_digit() {
            if !out.ends_with(' ') && !out.is_empty() { out.push(' '); }
            out.push(ch);
            while let Some(next) = chars.peek().copied() {
                if !next.is_ascii_digit() { break; }
                out.push(next);
                chars.next();
            }
            continue;
        }
        out.push(ch);
    }
    let mut words = Vec::new();
    for word in out.split_whitespace() {
        let lower = word.to_ascii_lowercase();
        let pretty = match lower.as_str() {
            "ppo" => "PPO".to_string(),
            "sac" => "SAC".to_string(),
            "td3" => "TD3".to_string(),
            "mqi" => "MQI".to_string(),
            "ai" => "AI".to_string(),
            _ if lower.chars().all(|c| c.is_ascii_digit()) => lower,
            _ => {
                let mut c = lower.chars();
                match c.next() { Some(first) => format!("{}{}", first.to_uppercase(), c.as_str()), None => String::new() }
            }
        };
        words.push(pretty);
    }
    if words.is_empty() { rest.replace('_', " ") } else { words.join(" ") }
}

struct RootView {
    runs_root: PathBuf,
    metric: usize,
}

impl Render for RootView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(gpui::rgb(0x0b1118))
            .text_color(gpui::rgb(0xd7e2eb))
            .p(px(16.0))
            .gap_3()
            .child(div().text_xl().child("RL Agent — Native Dashboard"))
            .child(div().child(format!("Runs: {}", self.runs_root.display())))
            .child(div().child(format!("Metric index: {}", self.metric)))
            .child(div().child("GPUI bootstrap (port in progress)."))
    }
}

pub(crate) fn parse_args() -> (PathBuf, usize) {
    let mut runs_root = PathBuf::from("runs");
    let mut metric: usize = 0;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => { if let Some(v) = args.next() { runs_root = PathBuf::from(v); } }
            "--metric" => {
                if let Some(v) = args.next() {
                    if let Some(i) = METRICS.iter().position(|(k, _)| *k == v) { metric = i; }
                    else { eprintln!("unknown metric '{v}', defaulting to {}", METRICS[0].0); }
                }
            }
            "--help" | "-h" => {
                eprintln!("Usage: rl_dash [--runs DIR] [--metric KEY]");
                std::process::exit(0);
            }
            other => eprintln!("unknown arg: {other}"),
        }
    }
    (runs_root, metric)
}

fn main() {
    let (runs_root, metric) = parse_args();
    Application::new().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1400.0), px(900.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(gpui::TitlebarOptions { title: Some("RL Agent — Native Dashboard".into()), ..Default::default() }),
                ..Default::default()
            },
            |_, cx| cx.new(|_| RootView { runs_root: runs_root.clone(), metric }),
        )
        .expect("open rl_dash window");
        cx.activate(true);
    });
}
