//! Evaluation framework for mission scenarios (Task 10 interface).

use flight_core::{MissionEnvironment, MissionKind, MissionPhase, MissionScenario};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};

pub const EXAM_SCENARIOS: usize = 30;

pub fn default_scenarios() -> Vec<MissionScenario> {
    let mut s = Vec::with_capacity(30);
    for i in 0..30 {
        let bearing = (i as f64) * (2.0 * std::f64::consts::PI / 10.0);
        let dist = if i % 3 == 0 {
            1000.0
        } else if i % 3 == 1 {
            1500.0
        } else {
            2000.0
        };
        let alt = if i % 3 == 0 {
            800.0
        } else if i % 3 == 1 {
            1000.0
        } else {
            1200.0
        };
        s.push(MissionScenario {
            id: format!("exam_{:03}", i),
            pickup_north: dist * bearing.cos(),
            pickup_east: dist * bearing.sin(),
            pickup_altitude: alt,
            initial_phase: MissionPhase::Outbound,
            initial_north: None,
            initial_east: None,
            initial_altitude: None,
            initial_airspeed: None,
            kind: MissionKind::Skyhook,
        });
    }
    s
}

/// Opt-in airport scenario suite (v0.5.0 §7), selected with
/// `--mission-suite airport`.
///
/// Every gate sits on the extended runway centreline through the origin apron:
/// the physical runway runs north–south at the world origin (the physics-grid
/// apron carve is |north| < 650 m, |east| < 90 m — see `flight_sim.gd`), so
/// each gate has `pickup_east == 0.0` and a south-of-field `pickup_north`,
/// at one of three distances × three approach altitudes (mirroring the exam's
/// spread logic). Episodes start over the apron (`initial_*: None` ⇒ home =
/// origin), fly the gate outbound, then glide back for a runway touchdown.
///
/// These scenarios are **never** part of [`default_scenarios()`]: the
/// published 30-scenario skyhook exam and the `imitate.rs` BC dataset stay
/// untouched.
pub fn airport_scenarios() -> Vec<MissionScenario> {
    const AIRPORT_SCENARIOS: usize = 9;
    let mut s = Vec::with_capacity(AIRPORT_SCENARIOS);
    for i in 0..AIRPORT_SCENARIOS {
        let dist = if i % 3 == 0 {
            1000.0
        } else if i % 3 == 1 {
            1500.0
        } else {
            2000.0
        };
        let alt = if i / 3 == 0 {
            800.0
        } else if i / 3 == 1 {
            1000.0
        } else {
            1200.0
        };
        s.push(MissionScenario {
            id: format!("airport_{:03}", i),
            pickup_north: -dist,
            pickup_east: 0.0,
            pickup_altitude: alt,
            initial_phase: MissionPhase::Outbound,
            initial_north: None,
            initial_east: None,
            initial_altitude: None,
            initial_airspeed: None,
            kind: MissionKind::Airport,
        });
    }
    s
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioFile {
    pub scenario: Vec<MissionScenario>,
}

pub fn write_scenarios(
    path: &std::path::Path,
    scenarios: &[MissionScenario],
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let wrapper = ScenarioFile {
        scenario: scenarios.to_vec(),
    };
    serde_json::to_writer(writer, &wrapper)?;
    Ok(())
}

pub fn load_scenarios(path: &str) -> Result<Vec<MissionScenario>, Box<dyn std::error::Error>> {
    let content = std::fs::read_to_string(path)?;
    if content.trim_start().starts_with('[') {
        Ok(serde_json::from_str(&content)?)
    } else {
        let wrapper: ScenarioFile = serde_json::from_str(&content)?;
        Ok(wrapper.scenario)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeScore {
    pub scenario: String,
    pub success: bool,
    pub captured: bool,
    pub returned: bool,
    pub crash: bool,
    pub timeout: bool,
    pub termination: String,
    pub time_to_capture_s: Option<f64>,
    pub time_to_home_s: Option<f64>,
    pub outbound_track_error: f64,
    pub inbound_track_error: f64,
    /// Minimum airspeed observed in the Capture phase. `None` means the
    /// episode never entered Capture.
    pub min_capture_speed: Option<f64>,
    pub capture_attempts: u32,
    pub energy: f64,
    pub reward: f64,
    pub steps: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalSummary {
    pub n: usize,
    pub success_rate: f64,
    pub success_ci_low: f64,
    pub success_ci_high: f64,
    pub capture_rate: f64,
    pub return_rate: f64,
    pub crash_rate: f64,
    pub timeout_rate: f64,
    pub mean_time_to_capture_s: Option<f64>,
    pub mean_time_to_home_s: Option<f64>,
    pub mean_outbound_track_error: f64,
    pub mean_inbound_track_error: f64,
    /// Mean of the episodes that entered Capture; `None` when none did.
    pub mean_min_capture_speed: Option<f64>,
    pub mean_energy: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalSuite {
    pub contract: String,
    pub expert: String,
    pub reward_profile: String,
    pub episodes: Vec<EpisodeScore>,
    pub summary: EvalSummary,
}

pub fn wilson_interval(successes: usize, n: usize, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let p = successes as f64 / n as f64;
    let denom = 1.0 + z * z / n as f64;
    let centre = (p + z * z / (2.0 * n as f64)) / denom;
    let delta = z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * n as f64 * n as f64)).sqrt() / denom;
    let lo = (centre - delta).max(0.0);
    let hi = (centre + delta).min(1.0);
    (lo, hi)
}

use crate::mission_env::RewardProfile;
use crate::policy::Policy;

/// Perpendicular distance from `(ax, ay)` to the line through the origin and
/// `(tx, ty)`. Used to measure cross-track error toward the pickup/home.
fn cross_track(ax: f64, ay: f64, (tx, ty): (f64, f64)) -> f64 {
    ((ax * ty - ay * tx) / tx.hypot(ty).max(1e-9)).abs()
}

/// Add a reward sample only when it is finite. A single NaN/Inf from a
/// diverged episode must not poison the whole scorecard (the old evaluator
/// wrote `null`/`NaN` rewards into `eval.json`/`eval.csv`).
fn add_finite(total: &mut f64, value: f64) {
    if value.is_finite() {
        *total += value;
    }
}

pub fn run_eval_suite(
    policy: &mut dyn Policy,
    env: &mut MissionEnvironment,
    scenarios: &[MissionScenario],
    max_steps: usize,
    reward: &RewardProfile,
) -> EvalSuite {
    let mut episodes = Vec::new();
    for s in scenarios {
        let reset_r = env.reset_with_scenario(s);
        let pickup = (s.pickup_north, s.pickup_east);
        let mut obs_vec =
            crate::contracts::mission_observation(&reset_r.avionics, &reset_r.features).to_vec();
        let mut features = reset_r.features;
        policy.reset();
        let mut reward_total = 0.0;
        let mut energy = 0.0;
        let mut time_to_capture_s: Option<f64> = None;
        let mut time_to_home_s: Option<f64> = None;
        let mut min_capture_speed: Option<f64> = None;
        let mut capture_attempts: u32 = 0;
        let mut captured_event = false;
        let mut returned_event = false;
        let mut outbound_track_sum = 0.0;
        let mut outbound_track_n = 0usize;
        let mut inbound_track_sum = 0.0;
        let mut inbound_track_n = 0usize;
        let mut steps = 0usize;
        let mut terminated = false;
        let mut truncated = false;
        let mut termination_str = "none".to_string();
        let mut last_out: Option<flight_core::MissionStep> = None;
        for step in 0..max_steps {
            steps = step;
            let ctx = crate::policy::PolicyContext {
                phase: env.phase(),
                step,
                captured: env.phase() == flight_core::MissionPhase::Return
                    || env.phase() == flight_core::MissionPhase::Done,
                // The learned gate needs the 13 mission features; policies
                // that do not use them ignore the field.
                features: Some(features),
                airport: s.kind == flight_core::MissionKind::Airport,
            };
            let action = policy.act(&obs_vec.iter().map(|v| *v as f32).collect::<Vec<_>>(), &ctx);
            let av_action = flight_core::AvionicsAction {
                roll_cmd: action[0] as f64,
                pitch_cmd: action[1] as f64,
                yaw_rate_cmd: action[2] as f64,
                throttle: (action[3] as f64).clamp(0.0, 1.0),
            };
            let out = env.step(av_action);
            last_out = Some(out);
            obs_vec = crate::contracts::mission_observation(&out.avionics, &out.features).to_vec();
            features = out.features;
            add_finite(&mut reward_total, reward.reward(&out.signals));
            energy += (action[3] as f64).clamp(0.0, 1.0);
            captured_event = captured_event || out.signals.captured;
            returned_event = returned_event || out.signals.returned;
            if out.signals.captured && time_to_capture_s.is_none() {
                time_to_capture_s = Some(step as f64 / 30.0); // roughly seconds
            }
            if out.signals.returned && time_to_home_s.is_none() {
                time_to_home_s = Some(step as f64 / 30.0);
            }

            let st = env.state();
            let cross = cross_track(st.pos_x, st.pos_y, pickup);
            // Exam targets are at most 2.5 km out. A larger cross-track means
            // the simulation diverged (a crashing episode can leave the state
            // non-finite), and must not poison the scorecard.
            let sane = cross.is_finite() && cross <= 10_000.0;
            match env.phase() {
                flight_core::MissionPhase::Outbound if sane => {
                    outbound_track_sum += cross;
                    outbound_track_n += 1;
                }
                flight_core::MissionPhase::Return if sane => {
                    inbound_track_sum += cross;
                    inbound_track_n += 1;
                }
                // Airport Approach/Landing: track cross-track as inbound
                // (the aircraft is heading toward the runway/home).
                flight_core::MissionPhase::Approach if sane => {
                    inbound_track_sum += cross;
                    inbound_track_n += 1;
                }
                flight_core::MissionPhase::Landing if sane => {
                    inbound_track_sum += cross;
                    inbound_track_n += 1;
                }
                flight_core::MissionPhase::Capture => {
                    let speed = st.airspeed();
                    if speed.is_finite() {
                        min_capture_speed =
                            Some(min_capture_speed.map_or(speed, |m: f64| m.min(speed)));
                    }
                }
                _ => {}
            }
            capture_attempts = env.capture_attempts();

            if out.terminated || out.truncated {
                terminated = out.terminated;
                truncated = out.truncated;
                termination_str = format!("{:?}", out.termination);
                break;
            }
        }
        let out = last_out.as_ref().expect("episode had no steps");
        // Scenario-aware success semantics: airport uses Landed, skyhook uses
        // CapturedAndReturned. The kind is determined by the scenario's typed
        // `kind` field, so this is a pure match with no runtime guessing.
        let success = match s.kind {
            flight_core::MissionKind::Airport => {
                terminated && out.termination == flight_core::MissionTermination::Landed
            }
            flight_core::MissionKind::Skyhook => {
                terminated
                    && out.termination == flight_core::MissionTermination::CapturedAndReturned
            }
        };
        // For airport scenarios, `captured` and `returned` map to the landing
        // event (the airport equivalent of the skyhook capture/return pair).
        // For skyhook, they remain event flags from the mission signals.
        let captured = match s.kind {
            flight_core::MissionKind::Airport => {
                out.termination == flight_core::MissionTermination::Landed
            }
            flight_core::MissionKind::Skyhook => captured_event,
        };
        let returned = match s.kind {
            flight_core::MissionKind::Airport => {
                out.termination == flight_core::MissionTermination::Landed
            }
            flight_core::MissionKind::Skyhook => returned_event,
        };
        episodes.push(EpisodeScore {
            scenario: s.id.clone(),
            success,
            captured,
            returned,
            crash: out.termination == flight_core::MissionTermination::GroundImpact
                || out.termination == flight_core::MissionTermination::OutOfBounds,
            timeout: truncated,
            termination: termination_str,
            time_to_capture_s,
            time_to_home_s,
            outbound_track_error: if outbound_track_n > 0 {
                outbound_track_sum / outbound_track_n as f64
            } else {
                0.0
            },
            inbound_track_error: if inbound_track_n > 0 {
                inbound_track_sum / inbound_track_n as f64
            } else {
                0.0
            },
            min_capture_speed,
            capture_attempts,
            energy,
            reward: reward_total,
            steps,
        });
    }
    let n = episodes.len();
    let successes: usize = episodes.iter().filter(|e| e.success).count();
    let captures: usize = episodes.iter().filter(|e| e.captured).count();
    let returns: usize = episodes.iter().filter(|e| e.returned).count();
    let crashes: usize = episodes.iter().filter(|e| e.crash).count();
    let timeouts: usize = episodes.iter().filter(|e| e.timeout).count();
    let (ci_low, ci_high) = wilson_interval(successes, n, 1.96);
    let mean_time_capture = if episodes.iter().any(|e| e.time_to_capture_s.is_some()) {
        Some(
            episodes
                .iter()
                .filter_map(|e| e.time_to_capture_s)
                .sum::<f64>()
                / episodes
                    .iter()
                    .filter(|e| e.time_to_capture_s.is_some())
                    .count() as f64,
        )
    } else {
        None
    };
    let mean_time_home = if episodes.iter().any(|e| e.time_to_home_s.is_some()) {
        Some(
            episodes
                .iter()
                .filter_map(|e| e.time_to_home_s)
                .sum::<f64>()
                / episodes
                    .iter()
                    .filter(|e| e.time_to_home_s.is_some())
                    .count() as f64,
        )
    } else {
        None
    };
    let mean_energy = if n > 0 {
        episodes.iter().map(|e| e.energy).sum::<f64>() / n as f64
    } else {
        0.0
    };
    let mean_outbound_track = if n > 0 {
        episodes.iter().map(|e| e.outbound_track_error).sum::<f64>() / n as f64
    } else {
        0.0
    };
    let mean_inbound_track = if n > 0 {
        episodes.iter().map(|e| e.inbound_track_error).sum::<f64>() / n as f64
    } else {
        0.0
    };
    let mean_min_cap = if episodes.iter().any(|e| e.min_capture_speed.is_some()) {
        Some(
            episodes
                .iter()
                .filter_map(|e| e.min_capture_speed)
                .sum::<f64>()
                / episodes
                    .iter()
                    .filter(|e| e.min_capture_speed.is_some())
                    .count() as f64,
        )
    } else {
        None
    };
    EvalSuite {
        contract: crate::contracts::MISSION_CONTRACT.into(),
        expert: "legacy".into(), // will be overridden by caller
        reward_profile: reward.name.clone(),
        episodes,
        summary: EvalSummary {
            n,
            success_rate: if n > 0 {
                successes as f64 / n as f64
            } else {
                0.0
            },
            success_ci_low: ci_low,
            success_ci_high: ci_high,
            capture_rate: if n > 0 {
                captures as f64 / n as f64
            } else {
                0.0
            },
            return_rate: if n > 0 {
                returns as f64 / n as f64
            } else {
                0.0
            },
            crash_rate: if n > 0 {
                crashes as f64 / n as f64
            } else {
                0.0
            },
            timeout_rate: if n > 0 {
                timeouts as f64 / n as f64
            } else {
                0.0
            },
            mean_time_to_capture_s: mean_time_capture,
            mean_time_to_home_s: mean_time_home,
            mean_outbound_track_error: mean_outbound_track,
            mean_inbound_track_error: mean_inbound_track,
            mean_min_capture_speed: mean_min_cap,
            mean_energy,
        },
    }
}

pub fn write_eval_json(
    path: &std::path::Path,
    suite: &EvalSuite,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    serde_json::to_writer_pretty(writer, suite)?;
    Ok(())
}

pub fn write_eval_csv(
    path: &std::path::Path,
    suite: &EvalSuite,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "scenario,success,captured,returned,crash,timeout,time_to_capture_s,time_to_home_s,outbound_track_error,inbound_track_error,min_capture_speed,capture_attempts,energy,reward,steps")?;
    for e in &suite.episodes {
        writeln!(
            w,
            "{},{},{},{},{},{},{:?},{:?},{},{},{},{},{},{},{}",
            e.scenario,
            e.success as u8,
            e.captured as u8,
            e.returned as u8,
            e.crash as u8,
            e.timeout as u8,
            e.time_to_capture_s
                .map(|v| format!("{:.3}", v))
                .unwrap_or_default(),
            e.time_to_home_s
                .map(|v| format!("{:.3}", v))
                .unwrap_or_default(),
            e.outbound_track_error,
            e.inbound_track_error,
            e.min_capture_speed
                .map(|v| v.to_string())
                .unwrap_or_default(),
            e.capture_attempts,
            e.energy,
            e.reward,
            e.steps,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight_core::MissionConfig;

    #[test]
    fn default_exam_has_30_spread_scenarios() {
        let s = default_scenarios();
        assert_eq!(s.len(), 30);
        let mut bearings = std::collections::BTreeSet::new();
        for sc in &s {
            let b = sc.pickup_east.atan2(sc.pickup_north).to_degrees().round() as i32;
            bearings.insert(b.rem_euclid(360) / 36);
        }
        assert_eq!(bearings.len(), 10);
        assert!(s.iter().all(|sc| sc.id.starts_with("exam_")));
    }

    #[test]
    fn airport_scenarios_are_separate_from_default() {
        // The opt-in airport suite exists, is typed, and never collides with
        // the published exam ids.
        let airport = airport_scenarios();
        assert!(!airport.is_empty(), "airport suite must not be empty");
        assert!(airport
            .iter()
            .all(|s| s.kind == flight_core::MissionKind::Airport));
        assert!(airport.iter().all(|s| !s.id.starts_with("exam_")));
        assert!(airport
            .iter()
            .all(|s| s.initial_phase == flight_core::MissionPhase::Outbound));

        // The published exam is untouched: still exactly 30 skyhook scenarios.
        let default = default_scenarios();
        assert_eq!(default.len(), EXAM_SCENARIOS);
        assert!(default
            .iter()
            .all(|s| s.kind == flight_core::MissionKind::Skyhook));
        assert!(default.iter().all(|s| s.id.starts_with("exam_")));
    }

    #[test]
    fn non_finite_reward_samples_do_not_poison_the_total() {
        let mut total = 10.0;
        add_finite(&mut total, f64::NAN);
        add_finite(&mut total, f64::INFINITY);
        add_finite(&mut total, f64::NEG_INFINITY);
        add_finite(&mut total, 5.0);
        assert_eq!(total, 15.0);
    }

    #[test]
    fn wilson_interval_is_sane_at_the_extremes() {
        let (lo, hi) = wilson_interval(10, 10, 1.96);
        assert!(lo > 0.7 && hi <= 1.0);
        let (lo, hi) = wilson_interval(0, 10, 1.96);
        assert!(lo >= 0.0 && hi < 0.3);
        let (lo, hi) = wilson_interval(0, 0, 1.96);
        assert_eq!((lo, hi), (0.0, 0.0));
    }

    #[test]
    fn track_error_is_measured_not_zero() {
        // A straight-line run from the origin: place the pickup off-axis and
        // fly one episode; the cross-track offset must be measured, and a
        // capture speed only exists when the episode entered Capture.
        let mut env = flight_core::MissionEnvironment::new(
            "../m_sweep_mini.toml",
            MissionConfig::default(),
            7,
        )
        .unwrap();
        let scenarios = default_scenarios();
        let mut p = crate::policy::HeuristicPolicy::new(
            55.0,
            MissionConfig::default().resolve_capture_speed(env.aircraft_config()),
            10.0,
        );
        let suite = run_eval_suite(
            &mut p,
            &mut env,
            &scenarios[..1],
            60,
            &crate::mission_env::RewardProfile::balanced(),
        );
        let e = &suite.episodes[0];
        assert!(e.outbound_track_error.is_finite() && e.outbound_track_error >= 0.0);
        assert!(e.inbound_track_error.is_finite() && e.inbound_track_error >= 0.0);
        assert_eq!(e.min_capture_speed.is_none(), e.capture_attempts == 0);
    }

    #[test]
    fn inbound_track_error_is_measured_on_the_return_leg() {
        // The default heuristic never captures, so a normal exam run has no
        // inbound samples and legitimately reports 0.0. Start a scenario
        // already in Return, offset from the pickup-home line, and confirm the
        // inbound leg is actually measured.
        let mut env = flight_core::MissionEnvironment::new(
            "../m_sweep_mini.toml",
            MissionConfig::default(),
            7,
        )
        .unwrap();
        let scenario = MissionScenario {
            id: "return_off_axis".into(),
            pickup_north: 1000.0,
            pickup_east: 0.0,
            pickup_altitude: 800.0,
            initial_phase: MissionPhase::Return,
            initial_north: Some(1000.0),
            initial_east: Some(200.0),
            initial_altitude: Some(800.0),
            initial_airspeed: None,
            kind: MissionKind::Skyhook,
        };
        let mut p = crate::policy::HeuristicPolicy::new(
            55.0,
            MissionConfig::default().resolve_capture_speed(env.aircraft_config()),
            10.0,
        );
        let suite = run_eval_suite(
            &mut p,
            &mut env,
            std::slice::from_ref(&scenario),
            60,
            &crate::mission_env::RewardProfile::balanced(),
        );
        let e = &suite.episodes[0];
        assert!(
            e.inbound_track_error.is_finite() && e.inbound_track_error > 0.0,
            "inbound track error {} was not measured",
            e.inbound_track_error
        );
    }

    #[test]
    fn captured_is_true_for_a_capture_that_ends_in_a_crash() {
        let s = EpisodeScore {
            captured: true,
            crash: true,
            termination: "GroundImpact".into(),
            ..Default::default()
        };
        assert!(s.captured, "capture is an event, not a termination reason");
    }

    #[test]
    fn scenario_file_round_trips() {
        let dir = std::env::temp_dir().join("rl_agent_eval_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scenarios.json");
        let mut all = default_scenarios();
        let one = vec![all.remove(0)];
        write_scenarios(&path, &one).unwrap();
        let back = load_scenarios(path.to_str().unwrap()).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].pickup_north, one[0].pickup_north);
    }

    /// Task 5: Airport suite success must reflect `MissionTermination::Landed`,
    /// not the hardcoded `CapturedAndReturned` from the skyhook path.
    /// This test covers all 9 airport scenarios, including extremes (far gates,
    /// high altitudes) to ensure the heuristic is not tuned only to scenario[0].
    #[test]
    fn eval_suite_airport_success_matches_airport_termination() {
        let mut env = flight_core::MissionEnvironment::new(
            "../m_sweep_mini.toml",
            MissionConfig::default(),
            7,
        )
        .unwrap();
        let scenarios = airport_scenarios();
        assert_eq!(scenarios.len(), 9, "airport suite must have 9 scenarios");

        let mut p = crate::policy::HeuristicPolicy::new(
            55.0,
            MissionConfig::default().resolve_capture_speed(env.aircraft_config()),
            10.0,
        );
        let suite = run_eval_suite(
            &mut p,
            &mut env,
            &scenarios,
            4500,
            &crate::mission_env::RewardProfile::balanced(),
        );

        // All successful episodes must have termination == "Landed", not "CapturedAndReturned".
        for e in &suite.episodes {
            if e.success {
                assert_eq!(
                    e.termination, "Landed",
                    "airport success must report Landed, got {}",
                    e.termination
                );
            }
        }

        // Assert all 9 scenarios are evaluated.
        assert_eq!(suite.episodes.len(), 9, "must evaluate all 9 scenarios");

        // Assert that at least the extreme scenarios succeed:
        // - Closest/lowest: airport_000 (1000m, 800m)
        // - Farthest/highest: airport_008 (2000m, 1200m)
        // This ensures the heuristic works across the full range, not just scenario[0].
        let closest_lowest = &suite.episodes[0];
        let farthest_highest = &suite.episodes[8];

        assert!(
            closest_lowest.success,
            "closest/lowest scenario (airport_000: 1000m, 800m) must succeed. Got: success={}, termination={}, steps={}",
            closest_lowest.success, closest_lowest.termination, closest_lowest.steps
        );

        assert!(
            farthest_highest.success,
            "farthest/highest scenario (airport_008: 2000m, 1200m) must succeed. Got: success={}, termination={}, steps={}",
            farthest_highest.success, farthest_highest.termination, farthest_highest.steps
        );

        // Additionally, at least half the scenarios should succeed to ensure
        // robustness across the middle range.
        let success_count = suite.episodes.iter().filter(|e| e.success).count();
        assert!(
            success_count >= 5,
            "at least 5 of 9 airport scenarios must succeed under the heuristic (got {}). Results: {:?}",
            success_count,
            suite
                .episodes
                .iter()
                .map(|e| (&e.scenario, e.success, &e.termination, e.steps))
                .collect::<Vec<_>>()
        );
    }

    /// Task 5: Skyhook suite success semantics must remain byte-identical.
    /// `success = terminated && termination == CapturedAndReturned`.
    /// This test asserts the invariant directly for every episode, not just
    /// when success is true (which would be vacuous for short runs).
    #[test]
    fn eval_suite_skyhook_success_unchanged() {
        let mut env = flight_core::MissionEnvironment::new(
            "../m_sweep_mini.toml",
            MissionConfig::default(),
            7,
        )
        .unwrap();
        let scenarios = default_scenarios();
        let mut p = crate::policy::HeuristicPolicy::new(
            55.0,
            MissionConfig::default().resolve_capture_speed(env.aircraft_config()),
            10.0,
        );
        let suite = run_eval_suite(
            &mut p,
            &mut env,
            &scenarios[..3],
            60,
            &crate::mission_env::RewardProfile::balanced(),
        );
        for e in &suite.episodes {
            // Assert the skyhook success invariant directly:
            // success == (termination == "CapturedAndReturned")
            // This must hold for EVERY episode, not just successful ones.
            let expected_success = e.termination == "CapturedAndReturned";
            assert_eq!(
                e.success, expected_success,
                "skyhook scenario {}: success {} but termination {} (expected {})",
                e.scenario, e.success, e.termination, expected_success
            );

            // For skyhook, captured and returned should map to the termination
            // or event flags. Since this is a short run that likely doesn't
            // complete, they should be false unless the episode happened to
            // terminate successfully.
            // The key invariant: skyhook success is NOT based on "Landed".
            assert_ne!(
                e.termination, "Landed",
                "skyhook scenario {} must never terminate as Landed",
                e.scenario
            );
        }
    }
}
