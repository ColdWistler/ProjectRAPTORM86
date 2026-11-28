use nalgebra::{DVector, Vector3};

use super::*;


#[cfg(test)]
mod tests {
    use super::*;

    fn sys(seed: u64) -> WeatherSystem {
        WeatherSystem::new(WeatherConfig::from_preset(WeatherPreset::Storm, seed))
    }

    fn run(seed: u64, deterministic: bool, steps: usize, dt: f64) -> Vec<Vector3<f64>> {
        let cfg = WeatherConfig::from_preset(WeatherPreset::Rain, seed)
            .with_deterministic(deterministic)
            .with_auto_change(5.0);
        let mut s = WeatherSystem::new(cfg);
        s.reset();
        let mut winds = Vec::with_capacity(steps);
        for i in 0..steps {
            let h = 1000.0 + (i as f64 % 50.0);
            winds.push(s.step(h, 60.0, dt));
        }
        winds
    }

    #[test]
    fn same_seed_same_wind_sequence() {
        // Stochastic recipe: identical seeds give identical NED wind traces.
        let a = run(1234, false, 600, 1.0 / 30.0);
        let b = run(1234, false, 600, 1.0 / 30.0);
        for (wa, wb) in a.iter().zip(b.iter()) {
            assert!((wa - wb).norm() < 1e-9, "seed reproducibility broken");
        }
        let c = run(999, false, 600, 1.0 / 30.0);
        assert!(
            (a.last().unwrap() - c.last().unwrap()).norm() > 1e-6,
            "different seeds should diverge"
        );
    }

    #[test]
    fn deterministic_mode_fixed_pattern_per_episode() {
        // Deterministic + same seed ⇒ byte-identical weather across resets.
        let mut s = sys(7);
        s.config.deterministic = true;
        let mut traces = Vec::new();
        for _ in 0..2 {
            s.reset();
            let mut t = Vec::new();
            for _i in 0..300 {
                t.push(s.step(900.0, 60.0, 1.0 / 30.0));
                assert_eq!(s.scene_index(), 0, "deterministic must not re-scene");
            }
            traces.push(t);
        }
        for (wa, wb) in traces[0].iter().zip(traces[1].iter()) {
            assert!((wa - wb).norm() < 1e-9);
        }
    }

    #[test]
    fn stochastic_recipe_changes_scene_over_time() {
        let cfg = WeatherConfig::from_preset(WeatherPreset::Rain, 42).with_auto_change(3.0);
        let mut s = WeatherSystem::new(cfg);
        // 30 s @ 10 Hz → ~10 scene re-rolls.
        for _ in 0..300 {
            s.step(1000.0, 60.0, 0.1);
        }
        assert!(
            s.scene_index() >= 8,
            "expected frequent scene changes, got {}",
            s.scene_index()
        );
    }

    #[test]
    fn observation_layout_and_bounds() {
        let mut s = sys(5);
        s.reset();
        for _i in 0..60 {
            s.step(1000.0, 60.0, 1.0 / 30.0);
        }
        let arr = s.observation_array();
        assert_eq!(arr.len(), WEATHER_OBS_DIM);
        // wind channels wired.
        assert!((arr[0] - s.last_wind.x).abs() < 1e-9);
        assert!((arr[1] - s.last_wind.y).abs() < 1e-9);
        assert!((arr[2] - s.last_wind.z).abs() < 1e-9);
        // Range checks on normalised channels.
        for i in [3usize, 4, 5, 6, 8, 9, 10, 11] {
            assert!(arr[i] >= 0.0 && arr[i] <= 1.0, "channel {i} out of [0,1]");
        }
        // Storm scene: rain, precip one-hot, severity top band.
        assert!(arr[4] > 0.4, "storm scene should rain");
        assert!(arr[11] > 0.99, "storm severity should be max");
        // Structured observation matches.
        let o = s.observation();
        assert_eq!(o.timestamp, s.sim_time());
        assert!(o.visibility > 0.0);
    }

    #[test]
    fn penalties_are_negative_and_monotonic_in_severity() {
        // Same base config, stepped through all four severities.
        let mut prev = 0.0f64;
        for severity in [
            WeatherSeverity::Clear,
            WeatherSeverity::Light,
            WeatherSeverity::Moderate,
            WeatherSeverity::Severe,
        ] {
            let mut s = WeatherSystem::new(
                WeatherConfig::from_preset(WeatherPreset::Clear, 1).with_severity(severity),
            );
            s.set_severity(severity);
            for _ in 0..30 {
                s.step(1000.0, 60.0, 1.0 / 30.0);
            }
            let p = s.reward_penalty_total();
            assert!(p <= 0.0, "penalty must be ≤ 0, got {p}");
            assert!(
                p <= prev + 1e-12,
                "penalty should get more negative with severity: {p} vs {prev}"
            );
            prev = p;
        }
    }

    #[test]
    fn evasive_maneuver_cuts_gust_rms() {
        // While an evasive maneuver is active the gust RMS is multiplied by
        // evasive_sigma_factor, so the turbulence exposure must drop.
        let mut s = sys(3);
        s.config.evasive_duration = 5.0;
        s.reset();
        for _ in 0..30 {
            s.step(1000.0, 60.0, 1.0 / 30.0);
        }
        let rms_before = s.sigma_effective;
        assert!(!s.is_evasive());
        s.trigger_evasive_maneuver();
        assert!(s.is_evasive());
        for _ in 0..10 {
            s.step(1000.0, 60.0, 1.0 / 30.0);
        }
        assert!(
            s.sigma_effective < rms_before,
            "evasive maneuver must cut gust RMS ({:.2} ≥ {rms_before:.2})",
            s.sigma_effective
        );
    }

    #[test]
    fn gust_limit_termination_fires() {
        let mut s = WeatherSystem::new(WeatherConfig::from_preset(WeatherPreset::ExtremeStorm, 9));
        s.config.extreme_weather_termination = true;
        s.config.gust_termination_limit = 20.0;
        // Deterministic envelope peaks at σ_u ≈ 9·1.35 = 12.2 m/s; short
        // integral scales decorrelate the gusts quickly so the 3-axis gust
        // magnitude reliably touches the 20 m/s cap.
        s.config.gust_magnitude = 45.0;
        s.config.deterministic = true;
        s.config.length_scales = Vector3::new(80.0, 80.0, 40.0);
        s.reset();
        let mut fired = false;
        for _ in 0..3000 {
            s.step(1000.0, 60.0, 1.0 / 30.0);
            if s.termination() != TerminationReason::None {
                fired = true;
                break;
            }
        }
        assert!(
            fired,
            "gust-limit termination never fired under a 20 m/s cap"
        );
    }

    #[test]
    fn curriculum_progresses_to_storm() {
        let mut c = WeatherCurriculum::new(100);
        let mut phases = Vec::new();
        for _ in 0..400 {
            if let Some(p) = c.step() {
                phases.push(p);
            }
        }
        assert_eq!(c.current, CurriculumPhase::Phase4Storm);
        assert!(c.is_complete());
        assert!(!phases.is_empty());
        // Phase configs map to the expected presets.
        assert_eq!(
            c.config(1).severity,
            WeatherSeverity::Severe,
            "final phase must be storm severity"
        );
        assert_eq!(c.progress(), 1.0);
    }

    #[test]
    fn normalizer_scales_to_unit() {
        let mut n = ObservationNormalizer::from_default_bounds();
        let obs = [
            15.0, -15.0, 5.0, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 0.5,
        ];
        n.update(&obs);
        let out = n.normalize(&obs);
        assert!(out.iter().all(|&v| (-1e-9..=1.0 + 1e-9).contains(&v)));
        assert!((out[0] - 0.75).abs() < 1e-9); // (15 - -30)/(30 - -30)
    }

    #[test]
    fn agent_actions_mutate_wind_and_reseed() {
        let mut s = sys(11);
        s.reset();
        s.modify_wind_vector(Vector3::new(3.0, 0.0, 0.0));
        let w1 = s.step(1000.0, 60.0, 1.0 / 30.0);
        // The agent bias is baked into total wind (compare without offset).
        let mut plain = sys(11);
        plain.reset();
        let w2 = plain.step(1000.0, 60.0, 1.0 / 30.0);
        assert!(
            (w1.x - w2.x).abs() > 2.9,
            "wind offset must shift the NED wind"
        );
        // Reseeding restarts the episode deterministically.
        s.set_seed(11);
        assert_eq!(s.sim_time(), 0.0, "set_seed must reset the episode clock");
    }

    #[test]
    fn wind_offset_clamped() {
        let mut s = sys(1);
        s.modify_wind_vector(Vector3::new(1e5, -1e5, 1e5));
        let o = s.wind_offset();
        assert!(o.x <= 30.0 && o.y >= -30.0 && o.z <= 30.0);
    }

    #[test]
    fn shear_vector_zero_when_disabled() {
        let mut s = sys(2);
        s.config.wind_shear = false;
        s.reset();
        let v = s.shear_gradient_vector(500.0);
        assert_eq!(v, Vector3::zeros());
    }
}
