use super::*;
use crate::config::load_config;

    use super::*;
    fn test_env() -> Environment {
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        Environment::with_config(
            path,
            EnvConfig {
                dt: 0.01,
                max_steps: 10_000,
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load")
    }

    #[test]
    fn reset_returns_level_flight_observation() {
        let mut env = test_env();
        let (obs, prev) = env.reset();
        assert_eq!(obs.len(), 12);
        assert_eq!(prev, 0);
        assert!((env.sim.state.altitude() - 1000.0).abs() < 1e-9);
        assert!((env.sim.state.airspeed() - 60.0).abs() < 1e-9);
        let (roll, pitch, _) = env.sim.state.euler_angles();
        assert!(roll.abs() < 1e-6 && pitch.abs() < 0.02);
    }

    #[test]
    fn no_op_action_stays_near_target() {
        let mut env = test_env();
        env.reset();
        let mut total = 0.0;
        let action = ControlAction::neutral();
        for _ in 0..500 {
            let r = env.step(action);
            total += r.reward;
            assert!(!r.terminated, "aircraft crashed");
            assert!(!r.truncated);
        }
        assert!(
            total > 0.0,
            "expected positive cumulative reward, got {total}"
        );
    }

    #[test]
    fn weather_observation_and_penalties_fold_into_env() {
        use crate::weather::{TurbulenceLevel, WeatherPreset};
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let mut env = Environment::with_config(
            path,
            EnvConfig {
                dt: 0.05,
                max_steps: 2_000,
                weather_config: Some(
                    WeatherConfig::from_preset(WeatherPreset::Rain, 77).with_deterministic(true),
                ),
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load");
        env.reset();

        let mut total = 0.0;
        for _ in 0..200 {
            let r = env.step(ControlAction::neutral());
            total += r.reward;
            let obs = env
                .weather_observation_array()
                .expect("weather obs should be available");
            assert_eq!(obs.len(), WEATHER_OBS_DIM);
            // Rain scene: rain channel up, precipitation one-hot on.
            assert!(obs[4] > 0.3, "rain intensity expected, got {}", obs[4]);
            assert!(obs[8] > 0.99, "rain one-hot expected");
            // A storm scene must apply a strictly negative weather penalty.
            assert!(env.weather_penalty() < 0.0, "weather penalty must be < 0");
        }
        // The weather penalties drag cumulative reward below what clear-air
        // no-op flight earns (total > 0 in clear weather).
        assert!(
            total < 0.0,
            "rain must degrade the episode reward, got {total}"
        );
        // Structured observation keeps the raw convenience fields.
        let wo = env.weather_observation().expect("struct observation");
        assert_eq!(
            wo.turbulence_level,
            TurbulenceLevel::Moderate.index(),
            "rain preset flies moderate turbulence"
        );
        assert!(wo.visibility < 20_000.0);
    }

    #[test]
    fn weather_reset_restores_same_seeded_episode() {
        use crate::weather::WeatherPreset;
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let make = || {
            Environment::with_config(
                path,
                EnvConfig {
                    dt: 0.05,
                    max_steps: 2_000,
                    weather_config: Some(
                        WeatherConfig::from_preset(WeatherPreset::Storm, 42)
                            .with_deterministic(true),
                    ),
                    ..Default::default()
                },
            )
            .expect("aircraft.toml should load")
        };
        let mut a = make();
        let mut b = make();
        a.reset();
        b.reset();
        let mut a_trace = Vec::new();
        let mut b_trace = Vec::new();
        for _ in 0..100 {
            a.step(ControlAction::neutral());
            b.step(ControlAction::neutral());
            a_trace.push(a.weather_observation_array().unwrap());
            b_trace.push(b.weather_observation_array().unwrap());
        }
        for (wa, wb) in a_trace.iter().zip(b_trace.iter()) {
            assert_eq!(wa, wb, "same seed must reproduce the weather trace");
        }
    }

    #[test]
    fn deterministic_weather_never_auto_changes_scene() {
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let mut env = Environment::with_config(
            path,
            EnvConfig {
                dt: 0.05,
                max_steps: 2_000,
                weather_config: Some(
                    WeatherConfig::from_preset(crate::weather::WeatherPreset::Storm, 3)
                        .with_deterministic(true)
                        .with_auto_change(1.0),
                ),
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load");
        env.reset();
        for _ in 0..200 {
            env.step(ControlAction::neutral());
        }
        assert_eq!(
            env.weather.as_ref().unwrap().scene_index(),
            0,
            "deterministic mode must keep one fixed scene"
        );
    }

    #[test]
    fn crashing_gives_very_negative_reward() {
        let mut env = test_env();
        env.reset();
        env.sim.state.pos_z = -50.0;
        env.sim.state.w = 20.0;
        let action = ControlAction {
            elevator: 0.5,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.0,
            flaps: 0.0,
        };
        let mut crashed = false;
        let mut total = 0.0;
        for _ in 0..500 {
            let r = env.step(action);
            total += r.reward;
            if r.terminated {
                total += env.terminal_penalty();
                crashed = true;
                break;
            }
        }
        assert!(crashed, "expected the aircraft to have crashed");
        assert!(
            total < 0.0,
            "expected negative cumulative reward, got {total}"
        );
    }

    #[test]
    fn terminal_penalty_includes_weather_penalty_when_weather_terminates() {
        let mut env = Environment::with_config(
            if std::path::Path::new("../aircraft.toml").exists() {
                "../aircraft.toml"
            } else {
                "aircraft.toml"
            },
            EnvConfig {
                dt: 0.05,
                max_steps: 10_000,
                weather_config: Some({
                    let mut cfg =
                        WeatherConfig::from_preset(crate::weather::WeatherPreset::Storm, 7);
                    cfg.deterministic = true;
                    cfg.extreme_weather_termination = true;
                    cfg.severe_exposure_limit = 0.0;
                    cfg.gust_termination_limit = 1_000.0;
                    cfg.visibility_timeout = 1_000.0;
                    cfg
                }),
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load");
        env.reset();
        let r = env.step(ControlAction::neutral());
        assert!(r.terminated, "extreme weather should terminate");
        assert!(
            env.terminal_penalty() < env.crash_penalty(),
            "weather termination should add extra penalty: crash {}, terminal {}",
            env.crash_penalty(),
            env.terminal_penalty()
        );
    }

    #[test]
    fn config_deserializes_from_disk() {
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let cfg = load_config(path).expect("aircraft.toml should load");
        assert!(cfg.mass > 0.0 && cfg.thrust_max > 0.0);
    }

    #[cfg(feature = "full-avionics")]
    fn test_avionics_env() -> AvionicsEnvironment {
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        AvionicsEnvironment::with_config(
            path,
            EnvConfig {
                dt: 0.05,
                max_steps: 100_000,
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load")
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn frame_reports_level_flight_g_load() {
        let mut env = test_avionics_env();
        env.reset();
        let frame = env.frame();
        assert!(
            (0.9..=1.1).contains(&frame.g_load),
            "level-flight g_load = {}, expected about 1",
            frame.g_load
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn frame_reports_agl_above_ground_datum() {
        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let mut env = AvionicsEnvironment::with_config(
            path,
            EnvConfig {
                dt: 0.05,
                ground_altitude: 250.0,
                ..Default::default()
            },
        )
        .expect("aircraft.toml should load");
        env.reset();
        let frame = env.frame();
        assert!(
            (frame.agl - 750.0).abs() < 1.0,
            "agl = {}, expected 750 m above a 250 m datum",
            frame.agl
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_reset_returns_sensor_observation() {
        let mut env = test_avionics_env();
        let (obs, prev) = env.reset();
        assert_eq!(obs.len(), AVIONICS_OBS_DIM);
        assert_eq!(prev, 0);
        // Sensors start idle (first sample fires on the first step) so the bus
        // still carries its nominal defaults.
        assert_eq!(obs[9], 3.0, "GPS starts with a 3D fix");
        assert!(
            (obs[12] - 16.8).abs() < 0.1,
            "battery starts near full voltage"
        );
        assert!(
            (obs[13] - 100.0).abs() < 0.1,
            "battery starts fully charged"
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_cruise_command_holds_flight() {
        let mut env = test_avionics_env();
        let (_, trim_thr) = env.sim.trim_level_flight(1000.0, 60.0);
        env.reset();
        let action = AvionicsAction::level_cruise(trim_thr);
        let mut alt_min = f64::INFINITY;
        let mut alt_max = f64::NEG_INFINITY;
        let mut last = None;
        for _ in 0..600 {
            // 600 * 0.05 s = 30 s of FC-stabilized cruise
            let r = env.step(action);
            assert!(!r.terminated, "FC-stabilized cruise crashed");
            alt_min = alt_min.min(env.sim.state.altitude());
            alt_max = alt_max.max(env.sim.state.altitude());
            last = Some(r);
        }
        let r = last.expect("stepped the environment");
        assert!(
            alt_min > 850.0 && alt_max < 1150.0,
            "FC must hold cruise altitude (range [{alt_min:.0}, {alt_max:.0}])"
        );
        assert!(
            r.observation[17] > 0.2,
            "ESC must be producing thrust at cruise, got {}",
            r.observation[17]
        );
        assert!(
            (r.observation[13] - 100.0).abs() < 2.0,
            "battery should be nearly undrained after 30 s (capacity {:.3}%, volt {:.3} V, esc {:.3})",
            r.observation[13],
            r.observation[12],
            r.observation[17]
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_battery_drains_over_cruise() {
        let mut env = test_avionics_env();
        let (_, trim_thr) = env.sim.trim_level_flight(1000.0, 60.0);
        env.reset();
        let action = AvionicsAction::level_cruise(trim_thr);
        let mut last = None;
        for _ in 0..1200 {
            // 60 s of cruise draws on the pack
            let r = env.step(action);
            assert!(!r.terminated);
            last = Some(r);
        }
        let r = last.unwrap();
        assert!(
            r.observation[13] < 99.99,
            "battery capacity must drain under cruise load, got {}%",
            r.observation[13]
        );
        assert!(
            r.observation[12] < 16.799,
            "battery voltage must sag under load, got {} V",
            r.observation[12]
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_gps_failure_degrades_observation() {
        let mut env = test_avionics_env();
        env.reset();
        let action = AvionicsAction::level_cruise(0.6);

        env.step(action);
        assert_eq!(env.observation()[9], 3.0, "GPS fix healthy before failure");

        env.inject_fault(FaultFlag::Gps);
        // GPS self-checks the flag on its next sample; a couple of steps
        // guarantee a 10 Hz sample elapses at dt=50 ms.
        env.step(action);
        env.step(action);
        let obs = env.observation();
        assert_eq!(obs[9], 0.0, "failed GPS must report no fix");
        assert_eq!(obs[6], 0.0, "failed GPS must zero the north position");
        assert_eq!(obs[7], 0.0, "failed GPS must zero the east position");

        env.clear_fault(FaultFlag::Gps);
        for _ in 0..4 {
            env.step(action);
        }
        assert_eq!(
            env.observation()[9],
            3.0,
            "GPS fix must recover after clearing the fault"
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_imu_failure_zeroes_gyro_observation() {
        let mut env = test_avionics_env();
        env.reset();
        env.inject_fault(FaultFlag::Imu);

        let r = env.step(AvionicsAction::level_cruise(0.6));
        assert_eq!(
            r.observation[0], 0.0,
            "gyro p must read zero on IMU failure"
        );
        assert_eq!(
            r.observation[1], 0.0,
            "gyro q must read zero on IMU failure"
        );
        assert_eq!(
            r.observation[2], 0.0,
            "gyro r must read zero on IMU failure"
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn avionics_battery_depletion_cuts_thrust_and_glides() {
        let mut env = test_avionics_env();
        let (_, trim_thr) = env.sim.trim_level_flight(1000.0, 60.0);
        env.reset();
        env.inject_fault(FaultFlag::BatteryDepleted);
        let action = AvionicsAction::level_cruise(trim_thr.max(0.8));

        for _ in 0..1200 {
            // 60 s of "cruise" with a dead pack
            let r = env.step(action);
            assert!(
                r.observation[17] < 0.05,
                "depleted battery must produce no thrust, got {}",
                r.observation[17]
            );
        }
        assert!(
            env.sim.state.altitude() < 950.0,
            "with no thrust the aircraft must descend (alt {:.0} m)",
            env.sim.state.altitude()
        );
    }

    #[cfg(feature = "full-avionics")]
    #[test]
    fn fc_estimate_matches_physics_euler_angles() {
        use crate::avionics::{standard_stack, AvionicsSystem};
        use crate::config::load_config;
        use crate::state::AircraftState;
        use nalgebra::Vector3;
        use std::f64::consts::FRAC_PI_6;

        let mut av: AvionicsSystem = standard_stack(1.0 / 60.0);
        av.init();

        let path = if std::path::Path::new("../aircraft.toml").exists() {
            "../aircraft.toml"
        } else {
            "aircraft.toml"
        };
        let mut state = AircraftState::default();
        let config = load_config(path).expect("aircraft.toml should load");
        state.trim_level_flight(&config, 50.0, 60.0);

        // Apply a known 30° roll (right wing down)
        let phi = FRAC_PI_6;
        let half = phi / 2.0;
        state.q0 = half.cos();
        state.q1 = half.sin();
        state.q2 = 0.0;
        state.q3 = 0.0;
        state.p = 0.0;
        state.q = 0.0;
        state.r = 0.0;
        state.u = 60.0;
        state.v = 0.0;
        state.w = 0.0;

        let (physics_roll, _physics_pitch, _) = state.euler_angles();
        assert!(
            physics_roll < 0.0,
            "setup must produce a bank, got {:.1}°",
            physics_roll.to_degrees()
        );

        let wind = Vector3::zeros();
        let q_dyn = 2000.0;
        av.bus_mut().write_true_state(&state, &wind, q_dyn);
        av.bus_mut().cmd_roll = 0.0;
        av.bus_mut().cmd_pitch = 0.0;
        av.bus_mut().cmd_yaw_rate = 0.0;
        av.bus_mut().cmd_throttle = 0.6;
        av.step();

        // Reconstruct the FC roll estimate from the quaternion stored on the bus
        let q = &av.bus().true_quat;
        let fc_roll =
            (2.0 * (q[2] * q[3] - q[1] * q[0])).atan2(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]));
        assert!(
            (fc_roll - physics_roll).abs() < 1e-9,
            "FC roll estimate must match physics euler: fc {:.1}° vs phys {:.1}°",
            fc_roll.to_degrees(),
            physics_roll.to_degrees()
        );
    }
