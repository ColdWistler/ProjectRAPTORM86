use crate::aero::{
    aero_flow, compute_forces, compute_forces_moments, compute_forces_with_terrain,
    compute_moments, ground_effect_factor, ControlInputs,
};
use crate::config::{AircraftConfig, Propulsion};
use crate::integrator::step;
use crate::state::AircraftState;
use crate::terrain::{Terrain, TerrainHill};
use crate::water::WaterGrid;
use nalgebra::Vector3;

#[test]
fn level_flight_maintains_altitude_and_velocity() {
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let dt = 0.01;
    let steps = 500; // 5 seconds of open-loop simulation

    let start = state.clone();
    for _ in 0..steps {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let alt_start = -start.pos_z;
    let alt_end = -state.pos_z;
    let speed_start = start.airspeed();
    let speed_end = state.airspeed();

    let tol_pos = 5.0; // meters over 300m traveled
    let tol_vel = 1.0; // m/s

    assert!(
        (alt_end - alt_start).abs() < tol_pos,
        "altitude drifted by {} m (start {}, end {})",
        (alt_end - alt_start).abs(),
        alt_start,
        alt_end
    );
    assert!(
        (speed_end - speed_start).abs() < tol_vel,
        "speed drifted by {} m/s (start {}, end {})",
        (speed_end - speed_start).abs(),
        speed_start,
        speed_end
    );
}

#[test]
fn throttling_up_climbs_instead_of_diving() {
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    // Push throttle well above the level-flight trim setting.
    let throttle_high = throttle_trim + 0.25;

    let dt = 1.0 / 60.0;
    let steps = 1800; // 30 seconds
    for _ in 0..steps {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_high,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let alt_end = state.altitude();
    assert!(
        alt_end > 1000.0,
        "after 30s of extra throttle the aircraft dove to {} m instead of climbing",
        alt_end
    );
    // The climb exchange dips the airspeed slightly below the 60 m/s trim
    // value (phugoid); just ensure it never approaches the ~25 m/s stall.
    assert!(
        state.airspeed() > 45.0,
        "airspeed collapsed to {} m/s (stall/mush detected)",
        state.airspeed()
    );
}

#[test]
fn sustained_throttle_climb_stays_bounded() {
    // A real fixed-stick, power-on airplane settles into a steady climb
    // with a lightly damped phugoid: airspeed wanders only a few m/s
    // around trim and the altitude gain per minute stays modest. This
    // guards against the runaway near-vertical zooms that result from
    // spurious energy leaks in the 6-DOF coupling.
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);
    let throttle_high = (throttle_trim + 0.35).min(1.0);

    let dt = 1.0 / 60.0;
    let mut tas_min = f64::INFINITY;
    let mut tas_max = f64::NEG_INFINITY;
    for _ in 0..3600 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_high,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
        tas_min = tas_min.min(state.airspeed());
        tas_max = tas_max.max(state.airspeed());
    }

    let climb_alt = state.altitude() - 1000.0;
    assert!(
        climb_alt > 0.0 && climb_alt < 400.0,
        "sustained throttle should climb steadily without runaway (gained {} m in 60 s)",
        climb_alt
    );
    assert!(
        tas_min > 45.0 && tas_max < 90.0,
        "airspeed swung beyond the bounded phugoid envelope (TAS [{tas_min:.1}, {tas_max:.1}])"
    );
}

#[test]
fn pitch_oscillation_damps_out() {
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);
    let trim_alpha = state.angle_of_attack();

    let dt = 1.0 / 60.0;

    // Pull briefly (1 s, ~{pull} deg) to excite the short-period pitch
    // oscillation (AoA, pitch rate), then release back to trim. The
    // long-period phugoid keeps the nose slowly rising for ~38 s, so we
    // assert on the short-period response (alpha & pitch-rate return to
    // near-trim), not the pitch attitude.
    for _ in 0..60 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim - 0.06,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }
    assert!(
        state.angle_of_attack().to_degrees() < 10.0,
        "prod pushed the aircraft to stall (alpha {})",
        state.angle_of_attack().to_degrees()
    );

    // Integrate for 3 s of released flight; the short-period oscillation
    // (alpha, q) must damp out within this window, visible as a deep
    // minimum in |q| shortly after release. The long-period phugoid
    // (~38 s) makes the pitch rate slowly grow again afterwards, so we
    // assert on the damping event, not the final rate.
    let mut q_min = f64::INFINITY;
    for _ in 0..180 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
        q_min = q_min.min(state.q.abs());
    }

    let (_, pitch, _) = state.euler_angles();
    assert!(
        q_min < 0.01,
        "short-period pitch oscillation not damped after release (min |q| in 3 s = {q_min})"
    );
    assert!(
        (state.angle_of_attack() - trim_alpha).abs() < 0.02,
        "angle of attack did not return to trim after release (alpha {})",
        state.angle_of_attack()
    );
    // The pitch attitude can legitimately drift on the slow phugoid;
    // just sanity-check we didn't diverge to vertical.
    assert!(
        pitch.abs() < 60.0_f64.to_radians(),
        "pitch diverged on the phugoid: {:.1} deg",
        pitch.to_degrees()
    );
}

fn aircraft_default() -> AircraftConfig {
    AircraftConfig {
        mass: 1100.0,
        wing_area: 16.2,
        wing_span: 11.0,
        chord: 1.47,
        ixx: 1300.0,
        iyy: 1900.0,
        izz: 2700.0,
        cl0: 0.3,
        cla: 5.5,
        cd0: 0.025,
        k_drag: 0.04,
        cm0: 0.0,
        cma: -1.1,
        cmq: -20.0,
        cme: -0.6,
        thrust_max: 1800.0,
        power_max: 119_000.0,
        propulsion: Propulsion::Propeller,
        oswald_e: 0.80,
        alpha_stall_pos: 16.0_f64.to_radians(),
        alpha_stall_neg: -12.0_f64.to_radians(),
        cd_max: 1.95,
        mach_crit: 0.65,
        cm_adot: -3.0,
        thrust_arm: 0.0,
        engine_count: 1,
        engine_lateral_arm: 0.0,
        prop_torque_coeff: 0.0,
        p_factor_coeff: 0.0,
        gyro_coeff: 0.0,
        throttle_split: 0.0,
        cy_beta: -0.31,
        cy_dr: -0.15,
        cl_beta: -0.09,
        cl_p: -0.45,
        cl_r: 0.10,
        cl_da: 0.07,
        cl_dr: 0.01,
        cn_beta: 0.12,
        cn_p: -0.02,
        cn_r: -0.16,
        cn_da: -0.004,
        cn_dr: 0.05,
        cl_flap: 1.10,
        cd_flap: 0.14,
        cm_flap: -0.20,
        flap_stall_shift: 6.0_f64.to_radians(),
        spiral_nose_drop_cm: 0.10,
        collision_panels: Vec::new(),
        morphing_wing: None,
        skyhook: None,
    }
}

#[test]
fn positive_aileron_banks_right_and_turns_right() {
    // Positive aileron deflection must roll the right wing DOWN (positive
    // euler roll) and the banked lift must carry the heading rightward.
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let yaw_start = state.euler_angles().2;
    let dt = 1.0 / 60.0;
    for _ in 0..120 {
        // 2 s of sustained right aileron (~11 deg deflection).
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.20,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let (roll, _, _) = state.euler_angles();
    let heading_change = state.euler_angles().2 - yaw_start;
    assert!(
        roll > 5f64.to_radians() && roll < 60f64.to_radians(),
        "right aileron should bank right-wing-down, got roll {:.1} deg",
        roll.to_degrees()
    );
    assert!(
        heading_change > 1.5f64.to_radians(),
        "banked drone should turn right, heading changed {:.1} deg",
        heading_change.to_degrees()
    );
}

#[test]
fn positive_rudder_yaws_right() {
    // Positive rudder deflection must yaw the nose RIGHT (heading up).
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let yaw_start = state.euler_angles().2;
    let dt = 1.0 / 60.0;
    for _ in 0..90 {
        // 1.5 s of sustained right rudder.
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.30,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let heading_change = state.euler_angles().2 - yaw_start;
    assert!(
        heading_change > 1.0f64.to_radians(),
        "positive rudder should yaw the nose right, heading changed {:.1} deg",
        heading_change.to_degrees()
    );
}

#[test]
fn pull_elevator_pitches_up() {
    // Negative elevator deflection (= stick pull, trailing edge down)
    // must pitch the nose UP above the trimmed pitch attitude.
    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let dt = 1.0 / 60.0;
    for _ in 0..120 {
        // 2 s at 0.05 rad (~3 deg) stick pull beyond trim.
        let elevator = elev_trim - 0.05;
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let (_, pitch, _) = state.euler_angles();
    assert!(
        pitch > 2f64.to_radians(),
        "stick pull should pitch the nose up, got pitch {:.1} deg",
        pitch.to_degrees()
    );
}

#[test]
fn flaps_add_lift_and_nose_down_moment() {
    // Deploying trailing-edge flaps must (a) increase the generated lift
    // and (b) add a nose-down pitching moment at otherwise identical
    // flight conditions. This verifies the flap effects actually reach
    // the aerodynamics (they were previously presentational only).
    let config = aircraft_default();
    let mut state = AircraftState::default();
    state.trim_level_flight(&config, 1000.0, 40.0);

    let flap = 30.0_f64.to_radians();
    let (f_clean, m_clean) = compute_forces_moments(
        &state,
        &config,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        0.0,
        &Vector3::zeros(),
    );
    let (f_flap, m_flap) = compute_forces_moments(
        &state,
        &config,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap,
            wing_sweep: 0.0,
        },
        0.0,
        &Vector3::zeros(),
    );

    // Flap lift acts upward = more negative body-Z force.
    assert!(
        f_flap.z < f_clean.z,
        "flaps should add lift (Fz clean {:.0} N, flap {:.0} N)",
        f_clean.z,
        f_flap.z
    );
    // Flap pitching moment is nose-down = more negative body-Y moment.
    assert!(
        m_flap.y < m_clean.y,
        "flaps should pitch the nose down (My clean {:.0}, flap {:.0})",
        m_clean.y,
        m_flap.y
    );
}

#[test]
fn steep_bank_idle_descends_not_climbs() {
    // A hand-off aircraft banked 90 deg (wings vertical) has no vertical
    // lift, so gravity must pull the nose down into a dive. It must NOT
    // be able to pitch its own nose up and climb (a previous bug). This
    // guards the steep-bank spiral nose-drop behavior.
    use nalgebra::UnitQuaternion;

    let config = aircraft_default();
    let mut state = AircraftState::default();
    let (elev_trim, throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let (_, pitch0, yaw0) = state.euler_angles();
    let q = (UnitQuaternion::from_euler_angles(0.0, pitch0, yaw0)
        * UnitQuaternion::from_axis_angle(
            &nalgebra::Vector3::x_axis(),
            std::f64::consts::FRAC_PI_2,
        ))
    .normalize();
    state.q0 = q.w;
    state.q1 = q.i;
    state.q2 = q.j;
    state.q3 = q.k;
    state.p = 0.0;
    state.q = 0.0;
    state.r = 0.0;
    state.v = 0.0;

    let alt0 = state.altitude();
    let dt = 1.0 / 60.0;
    // 10 s of hand-off, idle, no inputs.
    for _ in 0..600 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: elev_trim,
                aileron: 0.0,
                rudder: 0.0,
                throttle: throttle_trim,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
    }

    let alt_change = state.altitude() - alt0;
    assert!(
        alt_change < -10.0,
        "90-deg-banked idle aircraft should dive, not climb (dAlt {:.1} m)",
        alt_change
    );
}

/// A twin-engine variant of the default aircraft.
fn twin_default() -> AircraftConfig {
    let mut c = aircraft_default();
    c.engine_count = 2;
    c.engine_lateral_arm = 3.0;
    c.p_factor_coeff = -0.35;
    c.gyro_coeff = 0.05;
    c.throttle_split = 0.0;
    c
}

#[test]
fn engine_out_keeps_live_engine_at_commanded_throttle() {
    let c = twin_default();
    let (l0, r0, _) = crate::aero::engine_thrusts(&c, 0.8, 0.0, 60.0, 1.0);
    let (l1, r1, _) = crate::aero::engine_thrusts(&c, 0.8, 1.0, 60.0, 1.0);
    assert_eq!(l1, 0.0);
    assert!(
        (r1 - r0).abs() < 1e-9,
        "live engine spooled up: {r0} -> {r1}"
    );
    assert!(((l1 + r1) - 0.5 * (l0 + r0)).abs() < 1e-9);
}

#[test]
fn twin_engine_out_yaws_toward_dead_engine() {
    // Shutting down the left engine (split = +1: left at zero, right live)
    // must produce a yawing moment toward the dead (left) side, i.e. a
    // negative body-Z moment (nose +X, right +Y, down +Z: -Mz = yaw left).
    let mut config = twin_default();
    config.throttle_split = 1.0; // left engine out

    let mut state = AircraftState::default();
    let (elev_trim, _throttle_trim) = state.trim_level_flight(&config, 1000.0, 60.0);

    let (_, moments) = compute_forces_moments(
        &state,
        &config,
        ControlInputs {
            elevator: elev_trim,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.8,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        0.0,
        &Vector3::zeros(),
    );
    // The asymmetric thrust yaws the nose toward the dead (left) engine.
    assert!(
        moments.z < 0.0,
        "left-engine-out should yaw the nose left (negative Mz), got {:.0}",
        moments.z
    );

    // Reversing the failed engine should reverse the yaw direction.
    let mut config_l = config.clone();
    config_l.throttle_split = -1.0; // right engine out
    let (_, m_l) = compute_forces_moments(
        &state,
        &config_l,
        ControlInputs {
            elevator: elev_trim,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.8,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        0.0,
        &Vector3::zeros(),
    );
    assert!(
        m_l.z > 0.0,
        "right-engine-out should yaw the nose right (positive Mz), got {:.0}",
        m_l.z
    );
}

#[test]
fn twin_symmetric_thrust_matches_single_at_split_zero() {
    // With no asymmetric split, the twin must deliver the same total thrust
    // as the single-engine aircraft at the same throttle, so level-flight
    // trim and phugoid behaviour are unchanged.
    let single = aircraft_default();
    let twin = twin_default();
    let mut s_single = AircraftState::default();
    let mut s_twin = AircraftState::default();
    s_single.trim_level_flight(&single, 1000.0, 60.0);
    s_twin.trim_level_flight(&twin, 1000.0, 60.0);

    let zero = Vector3::zeros();
    let f_single = compute_forces(
        &s_single,
        &single,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        &zero,
    );
    let f_twin = compute_forces(
        &s_twin,
        &twin,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        &zero,
    );

    // Total axial thrust must be equal at the same throttle.
    assert!(
        (f_single.x - f_twin.x).abs() < 1.0,
        "twin symmetric thrust {:.1} should equal single {:.1}",
        f_twin.x,
        f_single.x
    );
}

#[test]
fn twin_asymmetric_yaw_scales_with_engine_arm() {
    // The asymmetric-thrust yawing moment must scale linearly with the
    // engine lateral arm (it is `(T_left - T_right) * arm`).
    let state = AircraftState::default();
    let base = twin_default();

    let mut wide = base.clone();
    wide.engine_lateral_arm = 2.0;
    let mut narrow = base.clone();
    narrow.engine_lateral_arm = 1.0;

    let yaw_for = |c: &AircraftConfig, split: f64| {
        let mut cc = c.clone();
        cc.throttle_split = split;
        let (_, m) = compute_forces_moments(
            &state,
            &cc,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 1.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            0.0,
            &Vector3::zeros(),
        );
        m.z
    };
    let wide_yaw = yaw_for(&wide, 1.0);
    let narrow_yaw = yaw_for(&narrow, 1.0);
    assert!(
        (wide_yaw - 2.0 * narrow_yaw).abs() < 1e-6,
        "asymmetric yaw should scale with the engine arm ({wide_yaw} vs 2*{narrow_yaw})"
    );
}

#[test]
fn twin_vmc_rudder_authority_grows_faster_than_asymmetric_yaw() {
    // Rudder + weathercock authority scale ~V^2 (via dynamic pressure),
    // while the static-limited asymmetric-thrust yaw is roughly constant
    // with speed. The ratio of rudder authority to asymmetric yaw must
    // therefore *increase* with speed — the Vmc mechanism: controllable
    // above a critical speed, uncontrollable below it.
    let base = twin_default();
    let speeds = [30.0f64, 60.0, 90.0];
    let mut prev_auth_ratio = f64::NEG_INFINITY;

    for speed in speeds {
        let mut c = base.clone();
        c.throttle_split = 0.0;
        let mut st = AircraftState::default();
        st.trim_level_flight(&c, 1000.0, speed);

        // Rudder yaw authority at full deflection (aero only: engine off).
        let mut c_aero = c.clone();
        c_aero.thrust_max = 1.0;
        c_aero.power_max = 1.0;
        let rud = compute_moments(
            &st,
            &c_aero,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: -0.35,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            0.0,
            &Vector3::zeros(),
        )
        .z;

        // Asymmetric-thrust yaw at full throttle, one engine out.
        let mut c_out = c.clone();
        c_out.throttle_split = 1.0;
        let asym = compute_moments(
            &st,
            &c_out,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 1.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            0.0,
            &Vector3::zeros(),
        )
        .z;

        let ratio = rud.abs() / asym.abs().max(1e-9);
        assert!(
                ratio > prev_auth_ratio,
                "rudder/asymmetric ratio must grow with speed (V={speed}: {ratio:.3} <= prev {prev_auth_ratio:.3})"
            );
        prev_auth_ratio = ratio;
    }
}

#[test]
fn twin_long_range_high_ld_cruises_without_throttle_saturation() {
    // The TwinEngine is configured as a high-aspect-ratio long-range twin.
    // At high altitude it must trim at a strongly-improved L/D and sustain
    // cruise without the throttle saturating (range-optimal, not sprint).
    let cfg_path = format!("{}/../TwinEngine.toml", env!("CARGO_MANIFEST_DIR"));
    let c = AircraftConfig::from_file(&cfg_path).expect("load TwinEngine.toml");
    assert_eq!(c.engine_count, 2, "TwinEngine must remain a twin");

    let mut st = AircraftState::default();
    let (_, thr) = st.trim_level_flight(&c, 8000.0, 48.0);
    assert!(
        thr < 1.0,
        "long-range cruise must not saturate throttle (got {thr:.2})"
    );

    // L/D from the trimmed conditions: CL = W/(qS), Cd from the polar.
    let rho = crate::Atmosphere::at_altitude(8000.0).density;
    let cl = 2.0 * c.mass * 9.80665 / (rho * 48.0 * 48.0 * c.wing_area);
    let ld = cl / (c.cd0 + c.k_drag * cl * cl);
    assert!(
        ld > 20.0,
        "long-range twin should beat L/D=20 at high-altitude cruise (got {ld:.1})"
    );
}

#[test]
fn jet_thrust_does_not_fall_off_with_speed() {
    // A propeller's available thrust collapses above its corner speed
    // (P/V), which caps the top speed. A jet's thrust must stay flat
    // with airspeed (only the density ratio changes it) — this is what
    // lets an "engine" aircraft cruise fast, unlike the drone props.
    let prop = aircraft_default();
    let jet = {
        let mut j = aircraft_default();
        j.propulsion = Propulsion::Jet;
        j
    };
    let zero = Vector3::zeros();
    let force_x = |c: &AircraftConfig, v: f64| {
        let st = AircraftState {
            u: v, // wings-level, no AoA: body-X force = thrust - drag
            ..AircraftState::default()
        };
        compute_forces(
            &st,
            c,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 1.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            &zero,
        )
        .x
    };
    // Both lose axial force to drag as the speed rises; the propeller
    // additionally loses engine thrust to the P/V power ceiling, so its
    // drop must be larger than the jet's.
    let drop_jet = force_x(&jet, 40.0) - force_x(&jet, 120.0);
    let drop_prop = force_x(&prop, 40.0) - force_x(&prop, 120.0);
    // The propeller alone loses the P/V power-ceiling thrust between these
    // speeds: static 1800 N at 40 m/s -> 119000/120 = 991.7 N at 120 m/s.
    // The jet keeps full thrust at both, so the extra drop must be exactly
    // that propeller-only loss (~808 N) — proving jet thrust is flat.
    let prop_thrust_loss = 1800.0 - 119_000.0 / 120.0;
    assert!(
            drop_prop - drop_jet > 0.0
                && (drop_prop - drop_jet - prop_thrust_loss).abs() < 5.0,
            "jet axial drop {drop_jet:.0} N should exceed prop drop {drop_prop:.0} N by only the P/V thrust loss {prop_thrust_loss:.0} N"
        );
}

#[test]
fn engine_mode_trims_to_sustained_fast_cruise() {
    // The Engine mode is a twin-turbofan jet — a "normal aircraft" instead
    // of the UAV drones. Jet propulsion must trim level far above the
    // propeller corner speed and hold that fast, high-altitude cruise
    // without saturating the throttle (long range = fast + efficient).
    let cfg_path = format!("{}/../Engine.toml", env!("CARGO_MANIFEST_DIR"));
    let c = AircraftConfig::from_file(&cfg_path).expect("load Engine.toml");
    assert_eq!(c.propulsion, Propulsion::Jet, "Engine mode must be a jet");
    assert_eq!(c.engine_count, 2, "Engine mode must remain a twin");

    let mut st = AircraftState::default();
    let (elev, thr) = st.trim_level_flight(&c, 8000.0, 200.0);
    assert!(
        thr < 0.9,
        "fast cruise must not saturate throttle (got {thr:.2})"
    );

    // 20 s of hands-off flight at that trim: airspeed + altitude must hold
    // within a narrow envelope (no stall, no runaway dive/climb).
    let dt = 1.0 / 60.0;
    let alt0 = st.altitude();
    let mut tas = st.airspeed();
    for _ in 0..1200 {
        step(
            &mut st,
            &c,
            ControlInputs {
                elevator: elev,
                aileron: 0.0,
                rudder: 0.0,
                throttle: thr,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            None,
            None,
        );
        tas = st.airspeed();
    }
    assert!(
        tas > 180.0 && tas < 300.0,
        "jet must sustain fast cruise (TAS {tas:.1} m/s)"
    );
    assert!(
        (st.altitude() - alt0).abs() < 80.0,
        "fast cruise must hold altitude (drifted {:.1} m)",
        (st.altitude() - alt0).abs()
    );
}

#[test]
fn engine_mode_full_throttle_accelerates_past_trim_speed() {
    // The jet must be able to *sustain* level flight well beyond the
    // 200 m/s cruise trim at full throttle — where a constant-power
    // propeller would already be hitting its P/V ceiling. We sweep the
    // speed solver: any speed whose level-flight trim needs throttle
    // <= 1.0 is achievable by the jet. This is what makes ENGINE MODE
    // actually "fast".
    let cfg_path = format!("{}/../Engine.toml", env!("CARGO_MANIFEST_DIR"));
    let c = AircraftConfig::from_file(&cfg_path).expect("load Engine.toml");
    let mut max_sustained: f64 = 0.0;
    let mut vs: f64 = 200.0;
    while vs < 340.0 {
        let mut st = AircraftState::default();
        let (_elev, throttle) = st.trim_level_flight(&c, 8000.0, vs);
        if throttle <= 1.0 {
            max_sustained = vs;
            vs += 2.0;
        } else {
            break;
        }
    }
    assert!(
            max_sustained > 220.0,
            "full-throttle jet must sustain >220 m/s level flight at 8000 m (max sustained {max_sustained:.0} m/s)"
        );
}

#[test]
fn terrain_collision_stops_descent_on_a_mountain() {
    // A Gaussian 400 m mountain at the origin. The aircraft should NOT be
    // able to pierce it: it must rest clamped on the terrain surface at its
    // (x, y) position, i.e. pos_z = -h(x, y), even though its sea-level
    // altitude is still positive.
    let config = aircraft_default();
    let auth = Terrain::from_hills(vec![TerrainHill {
        centre: [0.0, 0.0],
        amplitude: 400.0,
        sigma: 500.0,
    }]);

    // Start right above the peak, diving straight down.
    let mut state = AircraftState {
        pos_x: 0.0,
        pos_y: 0.0,
        pos_z: -410.0, // altitude 410 m (10 m above the peak)
        w: 40.0,       // 40 m/s down in body frame (level attitude)
        ..AircraftState::default()
    };

    let dt = 1.0 / 120.0;
    for _ in 0..120 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&auth),
            None,
        );
    }

    // After 1 s of diving the aircraft must rest exactly on the peak's
    // surface, not below sea level.
    let ground_ned = -auth.height(state.pos_x, state.pos_y);
    assert!(
        (state.pos_z - ground_ned).abs() < 1.0,
        "aircraft did not rest on the terrain: pos_z {:.1} vs ground {:.1}",
        state.pos_z,
        ground_ned
    );
    assert!(
        state.pos_z < 0.0,
        "terrain should hold the aircraft above sea level (pos_z {:.1} < 0)",
        state.pos_z
    );
    // Vertical sink must be gone.
    let up_earth = Vector3::new(0.0, 0.0, -1.0);
    let up_body = state.rotation_earth_to_body().transform_vector(&up_earth);
    let bv = Vector3::new(state.u, state.v, state.w);
    assert!(
        bv.dot(&up_body) >= 0.0,
        "descent velocity into the ground was not killed"
    );
}

#[test]
fn water_collision_stops_descent_at_the_surface() {
    // Flat terrain at 0 with 5 m of water above it: the aircraft must rest at
    // the WATER SURFACE (altitude 5, pos_z = -5), NOT pierce it to the seafloor
    // (altitude 0, pos_z = 0) — the spec's "invisible seafloor" fix.
    let config = aircraft_default();
    let terrain = Terrain::flat(); // height 0 everywhere
    let water = WaterGrid::new(-50.0, -50.0, 10.0, 11, 11, vec![5.0; 121]); // 5 m depth over the origin
    let mut state = AircraftState {
        pos_x: 0.0,
        pos_y: 0.0,
        pos_z: -15.0, // altitude 15 m (10 m above the water surface at 5)
        w: 40.0,      // 40 m/s down
        ..AircraftState::default()
    };
    let dt = 1.0 / 120.0;
    for _ in 0..120 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&terrain),
            Some(&water),
        );
    }
    let surface_ned =
        -(terrain.height(state.pos_x, state.pos_y) + water.depth(state.pos_x, state.pos_y));
    assert!(
        (state.pos_z - surface_ned).abs() < 1.0,
        "aircraft must rest on the water surface: pos_z {:.1} vs surface {:.1}",
        state.pos_z,
        surface_ned
    );
    assert!(
        state.pos_z < -4.0,
        "aircraft pierced the water to the seafloor: pos_z {:.1} (want < -4)",
        state.pos_z
    );
}

#[test]
fn water_floor_inert_without_water() {
    // The same descent with water=None rests on the TERRAIN (flat at 0) — the
    // historical behaviour, pinned so wiring water never changes the dry case.
    let config = aircraft_default();
    let terrain = Terrain::flat();
    let mut state = AircraftState {
        pos_x: 0.0,
        pos_y: 0.0,
        pos_z: -5.0, // altitude 5 m
        w: 40.0,
        ..AircraftState::default()
    };
    let dt = 1.0 / 120.0;
    for _ in 0..120 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&terrain),
            None,
        );
    }
    let ground_ned = -terrain.height(state.pos_x, state.pos_y);
    assert!(
        (state.pos_z - ground_ned).abs() < 1.0,
        "no water: rest on terrain, pos_z {:.1} vs ground {:.1}",
        state.pos_z,
        ground_ned
    );
}

#[test]
fn water_floor_inert_when_depth_zero() {
    // Water present but depth 0: the water floor is inert (the terrain clamp at
    // 0 wins) — a dry riverbed / zero-depth cell must not lift the aircraft.
    let config = aircraft_default();
    let terrain = Terrain::flat();
    let water = WaterGrid::new(-50.0, -50.0, 10.0, 11, 11, vec![0.0; 121]);
    let mut state = AircraftState {
        pos_x: 0.0,
        pos_y: 0.0,
        pos_z: -5.0,
        w: 40.0,
        ..AircraftState::default()
    };
    let dt = 1.0 / 120.0;
    for _ in 0..120 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&terrain),
            Some(&water),
        );
    }
    let ground_ned = -terrain.height(state.pos_x, state.pos_y);
    assert!(
        (state.pos_z - ground_ned).abs() < 1.0,
        "depth 0: water floor inert, rest on terrain, pos_z {:.1} vs ground {:.1}",
        state.pos_z,
        ground_ned
    );
}

#[test]
fn flat_terrain_keeps_historical_sea_level_floor() {
    let config = aircraft_default();
    let mut state = AircraftState {
        pos_z: 10.0, // 10 m *below* the datum (pos_z>0)
        w: 10.0,
        ..AircraftState::default()
    };

    let dt = 1.0 / 120.0;
    let auth = Terrain::flat();
    for _ in 0..20 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&auth),
            None,
        );
    }
    assert!(
        state.pos_z <= 0.0,
        "flat terrain must clamp at sea level, got pos_z {:.1}",
        state.pos_z
    );
}

#[test]
fn grid_terrain_collision_stops_descent_on_a_ridge() {
    // A 300 m ridge running along east (j axis) at cells with i == 3.
    let nx = 7;
    let nz = 5;
    let mut heights: Vec<f64> = vec![0.0; nx * nz];
    for j in 0..nz {
        heights[3 + j * nx] = 300.0;
    }
    let auth = Terrain::from_grid(-3000.0, -2000.0, 1000.0, nx, nz, heights);

    let config = aircraft_default();
    let mut state = AircraftState {
        pos_x: 0.0, // north between cells 3 -> 3*1000-3000 = 0 ... 1000
        pos_y: 0.0,
        pos_z: -310.0, // 10 m above the 300 m ridge
        w: 40.0,
        ..AircraftState::default()
    };

    let dt = 1.0 / 120.0;
    for _ in 0..120 {
        step(
            &mut state,
            &config,
            ControlInputs {
                elevator: 0.0,
                aileron: 0.0,
                rudder: 0.0,
                throttle: 0.0,
                flap: 0.0,
                wing_sweep: 0.0,
            },
            None,
            dt,
            Some(&auth),
            None,
        );
    }

    let ground_ned = -auth.height(state.pos_x, state.pos_y);
    assert!(
        (state.pos_z - ground_ned).abs() < 1.0,
        "aircraft did not rest on the grid ridge: pos_z {:.1} vs ground {:.1}",
        state.pos_z,
        ground_ned
    );
    assert!(
        state.pos_z < 0.0,
        "grid terrain should hold the aircraft above sea level (pos_z {:.1})",
        state.pos_z
    );
}

#[test]
fn ground_effect_boosts_lift_near_the_surface() {
    let config = aircraft_default();
    let auth = Terrain::from_hills(vec![TerrainHill {
        centre: [0.0, 0.0],
        amplitude: 50.0,
        sigma: 1000.0,
    }]);
    let zero = Vector3::zeros();

    // Start from a trimmed level-flight state (net vertical force ~0) and
    // park it at the surface / 3 spans up. Terrain is the SAME peak, so the
    // two states differ only in their distance above it.
    let mut low = AircraftState {
        pos_x: 0.0,
        pos_y: 0.0,
        ..AircraftState::default()
    };
    low.trim_level_flight(&config, 50.5, 60.0); // 0.5 m over the 50 m peak
    let ge_low = ground_effect_factor(
        auth.altitude_above_ground(0.0, 0.0, low.altitude()),
        config.wing_span,
    );

    let mut high = low.clone();
    high.pos_z -= 3.0 * config.wing_span; // 3*span above the surface
    let ge_high = ground_effect_factor(
        auth.altitude_above_ground(0.0, 0.0, high.altitude()),
        config.wing_span,
    );

    let f_low = compute_forces_with_terrain(
        &low,
        &config,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        &zero,
        Some(&auth),
    );
    let f_high = compute_forces_with_terrain(
        &high,
        &config,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        &zero,
        Some(&auth),
    );
    let f_ref = compute_forces(
        &high,
        &config,
        ControlInputs {
            elevator: 0.0,
            aileron: 0.0,
            rudder: 0.0,
            throttle: 0.5,
            flap: 0.0,
            wing_sweep: 0.0,
        },
        &zero,
    );

    // Body -Z is up: ground effect must raise the upward lift near the
    // surface, so f_low.z < f_high.z (both ~ = +/- gravity balance).
    assert!(
        ge_low > 0.3 && ge_high < 0.01,
        "ground-effect factors wrong: low {ge_low:.2}, high {ge_high:.3}"
    );
    assert!(
        f_low.z < f_high.z,
        "ground effect should add lift: AGL~0 gave z {:.1}, 3·b gave z {:.1}",
        f_low.z,
        f_high.z
    );
    // 3 spans up the effect is negligible: the terrain force must match the
    // flat-ground reference to within ~0.2% of the aircraft weight.
    let weight = config.mass * 9.80665;
    let rel = (f_high.z - f_ref.z).abs() / weight;
    assert!(
        rel < 0.002,
        "3·b above ground should have ~no ground effect (Δ {rel:.4} of weight)"
    );
}

#[test]
fn orographic_wind_produces_updrafts_and_downdrafts() {
    // A north-facing windward slope: terrain rises to the north
    // (dh/dnorth > 0). A north wind is forced up it -> updraft
    // (negative NED vertical wind).
    let auth = Terrain::from_hills(vec![TerrainHill {
        centre: [1000.0, 0.0],
        amplitude: 400.0,
        sigma: 500.0,
    }]);

    // Just north of the datum (south of the peak), the slope climbs north.
    // The ground surface here is ~54 m ASL (Gaussian at 2 sigma), so fly at
    // 100 m to stay in the air while the decay term still bites.
    let north = 0.0;
    let east = 0.0;
    let wind = Vector3::new(10.0, 0.0, 0.0); // 10 m/s north
    let orog = auth.orographic_wind(&wind, north, east, 100.0, 300.0);

    assert!(
        orog.z < 0.0,
        "windward slope must push air up (NED z<0), got {:.3}",
        orog.z
    );

    // A wind blowing *south* down the same slope is a downdraft (NED z>0).
    let wind_south = Vector3::new(-10.0, 0.0, 0.0);
    let orog_south = auth.orographic_wind(&wind_south, north, east, 100.0, 300.0);
    assert!(
        orog_south.z > 0.0,
        "leeward/downwind side must push air down (NED z>0), got {:.3}",
        orog_south.z
    );

    // Effect decays away from the ground.
    let high = auth.orographic_wind(&wind, north, east, 1000.0, 300.0);
    assert!(
        high.z.abs() < orog.z.abs() * 0.1,
        "orographic wind must decay with altitude (high {:.3} vs near {:.3})",
        high.z,
        orog.z
    );
}

#[test]
fn banked_attitude_kinematics_match_euler_rates() {
    // Regression: the quaternion update must be `0.5 * omega * q` (earth-
    // to-body), not `0.5 * q * omega`. With the wrong order a banked
    // attitude carrying combined p/q/r rates evolved the wrong way — the
    // Euler pitch rate ran opposite to `q*cos(phi) - r*sin(phi)` — so every
    // sustained turn diverged within ~20 s. Level flight and single-axis
    // moves looked fine, which is why the bug hid for so long.
    use nalgebra::UnitQuaternion;

    let config = aircraft_default();
    let mut state = AircraftState::default();
    state.trim_level_flight(&config, 1000.0, 18.0);

    // Add a bank and a pitch offset about the body axes, then read the
    // actual resulting Euler angles rather than assuming a convention.
    let base = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        state.q0, state.q1, state.q2, state.q3,
    ));
    let extra = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -20.0_f64.to_radians())
        * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 5.0_f64.to_radians());
    let q_att = (base * extra).normalize();
    state.q0 = q_att.w;
    state.q1 = q_att.i;
    state.q2 = q_att.j;
    state.q3 = q_att.k;

    // Combined body rates: exactly the case the old multiplication order
    // got wrong.
    let (p, q_rate, r) = (0.4, 0.2, 0.3);
    state.p = p;
    state.q = q_rate;
    state.r = r;

    let (phi0, theta0, _psi0) = state.euler_angles();

    // A tiny step keeps the aero moments from changing the rates enough to
    // matter, so the attitude change is dominated by the kinematics.
    let dt = 1e-5;
    let controls = ControlInputs {
        elevator: 0.0,
        aileron: 0.0,
        rudder: 0.0,
        throttle: 0.0,
        flap: 0.0,
        wing_sweep: 0.0,
    };
    step(&mut state, &config, controls, None, dt, None, None);

    let (phi1, theta1, _psi1) = state.euler_angles();
    let wrap = |a: f64| {
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut w = a % two_pi;
        if w > std::f64::consts::PI {
            w -= two_pi;
        } else if w <= -std::f64::consts::PI {
            w += two_pi;
        }
        w
    };
    let phi_dot = wrap(phi1 - phi0) / dt;
    let theta_dot = wrap(theta1 - theta0) / dt;

    let expected_phi_dot = p + theta0.tan() * (q_rate * phi0.sin() + r * phi0.cos());
    let expected_theta_dot = q_rate * phi0.cos() - r * phi0.sin();

    assert!(
        (theta_dot - expected_theta_dot).abs() < 1e-3,
        "theta_dot {:.5} != {:.5} (quaternion kinematics order regression)",
        theta_dot,
        expected_theta_dot
    );
    assert!(
        (phi_dot - expected_phi_dot).abs() < 1e-2,
        "phi_dot {:.5} != {:.5} (quaternion kinematics order regression)",
        phi_dot,
        expected_phi_dot
    );
}

fn toml_config(name: &str) -> AircraftConfig {
    let path = format!("{}/../{}", env!("CARGO_MANIFEST_DIR"), name);
    AircraftConfig::from_file(&path).unwrap_or_else(|e| panic!("load {name}: {e}"))
}

#[test]
fn sweep_rad_maps_control_fraction() {
    let config = toml_config("m_sweep_mini.toml");
    assert_eq!(config.sweep_rad(0.0), 0.0);
    assert!((config.sweep_rad(1.0) - 24.0_f64.to_radians()).abs() < 1e-12);
    assert!((config.sweep_rad(2.0) - 24.0_f64.to_radians()).abs() < 1e-12);
}

#[test]
fn fixed_wing_configs_ignore_sweep() {
    let config = toml_config("MQI.toml");
    let state = AircraftState {
        u: 30.0,
        w: 2.0,
        ..Default::default()
    };
    let controls = |sweep| ControlInputs {
        elevator: 0.0,
        aileron: 0.0,
        rudder: 0.0,
        throttle: 0.0,
        flap: 0.0,
        wing_sweep: sweep,
    };
    let zero = Vector3::zeros();
    let clean = aero_flow(&state, &config, controls(0.0), &zero, None).cl_cd();
    let swept = aero_flow(&state, &config, controls(1.0), &zero, None).cl_cd();
    assert_eq!(clean, swept);
}

#[test]
fn sweep_changes_mini_lift_and_drag() {
    let config = toml_config("m_sweep_mini.toml");
    let zero = Vector3::zeros();
    let controls = |sweep| ControlInputs {
        elevator: 0.0,
        aileron: 0.0,
        rudder: 0.0,
        throttle: 0.0,
        flap: 0.0,
        wing_sweep: sweep,
    };

    // At a fixed positive alpha, sweep reduces the lift-curve slope.
    let lifting = AircraftState {
        u: 22.0,
        w: 2.0,
        ..Default::default()
    };
    let (cl_clean, _) = aero_flow(&lifting, &config, controls(0.0), &zero, None).cl_cd();
    let (cl_swept, _) = aero_flow(&lifting, &config, controls(1.0), &zero, None).cl_cd();
    assert!(
        cl_swept < cl_clean,
        "sweep must reduce CL: {cl_clean} -> {cl_swept}"
    );

    // At zero alpha the CL-slope effect is absent, isolating the parasite rise.
    let zero_alpha = AircraftState {
        u: 22.0,
        ..Default::default()
    };
    let (_, cd_clean) = aero_flow(&zero_alpha, &config, controls(0.0), &zero, None).cl_cd();
    let (_, cd_swept) = aero_flow(&zero_alpha, &config, controls(1.0), &zero, None).cl_cd();
    assert!(
        cd_swept > cd_clean,
        "sweep must add parasite drag: {cd_clean} -> {cd_swept}"
    );
}

#[test]
fn effective_panels_rotate_outer_wing() {
    let config = toml_config("m_sweep_mini.toml");
    let unswept = config.effective_collision_panels(0.0);
    let swept = config.effective_collision_panels(24.0_f64.to_radians());
    let panel = |panels: &[crate::config::CollisionPanel], id: &str| {
        panels
            .iter()
            .find(|p| p.id == id)
            .unwrap_or_else(|| panic!("missing {id}"))
            .cp
    };
    assert_ne!(
        panel(&unswept, "outer_wing_l"),
        panel(&swept, "outer_wing_l")
    );
    assert_eq!(panel(&unswept, "nose_cone"), panel(&swept, "nose_cone"));
}

#[test]
fn mini_induced_drag_has_physical_oswald_efficiency() {
    let config = toml_config("m_sweep_mini.toml");
    let e = 1.0 / (std::f64::consts::PI * config.aspect_ratio() * config.induced_drag_k());
    assert!(
        (0.5..=1.01).contains(&e),
        "Oswald efficiency must be physical (within rounding), got {e}"
    );
}

#[test]
fn mini_trims_at_mission_speed_after_retune() {
    let config = toml_config("m_sweep_mini.toml");
    let mut state = AircraftState::default();
    let (elevator, throttle) = state.trim_level_flight(&config, 1000.0, 22.0);
    assert!(
        elevator.is_finite(),
        "elevator trim is not finite: {elevator}"
    );
    assert!(
        throttle.is_finite(),
        "throttle trim is not finite: {throttle}"
    );
    assert!(
        (0.0..=1.0).contains(&throttle),
        "throttle out of range: {throttle}"
    );
}

#[test]
fn twin_engine_arm_matches_scaled_visual() {
    let config = toml_config("TwinEngine.toml");
    assert!((config.engine_lateral_arm - 4.8).abs() < 1e-9);
}
