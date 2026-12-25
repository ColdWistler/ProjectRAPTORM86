//! 4th-order Runge-Kutta (RK4) rigid-body integrator.
//!
//! The integrator advances a 13-element state vector consisting of:
//!   * Earth-frame position `(x, y, z)` — 3
//!   * Body-frame linear velocity `(u, v, w)` — 3
//!   * Quaternion orientation `(q0, q1, q2, q3)` — 4
//!   * Body-frame angular rates `(p, q, r)` — 3
//!
//! # Standards References
//! - Runge–Kutta coefficients and stage construction: Press et al.,
//!   *Numerical Recipes in C*, 2nd ed., §16.1 (classic RK4).
//! - Quaternion kinematics `dq/dt = ½·q⊗ω`: Stevens & Lewis,
//!   *Aircraft Control and Simulation*, 2nd ed., §3.2.
//! - Euler's rigid-body moment equations: Stevens & Lewis §3.3.

use nalgebra::{UnitQuaternion, Vector3};

use crate::aero::aero_flow;
use crate::aero::ControlInputs;
use crate::config::AircraftConfig;
use crate::hitbox::resolve_contacts;
use crate::props::{check_prop_contacts, PropPrimitive};
use crate::shape::compute_shape_wind;
use crate::state::AircraftState;
use crate::terrain::Terrain;
use crate::water::WaterGrid;

// ---------------------------------------------------------------------------
// Integrator tuning constants
// ---------------------------------------------------------------------------

/// Orographic vertical-wind decay height scale (m AGL) applied inside
/// [`step`] when a terrain is active. Matches the decay scale documented on
/// [`Terrain::orographic_wind`].
pub const OROGRAPHIC_DECAY_SCALE: f64 = 300.0;

/// Guard numerator floor for the alpha-dot computation `(u·ẇ − w·u̇)/(u²+w²)`:
/// avoids a division blow-up at (near) zero horizontal airspeed. Values below
/// this are treated as vertically-incident flow.
const ALPHA_DOT_SQ_MIN: f64 = 1e-6;

/// Compressed state used for RK4 derivative evaluation.
#[derive(Clone)]
struct DynState {
    pos_x: f64,
    pos_y: f64,
    pos_z: f64,
    u: f64,
    v: f64,
    w: f64,
    q0: f64,
    q1: f64,
    q2: f64,
    q3: f64,
    p: f64,
    q: f64,
    r: f64,
}

impl From<&AircraftState> for DynState {
    fn from(s: &AircraftState) -> Self {
        DynState {
            pos_x: s.pos_x,
            pos_y: s.pos_y,
            pos_z: s.pos_z,
            u: s.u,
            v: s.v,
            w: s.w,
            q0: s.q0,
            q1: s.q1,
            q2: s.q2,
            q3: s.q3,
            p: s.p,
            q: s.q,
            r: s.r,
        }
    }
}

impl DynState {
    /// Convert a dynamic state back into an `AircraftState`.
    fn into_state(self) -> AircraftState {
        AircraftState {
            pos_x: self.pos_x,
            pos_y: self.pos_y,
            pos_z: self.pos_z,
            u: self.u,
            v: self.v,
            w: self.w,
            q0: self.q0,
            q1: self.q1,
            q2: self.q2,
            q3: self.q3,
            p: self.p,
            q: self.q,
            r: self.r,
        }
    }

    /// Estimate the unit quaternion from the (possibly unnormalized) scalar
    /// components, used during intermediate RK4 stages where the norm is
    /// only approximately 1.
    fn rotation(&self) -> UnitQuaternion<f64> {
        UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            self.q0, self.q1, self.q2, self.q3,
        ))
    }
}

/// Compute the time-derivative of the full dynamics state.
fn derivatives(
    s: &DynState,
    config: &AircraftConfig,
    controls: ControlInputs,
    wind_earth: &Vector3<f64>,
    terrain: Option<&Terrain>,
) -> (DynState, Vector3<f64>) {
    // --- Reconstruct an AircraftState to reuse aero/observer logic ------
    let aircraft = s.clone().into_state();
    let flow = aero_flow(&aircraft, config, controls, wind_earth, terrain);
    let mut forces = flow.forces(&aircraft, config, controls);

    // Shape-based wind interaction: the imposed wind pushes on the aircraft's
    // flat-plate collision-shape panels, adding a geometry-dependent force.
    // Morphing wings rotate their outer panels with the current sweep input.
    let panels = config.effective_collision_panels(config.sweep_rad(controls.wing_sweep));
    let (shape_force, shape_moment) = compute_shape_wind(&aircraft, &panels, wind_earth);
    forces += shape_force;

    // --- Translational kinematics ---------------------------------------
    let rot_earth_to_body: UnitQuaternion<f64> = s.rotation();
    let rot_body_to_earth = rot_earth_to_body.inverse();
    let body_vel = Vector3::new(s.u, s.v, s.w);
    let earth_vel = rot_body_to_earth.transform_vector(&body_vel);

    // --- Translational dynamics (Newton's 2nd law, rotating frame) ------
    let omega = Vector3::new(s.p, s.q, s.r);
    let mass = config.mass.max(1e-6);
    let accel = forces / mass - omega.cross(&body_vel);

    // --- Specific force (what an accelerometer reads) -------------------
    // `forces` already includes gravity. Removing it leaves the
    // non-gravitational (aerodynamic + thrust) force, whose body-normal
    // component divided by g0 is the signed load factor a HUD displays.
    let gravity_body =
        rot_earth_to_body.transform_vector(&Vector3::new(0.0, 0.0, config.mass * crate::aero::G));
    let specific_force = (forces - gravity_body) / mass;

    // --- Rotational kinematics: quaternion propagation ------------------
    // Positive q (pitch rate about body +Y) is a nose-up rotation for this
    // quaternion convention (see trim_level_flight / from_axis_angle(-Y)),
    // matching the -omega.cross(&body_vel) transport term above.
    let omega_quat = nalgebra::Quaternion::new(0.0, -s.p, -s.q, -s.r);
    let q_as_quat = nalgebra::Quaternion::new(s.q0, s.q1, s.q2, s.q3);
    let q_view_dot = 0.5 * omega_quat * q_as_quat;

    // --- Alpha-dot from the kinematic acceleration (for Cm_adot damping).
    //     alpha = atan2(w, u)  =>  d(alpha)/dt = (u*w_dot - w*u_dot) / (u² + w²).
    //     The body accelerations depend only on the forces, not the moments,
    //     so there is no circularity here.
    let v_t_sq = s.u * s.u + s.w * s.w;
    let alpha_dot = (s.u * accel.z - s.w * accel.x) / v_t_sq.max(ALPHA_DOT_SQ_MIN);

    // --- Rotational dynamics (Euler's equations) ------------------------
    let mut moments = flow.moments(&aircraft, config, controls, alpha_dot);
    moments += shape_moment;
    let ixx = config.ixx.max(1e-6);
    let iyy = config.iyy.max(1e-6);
    let izz = config.izz.max(1e-6);
    let p_dot = (moments.x + (iyy - izz) * s.q * s.r) / ixx;
    let q_dot = (moments.y + (izz - ixx) * s.p * s.r) / iyy;
    let r_dot = (moments.z + (ixx - iyy) * s.p * s.q) / izz;

    // --- Assemble the derivative vector ---------------------------------
    (
        DynState {
            pos_x: earth_vel.x,
            pos_y: earth_vel.y,
            pos_z: earth_vel.z,
            u: accel.x,
            v: accel.y,
            w: accel.z,
            q0: q_view_dot.w,
            q1: q_view_dot.i,
            q2: q_view_dot.j,
            q3: q_view_dot.k,
            p: p_dot,
            q: q_dot,
            r: r_dot,
        },
        specific_force,
    )
}

/// Advance the aircraft state by `dt` seconds using RK4 with full 6-DOF control inputs.
///
/// `terrain` (optional) enables terrain ground collision, ground-effect force
/// augmentation and orographic (terrain-induced) vertical wind. With `None`
/// the aircraft flies over a flat infinite plane at the reference datum.
/// `water` (optional) is a depth grid: where it reports depth > 0 the water
/// surface (`terrain_height + depth`) becomes the collision floor, so the
/// aircraft can no longer sink below it over ocean/lakes/rivers (physical water
/// — the "invisible seafloor" fix). Water affects only the clamp, not aero.
///
/// Terrain/water-only convenience wrapper: delegates to [`step_with_props`] with
/// an empty prop list, so terrain-only callers are unchanged (v0.5.0 §6).
pub fn step(
    state: &mut AircraftState,
    config: &AircraftConfig,
    controls: ControlInputs,
    wind_earth: Option<&Vector3<f64>>,
    dt: f64,
    terrain: Option<&Terrain>,
    water: Option<&WaterGrid>,
) -> Vector3<f64> {
    step_with_props(state, config, controls, wind_earth, dt, terrain, water, &[])
}

/// Advance the aircraft state by `dt` seconds using RK4, additionally testing
/// the aircraft against a list of static [`PropPrimitive`]s (placed buildings /
/// airport props, v0.5.0 §6). Prop contacts are resolved as a **soft impulse**
/// after the ground/water clamp (positional de-penetration + inward-velocity
/// cancellation + a clamped angular impulse from the contact moment); the
/// ground/water clamp is re-applied afterwards so it remains the net. An empty
/// `props` slice is a no-op for the prop path, so this reduces exactly to
/// [`step`]. No crash-and-respawn or damage model in 0.5.0.
#[allow(clippy::too_many_arguments)]
pub fn step_with_props(
    state: &mut AircraftState,
    config: &AircraftConfig,
    controls: ControlInputs,
    wind_earth: Option<&Vector3<f64>>,
    dt: f64,
    terrain: Option<&Terrain>,
    water: Option<&WaterGrid>,
    props: &[PropPrimitive],
) -> Vector3<f64> {
    let s0 = DynState::from(&*state);
    let half = dt * 0.5;

    // Resolve the wind field once for the entire step (quasi-static over dt),
    // adding any terrain-orographic vertical wind on top of the supplied field.
    let zero_wind = Vector3::zeros();
    let mut wind_buf = wind_earth.copied().unwrap_or(zero_wind);
    if let Some(t) = terrain {
        let wr = wind_earth.unwrap_or(&zero_wind);
        wind_buf += t.orographic_wind(
            wr,
            state.pos_x,
            state.pos_y,
            state.altitude(),
            OROGRAPHIC_DECAY_SCALE, // orographic decay height scale (m AGL)
        );
    }
    let wind = &wind_buf;

    let k1 = derivatives(&s0, config, controls, wind, terrain);

    let s2 = add_scaled(&s0, &k1.0, half);
    let k2 = derivatives(&s2, config, controls, wind, terrain);

    let s3 = add_scaled(&s0, &k2.0, half);
    let k3 = derivatives(&s3, config, controls, wind, terrain);

    let s4 = add_scaled(&s0, &k3.0, dt);
    let k4 = derivatives(&s4, config, controls, wind, terrain);

    // Combine the four stage slopes: (k1 + 2k2 + 2k3 + k4)/6.
    let one_sixth = dt / 6.0;
    let combined = combine_k(&k1.0, &k2.0, &k3.0, &k4.0, one_sixth);
    let next = add_scaled(&s0, &combined, 1.0);

    *state = next.into_state();
    state.normalize_quaternion();

    // --- Ground-plane collision (the net) --------------------------------
    clamp_to_ground(state, terrain, water);

    // --- Prop collision (v0.5.0 §6, soft impulse) ------------------------
    // Resolved after the ground clamp; the clamp is re-applied so the
    // ground/water surface remains the net. A no-op when `props` is empty.
    if !props.is_empty() {
        resolve_prop_contacts(state, config, controls, props, dt);
        clamp_to_ground(state, terrain, water);
    }

    // Specific force at the start of the step: the value the frame captured
    // right after this step will report (one 1/30 s step behind the state).
    k1.1
}

/// Clamp the aircraft to the ground/water surface (the collision "net").
///
/// NED frame: altitude = -pos_z. Without a terrain the ground is a flat plane
/// at the reference datum (pos_z = 0). With terrain supplied the ground follows
/// the elevation surface `h(pos_x, pos_y)`, i.e. the aircraft rests on
/// pos_z = -h. Physical water lifts the floor: where the water grid reports
/// depth > 0 the water surface (`terrain + depth`) is the floor, so the
/// aircraft can no longer sink below it. On contact the position is clamped to
/// the surface, the downward velocity is projected out, and the body angular
/// rates are killed so the aircraft settles instead of tumbling/skipping.
fn clamp_to_ground(
    state: &mut AircraftState,
    terrain: Option<&Terrain>,
    water: Option<&WaterGrid>,
) {
    let terrain_h = match terrain {
        Some(t) => t.height(state.pos_x, state.pos_y),
        None => 0.0,
    };
    let mut ground_h = terrain_h;
    if let Some(w) = water {
        let d = w.depth(state.pos_x, state.pos_y);
        if d > 0.0 {
            ground_h += d;
        }
    }
    let ground_z_ned = -ground_h;
    if state.pos_z > ground_z_ned {
        state.pos_z = ground_z_ned;
        // Project out the downward component of the earth-frame velocity by
        // removing it from the body-frame velocity. NED up is -z.
        let rot_earth_to_body = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            state.q0, state.q1, state.q2, state.q3,
        ));
        let up_earth = Vector3::new(0.0, 0.0, -1.0); // NED up is -z
        let up_body = rot_earth_to_body.transform_vector(&up_earth);
        let bv = Vector3::new(state.u, state.v, state.w);
        let velocity_along_up = bv.dot(&up_body);
        if velocity_along_up < 0.0 {
            let corrected = bv - up_body * velocity_along_up;
            state.u = corrected.x;
            state.v = corrected.y;
            state.w = corrected.z;
        }
        // Kill the body angular rates on contact so an aircraft that touches
        // down with residual roll/pitch/yaw momentum settles instead of
        // tumbling/skipping along the surface.
        state.p = 0.0;
        state.q = 0.0;
        state.r = 0.0;
    }
}

/// Upper bound on the angular-rate change from a single prop-contact impulse
/// (rad/s). Keeps the soft-impulse moment term from blowing the attitude up if
/// a panel is deeply embedded; the ground clamp remains the net.
const PROP_MAX_RATE_DELTA: f64 = 4.0;

/// Resolve aircraft-vs-prop contacts as a soft impulse (v0.5.0 §6).
///
/// 1. **De-penetrate:** push the position out along the deepest contact normal.
/// 2. **Soft stop:** project out the velocity component directed into each
///    penetrating surface (no bounce, no damage).
/// 3. **Moment:** apply the contact-offset torque (from [`resolve_contacts`],
///    `position_ned` vs CG) as a body-frame angular-rate impulse, clamped to
///    [`PROP_MAX_RATE_DELTA`] per axis.
///
/// The caller re-applies [`clamp_to_ground`] afterwards so the ground/water
/// surface remains the net. No-op when there are no contacts.
fn resolve_prop_contacts(
    state: &mut AircraftState,
    config: &AircraftConfig,
    controls: ControlInputs,
    props: &[PropPrimitive],
    dt: f64,
) {
    let panels = config.effective_collision_panels(config.sweep_rad(controls.wing_sweep));
    let contacts = check_prop_contacts(state, &panels, props);
    if contacts.is_empty() {
        return;
    }

    // Contact-offset moment about the (pre-correction) CG, computed before any
    // state mutation so the arm is consistent with the detected contacts.
    // (resolve_contacts only reads the CG; the mutable reborrow ends here.)
    let (_, moment) = resolve_contacts(state, &contacts, dt);

    // 1. De-penetrate along the deepest contact normal.
    let mut deepest = 0usize;
    for i in 1..contacts.len() {
        if contacts[i].penetration > contacts[deepest].penetration {
            deepest = i;
        }
    }
    let dc = &contacts[deepest];
    if dc.penetration > 0.0 {
        state.pos_x += dc.normal_ned.x * dc.penetration;
        state.pos_y += dc.normal_ned.y * dc.penetration;
        state.pos_z += dc.normal_ned.z * dc.penetration;
    }

    // 2. Soft stop: cancel velocity directed into each penetrating surface.
    let rot_earth_to_body = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        state.q0, state.q1, state.q2, state.q3,
    ));
    let rot_body_to_earth = rot_earth_to_body.inverse();
    let mut vel_ned = rot_body_to_earth.transform_vector(&Vector3::new(state.u, state.v, state.w));
    for c in contacts.iter() {
        if c.penetration > 0.0 {
            let vn = vel_ned.dot(&c.normal_ned);
            if vn < 0.0 {
                vel_ned -= c.normal_ned * vn;
            }
        }
    }
    let vel_body = rot_earth_to_body.transform_vector(&vel_ned);
    state.u = vel_body.x;
    state.v = vel_body.y;
    state.w = vel_body.z;

    // 3. Contact-offset moment -> clamped body-frame angular-rate impulse.
    let moment_body = rot_earth_to_body.transform_vector(&moment);
    let ixx = config.ixx.max(1e-6);
    let iyy = config.iyy.max(1e-6);
    let izz = config.izz.max(1e-6);
    let clamp = PROP_MAX_RATE_DELTA;
    state.p = (state.p + moment_body.x / ixx * dt).clamp(-clamp, clamp);
    state.q = (state.q + moment_body.y / iyy * dt).clamp(-clamp, clamp);
    state.r = (state.r + moment_body.z / izz * dt).clamp(-clamp, clamp);
}

/// `a + b * scale` element-wise, used for RK4 stage construction.
fn add_scaled(a: &DynState, b: &DynState, scale: f64) -> DynState {
    DynState {
        pos_x: a.pos_x + scale * b.pos_x,
        pos_y: a.pos_y + scale * b.pos_y,
        pos_z: a.pos_z + scale * b.pos_z,
        u: a.u + scale * b.u,
        v: a.v + scale * b.v,
        w: a.w + scale * b.w,
        q0: a.q0 + scale * b.q0,
        q1: a.q1 + scale * b.q1,
        q2: a.q2 + scale * b.q2,
        q3: a.q3 + scale * b.q3,
        p: a.p + scale * b.p,
        q: a.q + scale * b.q,
        r: a.r + scale * b.r,
    }
}

/// Weighted combination `(k1 + 2*k2 + 2*k3 + k4) * w`.
fn combine_k(k1: &DynState, k2: &DynState, k3: &DynState, k4: &DynState, w: f64) -> DynState {
    DynState {
        pos_x: (k1.pos_x + 2.0 * k2.pos_x + 2.0 * k3.pos_x + k4.pos_x) * w,
        pos_y: (k1.pos_y + 2.0 * k2.pos_y + 2.0 * k3.pos_y + k4.pos_y) * w,
        pos_z: (k1.pos_z + 2.0 * k2.pos_z + 2.0 * k3.pos_z + k4.pos_z) * w,
        u: (k1.u + 2.0 * k2.u + 2.0 * k3.u + k4.u) * w,
        v: (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v) * w,
        w: (k1.w + 2.0 * k2.w + 2.0 * k3.w + k4.w) * w,
        q0: (k1.q0 + 2.0 * k2.q0 + 2.0 * k3.q0 + k4.q0) * w,
        q1: (k1.q1 + 2.0 * k2.q1 + 2.0 * k3.q1 + k4.q1) * w,
        q2: (k1.q2 + 2.0 * k2.q2 + 2.0 * k3.q2 + k4.q2) * w,
        q3: (k1.q3 + 2.0 * k2.q3 + 2.0 * k3.q3 + k4.q3) * w,
        p: (k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p) * w,
        q: (k1.q + 2.0 * k2.q + 2.0 * k3.q + k4.q) * w,
        r: (k1.r + 2.0 * k2.r + 2.0 * k3.r + k4.r) * w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aero::G;

    fn config() -> AircraftConfig {
        let path = format!("{}/../aircraft.toml", env!("CARGO_MANIFEST_DIR"));
        AircraftConfig::from_file(&path).expect("aircraft.toml should load")
    }

    #[test]
    fn step_returns_level_flight_specific_force() {
        let config = config();
        let mut state = AircraftState::default();
        let (elevator, throttle) = state.trim_level_flight(&config, 1000.0, 60.0);
        let controls = ControlInputs {
            elevator,
            aileron: 0.0,
            rudder: 0.0,
            throttle,
            flap: 0.0,
            wing_sweep: 0.0,
        };

        let specific_force = step(&mut state, &config, controls, None, 0.01, None, None);
        // Body +Z points down, so a positive normal load is upward specific
        // force, i.e. the negative body-Z component.
        let load = -specific_force.z / G;
        assert!(
            (0.9..=1.1).contains(&load),
            "level-flight body-normal load = {load}, expected about 1"
        );
    }
}
