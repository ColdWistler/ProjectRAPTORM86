//! Flat-plate collision-shape wind interaction.
//!
//! The aircraft carries a set of flat-plate panels (the "collision shape").
//! The imposed wind pours onto each panel and pushes it with a pressure force
//! proportional to the wind speed component normal to the panel, scaled by the
//! panel area and a flat-plate drag coefficient. Because every panel has a
//! centre of pressure offset from the CG, the resulting force also produces a
//! moment that rolls/pitches/yaws the aircraft depending on its shape.
//!
//! This is deliberately driven by the *wind field* (not the aircraft's own
//! relative airspeed, which the coefficient-based aerodynamics in `aero.rs`
//! already handle). In still air the wind is zero and these panels add
//! nothing, so the level-flight trim behaviour is preserved unchanged.
//!
//! Convention matches the rest of the engine: body frame with nose +X,
//! right +Y, down +Z; the wind is supplied in the Earth NED frame as everywhere else.
//!
//! # Standards References
//! - Flat-plate pressure model: Hoerner, *Fluid-Dynamic Drag*, 2nd ed., §3-11
//!   (bluff body drag coefficients; Cd ≈ 1.2 for a flat plate normal to flow).
//! - Turbulent skin-friction correlation: Schlichting, *Boundary-Layer Theory*,
//!   8th ed., §9.2 (`C_f = 0.074 / Re^(1/5)`).
//! - Form-factor estimate: Hoerner, *Fluid-Dynamic Drag*, §6-3.

use nalgebra::Vector3;

use crate::config::CollisionPanel;
use crate::state::AircraftState;

/// Sea-level air density (kg/m³), used for the shape-pressure magnitude.
pub const RHO_SL: f64 = 1.225;
/// Dynamic viscosity of air at sea level (Pa·s) for Reynolds number.
const MU_AIR: f64 = 1.81e-5;

/// Stream-velocity guard (m/s): below this the panel wind is treated as
/// zero and no force is produced (matches the "still air adds nothing"
/// design note at the top of this module).
const STREAM_VEL_MIN: f64 = 1e-6;

/// Floor applied to the caller-supplied mesh frontal/wetted areas (m²) so the
/// load magnitude never collapses if a degenerate metric is passed in.
const AREA_MIN: f64 = 1e-6;

/// Floor applied to the caller-supplied reference length (m).
const REFERENCE_LEN_MIN: f64 = 0.1;

/// Floor on the cross-section diameter derived from the frontal area (m).
const CROSS_DIAM_MIN: f64 = 0.1;

/// Clamp on the body slenderness ratio used for the form factor (a very
/// stubby body is never *more* separated than a flat plate).
const THICKNESS_MAX: f64 = 1.0;

/// Flat-plate turbulent skin friction `C_f = 0.074 / Re^(1/5)`
/// (Schlichting §9.2). Below this Reynolds number the flow is treated as
/// laminar/low-Re with a fixed `C_f` floor.
const SKIN_FRICTION_RAW_CONST: f64 = 0.074;
const SKIN_FRICTION_RE_EXP: f64 = 0.2;
const SKIN_FRICTION_RE_MIN: f64 = 10.0;
const SKIN_FRICTION_RE_LOW: f64 = 0.02;

/// Form-factor polynomial coefficients (Hoerner §6-3): skin-friction is
/// amplified by `1 + 1.5·(t/L)^(3/2) + 7·(t/L)^3`.
const FORM_FACTOR_A: f64 = 1.5;
const FORM_FACTOR_B: f64 = 7.0;

/// Pressure (form) drag on the frontal area: `Cd_p = 0.10 + 1.1/(1+(L/D/1.5)²)`
/// (≈1.2 for a flat plate at L/D→0, ≈0.1 for a long fuselage at L/D≈8).
const PRESS_CD_BASE: f64 = 0.10;
const PRESS_CD_BLUF_BODY: f64 = 1.1;
const CD_SLENDERNESS_CHAR: f64 = 1.5;

/// Compute the body-frame force and moment produced by the wind impinging on
/// the aircraft's flat-plate collision-shape panels.
///
/// Returns `(forces, moments)` in the **body** frame: force in Newtons,
/// moment in N·m (`[roll, pitch, yaw]` = `[L, M, N]`).
pub fn compute_shape_wind(
    state: &AircraftState,
    panels: &[CollisionPanel],
    wind_earth: &Vector3<f64>,
) -> (Vector3<f64>, Vector3<f64>) {
    let mut force = Vector3::zeros();
    let mut moment = Vector3::zeros();

    // Wind velocity expressed in the body frame: the air is moving in this
    // direction relative to the aircraft's axes.
    let wind_body = state.rotation_earth_to_body().transform_vector(wind_earth);

    for panel in panels {
        let n_raw = Vector3::new(panel.normal[0], panel.normal[1], panel.normal[2]);
        if n_raw.norm() < 1e-12 {
            continue;
        }
        let n = n_raw.normalize();
        let cp = Vector3::new(panel.cp[0], panel.cp[1], panel.cp[2]);

        // Wind-speed component normal to the panel surface.
        let vn = wind_body.dot(&n);

        // Flat-plate pressure: F = ½·ρ·|vn|·vn·A·Cd, directed along +n (the
        // wind pushes the panel in its own normal direction). The |vn|·vn form
        // keeps the sign correct for wind approaching from either side.
        let f = 0.5 * RHO_SL * vn.abs() * vn * panel.area * panel.cd;

        force += n * f;
        // Moment from the force applied at the centre of pressure, about the
        // CG.
        moment += cp.cross(&(n * f));
    }

    (force, moment)
}

impl Default for ImportedAero {
    fn default() -> Self {
        ImportedAero {
            force: Vector3::zeros(),
            moment: Vector3::zeros(),
            frontal_area: 0.0,
            wetted_area: 0.0,
            reference_len: 0.0,
            cd_frontal: 0.0,
            re: 0.0,
        }
    }
}

/// Diagnostics + result of a realistic imported-shape drag computation.
#[derive(Debug, Clone, Copy)]
pub struct ImportedAero {
    /// Total aerodynamic force in the body frame (N).
    pub force: Vector3<f64>,
    /// Total aerodynamic moment about the body origin (N·m), `[roll,pitch,yaw]`.
    pub moment: Vector3<f64>,
    /// Projected frontal area normal to the stream (m²) — resolution independent.
    pub frontal_area: f64,
    /// Wetted (surface) area (m²).
    pub wetted_area: f64,
    /// Reference (stream-wise) length for Reynolds number (m).
    pub reference_len: f64,
    /// Total drag coefficient referenced to the frontal area.
    pub cd_frontal: f64,
    /// Reynolds number based on the reference length.
    pub re: f64,
}

/// Physically-grounded drag for an arbitrary imported model, replacing the
/// crude "every panel is a flat plate with Cd=1.2" model.
///
/// The body is decomposed into:
///  - **Skin friction** on the wetted area, via the turbulent flat-plate
///    correlation `C_f = 0.074 / Re^(1/5)` (Schlichting), scaled by a
///    Hoerner form factor `K = 1 + 1.5(t/l)^1.5 + 7(t/l)^3` that accounts for
///    how strongly the thickness ratio inflates the friction drag of a
///    non-streamlined body.
///  - **Pressure / form drag** on the projected frontal area, from a
///    slenderness-dependent drag coefficient: bluff bodies approach ~1.2,
///    neatly streamlined bodies fall toward ~0.05–0.15.
///
/// The total drag acts along the stream direction (downstream), and the
/// per-panel centre-of-pressure offsets still produce a realistic roll / pitch
/// / yaw moment when the model is yawed or pitched in the flow. Wetted area,
/// frontal area and reference length are supplied precomputed from the source
/// mesh (resolution independent) so the magnitude does not drift with the
/// voxelization resolution.
pub fn compute_imported_shape_wind(
    panels: &[CollisionPanel],
    stream_body: &Vector3<f64>,
    mesh_wetted_area: f64,
    mesh_frontal_area: f64,
    mesh_reference_len: f64,
) -> ImportedAero {
    let v = stream_body.norm();
    if v < STREAM_VEL_MIN || panels.is_empty() {
        return ImportedAero {
            force: Vector3::zeros(),
            moment: Vector3::zeros(),
            frontal_area: 0.0,
            wetted_area: 0.0,
            reference_len: 0.0,
            cd_frontal: 0.0,
            re: 0.0,
        };
    }
    let s = *stream_body / v; // unit stream direction (body frame)

    // Use the resolution-independent mesh metrics supplied by the caller.
    let frontal_area = mesh_frontal_area.max(AREA_MIN);
    let wetted_area = mesh_wetted_area.max(AREA_MIN);
    let reference_len = mesh_reference_len.max(REFERENCE_LEN_MIN);

    // Track the panel bounding box only as a fallback centre-of-pressure.
    let mut min_cp = [f64::INFINITY; 3];
    let mut max_cp = [f64::NEG_INFINITY; 3];
    for p in panels {
        for a_ in 0..3 {
            min_cp[a_] = min_cp[a_].min(p.cp[a_]);
            max_cp[a_] = max_cp[a_].max(p.cp[a_]);
        }
    }

    // Cross-section diameter from the frontal area -> slenderness L/D.
    // Floor is on diameter (CROSS_DIAM_MIN), not on area.
    let cross_diam = (4.0 * frontal_area / std::f64::consts::PI)
        .sqrt()
        .max(CROSS_DIAM_MIN);
    let slenderness = reference_len / cross_diam; // L / D

    // --- Reynolds number & skin friction ------------------------------------
    let re = RHO_SL * v * reference_len / MU_AIR;
    // Turbulent flat-plate skin friction (Schlichting): C_f = 0.074/Re^0.2.
    let cf = if re > SKIN_FRICTION_RE_MIN {
        SKIN_FRICTION_RAW_CONST / re.powf(SKIN_FRICTION_RE_EXP)
    } else {
        SKIN_FRICTION_RE_LOW
    };
    // Hoerner form factor: thicker, blunter body -> more skin-friction drag.
    let thickness = slenderness.recip();
    let thin = thickness.min(THICKNESS_MAX);
    let form_factor = 1.0 + FORM_FACTOR_A * thin.powf(1.5) + FORM_FACTOR_B * thin.powf(3.0);

    // --- Pressure / form drag coefficient -----------------------------------
    // Slenderness-based: long smooth bodies are shaped to shed flow (low Cd),
    // compact bluff bodies behave like a flat plate (Cd ~ 1.1-1.2).
    let cd_pressure =
        PRESS_CD_BASE + PRESS_CD_BLUF_BODY / (1.0 + (slenderness / CD_SLENDERNESS_CHAR).powf(2.0));

    let drag_coeff_frontal = cd_pressure + form_factor * cf * (wetted_area / frontal_area);

    // --- Assemble drag ------------------------------------------------------
    // Drag force pushes the body downstream, i.e. along the stream direction.
    let q = 0.5 * RHO_SL * v * v;
    let f_total = q * drag_coeff_frontal * frontal_area;
    let force = s * f_total;

    // Moment: the drag acts through the body's centre of pressure. Take the
    // area-weighted centroid of the projected pressure panels.
    let mut cp_sum = Vector3::zeros();
    let mut w_sum = 0.0;
    for p in panels {
        let n = Vector3::new(p.normal[0], p.normal[1], p.normal[2]);
        let norm = n.norm();
        if norm < 1e-12 {
            continue;
        }
        let nhat = n / norm;
        let facing = nhat.dot(&s);
        let cp = Vector3::new(p.cp[0], p.cp[1], p.cp[2]);
        let w = (p.area * facing).abs();
        cp_sum += cp * w;
        w_sum += w;
    }
    let cop = if w_sum > 1e-12 {
        cp_sum / w_sum
    } else {
        Vector3::new(
            0.5 * (min_cp[0] + max_cp[0]),
            0.5 * (min_cp[1] + max_cp[1]),
            0.5 * (min_cp[2] + max_cp[2]),
        )
    };
    let moment = cop.cross(&force);

    ImportedAero {
        force,
        moment,
        frontal_area,
        wetted_area,
        reference_len,
        cd_frontal: drag_coeff_frontal,
        re,
    }
}

/// Verification & Validation (V&V) for the flat-plate collision-shape wind
/// model: the sign/orientation of panel normals and the resulting wind force
/// and moment from a panel surface.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AircraftState;

    fn panel(area: f64, n: [f64; 3], cp: [f64; 3], cd: f64) -> CollisionPanel {
        CollisionPanel {
            area,
            normal: n,
            cp,
            cd,
            id: String::new(),
        }
    }

    /// In still air the collision shape must produce zero force/moment so the
    /// tuned level-flight trim is preserved.
    #[test]
    fn still_air_produces_no_shape_force() {
        let state = AircraftState::default();
        let panels = vec![
            panel(4.0, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], 1.5),
            panel(2.0, [0.0, 0.0, 1.0], [-1.5, 0.0, 0.5], 1.5),
        ];
        let (f, m) = compute_shape_wind(&state, &panels, &Vector3::zeros());
        assert!(f.norm() < 1e-9 && m.norm() < 1e-9);
    }

    /// The shipped TOML panels must use the physics body frame (nose +X,
    /// right +Y, down +Z), not the Godot visual frame (up +Y, right +Z).
    #[test]
    fn aircraft_toml_fin_and_wing_normals_are_body_frame() {
        let path = format!("{}/../aircraft.toml", env!("CARGO_MANIFEST_DIR"));
        let config =
            crate::config::AircraftConfig::from_file(&path).expect("aircraft.toml should load");
        assert_eq!(config.collision_panels[1].normal, [0.0, 1.0, 0.0]);
        assert_eq!(config.collision_panels[2].normal, [0.0, 0.0, 1.0]);
    }

    /// A body-+Y crosswind on a fin panel whose normal is also +Y produces a
    /// side force and a yawing moment about body Z from the fin's lever arm.
    #[test]
    fn crosswind_on_fin_yaws_about_body_z() {
        let state = AircraftState::default();
        let fin = panel(1.6, [0.0, 1.0, 0.0], [-1.9, 0.0, 0.0], 1.8);
        let wind = Vector3::new(0.0, 5.0, 0.0);
        let (f, m) = compute_shape_wind(&state, &[fin], &wind);

        assert!(f.y > 0.0, "expected +Y force, got {f:?}");
        assert!(m.z < 0.0, "fin should yaw left; expected -Mz, got {m:?}");
        assert!(m.y.abs() < 1e-9, "crosswind must not pitch, got {m:?}");
    }

    /// A body-+Z (downward) gust on a wing underside produces a downward force
    /// and a rolling moment from the wing's lateral lever arm, not yaw.
    #[test]
    fn vertical_gust_on_wing_produces_vertical_force_and_roll() {
        let state = AircraftState::default();
        let wing = panel(4.5, [0.0, 0.0, 1.0], [0.0, 5.0, 0.0], 1.5);
        let wind = Vector3::new(0.0, 0.0, 5.0);
        let (f, m) = compute_shape_wind(&state, &[wing], &wind);

        assert!(f.z > 0.0, "expected +Z force, got {f:?}");
        assert!(m.x > 0.0, "expected rolling moment, got {m:?}");
        assert!(m.z.abs() < 1e-9, "vertical gust must not yaw, got {m:?}");
    }

    /// Build a voxel-shell panel set approximating a unit cube centred at the
    /// origin (one panel per exposed face), normalised outward.
    fn cube_shell() -> Vec<CollisionPanel> {
        let mut shell = Vec::new();
        // Six faces at +-0.5, each with area 1.0.
        let faces: [([f64; 3], [f64; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.5, 0.0, 0.0]),
            ([-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.5, 0.0]),
            ([0.0, -1.0, 0.0], [0.0, -0.5, 0.0]),
            ([0.0, 0.0, 1.0], [0.0, 0.0, 0.5]),
            ([0.0, 0.0, -1.0], [0.0, 0.0, -0.5]),
        ];
        for (n, cp) in faces {
            shell.push(panel(1.0, n, cp, 1.2));
        }
        shell
    }

    #[test]
    fn imported_still_air_is_zero() {
        let aero = compute_imported_shape_wind(&cube_shell(), &Vector3::zeros(), 6.0, 1.0, 1.0);
        assert!(aero.force.norm() < 1e-9 && aero.moment.norm() < 1e-9);
        assert!(aero.cd_frontal == 0.0);
    }

    #[test]
    fn imported_cube_has_bluff_cd_and_drag_along_stream() {
        // A 1 m cube at 20 m/s: frontal area 1 m², Re ~ 1.3e6, Cd ~ 1.0-1.2,
        // drag should push strongly along the stream (+X here).
        let stream = Vector3::new(20.0, 0.0, 0.0);
        let aero = compute_imported_shape_wind(&cube_shell(), &stream, 6.0, 1.0, 1.0);
        assert!(
            aero.force.x > 50.0,
            "expected substantial drag, got {:?}",
            aero.force
        );
        // Drag direction = downstream (along stream).
        assert!(aero.force.y.abs() < aero.force.x * 1e-6);
        assert!(aero.force.z.abs() < aero.force.x * 1e-6);
        // A cube is a bluff body: Cd on frontal area should be O(1).
        assert!(
            aero.cd_frontal > 0.6 && aero.cd_frontal < 1.6,
            "cube Cd {} out of bluff range",
            aero.cd_frontal
        );
        // Reynolds number in the right ballpark.
        assert!((aero.re - 1.225 * 20.0 * 1.0 / 1.81e-5).abs() / aero.re < 0.05);
        // Centre of pressure is the cube centroid => moment near zero.
        assert!(
            aero.moment.norm() < 1e-6,
            "centred cube moment {}",
            aero.moment
        );
    }

    #[test]
    fn imported_slender_body_has_lower_cd() {
        // A slender stretched box (single panel chain) is more streamlined than
        // an equal-cube: Cd should drop as slenderness rises.
        let stream = Vector3::new(20.0, 0.0, 0.0);
        let blunt = compute_imported_shape_wind(&cube_shell(), &stream, 6.0, 1.0, 1.0);
        // Make a long slender rod along X: side panels stacked along the length,
        // small frontal area, large wetted area.
        let mut slender = Vec::new();
        for x in [-2.0, -1.0, 0.0, 1.0, 2.0] {
            slender.push(panel(0.25, [0.0, 1.0, 0.0], [x, 0.25, 0.0], 1.2));
            slender.push(panel(0.25, [0.0, -1.0, 0.0], [x, -0.25, 0.0], 1.2));
            slender.push(panel(0.25, [0.0, 0.0, 1.0], [x, 0.0, 0.25], 1.2));
            slender.push(panel(0.25, [0.0, 0.0, -1.0], [x, 0.0, -0.25], 1.2));
        }
        // Two end caps give the frontal area (normal along X).
        slender.push(panel(1.0, [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], 1.2));
        slender.push(panel(1.0, [-1.0, 0.0, 0.0], [-2.5, 0.0, 0.0], 1.2));
        // Slender body: wetted 7 m², frontal 1 m², length 5 m.
        let slim = compute_imported_shape_wind(&slender, &stream, 7.0, 1.0, 5.0);
        assert!(
            slim.cd_frontal < blunt.cd_frontal,
            "slender Cd {} should be < blunt {}",
            slim.cd_frontal,
            blunt.cd_frontal
        );
    }
}
