//! Prop collision primitives and contact detection (v0.5.0 §6).
//!
//! The aircraft is Rust-driven, so building/prop collision lives here, not in
//! Godot bodies. Placed props (from the sculta `<name>.collide.json` manifests,
//! converted to world space) are pushed to the sim as a finite list of
//! [`PropPrimitive`]s. [`check_prop_contacts`] tests each aircraft collision
//! panel against each primitive and reports penetrating panels as [`Contact`]s
//! (the same shape [`crate::hitbox::check_terrain_contacts`] produces), so the
//! existing soft-impulse resolver can act on them.
//!
//! # Frames
//! Everything here is NED: `+x` north, `+y` east, `+z` down. A [`PropBox`] is
//! an oriented box whose `half_extents` are in its local frame and whose `yaw`
//! rotates it about the local **down** (`+z`) axis; `half_extents[2]` is the
//! vertical half-height. A [`PropCylinder`] is upright (axis = down), with
//! `radius` in the horizontal plane and `height` along the axis.

use crate::config::CollisionPanel;
use crate::hitbox::Contact;
use crate::state::AircraftState;
use nalgebra::Vector3;

/// A static world collision primitive (a placed prop), in NED.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropPrimitive {
    /// Oriented box: `centre_ned` is the box centre, `half_extents` are the
    /// local half-sizes `[x, y, z]` (z = vertical), `yaw` rotates about down.
    Box {
        centre_ned: Vector3<f64>,
        half_extents: [f64; 3],
        yaw: f64,
    },
    /// Upright cylinder: `centre_ned` is the centre, `radius` horizontal,
    /// `height` along the (down) axis.
    Cylinder {
        centre_ned: Vector3<f64>,
        radius: f64,
        height: f64,
    },
}

/// Penetration depth (m, > 0 when inside) and the outward unit normal (NED) at
/// the deepest axis for a point inside a primitive. `None` when the point is
/// outside (or the primitive is degenerate).
pub fn prop_penetration(
    prop: &PropPrimitive,
    point_ned: Vector3<f64>,
) -> Option<(f64, Vector3<f64>)> {
    match prop {
        PropPrimitive::Box {
            centre_ned,
            half_extents,
            yaw,
        } => {
            let [hx, hy, hz] = *half_extents;
            if hx <= 0.0 || hy <= 0.0 || hz <= 0.0 {
                return None;
            }
            let d = point_ned - centre_ned;
            // Rotate the world offset into the box frame by -yaw about down (+z).
            let (c, s) = (yaw.cos(), yaw.sin());
            let lx = c * d.x + s * d.y;
            let ly = -s * d.x + c * d.y;
            let lz = d.z;
            if lx.abs() > hx || ly.abs() > hy || lz.abs() > hz {
                return None;
            }
            // Penetration per axis; the smallest is the push-out direction.
            let px = hx - lx.abs();
            let py = hy - ly.abs();
            let pz = hz - lz.abs();
            let (pen, nx, ny, nz) = if px <= py && px <= pz {
                (px, lx.signum(), 0.0, 0.0)
            } else if py <= pz {
                (py, 0.0, ly.signum(), 0.0)
            } else {
                (pz, 0.0, 0.0, lz.signum())
            };
            // Guard: a point exactly on a face/edge can have a zero component;
            // fall back to the vertical (up) normal so the contact is resolvable.
            if nx == 0.0 && ny == 0.0 && nz == 0.0 {
                return Some((0.0, Vector3::new(0.0, 0.0, -1.0)));
            }
            // Rotate the local normal back to the world frame by +yaw about down.
            let normal_ned = Vector3::new(c * nx - s * ny, s * nx + c * ny, nz);
            Some((pen.max(0.0), normal_ned))
        }
        PropPrimitive::Cylinder {
            centre_ned,
            radius,
            height,
        } => {
            if *radius <= 0.0 || *height <= 0.0 {
                return None;
            }
            let d = point_ned - centre_ned;
            let horiz = (d.x * d.x + d.y * d.y).sqrt();
            if horiz > *radius || d.z.abs() > *height / 2.0 {
                return None;
            }
            let pr = *radius - horiz;
            let pz = *height / 2.0 - d.z.abs();
            if pr <= pz {
                // Radial push-out (horizontal normal). Degenerate at the axis.
                if horiz <= 1e-9 {
                    return Some((pr.max(0.0), Vector3::new(0.0, 0.0, -1.0)));
                }
                let normal = Vector3::new(d.x / horiz, d.y / horiz, 0.0);
                Some((pr.max(0.0), normal))
            } else {
                // Vertical push-out (up or down).
                let normal = Vector3::new(0.0, 0.0, d.z.signum());
                Some((pz.max(0.0), normal))
            }
        }
    }
}

/// Check each aircraft collision panel against each prop primitive and report
/// the deepest penetrating primitive per panel as a [`Contact`]. Mirrors
/// [`crate::hitbox::check_terrain_contacts`]: panels are transformed from the
/// body frame (CG-relative) into NED, and the contact normal/impulse follow the
/// same convention so [`crate::hitbox::resolve_contacts`] can act on them.
///
/// Returns an empty vec when `props` is empty (the common, terrain-only case).
pub fn check_prop_contacts(
    state: &AircraftState,
    panels: &[CollisionPanel],
    props: &[PropPrimitive],
) -> Vec<Contact> {
    let mut contacts = Vec::new();
    if props.is_empty() || panels.is_empty() {
        return contacts;
    }
    let rot = state.rotation_earth_to_body();
    let rot_inv = rot.inverse();
    let pos = Vector3::new(state.pos_x, state.pos_y, state.pos_z);
    let vel_ned = state.velocity_ned();

    for panel in panels {
        let cp_body = Vector3::new(panel.cp[0], panel.cp[1], panel.cp[2]);
        let cp_ned = rot_inv.transform_vector(&cp_body) + pos;

        // Deepest penetrating primitive for this panel.
        let mut best: Option<(f64, Vector3<f64>)> = None;
        for prop in props {
            if let Some(hit) = prop_penetration(prop, cp_ned) {
                if hit.0 > best.map_or(f64::NEG_INFINITY, |b| b.0) {
                    best = Some(hit);
                }
            }
        }
        if let Some((penetration, normal_ned)) = best {
            let vel_rel = vel_ned.dot(&normal_ned).min(0.0).abs();
            contacts.push(Contact {
                panel_id: panel.id.clone(),
                position_ned: cp_ned,
                normal_ned,
                penetration,
                impulse: (penetration * 10000.0 + vel_rel * 1000.0).min(50000.0),
                velocity_rel: vel_rel,
            });
        }
    }
    contacts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CollisionPanel;
    use crate::state::AircraftState;
    use nalgebra::Vector3;

    fn box_at(cx: f64, cy: f64, cz: f64, hx: f64, hy: f64, hz: f64) -> PropPrimitive {
        PropPrimitive::Box {
            centre_ned: Vector3::new(cx, cy, cz),
            half_extents: [hx, hy, hz],
            yaw: 0.0,
        }
    }

    #[test]
    fn point_in_axis_aligned_box() {
        let b = box_at(10.0, 20.0, 5.0, 2.0, 3.0, 4.0);
        // Centre is inside with penetration = min half-extent (x: 2).
        let (pen, _n) = prop_penetration(&b, Vector3::new(10.0, 20.0, 5.0)).unwrap();
        assert!(
            (pen - 2.0).abs() < 1e-9,
            "centre penetration = min hx = {pen}"
        );
        // Just outside in +x -> None.
        assert!(prop_penetration(&b, Vector3::new(12.5, 20.0, 5.0)).is_none());
        // Just inside in +x -> positive penetration, normal +x.
        let (pen, n) = prop_penetration(&b, Vector3::new(11.5, 20.0, 5.0)).unwrap();
        assert!((pen - 0.5).abs() < 1e-9, "x penetration = {pen}");
        assert!(
            (n - Vector3::new(1.0, 0.0, 0.0)).norm() < 1e-9,
            "normal +x = {n:?}"
        );
        // Below (deeper down, +z) -> normal +z (down).
        let (_, n) = prop_penetration(&b, Vector3::new(10.0, 20.0, 8.5)).unwrap();
        assert!(
            (n - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-9,
            "normal +z = {n:?}"
        );
    }

    #[test]
    fn point_in_yawed_box_rotates_normal() {
        // 90-degree yaw about down maps local +x to world +y.
        let b = PropPrimitive::Box {
            centre_ned: Vector3::zeros(),
            half_extents: [2.0, 1.0, 3.0],
            yaw: std::f64::consts::FRAC_PI_2,
        };
        // A point at world +y by 1.5 is beyond the local x half-extent (2)? No:
        // local x = world y at 90 deg. world (0,1.5,0) -> local x=1.5 < 2 inside.
        let (pen, n) = prop_penetration(&b, Vector3::new(0.0, 1.5, 0.0)).unwrap();
        assert!((pen - 0.5).abs() < 1e-9, "pen = {pen}");
        // Normal should be world +y (the rotated local +x).
        assert!(
            (n - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-9,
            "normal world +y = {n:?}"
        );
        // world +x by 1.5 -> local y = -1.5 (|.|<1? no, 1.5>1) outside.
        assert!(prop_penetration(&b, Vector3::new(1.5, 0.0, 0.0)).is_none());
    }

    #[test]
    fn point_in_cylinder() {
        let c = PropPrimitive::Cylinder {
            centre_ned: Vector3::new(0.0, 0.0, 0.0),
            radius: 2.0,
            height: 6.0,
        };
        // Radially inside near the rim -> radial normal.
        let (pen, n) = prop_penetration(&c, Vector3::new(1.5, 0.0, 0.0)).unwrap();
        assert!((pen - 0.5).abs() < 1e-9, "radial pen = {pen}");
        assert!(
            (n - Vector3::new(1.0, 0.0, 0.0)).norm() < 1e-9,
            "radial normal = {n:?}"
        );
        // Outside radius -> None.
        assert!(prop_penetration(&c, Vector3::new(2.5, 0.0, 0.0)).is_none());
        // Outside height -> None.
        assert!(prop_penetration(&c, Vector3::new(0.0, 0.0, 3.5)).is_none());
        // Near the top cap (inside radius) -> vertical normal up (-z).
        let (_, n) = prop_penetration(&c, Vector3::new(0.5, 0.0, 2.8)).unwrap();
        assert!(
            (n - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-9,
            "cap normal = {n:?}"
        );
    }

    #[test]
    fn degenerate_primitives_report_none() {
        let bad_box = box_at(0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
        assert!(prop_penetration(&bad_box, Vector3::zeros()).is_none());
        let bad_cyl = PropPrimitive::Cylinder {
            centre_ned: Vector3::zeros(),
            radius: 0.0,
            height: 1.0,
        };
        assert!(prop_penetration(&bad_cyl, Vector3::zeros()).is_none());
    }

    #[test]
    fn check_prop_contacts_reports_penetrating_panel() {
        // Level, unrotated aircraft at the origin; a single panel at the CG.
        let mut state = AircraftState::default();
        state.pos_x = 0.0;
        state.pos_y = 0.0;
        state.pos_z = 0.0;
        let panel = CollisionPanel {
            area: 1.0,
            normal: [0.0, 0.0, -1.0],
            cp: [0.0, 0.0, 0.0],
            cd: 1.5,
            id: "test".to_string(),
        };
        let panels = [panel];
        // No props -> no contacts (terrain-only fast path).
        assert!(check_prop_contacts(&state, &panels, &[]).is_empty());
        // A box engulfing the origin -> one contact with an outward normal.
        let props = [box_at(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)];
        let contacts = check_prop_contacts(&state, &panels, &props);
        assert_eq!(contacts.len(), 1, "one penetrating panel -> one contact");
        assert!(contacts[0].penetration > 0.0);
        assert!(contacts[0].impulse > 0.0);
    }

    #[test]
    fn check_prop_contacts_empty_when_panel_outside() {
        let state = AircraftState::default();
        let panel = CollisionPanel {
            area: 1.0,
            normal: [0.0, 0.0, -1.0],
            cp: [0.0, 0.0, 0.0],
            cd: 1.5,
            id: "test".to_string(),
        };
        // Box far away -> no contact.
        let props = [box_at(1000.0, 1000.0, 1000.0, 2.0, 2.0, 2.0)];
        assert!(check_prop_contacts(&state, &[panel], &props).is_empty());
    }
}
