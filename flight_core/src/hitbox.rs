//! Hitbox and contact resolution system.
//!
//! Handles collision detection between aircraft panels and terrain/objects,
//! applies impulses and friction.

use crate::config::CollisionPanel;
use crate::state::AircraftState;
use crate::terrain::Terrain;
use nalgebra::Vector3;

#[derive(Debug, Clone)]
pub struct Contact {
    pub panel_id: String,
    pub position_ned: Vector3<f64>,
    pub normal_ned: Vector3<f64>,
    pub penetration: f64,
    pub impulse: f64,
    pub velocity_rel: f64,
}

#[derive(Debug, Clone, Default)]
pub struct ContactState {
    pub contacts: Vec<Contact>,
    pub in_contact: bool,
}

/// Check for contacts between panels and terrain
pub fn check_terrain_contacts(
    state: &AircraftState,
    panels: &[CollisionPanel],
    terrain: Option<&Terrain>,
) -> Vec<Contact> {
    let mut contacts = Vec::new();
    let Some(terrain) = terrain else {
        return contacts;
    };

    let rot = state.rotation_earth_to_body();
    let rot_inv = rot.inverse();
    let pos = Vector3::new(state.pos_x, state.pos_y, state.pos_z);
    let vel_ned = state.velocity_ned();

    for panel in panels {
        let cp_body = Vector3::new(panel.cp[0], panel.cp[1], panel.cp[2]);
        let cp_ned = rot_inv.transform_vector(&cp_body) + pos;

        // Get terrain height at this position
        let terrain_height = terrain.height(cp_ned.x, cp_ned.y);
        // Terrain height is in some frame; altitude is -pos_z
        let altitude = -cp_ned.z;

        if altitude < terrain_height + 0.1 {
            let penetration = terrain_height + 0.1 - altitude;
            let normal_up = Vector3::new(0.0, 0.0, -1.0); // Upward in NED frame (negative z direction)
            let vel_rel = vel_ned.dot(&normal_up).min(0.0).abs();

            contacts.push(Contact {
                panel_id: panel.id.clone(),
                position_ned: cp_ned,
                normal_ned: normal_up,
                penetration,
                impulse: (penetration * 10000.0 + vel_rel * 1000.0).min(50000.0),
                velocity_rel: vel_rel,
            });
        }
    }

    contacts
}

/// Resolve contacts by applying impulses.
///
/// Returns the net `(force, moment)` in the NED frame. The force is the sum of
/// the per-contact normal impulses. The moment (v0.5.0 §6) is the sum of each
/// contact's offset torque about the aircraft centre of gravity:
/// `moment += (position_ned − cg) × (normal_ned · impulse)`, where the CG is
/// the state position. `_dt` is accepted for API stability but unused (the
/// impulse is already a magnitude, not a rate).
pub fn resolve_contacts(
    state: &mut AircraftState,
    contacts: &[Contact],
    _dt: f64,
) -> (Vector3<f64>, Vector3<f64>) {
    let mut force = Vector3::zeros();
    let mut moment = Vector3::zeros();

    if contacts.is_empty() {
        return (force, moment);
    }

    let cg = Vector3::new(state.pos_x, state.pos_y, state.pos_z);
    for contact in contacts {
        if contact.penetration > 0.0 {
            // Apply normal impulse
            let impulse_force = contact.normal_ned * contact.impulse;
            force += impulse_force;
            // Offset torque about the CG (contact position relative to CG).
            let arm = contact.position_ned - cg;
            moment += arm.cross(&impulse_force);
        }
    }

    (force, moment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    fn contact_at(pos: Vector3<f64>, normal: Vector3<f64>, pen: f64, impulse: f64) -> Contact {
        Contact {
            panel_id: "p".to_string(),
            position_ned: pos,
            normal_ned: normal,
            penetration: pen,
            impulse,
            velocity_rel: 0.0,
        }
    }

    #[test]
    fn resolve_contacts_sums_forces_and_zero_moment_at_cg() {
        let mut state = AircraftState::default();
        state.pos_x = 0.0;
        state.pos_y = 0.0;
        state.pos_z = 0.0;
        // A contact exactly at the CG produces force but no moment (zero arm).
        let contacts = vec![contact_at(
            Vector3::zeros(),
            Vector3::new(0.0, 0.0, -1.0),
            1.0,
            100.0,
        )];
        let (force, moment) = resolve_contacts(&mut state, &contacts, 0.01);
        assert!((force - Vector3::new(0.0, 0.0, -100.0)).norm() < 1e-9);
        assert!(moment.norm() < 1e-9, "contact at CG -> zero moment");
    }

    #[test]
    fn resolve_contacts_moment_uses_offset_arm() {
        let mut state = AircraftState::default();
        state.pos_x = 0.0;
        state.pos_y = 0.0;
        state.pos_z = 0.0;
        // Contact 1 m north (+x) of the CG, pushing up (-z), impulse 100.
        // arm = (1,0,0), force = (0,0,-100); moment = arm x force = (0* -100 - 0*0,
        // 0*0 - 1*(-100), 1*0 - 0*0) = (0, 100, 0).
        let contacts = vec![contact_at(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, -1.0),
            1.0,
            100.0,
        )];
        let (force, moment) = resolve_contacts(&mut state, &contacts, 0.01);
        assert!((force - Vector3::new(0.0, 0.0, -100.0)).norm() < 1e-9);
        assert!(
            (moment - Vector3::new(0.0, 100.0, 0.0)).norm() < 1e-9,
            "offset arm torque = {moment:?}"
        );
    }

    #[test]
    fn resolve_contacts_skips_zero_penetration() {
        let mut state = AircraftState::default();
        let contacts = vec![contact_at(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, -1.0),
            0.0,
            100.0,
        )];
        let (force, moment) = resolve_contacts(&mut state, &contacts, 0.01);
        assert!(
            force.norm() < 1e-9 && moment.norm() < 1e-9,
            "zero penetration ignored"
        );
    }

    #[test]
    fn resolve_contacts_empty() {
        let mut state = AircraftState::default();
        let (force, moment) = resolve_contacts(&mut state, &[], 0.01);
        assert!(force.norm() < 1e-9 && moment.norm() < 1e-9);
    }
}
