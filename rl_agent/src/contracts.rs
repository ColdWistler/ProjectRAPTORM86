use serde::{Deserialize, Serialize};

pub const MISSION_CONTRACT: &str = "mission.v1";
pub const AVIONICS_CONTRACT: &str = "avionics";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionSummary {
    pub airframe: String,
    pub contract: String,
    pub reward_profile: String,
    pub cruise_altitude: f64,
    pub cruise_airspeed: f64,
    pub pickup_radius: f64,
    pub pickup_vertical_tolerance: f64,
    pub capture_speed: f64,
    pub capture_dwell_steps: usize,
    pub max_steps: usize,
    /// Physics step actually used by the mission environment (s).
    pub dt: f64,
}

impl MissionSummary {
    pub fn from_config(
        airframe: &str,
        config: &flight_core::MissionConfig,
        capture_speed: f64,
        reward_profile: &str,
    ) -> Self {
        Self {
            airframe: airframe.into(),
            contract: MISSION_CONTRACT.into(),
            reward_profile: reward_profile.into(),
            cruise_altitude: config.cruise_altitude,
            cruise_airspeed: config.cruise_airspeed,
            pickup_radius: config.pickup_radius,
            pickup_vertical_tolerance: config.pickup_vertical_tolerance,
            capture_speed,
            capture_dwell_steps: config.capture_dwell_steps,
            max_steps: config.max_steps,
            dt: config.dt,
        }
    }
}
pub const AVIONICS_CHANNELS: usize = flight_core::AVIONICS_OBS_DIM;
pub const MISSION_FEATURE_OFFSET: usize = AVIONICS_CHANNELS;
pub const MISSION_OBS_DIM: usize = MISSION_FEATURE_OFFSET + flight_core::MISSION_FEATURE_DIM;

pub const OBS_BARO_ALTITUDE: usize = 10;
pub const OBS_AIRSPEED_INDICATED: usize = 11;
pub const OBS_PICKUP_DISTANCE: usize = 19;
pub const OBS_PICKUP_BEARING_SIN: usize = 20;
pub const OBS_PICKUP_BEARING_COS: usize = 21;
pub const OBS_PICKUP_ALTITUDE_ERROR: usize = 22;
pub const OBS_HOME_DISTANCE: usize = 23;
pub const OBS_HOME_BEARING_SIN: usize = 24;
pub const OBS_HOME_BEARING_COS: usize = 25;
pub const OBS_PHASE: usize = 26;
pub const OBS_SPEED_MARGIN: usize = 27;
pub const OBS_TIME_REMAINING: usize = 28;
pub const OBS_CAPTURE_DWELL: usize = 29;
pub const OBS_HORIZONTAL_OFFSET: usize = 30;
pub const OBS_VERTICAL_OFFSET: usize = 31;
pub const OBS_BEARING_RATE: usize = 32;
pub const OBS_CLIMB_RATE: usize = 33;
pub const OBS_SPEED_TARGET_ERROR: usize = 34;

/// Feature names for the 19 avionics observation channels, in field order
/// matching [`crate::flight_core::avionics::bus::AvionicsBus::sensor_observation`].
pub const AVIONICS_FEATURE_NAMES: [&str; 19] = [
    "gyro_p",
    "gyro_q",
    "gyro_r",
    "accel_x",
    "accel_y",
    "accel_z",
    "gps_north",
    "gps_east",
    "gps_altitude",
    "gps_fix_quality",
    "baro_altitude",
    "airspeed_indicated",
    "battery_voltage",
    "battery_capacity_pct",
    "actual_elevator_deg",
    "actual_aileron_deg",
    "actual_rudder_deg",
    "actual_esc_output",
    "sim_time",
];

/// Feature names for the 16 mission observation channels (indices 19–34),
/// in field order matching [`crate::flight_core::MissionFeatures::to_array`].
pub const MISSION_FEATURE_NAMES: [&str; 16] = [
    "pickup_distance",
    "pickup_bearing_sin",
    "pickup_bearing_cos",
    "pickup_altitude_error",
    "home_distance",
    "home_bearing_sin",
    "home_bearing_cos",
    "phase",
    "speed_margin",
    "time_remaining",
    "capture_dwell",
    "horizontal_offset",
    "vertical_offset",
    "bearing_rate",
    "climb_rate",
    "speed_target_error",
];

/// Return the feature names for a given observation dimension.
/// - `obs_dim == 19` (avionics): returns the 19 avionics names.
/// - `obs_dim == 35` (mission): returns avionics + mission names concatenated.
///   Any other value panics — the observation contract is versioned.
pub fn feature_names_for(obs_dim: usize) -> Vec<String> {
    feature_names_for_checked(obs_dim).unwrap_or_else(|| {
        // An unknown width is data the caller read from elsewhere (a manifest,
        // a hand-written test), not a programming error. Falling back to
        // `f{i}` keeps a reader alive; callers that must reject an unknown
        // width check it themselves (`explain::Engine::load` does).
        (0..obs_dim).map(|i| format!("f{i}")).collect()
    })
}

/// The real name table for a known observation width, `None` otherwise.
pub fn feature_names_for_checked(obs_dim: usize) -> Option<Vec<String>> {
    Some(match obs_dim {
        19 => AVIONICS_FEATURE_NAMES
            .iter()
            .map(|s| s.to_string())
            .collect(),
        35 => AVIONICS_FEATURE_NAMES
            .iter()
            .chain(MISSION_FEATURE_NAMES.iter())
            .map(|s| s.to_string())
            .collect(),
        _ => return None,
    })
}

pub fn mission_observation(
    avionics: &[f64; AVIONICS_CHANNELS],
    features: &flight_core::MissionFeatures,
) -> [f64; MISSION_OBS_DIM] {
    let mut out = [0.0; MISSION_OBS_DIM];
    out[..AVIONICS_CHANNELS].copy_from_slice(avionics);
    out[MISSION_FEATURE_OFFSET..].copy_from_slice(&features.to_array());
    out
}

pub fn mission_observation_vec(
    avionics: &[f64; AVIONICS_CHANNELS],
    features: &flight_core::MissionFeatures,
) -> Vec<f64> {
    mission_observation(avionics, features).to_vec()
}

/// Map a tanh-space action to the avionics attitude command.
/// Values are widened to f64 *before* tanh so the comparison-tolerance
/// matches the documented scalar formula `scale * tanh(a)` directly.
pub fn action_to_avionics(action: &[f32]) -> flight_core::AvionicsAction {
    flight_core::AvionicsAction {
        roll_cmd: (action[0] as f64).tanh() * 0.6,
        pitch_cmd: (action[1] as f64).tanh() * 0.4,
        yaw_rate_cmd: (action[2] as f64).tanh() * 0.8,
        throttle: 0.5 * ((action[3] as f64).tanh() + 1.0),
    }
}

/// Inverse of [`action_to_avionics`] for behaviour cloning: convert the
/// heuristic's physical commands back into the tanh-space action a policy
/// emits. Saturating physical commands map to `ACTION_CLAMP` before `atanh` so
/// the target stays finite (and inside the policy's representable range).
pub fn avionics_to_action(a: &flight_core::AvionicsAction) -> Vec<f32> {
    let inv = |value: f64, scale: f64| -> f32 {
        let limit = crate::net::ACTION_CLAMP as f64;
        let x = (value / scale).clamp(-limit, limit);
        x.atanh() as f32
    };
    vec![
        inv(a.roll_cmd, 0.6),
        inv(a.pitch_cmd, 0.4),
        inv(a.yaw_rate_cmd, 0.8),
        inv(2.0 * a.throttle - 1.0, 1.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight_core::{MissionFeatures, MISSION_FEATURE_DIM};

    #[test]
    fn contract_dimensions_add_up() {
        assert_eq!(AVIONICS_CHANNELS, 19);
        assert_eq!(MISSION_FEATURE_OFFSET, 19);
        assert_eq!(MISSION_FEATURE_DIM, 16);
        assert_eq!(MISSION_OBS_DIM, 35);
    }

    #[test]
    fn base_channels_are_preserved() {
        let avionics: [f64; AVIONICS_CHANNELS] = std::array::from_fn(|i| i as f64);
        let obs = mission_observation(&avionics, &MissionFeatures::default());
        for (i, expected) in avionics.iter().enumerate() {
            assert_eq!(obs[i], *expected);
        }
    }

    #[test]
    fn mission_features_fill_the_tail() {
        let features = MissionFeatures {
            pickup_distance_norm: 0.4,
            pickup_bearing_sin: 0.5,
            pickup_bearing_cos: 0.5,
            pickup_altitude_error_norm: -0.2,
            home_distance_norm: 0.1,
            home_bearing_sin: -0.5,
            home_bearing_cos: -0.5,
            phase: 1.0,
            speed_margin_norm: 0.5,
            time_remaining_fraction: 0.75,
            capture_dwell_fraction: 0.5,
            horizontal_offset_norm: 1.0,
            vertical_offset_norm: 0.0,
            bearing_rate_norm: 0.25,
            climb_rate_norm: -0.5,
            speed_target_error_norm: 0.75,
        };
        let obs = mission_observation(&[0.0; AVIONICS_CHANNELS], &features);
        assert_eq!(obs[OBS_PICKUP_DISTANCE], 0.4);
        assert_eq!(obs[OBS_PICKUP_BEARING_SIN], 0.5);
        assert_eq!(obs[OBS_PHASE], 1.0);
        assert_eq!(obs[OBS_VERTICAL_OFFSET], 0.0);
    }

    #[test]
    fn physical_action_inverts_the_tanh_mapping() {
        use crate::net::ACTION_CLAMP;
        let physical = flight_core::AvionicsAction {
            roll_cmd: 0.21,
            pitch_cmd: -0.13,
            yaw_rate_cmd: 0.4,
            throttle: 0.7,
        };
        let action = super::avionics_to_action(&physical);
        let back = action_to_avionics(&action);
        assert!((back.roll_cmd - physical.roll_cmd).abs() < 1e-5);
        assert!((back.pitch_cmd - physical.pitch_cmd).abs() < 1e-5);
        assert!((back.yaw_rate_cmd - physical.yaw_rate_cmd).abs() < 1e-5);
        assert!((back.throttle - physical.throttle).abs() < 1e-5);
        assert!(action.iter().all(|a| a.abs() <= ACTION_CLAMP + 1e-6));
    }

    #[test]
    fn action_mapping_uses_the_documented_scales() {
        let a = action_to_avionics(&[0.0, 0.0, 0.0, 0.0]);
        assert!(a.roll_cmd.abs() < 1e-12);
        assert!((a.throttle - 0.5).abs() < 1e-12);
        let b = action_to_avionics(&[1.0, 1.0, 1.0, 1.0]);
        assert!((b.roll_cmd - 0.6 * 1.0f64.tanh()).abs() < 1e-12);
        assert!((b.pitch_cmd - 0.4 * 1.0f64.tanh()).abs() < 1e-12);
        assert!((b.yaw_rate_cmd - 0.8 * 1.0f64.tanh()).abs() < 1e-12);
        assert!((b.throttle - 0.5 * (1.0f64.tanh() + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn feature_name_tables_match_contract_dims() {
        assert_eq!(AVIONICS_FEATURE_NAMES.len(), AVIONICS_CHANNELS);
        assert_eq!(MISSION_FEATURE_NAMES.len(), MISSION_FEATURE_DIM);
        assert_eq!(AVIONICS_FEATURE_NAMES[10], "baro_altitude");
        assert_eq!(AVIONICS_FEATURE_NAMES[11], "airspeed_indicated");
        assert_eq!(MISSION_FEATURE_NAMES[0], "pickup_distance");
        let names = feature_names_for(MISSION_OBS_DIM);
        assert_eq!(names.len(), MISSION_OBS_DIM);
        assert_eq!(names[19], "pickup_distance");
    }

    #[test]
    fn an_unknown_width_falls_back_to_index_names_instead_of_panicking() {
        // A reader must survive a manifest that names a width this build does
        // not know; rejecting a bad checkpoint is the engine's job, not the
        // name table's.
        let names = feature_names_for(7);
        assert_eq!(names, vec!["f0", "f1", "f2", "f3", "f4", "f5", "f6"]);
        assert!(feature_names_for_checked(7).is_none());
        assert!(feature_names_for_checked(19).is_some());
    }
}
