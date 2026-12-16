//! Wire-format contract for `rl_agent` flight frames.
//!
//! The dashboard keeps its own copy of the frame layout. `rl_dash` does depend
//! on `rl_agent` now (for the observation record layout), but the frame table
//! is mirrored here so this reader stays readable on its own and a layout
//! change has to be made in two places, which the schema contract test
//! enforces. The writer publishes `stream.json`;
//! [`validate_manifest`] cross-checks that manifest against this table before a
//! single frame is decoded, turning a layout drift into a readable error
//! instead of an aircraft in a physically impossible attitude.

/// The newest stream schema this reader understands. The writer's schema is
/// authoritative; see [`SUPPORTED_SCHEMAS`] for the full accepted set.
///
/// Test-only: fixture builders publish this schema, while production decoding
/// only cares about [`SUPPORTED_SCHEMAS`].
#[cfg(test)]
pub const EXPECTED_SCHEMA: &str = "rl_agent.stream.v3";

/// Schemas this reader understands.
///
/// The 160-byte frame layout is identical in v2 and v3; v3 only adds the
/// observation sidecar, so a v2 reader can still render v3 frames.
pub const SUPPORTED_SCHEMAS: &[&str] = &["rl_agent.stream.v2", "rl_agent.stream.v3"];

/// Bytes per frame. Mirrors `rl_agent::stream::FRAME_BYTES`.
pub const FRAME_BYTES: usize = 160;

/// Ring slots. Mirrors `rl_agent::stream::RING_SLOTS`.
pub const RING_SLOTS: usize = 65_536;

/// Number of fields declared by schema v2.
pub const FIELD_COUNT: usize = 41;

/// Field offsets in declaration order. Mirrors
/// `rl_agent::stream::FRAME_FIELD_OFFSETS`.
pub const FIELD_OFFSETS: [u16; FIELD_COUNT] = [
    0, 4, 8, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88,
    92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144, 148, 152, 156,
];

/// Field names, parallel to [`FIELD_OFFSETS`], for error messages.
pub const FIELD_NAMES: [&str; FIELD_COUNT] = [
    "iteration",
    "step",
    "episode",
    "worker_id",
    "flags",
    "sim_time",
    "north",
    "east",
    "altitude",
    "vel_north",
    "vel_east",
    "vel_down",
    "roll",
    "pitch",
    "yaw",
    "p",
    "q",
    "r",
    "airspeed",
    "alpha",
    "beta",
    "action_roll",
    "action_pitch",
    "action_yaw_rate",
    "action_throttle",
    "elevator_deg",
    "aileron_deg",
    "rudder_deg",
    "throttle",
    "baro_altitude",
    "airspeed_indicated",
    "reward",
    "g_load",
    "agl",
    "target_north",
    "target_east",
    "target_altitude",
    "home_north",
    "home_east",
    "phase",
    "mission_flags",
];

/// [`Sample::phase`] value for runs without a mission.
pub const PHASE_NONE: u32 = u32::MAX;
/// [`Sample::mission_flags`] bit: the run has mission geometry.
#[allow(dead_code)]
pub const MISSION_FLAG_HAS_MISSION: u32 = 1 << 0;
/// [`Sample::mission_flags`] bit: the pickup has been captured.
#[allow(dead_code)]
pub const MISSION_FLAG_CAPTURED: u32 = 1 << 1;

/// The subset of a frame the 3D view needs.
///
/// Deliberately smaller than the wire record: decoding a field nothing reads
/// would only be dead weight (and dead-code warnings).
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub iteration: u32,
    pub step: u32,
    pub episode: u32,
    /// `terminated | truncated << 1` for the frame's episode.
    pub flags: u16,
    pub sim_time: f64,
    pub north: f64,
    pub east: f64,
    pub altitude: f64,
    pub roll: f64,
    pub pitch: f64,
    pub yaw: f64,
    pub airspeed: f64,
    pub g_load: f64,
    pub agl: f64,
    pub target_north: f64,
    pub target_east: f64,
    pub target_altitude: f64,
    pub home_north: f64,
    pub home_east: f64,
    pub phase: u32,
    pub mission_flags: u32,
}

impl Sample {
    #[allow(dead_code)]
    /// `true` when this sample ends its episode.
    #[allow(dead_code)]
    pub fn is_episode_end(&self) -> bool {
        self.flags != 0
    }

    /// `true` when the run carries mission geometry.
    #[allow(dead_code)]
    pub fn has_mission(&self) -> bool {
        self.mission_flags & MISSION_FLAG_HAS_MISSION != 0
    }

    /// The pickup was captured at or before this sample.
    #[allow(dead_code)]
    pub fn captured(&self) -> bool {
        self.mission_flags & MISSION_FLAG_CAPTURED != 0
    }

    /// A neutral sample for reader tests.
    #[cfg(test)]
    pub fn test_frame(episode: u32, step: u32) -> Self {
        Self {
            iteration: 0,
            step,
            episode,
            flags: 0,
            sim_time: f64::from(step) * 0.05,
            north: f64::from(step),
            east: 0.0,
            altitude: 1000.0,
            roll: 0.0,
            pitch: 0.0,
            yaw: 0.0,
            airspeed: 60.0,
            g_load: 1.0,
            agl: 1000.0,
            target_north: 0.0,
            target_east: 0.0,
            target_altitude: 0.0,
            home_north: 0.0,
            home_east: 0.0,
            phase: PHASE_NONE,
            mission_flags: 0,
        }
    }
}

/// Split a sample stream into contiguous per-episode segments.
///
/// An episode reset teleports the aircraft back home, so drawing one polyline
/// across the reset would show a phantom line from the crash site to the
/// runway. The view draws each segment separately.
pub fn split_by_episode(samples: &[Sample]) -> Vec<&[Sample]> {
    let mut out: Vec<&[Sample]> = Vec::new();
    let mut start = 0;
    for i in 1..samples.len() {
        if samples[i].episode != samples[i - 1].episode {
            out.push(&samples[start..i]);
            start = i;
        }
    }
    if start < samples.len() {
        out.push(&samples[start..]);
    }
    out
}

/// What a reader needs to know before it can parse a run's frames.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub frame_bytes: usize,
    pub ring_slots: usize,
    pub field_offsets: Vec<u16>,
}

/// Check a run's manifest against the layout this build understands.
pub fn validate_manifest(m: &Manifest) -> Result<(), String> {
    if !SUPPORTED_SCHEMAS.contains(&m.schema.as_str()) {
        return Err(format!(
            "stream schema is {} but this viewer reads {}",
            m.schema,
            SUPPORTED_SCHEMAS.join(" or ")
        ));
    }
    if m.frame_bytes != FRAME_BYTES {
        return Err(format!(
            "frame stride is {} bytes but this viewer reads {FRAME_BYTES}",
            m.frame_bytes
        ));
    }
    if m.ring_slots != RING_SLOTS {
        return Err(format!(
            "ring has {} slots but this viewer expects {RING_SLOTS}",
            m.ring_slots
        ));
    }
    if m.field_offsets.len() != FIELD_COUNT {
        return Err(format!(
            "writer published {} field offsets but this viewer has {FIELD_COUNT}",
            m.field_offsets.len()
        ));
    }
    for (i, (&actual, &expected)) in m.field_offsets.iter().zip(FIELD_OFFSETS.iter()).enumerate() {
        if actual != expected {
            return Err(format!(
                "field {i} ({}) is at byte {actual} in the writer, byte {expected} here",
                FIELD_NAMES[i]
            ));
        }
    }
    Ok(())
}

/// Decode one frame. Returns `None` unless the slice is exactly [`FRAME_BYTES`].
pub fn decode(bytes: &[u8]) -> Option<Sample> {
    if bytes.len() != FRAME_BYTES {
        return None;
    }
    let u16_at = |off: usize| -> u16 {
        bytes
            .get(off..off + 2)
            .and_then(|b| b.try_into().ok())
            .map(u16::from_le_bytes)
            .unwrap_or(0)
    };
    let u32_at = |off: usize| -> u32 {
        bytes
            .get(off..off + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    };
    let f32_at = |off: usize| -> f64 {
        bytes
            .get(off..off + 4)
            .and_then(|b| b.try_into().ok())
            .map(f32::from_le_bytes)
            .unwrap_or(0.0) as f64
    };

    Some(Sample {
        iteration: u32_at(0),
        step: u32_at(4),
        episode: u32_at(8),
        flags: u16_at(14),
        sim_time: f32_at(16),
        north: f32_at(20),
        east: f32_at(24),
        altitude: f32_at(28),
        roll: f32_at(44),
        pitch: f32_at(48),
        yaw: f32_at(52),
        airspeed: f32_at(68),
        g_load: f32_at(124),
        agl: f32_at(128),
        target_north: f32_at(132),
        target_east: f32_at(136),
        target_altitude: f32_at(140),
        home_north: f32_at(144),
        home_east: f32_at(148),
        phase: u32_at(152),
        mission_flags: u32_at(156),
    })
}

/// Encode a sample exactly as the writer lays it out.
///
/// Test-only: the dashboard never writes frames, but reader tests need
/// realistic bytes to decode.
#[cfg(test)]
pub fn encode_sample(s: &Sample) -> Vec<u8> {
    let mut b = vec![0u8; FRAME_BYTES];
    let put_u16 = |b: &mut [u8], off: usize, v: u16| {
        b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let put_u32 = |b: &mut [u8], off: usize, v: u32| {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_f32 = |b: &mut [u8], off: usize, v: f64| {
        b[off..off + 4].copy_from_slice(&(v as f32).to_le_bytes());
    };
    put_u32(&mut b, 0, s.iteration);
    put_u32(&mut b, 4, s.step);
    put_u32(&mut b, 8, s.episode);
    put_u16(&mut b, 14, s.flags);
    put_f32(&mut b, 16, s.sim_time);
    put_f32(&mut b, 20, s.north);
    put_f32(&mut b, 24, s.east);
    put_f32(&mut b, 28, s.altitude);
    put_f32(&mut b, 44, s.roll);
    put_f32(&mut b, 48, s.pitch);
    put_f32(&mut b, 52, s.yaw);
    put_f32(&mut b, 68, s.airspeed);
    put_f32(&mut b, 124, s.g_load);
    put_f32(&mut b, 128, s.agl);
    put_f32(&mut b, 132, s.target_north);
    put_f32(&mut b, 136, s.target_east);
    put_f32(&mut b, 140, s.target_altitude);
    put_f32(&mut b, 144, s.home_north);
    put_f32(&mut b, 148, s.home_east);
    put_u32(&mut b, 152, s.phase);
    put_u32(&mut b, 156, s.mission_flags);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Sample {
        Sample {
            iteration: 3,
            step: 42,
            episode: 7,
            flags: 2,
            sim_time: 12.5,
            north: -120.5,
            east: 340.25,
            altitude: 1013.5,
            roll: 0.25,
            pitch: -0.125,
            yaw: 1.5,
            airspeed: 61.5,
            g_load: 2.75,
            agl: 813.5,
            target_north: 1200.0,
            target_east: -800.0,
            target_altitude: 1400.0,
            home_north: 300.0,
            home_east: -200.0,
            phase: 2,
            mission_flags: 3,
        }
    }

    fn manifest() -> Manifest {
        Manifest {
            schema: "rl_agent.stream.v2".to_string(),
            frame_bytes: FRAME_BYTES,
            ring_slots: RING_SLOTS,
            field_offsets: FIELD_OFFSETS.to_vec(),
        }
    }

    #[test]
    fn accepts_a_v2_manifest() {
        assert_eq!(validate_manifest(&manifest()), Ok(()));
    }

    #[test]
    fn accepts_both_v2_and_v3_manifests() {
        let base = Manifest {
            schema: String::new(),
            frame_bytes: FRAME_BYTES,
            ring_slots: RING_SLOTS,
            field_offsets: FIELD_OFFSETS.to_vec(),
        };
        for schema in ["rl_agent.stream.v2", "rl_agent.stream.v3"] {
            let m = Manifest {
                schema: schema.into(),
                ..base.clone()
            };
            validate_manifest(&m).unwrap_or_else(|e| panic!("{schema} rejected: {e}"));
        }
        let unknown = Manifest {
            schema: "rl_agent.stream.v9".into(),
            ..base.clone()
        };
        let err = validate_manifest(&unknown).unwrap_err();
        assert!(
            err.contains("v9") && err.contains("v2") && err.contains("v3"),
            "{err}"
        );
    }

    #[test]
    fn rejects_a_v1_manifest_with_a_clear_message() {
        let mut m = manifest();
        m.schema = "rl_agent.stream.v1".into();
        let err = validate_manifest(&m).unwrap_err();
        assert!(err.contains("rl_agent.stream.v1"), "{err}");
        assert!(err.contains("rl_agent.stream.v2"), "{err}");
    }

    #[test]
    fn rejects_a_wrong_stride() {
        let mut m = manifest();
        m.frame_bytes = 124;
        let err = validate_manifest(&m).unwrap_err();
        assert!(err.contains("124") && err.contains("160"), "{err}");
    }

    #[test]
    fn rejects_a_short_offset_table() {
        let mut m = manifest();
        m.field_offsets.truncate(FIELD_COUNT - 1);
        let err = validate_manifest(&m).unwrap_err();
        assert!(err.contains("40") && err.contains("41"), "{err}");
    }

    #[test]
    fn rejects_a_shifted_offset_table_and_names_the_field() {
        let mut m = manifest();
        m.field_offsets[33] = 129; // agl
        let err = validate_manifest(&m).unwrap_err();
        assert!(err.contains("agl"), "{err}");
        assert!(err.contains("129") && err.contains("128"), "{err}");
    }

    #[test]
    fn decodes_every_rendered_field_round_trip() {
        let s = sample();
        let bytes = encode_sample(&s);
        assert_eq!(bytes.len(), FRAME_BYTES);
        assert_eq!(decode(&bytes), Some(s));
    }

    #[test]
    fn decode_rejects_a_wrong_length() {
        assert_eq!(decode(&[0u8; FRAME_BYTES - 1]), None);
        assert_eq!(decode(&[0u8; FRAME_BYTES + 4]), None);
    }

    #[test]
    fn offset_table_ends_exactly_at_the_stride() {
        assert_eq!(FIELD_OFFSETS.len(), FIELD_COUNT);
        assert_eq!(FIELD_NAMES.len(), FIELD_COUNT);
        assert_eq!(FIELD_OFFSETS[FIELD_COUNT - 1] as usize + 4, FRAME_BYTES);
        assert!(FIELD_OFFSETS.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn sample_flags_decode_mission_state() {
        let s = sample();
        assert!(s.has_mission());
        assert!(s.captured());
        assert!(s.is_episode_end(), "flags=2 marks a truncated episode");

        let mut plain = s.clone();
        plain.mission_flags = 0;
        plain.phase = PHASE_NONE;
        assert!(!plain.has_mission());
        assert!(!plain.captured());
    }

    #[test]
    fn split_by_episode_breaks_on_resets() {
        let samples: Vec<Sample> = [1, 1, 2, 2, 2, 3]
            .into_iter()
            .map(|ep| Sample::test_frame(ep, 0))
            .collect();
        let segments = split_by_episode(&samples);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].len(), 2);
        assert_eq!(segments[1].len(), 3);
        assert_eq!(segments[2].len(), 1);
        assert_eq!(segments[2][0].episode, 3);
    }
}
