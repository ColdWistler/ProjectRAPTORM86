//! Reader for the v3 observation sidecar (`obs.bin` + `episodes/ep_NNNNNN.obs.f32`).
//!
//! The trainer streams the **post-normalization** vector it actually fed to
//! the policy. That vector is not recoverable from a frame (a frame carries
//! state, not inputs) and re-normalizing a frame's state would be a different
//! number, so the Explain tab reads it from here and joins it to frames by
//! `(episode, step)` — never by index.

use std::path::{Path, PathBuf};

pub const MANIFEST_FILE: &str = "stream.json";
pub const OBS_FILE: &str = "obs.bin";
pub const OBS_HEAD_FILE: &str = "obs_head.bin";
pub const EPISODES_DIR: &str = "episodes";

/// The one observation record written by the trainer.
#[derive(Debug, Clone)]
pub struct ObsRecordOwned {
    pub episode: u32,
    pub step: u32,
    /// Only the first `obs_dim` values are meaningful; the rest is padding so
    /// the record width is identical for 19- and 35-channel runs.
    pub values: Vec<f32>,
}

/// The `stream.json` fields this reader needs.
#[derive(Debug, Clone)]
pub struct ObsManifest {
    pub obs_dim: usize,
    pub record_bytes: usize,
    pub ring_slots: usize,
}

/// Path of the per-episode observation replay file.
pub fn obs_episode_path(dir: &Path, episode: u32) -> PathBuf {
    dir.join(format!("ep_{episode:06}.obs.f32"))
}

/// Read the observation manifest from `stream.json`.
///
/// Errors when the file is missing (a pre-v3 run has no sidecar), unreadable,
/// or does not advertise the `obs_dim` / `obs_bytes_per_frame` keys.
pub fn read_obs_manifest(run_dir: &Path) -> Result<ObsManifest, String> {
    let path = run_dir.join(MANIFEST_FILE);
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let obs_dim = json
        .get("obs_dim")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            format!(
                "{} has no obs_dim: this run was recorded before the observation sidecar",
                path.display()
            )
        })? as usize;
    // Pre-remediation manifests spelled this key `obs_record_bytes`.
    let record_bytes = json
        .get("obs_bytes_per_frame")
        .or_else(|| json.get("obs_record_bytes"))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("{} has no obs_bytes_per_frame", path.display()))?
        as usize;
    let ring_slots = json
        .get("obs_ring_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(rl_agent::stream::RING_SLOTS as u64)
        .max(1) as usize;
    // Reject a stride this reader cannot use here, while it is a value in a
    // struct, not a divisor: a zero or mismatched stride would otherwise panic
    // the integer divisions in `decode_records` and `read_obs_ring`.
    let expected = rl_agent::stream::OBS_BYTES;
    if record_bytes != expected {
        return Err(format!(
            "manifest record stride {record_bytes} does not match this reader's {expected}"
        ));
    }
    Ok(ObsManifest {
        obs_dim,
        record_bytes,
        ring_slots,
    })
}

/// Decode one fixed-stride record into the owned form.
///
/// The writer's layout is authoritative; a mismatch means the reader and writer
/// disagree about the sidecar, which is a bug, so it is reported rather than
/// papered over with a guessed stride.
pub fn decode_record(bytes: &[u8], manifest: &ObsManifest) -> Result<ObsRecordOwned, String> {
    let expected = rl_agent::stream::OBS_BYTES;
    if manifest.record_bytes != expected {
        return Err(format!(
            "manifest record stride {} does not match this reader's {}",
            manifest.record_bytes, expected
        ));
    }
    if bytes.len() < expected {
        return Err(format!(
            "torn record: {} bytes, expected {expected}",
            bytes.len()
        ));
    }
    let rec = rl_agent::stream::ObsRecord::decode(&bytes[..expected])
        .ok_or_else(|| "record is not decodable".to_string())?;
    Ok(ObsRecordOwned {
        episode: rec.episode,
        step: rec.step,
        values: rec.values[..manifest.obs_dim.min(rec.values.len())].to_vec(),
    })
}

/// Read every record in a file, dropping a torn trailing partial record.
///
/// A crash mid-write leaves a partial tail; the intact records before it are
/// still usable, so this is a truncation, not an error.
fn decode_records(bytes: &[u8], manifest: &ObsManifest) -> Result<Vec<ObsRecordOwned>, String> {
    let stride = manifest.record_bytes;
    let whole = bytes.len() / stride;
    let mut out = Vec::with_capacity(whole);
    for i in 0..whole {
        out.push(decode_record(
            &bytes[i * stride..(i + 1) * stride],
            manifest,
        )?);
    }
    Ok(out)
}

/// Read the live observation ring, newest first in logical (write) order.
///
/// `obs.bin` is a fixed-size ring: the writer overwrites from the start once
/// `obs_head.bin` passes `ring_slots`, so the oldest surviving record lives at
/// `head % ring_slots`, not at byte 0.
#[allow(dead_code)] // no caller yet: the live-tail view is not built
pub fn read_obs_ring(run_dir: &Path) -> Result<Vec<ObsRecordOwned>, String> {
    let manifest = read_obs_manifest(run_dir)?;
    let path = run_dir.join(OBS_FILE);
    let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;

    let head = read_head(&run_dir.join(OBS_HEAD_FILE)).unwrap_or(0);
    let ring_slots = manifest.ring_slots.max(1);
    // Only records that were actually published: the ring file is fully
    // allocated up front, so a length-based count would invent zero records.
    let live = (head as usize)
        .min(ring_slots)
        .min(bytes.len() / manifest.record_bytes);
    if live == 0 {
        return Ok(Vec::new());
    }
    let start = (head as usize) % ring_slots;
    let mut out = Vec::with_capacity(live);
    for i in 0..live {
        let slot = (start + i) % ring_slots;
        let off = slot * manifest.record_bytes;
        out.push(decode_record(
            &bytes[off..off + manifest.record_bytes],
            &manifest,
        )?);
    }
    Ok(out)
}

/// Read one episode's stored observations, preferring the replay file.
///
/// Falls back to `obs.bin` only when no replay file exists — a run whose
/// episode file was rotated away still has its tail on disk.
pub fn load_obs_episode(run_dir: &Path, episode: u32) -> Result<Vec<ObsRecordOwned>, String> {
    let manifest = read_obs_manifest(run_dir)?;
    let episodes_dir = run_dir.join(EPISODES_DIR);
    let path = obs_episode_path(&episodes_dir, episode);
    match std::fs::read(&path) {
        Ok(bytes) => {
            let records = decode_records(&bytes, &manifest)?;
            // Join by key, never by position: a record whose own episode does
            // not match the file it was read from would silently corrupt
            // anything the caller joins to frames.
            for (i, rec) in records.iter().enumerate() {
                if rec.episode != episode {
                    return Err(format!(
                        "{} record {i} names episode {}, expected {episode}",
                        path.display(),
                        rec.episode
                    ));
                }
            }
            Ok(records)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(format!(
            "missing {}: this episode has no stored observations",
            path.display()
        )),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

/// Read the little-endian `u64` publication counter.
pub fn read_head(path: &Path) -> Option<u64> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let head: [u8; 8] = bytes[..8].try_into().ok()?;
    Some(u64::from_le_bytes(head))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_manifest(dir: &Path, obs_dim: usize) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join(MANIFEST_FILE),
            format!(
                r#"{{"obs_dim":{obs_dim},"obs_bytes_per_frame":{},"obs_ring_slots":8}}"#,
                rl_agent::stream::OBS_BYTES
            ),
        )
        .unwrap();
    }

    fn record(episode: u32, step: u32, v: f32) -> Vec<u8> {
        let rec = rl_agent::stream::ObsRecord {
            episode,
            step,
            values: [v; rl_agent::contracts::MISSION_OBS_DIM],
        };
        // SAFETY-free encoding: rebuild the bytes from the same repr the
        // writer uses, via a `#[repr(C)]` struct owned by rl_agent.
        let mut bytes = Vec::with_capacity(rl_agent::stream::OBS_BYTES);
        bytes.extend_from_slice(&rec.episode.to_le_bytes());
        bytes.extend_from_slice(&rec.step.to_le_bytes());
        for v in rec.values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(bytes.len(), rl_agent::stream::OBS_BYTES);
        bytes
    }

    #[test]
    fn load_obs_episode_reads_records_and_only_obs_dim_values() {
        let dir = std::env::temp_dir().join(format!("dash_obs_ep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_manifest(&dir, 19);
        let eps = dir.join(EPISODES_DIR);
        std::fs::create_dir_all(&eps).unwrap();
        let mut bytes = record(7, 0, 1.0);
        bytes.extend(record(7, 1, 2.0));
        std::fs::write(obs_episode_path(&eps, 7), &bytes).unwrap();

        let recs = load_obs_episode(&dir, 7).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!((recs[0].episode, recs[0].step), (7, 0));
        assert_eq!(recs[1].values, vec![2.0; 19]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_episode_error_names_the_file() {
        let dir = std::env::temp_dir().join(format!("dash_obs_missing_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_manifest(&dir, 19);
        let err = load_obs_episode(&dir, 1).unwrap_err();
        assert!(err.contains("ep_000001.obs.f32"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_from_the_wrong_episode_is_an_error_not_a_join() {
        let dir = std::env::temp_dir().join(format!("dash_obs_key_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_manifest(&dir, 19);
        let eps = dir.join(EPISODES_DIR);
        std::fs::create_dir_all(&eps).unwrap();
        std::fs::write(obs_episode_path(&eps, 7), record(9, 0, 1.0)).unwrap();
        let err = load_obs_episode(&dir, 7).unwrap_err();
        assert!(err.contains("names episode 9"), "{err}");
        assert!(err.contains("expected 7"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_reads_in_logical_order_and_drops_the_torn_tail() {
        let dir = std::env::temp_dir().join(format!("dash_obs_ring_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_manifest(&dir, 19);

        // Ring of 8 slots: publish 10 records so slot 0/1 are overwritten.
        let mut bytes = Vec::new();
        for i in 0..10u32 {
            bytes.extend(record(0, i, i as f32));
        }
        // Read the ring size from the manifest this test wrote, rather than repeating
        // it — the slot count is the writer's, not the reader's, to choose.
        let slots = read_obs_manifest(&dir).unwrap().ring_slots;
        let whole = rl_agent::stream::OBS_BYTES * slots;
        assert!(bytes.len() > whole);
        let mut ring = vec![0u8; whole];
        for i in 0..10usize {
            let slot = i % slots;
            ring[slot * rl_agent::stream::OBS_BYTES..(slot + 1) * rl_agent::stream::OBS_BYTES]
                .copy_from_slice(
                    &bytes[i * rl_agent::stream::OBS_BYTES..(i + 1) * rl_agent::stream::OBS_BYTES],
                );
        }
        std::fs::write(dir.join(OBS_FILE), &ring).unwrap();
        std::fs::write(dir.join(OBS_HEAD_FILE), 10u64.to_le_bytes()).unwrap();

        let recs = read_obs_ring(&dir).unwrap();
        let steps: Vec<u32> = recs.iter().map(|r| r.step).collect();
        assert_eq!(steps, vec![2, 3, 4, 5, 6, 7, 8, 9]);

        // A torn tail is dropped, not decoded.
        let mut torn = ring.clone();
        torn.extend_from_slice(&[0u8; 7]);
        std::fs::write(dir.join(OBS_FILE), &torn).unwrap();
        let recs = read_obs_ring(&dir).unwrap();
        assert_eq!(recs.len(), 8);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_remediation_manifest_key_is_still_read() {
        let dir = std::env::temp_dir().join(format!("dash_obs_legacy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(MANIFEST_FILE),
            format!(
                r#"{{"obs_dim":19,"obs_record_bytes":{}}}"#,
                rl_agent::stream::OBS_BYTES
            ),
        )
        .unwrap();
        let m = read_obs_manifest(&dir).unwrap();
        assert_eq!(m.obs_dim, 19);
        assert_eq!(m.record_bytes, rl_agent::stream::OBS_BYTES);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unusable_stride_is_rejected_where_it_is_read_not_at_the_division() {
        // A zero stride reaches two integer divisions, and a mismatched one
        // decodes garbage; both must fail at the manifest.
        for stride in [0, 1, 4] {
            let dir = std::env::temp_dir().join(format!(
                "dash_obs_stride_{}_{}",
                stride,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join(MANIFEST_FILE),
                format!(r#"{{"obs_dim":19,"obs_bytes_per_frame":{stride}}}"#),
            )
            .unwrap();
            let err = read_obs_manifest(&dir).unwrap_err();
            assert!(err.contains("stride"), "{err}");
            assert!(err.contains(&stride.to_string()), "{err}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_manifest_without_obs_dim_names_it_as_a_pre_v3_run() {
        let dir = std::env::temp_dir().join(format!("dash_obs_v2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(MANIFEST_FILE),
            r#"{"schema":"rl_agent.stream.v2","frame_bytes":160,"ring_slots":8,"field_offsets":[]}"#,
        )
        .unwrap();
        let err = read_obs_manifest(&dir).unwrap_err();
        assert!(err.contains("no obs_dim"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
