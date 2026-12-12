//! Provenance metadata for exported audit reports: which inputs produced
//! the numbers and how complete each attribution source is.
//!
//! Everything here is deterministic: identical inputs produce identical
//! markdown, and no wall-clock timestamp is ever recorded.

use rl_agent::ontology::{fnv1a_64, Coverage};

/// The reference input an attribution was computed against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    /// Reserved for a zero-vector baseline; no current exporter uses it.
    #[allow(dead_code)]
    Zero,
    EpisodeMean,
    Absent,
}

/// Which telemetry produced an attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Trace,
    IntegratedGradients,
}

/// One attribution source's method and completeness.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceProvenance {
    pub source: SourceKind,
    pub method: String,
    pub ig_steps: Option<usize>,
    pub baseline: BaselineKind,
    pub coverage: Coverage,
    pub scope: String,
}

/// Everything a report needs to say about where its numbers came from.
#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    pub run_id: String,
    pub git_commit: Option<String>,
    pub checkpoint_dir: String,
    pub checkpoint_digest: Option<String>,
    pub ontology_version: String,
    pub ontology_digest: String,
    pub episode: u32,
    pub action_dim: Option<usize>,
    pub sources: Vec<SourceProvenance>,
}

impl BaselineKind {
    fn label(self) -> &'static str {
        match self {
            BaselineKind::Zero => "zero",
            BaselineKind::EpisodeMean => "episode-mean",
            BaselineKind::Absent => "absent",
        }
    }
}

impl SourceKind {
    fn label(self) -> &'static str {
        match self {
            SourceKind::Trace => "trace",
            SourceKind::IntegratedGradients => "integrated gradients",
        }
    }
}

impl Provenance {
    /// Markdown `## Provenance` section. Fixed field order, `—` for `None`,
    /// one bullet per source in stored order; never a generation time.
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("## Provenance\n\n");
        md.push_str(&format!("- **Run ID**: {}\n", self.run_id));
        md.push_str(&format!(
            "- **Git commit**: {}\n",
            self.git_commit.as_deref().unwrap_or("—")
        ));
        md.push_str(&format!("- **Checkpoint dir**: {}\n", self.checkpoint_dir));
        md.push_str(&format!(
            "- **Checkpoint digest**: {}\n",
            self.checkpoint_digest.as_deref().unwrap_or("—")
        ));
        md.push_str(&format!(
            "- **Ontology version**: {}\n",
            self.ontology_version
        ));
        md.push_str(&format!(
            "- **Ontology digest**: {}\n",
            self.ontology_digest
        ));
        md.push_str(&format!("- **Episode**: {}\n", self.episode));
        md.push_str(&format!(
            "- **Action dim**: {}\n",
            self.action_dim
                .map(|d| d.to_string())
                .unwrap_or_else(|| "—".into())
        ));
        for src in &self.sources {
            md.push_str(&format!(
                "- source: {}, method: {}, IG steps: {}, baseline: {}, coverage: {}, scope: {}\n",
                src.source.label(),
                src.method,
                src.ig_steps
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "—".into()),
                src.baseline.label(),
                src.coverage.label(),
                src.scope,
            ));
        }
        md.push('\n');
        md
    }
}

/// Content digest of a checkpoint directory: every regular file's relative
/// path, length, and bytes folded into one FNV-1a 64 hash. Symlinks are
/// skipped (they could cycle); directories recurse. Above 64 MiB of total
/// file bytes only paths and lengths are hashed and the digest is suffixed
/// `" (size-only)"`. `None` when the directory is missing or unreadable.
pub fn checkpoint_digest(dir: &std::path::Path) -> Option<String> {
    const MAX_FULL_BYTES: u64 = 64 * 1024 * 1024;

    let mut files: Vec<(String, std::path::PathBuf, u64)> = Vec::new();
    collect_files(dir, dir, &mut files)?;
    // Sort by relative path bytes so the digest does not depend on the
    // order the filesystem happened to return.
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let total: u64 = files.iter().map(|(_, _, len)| len).sum();
    let size_only = total > MAX_FULL_BYTES;

    let mut buf: Vec<u8> = Vec::new();
    for (rel, path, len) in &files {
        buf.extend_from_slice(rel.as_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        if !size_only {
            let bytes = std::fs::read(path).ok()?;
            buf.extend_from_slice(&bytes);
        }
    }
    let hash = fnv1a_64(&buf);
    if size_only {
        Some(format!("{hash:016x} (size-only)"))
    } else {
        Some(format!("{hash:016x}"))
    }
}

/// Recursively collect `(relative path, absolute path, len)` for regular
/// files under `dir`, skipping symlinks. `None` on any read error.
fn collect_files(
    root: &std::path::Path,
    dir: &std::path::Path,
    out: &mut Vec<(String, std::path::PathBuf, u64)>,
) -> Option<()> {
    for entry in std::fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let file_type = entry.file_type().ok()?;
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_files(root, &path, out)?;
        } else if file_type.is_file() {
            let meta = std::fs::symlink_metadata(&path).ok()?;
            let rel = path.strip_prefix(root).ok()?;
            let rel = rel.to_str()?.replace('\\', "/");
            out.push((rel, path, meta.len()));
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_markdown_is_stable_and_has_no_timestamp() {
        let p = Provenance {
            run_id: "run-1".into(),
            git_commit: Some("abc123".into()),
            checkpoint_dir: "checkpoints".into(),
            checkpoint_digest: Some("0123456789abcdef".into()),
            ontology_version: "uav.ontology.v1".into(),
            ontology_digest: "fedcba9876543210".into(),
            episode: 3,
            action_dim: Some(1),
            sources: vec![
                SourceProvenance {
                    source: SourceKind::Trace,
                    method: "grad_input".into(),
                    ig_steps: None,
                    baseline: BaselineKind::Absent,
                    coverage: Coverage::Partial {
                        present: 5,
                        total: 19,
                    },
                    scope: "taken action (all dims), top-k".into(),
                },
                SourceProvenance {
                    source: SourceKind::IntegratedGradients,
                    method: "integrated_gradients".into(),
                    ig_steps: Some(20),
                    baseline: BaselineKind::EpisodeMean,
                    coverage: Coverage::Complete,
                    scope: "Pitch command, full".into(),
                },
            ],
        };
        let a = p.to_markdown();
        let b = p.to_markdown();
        assert_eq!(a, b);
        assert!(a.contains("## Provenance"));
        assert!(a.contains("run-1"));
        assert!(!a.to_lowercase().contains("generated at"));
    }

    #[test]
    fn checkpoint_digest_is_stable_and_content_sensitive() {
        let dir = std::env::temp_dir().join(format!("ckpt_digest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.bin"), b"one").unwrap();
        std::fs::write(dir.join("b.bin"), b"two").unwrap();
        let a = checkpoint_digest(&dir).unwrap();
        assert_eq!(a, checkpoint_digest(&dir).unwrap());
        std::fs::write(dir.join("b.bin"), b"changed").unwrap();
        assert_ne!(a, checkpoint_digest(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
