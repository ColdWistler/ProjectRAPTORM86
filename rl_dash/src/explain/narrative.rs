//! Episode decision-audit narrative generator.

use crate::flight::wire::Sample;

/// Report generated for an episode.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
pub struct EpisodeReport {
    pub markdown: String,
}

/// Build a decision-audit report for an episode.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
pub fn build_episode_report(
    title: &str,
    frames: &[Sample],
    feature_names: &[String],
    trace: Option<&crate::model::DecisionTrace>,
    violations: &[(u32, String)],
    _attributions: &[(u32, Vec<f32>)],
) -> EpisodeReport {
    let mut md = String::new();

    // Overview
    md.push_str(&format!("# {}\n\n", title));
    md.push_str("## Overview\n\n");
    md.push_str(&format!("- **Steps**: {}\n", frames.len()));
    md.push_str(&format!(
        "- **Duration (sim)**: {:.1} s\n",
        frames.last().map(|f| f.sim_time).unwrap_or(0.0)
    ));

    let outcome = if frames.iter().any(|f| f.flags != 0) {
        if frames.last().map(|f| f.flags & 1 != 0).unwrap_or(false) {
            "TERMINATED (crash)"
        } else {
            "TRUNCATED (step budget)"
        }
    } else {
        "UNKNOWN"
    };
    md.push_str(&format!("- **Outcome**: {}\n\n", outcome));

    // Phase step counts (if mission)
    let mut phase_counts = [0, 0, 0];
    for f in frames {
        if f.phase < 3 {
            phase_counts[f.phase as usize] += 1;
        }
    }
    md.push_str(&format!(
        "- **Phases**: Outbound {} steps, Capture {} steps, Return {} steps\n\n",
        phase_counts[0], phase_counts[1], phase_counts[2]
    ));

    // Key Decision Points
    md.push_str("## Key Decision Points\n\n");
    if let Some(trace) = trace {
        if !trace.topk_features.is_empty() {
            md.push_str("| Step | Phase | Action | Top Drivers | Rationale |\n");
            md.push_str("|------|-------|--------|-------------|-----------|\n");

            let num_samples = trace.sample_steps.len().min(5);
            for i in 0..num_samples {
                let step = trace.sample_steps[i];
                if step as usize >= frames.len() {
                    continue;
                }
                let frame = &frames[step as usize];
                let topk = &trace.topk_features[i];

                let phase_name = match frame.phase {
                    0 => "Outbound",
                    1 => "Capture",
                    2 => "Return",
                    _ => "Done",
                };

                // Sample has roll/pitch/yaw as attitude, not actions
                let action_str = format!(
                    "roll={:.2} pitch={:.2} yaw={:.2}",
                    frame.roll, frame.pitch, frame.yaw
                );

                let drivers: Vec<String> = topk
                    .iter()
                    .take(3)
                    .map(|(idx, attr)| {
                        let name = feature_names
                            .get(*idx)
                            .cloned()
                            .unwrap_or_else(|| format!("f{}", idx));
                        format!("{} ({:+.2})", name, attr)
                    })
                    .collect();

                let rationale = topk
                    .first()
                    .map(|(idx, _)| {
                        let name = feature_names
                            .get(*idx)
                            .cloned()
                            .unwrap_or_else(|| format!("f{}", idx));
                        format!(
                            "drove {} based on {}",
                            if *idx < 4 { "action" } else { "observation" },
                            name
                        )
                    })
                    .unwrap_or_else(|| "unknown".to_string());

                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} |\n",
                    step,
                    phase_name,
                    action_str,
                    drivers.join(", "),
                    rationale
                ));
            }
            md.push('\n');
        } else {
            md.push_str("*No decision trace available for this run.*\n\n");
        }
    }

    // Conformance
    md.push_str("## Conformance\n\n");
    if violations.is_empty() {
        md.push_str("No guideline violations in this episode.\n\n");
    } else {
        md.push_str("| Rule | Violations |\n");
        md.push_str("|------|------------|\n");
        use std::collections::HashMap;
        let mut counts: std::collections::HashMap<String, u32> = HashMap::new();
        for (_, rule_id) in violations {
            *counts.entry(rule_id.clone()).or_insert(0) += 1;
        }
        for (rule, count) in counts {
            md.push_str(&format!("| {} | {} |\n", rule, count));
        }
        md.push('\n');
    }

    // Anomalies
    md.push_str("## Anomalies\n\n");
    let mut anomalies = Vec::new();

    if let Some(trace) = trace {
        let entropy_vals: Vec<f64> = trace.entropy_per_step.to_vec();
        let mean_entropy = entropy_vals.iter().sum::<f64>() / entropy_vals.len().max(1) as f64;
        for (i, &entropy) in entropy_vals.iter().enumerate() {
            if entropy > 2.0 * mean_entropy && mean_entropy > 0.0 {
                let step = trace.sample_steps.get(i).copied().unwrap_or(i as u64);
                anomalies.push(format!(
                    "Step {}: Entropy spike ({:.2}× mean)",
                    step,
                    entropy / mean_entropy
                ));
            }
        }
    }

    // Action anomalies
    if frames.len() > 1 {
        let mut action_means = [0.0f32; 4];
        let mut action_stds = [0.0f32; 4];
        for frame in frames {
            // Use roll, pitch, yaw, airspeed as proxy for actions
            action_means[0] += frame.roll as f32;
            action_means[1] += frame.pitch as f32;
            action_means[2] += frame.yaw as f32;
            action_means[3] += frame.airspeed as f32;
        }
        let n = frames.len() as f32;
        action_means.iter_mut().for_each(|v| *v /= n);
        for frame in frames {
            action_stds[0] += (frame.roll as f32 - action_means[0]).powi(2);
            action_stds[1] += (frame.pitch as f32 - action_means[1]).powi(2);
            action_stds[2] += (frame.yaw as f32 - action_means[2]).powi(2);
            action_stds[3] += (frame.airspeed as f32 - action_means[3]).powi(2);
        }
        action_stds.iter_mut().for_each(|v| *v = (*v / n).sqrt());

        for (i, frame) in frames.iter().enumerate() {
            let actions = [
                frame.roll as f32,
                frame.pitch as f32,
                frame.yaw as f32,
                frame.airspeed as f32,
            ];
            for (dim, &val) in actions.iter().enumerate() {
                if action_stds[dim] > 0.0
                    && (val - action_means[dim]).abs() > 3.0 * action_stds[dim]
                {
                    anomalies.push(format!(
                        "Step {}: {} {:.3} (μ={:.3}, σ={:.3})",
                        i,
                        ["Roll", "Pitch", "Yaw", "Airspeed"][dim],
                        val,
                        action_means[dim],
                        action_stds[dim]
                    ));
                }
            }
        }
    }

    if anomalies.is_empty() {
        md.push_str("No significant anomalies detected.\n\n");
    } else {
        for a in anomalies {
            md.push_str(&format!("- {}\n", a));
        }
        md.push('\n');
    }

    EpisodeReport { markdown: md }
}
