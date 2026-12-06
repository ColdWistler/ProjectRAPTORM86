//! Episode decision-audit narrative generator.

use crate::flight::wire::Sample;

/// Report generated for an episode.
pub struct EpisodeReport {
    pub markdown: String,
}

/// Build a decision-audit report for an episode.
pub fn build_episode_report(
    title: &str,
    frames: &[Sample],
    feature_names: &[String],
    trace: Option<&crate::model::DecisionTrace>,
    violations: &[(u32, String)],
    catalog: &[crate::model::RuleMeta],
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

    // Key Decision Points. Trace samples are keyed by (episode, episode
    // step); transcribing them to replay frames by *position* picks the wrong
    // row as soon as the report covers more than one episode or the trace is
    // denser than the frames.
    md.push_str("## Key Decision Points\n\n");
    let episode = frames.first().map(|f| f.episode);
    // Frames are keyed by the rollout step they were recorded at, which is
    // what `sample_steps` carries — an episode-scoped step cannot join to a
    // frame without knowing where the episode started.
    let by_step: std::collections::BTreeMap<u32, &Sample> =
        frames.iter().map(|f| (f.step, f)).collect();
    if let Some(trace) = trace {
        if !trace.topk_features.is_empty() {
            md.push_str("| Rollout step | Episode step | Phase | Top Drivers | Rationale |\n");
            md.push_str("|--------------|--------------|-------|-------------|-----------|\n");
            // Bound every parallel vector independently so a malformed trace
            // (e.g. more `sample_steps` than `topk_features`) renders a short
            // table instead of panicking the GUI.
            let n = trace
                .sample_steps
                .len()
                .min(trace.topk_features.len())
                .min(5);
            for i in 0..n {
                let step = trace.sample_steps[i];
                let topk = &trace.topk_features[i];
                // The episode the sample belongs to, when the trace records
                // one. A sample from another episode has no frame here.
                let sample_episode = trace
                    .sample_episodes
                    .get(i)
                    .copied()
                    .or(episode)
                    .filter(|e| Some(*e) == episode);
                let frame = sample_episode.and_then(|_| by_step.get(&(step as u32)).copied());
                // 0-based step within the episode; pre-remediation traces do
                // not record it, so the rollout step is shown instead.
                let episode_step = trace
                    .sample_episode_steps
                    .get(i)
                    .copied()
                    .unwrap_or(step as u32);
                let phase_name = frame
                    .map(|f| match f.phase {
                        0 => "Outbound",
                        1 => "Capture",
                        2 => "Return",
                        _ => "Done",
                    })
                    .unwrap_or("—");
                let drivers: Vec<String> = topk
                    .iter()
                    .take(3)
                    .map(|(idx, attr)| {
                        let name = feature_names
                            .get(*idx)
                            .cloned()
                            .unwrap_or_else(|| format!("f{idx}"));
                        format!("{name} ({attr:+.2})")
                    })
                    .collect();
                let rationale = topk
                    .first()
                    .map(|(idx, _)| {
                        let name = feature_names
                            .get(*idx)
                            .cloned()
                            .unwrap_or_else(|| format!("f{idx}"));
                        format!("drove the action based on {name}")
                    })
                    .unwrap_or_else(|| "unknown".to_string());
                md.push_str(&format!(
                    "| {step} | {episode_step} | {phase_name} | {} | {rationale} |\n",
                    drivers.join(", "),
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
        md.push_str("| Rule | Severity | Violations |\n");
        md.push_str("|------|----------|------------|\n");
        // Sorted by rule id so two runs with the same violations produce
        // byte-identical reports that diff cleanly.
        let mut counts: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
        for (_, rule_id) in violations {
            *counts.entry(rule_id.clone()).or_insert(0) += 1;
        }
        for (rule, count) in counts {
            // Severity comes from the rule catalog when the run carries one,
            // so a violation is labelled by consequence, not only by name.
            let severity = catalog
                .iter()
                .find(|m| m.id == rule)
                .map(|m| m.severity.clone())
                .unwrap_or_else(|| "—".to_string());
            md.push_str(&format!("| {rule} | {severity} | {count} |\n"));
        }
        md.push('\n');
    }
    // The catalog explains what each rule asks for, which is what makes a
    // violation actionable to a reader who was not there when training ran.
    if !catalog.is_empty() {
        md.push_str("### Rules checked\n\n");
        for rule in catalog {
            md.push_str(&format!(
                "- **{}** ({}) — {}\n",
                rule.id, rule.severity, rule.description
            ));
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

    // State anomalies. These are recorded aircraft states (attitude and
    // airspeed), not the policy's commanded actions, so label them honestly.
    if frames.len() > 1 {
        let mut state_means = [0.0f32; 4];
        let mut state_stds = [0.0f32; 4];
        for frame in frames {
            state_means[0] += frame.roll as f32;
            state_means[1] += frame.pitch as f32;
            state_means[2] += frame.yaw as f32;
            state_means[3] += frame.airspeed as f32;
        }
        let n = frames.len() as f32;
        state_means.iter_mut().for_each(|v| *v /= n);
        for frame in frames {
            state_stds[0] += (frame.roll as f32 - state_means[0]).powi(2);
            state_stds[1] += (frame.pitch as f32 - state_means[1]).powi(2);
            state_stds[2] += (frame.yaw as f32 - state_means[2]).powi(2);
            state_stds[3] += (frame.airspeed as f32 - state_means[3]).powi(2);
        }
        state_stds.iter_mut().for_each(|v| *v = (*v / n).sqrt());

        for (i, frame) in frames.iter().enumerate() {
            let states = [
                frame.roll as f32,
                frame.pitch as f32,
                frame.yaw as f32,
                frame.airspeed as f32,
            ];
            for (dim, &val) in states.iter().enumerate() {
                if state_stds[dim] > 0.0 && (val - state_means[dim]).abs() > 3.0 * state_stds[dim] {
                    anomalies.push(format!(
                        "Step {}: state {} {:.3} (μ={:.3}, σ={:.3})",
                        i,
                        ["Roll", "Pitch", "Yaw", "Airspeed"][dim],
                        val,
                        state_means[dim],
                        state_stds[dim]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::Sample;
    use crate::model::DecisionTrace;

    fn frames() -> Vec<Sample> {
        vec![
            Sample {
                episode: 3,
                step: 0,
                sim_time: 0.0,
                roll: 0.1,
                ..Sample::test_frame(3, 0)
            },
            Sample {
                episode: 3,
                step: 1,
                sim_time: 0.03,
                roll: 0.4,
                pitch: 0.2,
                ..Sample::test_frame(3, 1)
            },
        ]
    }

    #[test]
    fn report_has_all_sections_and_real_numbers() {
        let trace = DecisionTrace {
            sample_steps: vec![0, 1],
            sample_episodes: vec![3, 3],
            sample_episode_steps: vec![0, 1],
            topk_features: vec![vec![(0, 0.5)], vec![(1, -0.25)]],
            entropy_per_step: vec![1.0, 1.2],
            ..Default::default()
        };
        let report = build_episode_report(
            "Run",
            &frames(),
            &["a".into(), "b".into()],
            Some(&trace),
            &[(3, "a-rule".to_string())],
            &[crate::model::RuleMeta {
                id: "a-rule".into(),
                severity: "critical".into(),
                description: "Never do the forbidden thing".into(),
            }],
            &[],
        );
        let md = report.markdown;
        assert!(md.contains("# Run"));
        assert!(md.contains("## Key Decision Points"));
        assert!(md.contains("## Conformance"));
        assert!(md.contains("## Anomalies"));
        assert!(md.contains("a (+0.50)"));
        assert!(md.contains("| 1 |"));
        // The violation table carries the rule's severity, and the catalog
        // spells out what the rule asked for.
        assert!(md.contains("| a-rule | critical | 1 |"), "{md}");
        assert!(md.contains("Never do the forbidden thing"), "{md}");
    }

    #[test]
    fn a_report_with_no_catalog_still_lists_its_violations() {
        let v = vec![(3, "a-rule".to_string())];
        let a = build_episode_report("R", &frames(), &[], None, &v, &[], &[]).markdown;
        assert!(a.contains("| a-rule | — | 1 |"), "{a}");
        assert!(!a.contains("### Rules checked"), "{a}");
    }

    #[test]
    fn malformed_trace_with_short_topk_does_not_panic() {
        let trace = DecisionTrace {
            sample_steps: vec![0, 1, 2],
            topk_features: vec![vec![(0, 0.1)]], // shorter than sample_steps
            entropy_per_step: vec![1.0],
            ..Default::default()
        };
        let report =
            build_episode_report("Bad", &frames(), &["a".into()], Some(&trace), &[], &[], &[]);
        assert!(report.markdown.contains("## Key Decision Points"));
    }

    #[test]
    fn out_of_range_feature_index_is_named_not_panicked() {
        let trace = DecisionTrace {
            sample_steps: vec![0],
            topk_features: vec![vec![(99, 0.1)]],
            entropy_per_step: vec![0.5],
            ..Default::default()
        };
        let report =
            build_episode_report("Bad", &frames(), &["a".into()], Some(&trace), &[], &[], &[]);
        assert!(report.markdown.contains("f99"));
    }

    #[test]
    fn conformance_rows_are_sorted_and_deterministic() {
        let v = vec![(0, "z-rule".to_string()), (1, "a-rule".to_string())];
        let a = build_episode_report("R", &frames(), &[], None, &v, &[], &[]).markdown;
        let b = build_episode_report("R", &frames(), &[], None, &v, &[], &[]).markdown;
        assert_eq!(a, b);
        assert!(a.find("a-rule").unwrap() < a.find("z-rule").unwrap());
    }
}
