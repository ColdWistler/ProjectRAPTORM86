//! Episode decision-audit narrative generator.

use crate::explain::ontology_view;
use crate::explain::provenance::{Provenance, SourceKind};
use crate::flight::wire::Sample;

/// Report generated for an episode.
pub struct EpisodeReport {
    pub markdown: String,
}

/// Every input one episode report needs. Borrowed so the export path can
/// build it once from the live tab state without cloning the episode.
pub struct ReportContext<'a> {
    pub run_dir: &'a std::path::Path,
    pub title: &'a str,
    pub frames: &'a [Sample],
    pub feature_names: &'a [String],
    pub trace: Option<&'a crate::model::DecisionTrace>,
    pub violations: &'a [(u32, String)],
    pub catalog: &'a [crate::model::RuleMeta],
    pub attributions: &'a [(u32, Vec<f32>)],
    pub action_dim: Option<usize>,
    pub ontology: Option<&'a rl_agent::ontology::BoundOntology>,
    pub provenance: &'a Provenance,
}

/// Build a decision-audit report for an episode.
pub fn build_episode_report(ctx: &ReportContext<'_>) -> EpisodeReport {
    let title = ctx.title;
    let frames = ctx.frames;
    let feature_names = ctx.feature_names;
    let trace = ctx.trace;
    let violations = ctx.violations;
    let catalog = ctx.catalog;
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

    // Provenance says where the numbers came from and how complete each
    // attribution source is. It carries no wall-clock timestamp.
    md.push_str(&ctx.provenance.to_markdown());

    // Concept Summary: the complete per-action-dimension IG rolled up over
    // the whole episode. Never substitute the partial trace top-k here.
    md.push_str("## Concept Summary\n\n");
    if let (Some(bound), Some(dim), false) =
        (ctx.ontology, ctx.action_dim, ctx.attributions.is_empty())
    {
        let steps: Vec<std::collections::BTreeMap<String, f32>> = ctx
            .attributions
            .iter()
            .map(|(_, values)| {
                values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        (
                            feature_names
                                .get(i)
                                .cloned()
                                .unwrap_or_else(|| format!("f{i}")),
                            *v,
                        )
                    })
                    .collect()
            })
            .collect();
        let tree = bound.attribute_series(&steps);
        let action = crate::explain::action_label(dim);
        let ig_steps = ctx
            .provenance
            .sources
            .iter()
            .find(|s| s.source == SourceKind::IntegratedGradients)
            .and_then(|s| s.ig_steps)
            .unwrap_or(0);
        md.push_str(&format!(
            "integrated gradients, {ig_steps} steps, episode-mean baseline — {action} command, complete\n\n"
        ));
        let mut children: Vec<&rl_agent::ontology::NodeValue> = tree.root.children.iter().collect();
        children.sort_by(|a, b| {
            b.magnitude
                .total_cmp(&a.magnitude)
                .then_with(|| a.id.cmp(&b.id))
        });
        for child in children.iter().take(5) {
            md.push_str(&format!(
                "- {}: net {:+.3}, magnitude {:.3} ({})\n",
                child.label,
                child.net,
                child.magnitude,
                child.coverage.label()
            ));
        }
        if !tree.unmapped.is_empty() {
            let names: Vec<&str> = tree.unmapped.iter().map(|(n, _)| n.as_str()).collect();
            md.push_str(&format!(
                "- unmapped channels (not in ontology): {}\n",
                names.join(", ")
            ));
        }
        md.push('\n');
    } else if ctx.attributions.is_empty() {
        md.push_str(
            "*No integrated-gradient attributions were computed for this episode; compute the heatmap first.*\n\n",
        );
    } else {
        md.push_str(
            "*Integrated-gradient attributions are present, but no ontology is bound to this run; bind an ontology to roll them up.*\n\n",
        );
    }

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
            md.push_str("*Source: top-k trace, taken action (all dims) — partial.*\n\n");
            md.push_str(
                "| Rollout step | Episode step | Phase | Top Drivers | Concept | Rationale |\n",
            );
            md.push_str(
                "|--------------|--------------|-------|-------------|---------|-----------|\n",
            );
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
                        let path = ctx
                            .ontology
                            .map(|b| ontology_view::driver_path(b, feature_names, *idx))
                            .unwrap_or(name);
                        format!("drove the action based on {path}")
                    })
                    .unwrap_or_else(|| "unknown".to_string());
                let concept = topk
                    .first()
                    .map(|(idx, _)| {
                        ctx.ontology
                            .map(|b| ontology_view::driver_path(b, feature_names, *idx))
                            .unwrap_or_else(|| {
                                feature_names
                                    .get(*idx)
                                    .cloned()
                                    .unwrap_or_else(|| format!("f{idx}"))
                            })
                    })
                    .unwrap_or_else(|| "—".to_string());
                md.push_str(&format!(
                    "| {step} | {episode_step} | {phase_name} | {} | {concept} | {rationale} |\n",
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

    // Decision Appendix: the five steps with the largest complete IG
    // magnitude, rolled up the same tree the rest of the app uses.
    md.push_str("## Decision Appendix\n\n");
    let appendix = ctx
        .ontology
        .filter(|_| !ctx.attributions.is_empty())
        .map(|bound| {
            let mut rows: Vec<(u32, f32, rl_agent::ontology::AttributionTree)> = ctx
                .attributions
                .iter()
                .map(|(step, values)| {
                    let map: std::collections::BTreeMap<String, f32> = values
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            (
                                feature_names
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| format!("f{i}")),
                                *v,
                            )
                        })
                        .collect();
                    let tree = bound.attribute(&map);
                    (*step, tree.root.magnitude, tree)
                })
                .collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows
        });
    match appendix {
        Some(rows) => {
            for (step, _, tree) in rows.iter().take(5) {
                md.push_str(&format!("### Step {step}\n\n"));
                render_node(&mut md, &tree.root, 0);
                md.push('\n');
            }
        }
        None if ctx.attributions.is_empty() => md.push_str(
            "*No integrated-gradient attributions were computed for this episode; compute the heatmap first.*\n\n",
        ),
        None => md.push_str(
            "*Integrated-gradient attributions are present, but no ontology is bound to this run; bind an ontology to roll them up.*\n\n",
        ),
    }

    md.push_str("## Limitations\n\n");
    md.push_str(
        "- Attribution shows what the policy's output is sensitive to; it is not proof of causation.\n",
    );
    md.push_str(
        "- Top-k telemetry traces are partial and cover the taken action across all dimensions.\n",
    );
    md.push_str("- This report supports an assurance review; it does not certify the policy.\n\n");

    EpisodeReport { markdown: md }
}

/// Render one concept node as a nested markdown bullet, then its channels and
/// children. Declaration order is preserved; the root itself is not listed.
fn render_node(md: &mut String, node: &rl_agent::ontology::NodeValue, depth: usize) {
    let indent = "  ".repeat(depth);
    if depth > 0 {
        md.push_str(&format!(
            "{indent}- {}: net {:+.3}, magnitude {:.3} ({})\n",
            node.label,
            node.net,
            node.magnitude,
            node.coverage.label()
        ));
    }
    for ch in &node.channels {
        // Channels are formatted to one extra level so they read as leaves.
        md.push_str(&format!("{indent}  - {} ({:+.3})\n", ch.name, ch.value));
    }
    for child in &node.children {
        render_node(md, child, depth + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explain::provenance::Provenance;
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
        let frames = frames();
        let names = vec!["a".to_string(), "b".to_string()];
        let violations = vec![(3u32, "a-rule".to_string())];
        let catalog = vec![crate::model::RuleMeta {
            id: "a-rule".into(),
            severity: "critical".into(),
            description: "Never do the forbidden thing".into(),
        }];
        let provenance = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "Run",
            frames: &frames,
            feature_names: &names,
            trace: Some(&trace),
            violations: &violations,
            catalog: &catalog,
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &provenance,
        };
        let report = build_episode_report(&ctx);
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
        assert!(
            md.contains("top-k trace, taken action (all dims) — partial"),
            "{md}"
        );
    }

    #[test]
    fn a_report_with_no_catalog_still_lists_its_violations() {
        let frames = frames();
        let v = vec![(3, "a-rule".to_string())];
        let p = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "R",
            frames: &frames,
            feature_names: &[],
            trace: None,
            violations: &v,
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &p,
        };
        let a = build_episode_report(&ctx).markdown;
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
        let frames = frames();
        let names = vec!["a".to_string()];
        let p = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "Bad",
            frames: &frames,
            feature_names: &names,
            trace: Some(&trace),
            violations: &[],
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &p,
        };
        let report = build_episode_report(&ctx);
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
        let frames = frames();
        let names = vec!["a".to_string()];
        let p = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "Bad",
            frames: &frames,
            feature_names: &names,
            trace: Some(&trace),
            violations: &[],
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &p,
        };
        let report = build_episode_report(&ctx);
        assert!(report.markdown.contains("f99"));
    }

    #[test]
    fn conformance_rows_are_sorted_and_deterministic() {
        let frames = frames();
        let v = vec![(0, "z-rule".to_string()), (1, "a-rule".to_string())];
        let p = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "R",
            frames: &frames,
            feature_names: &[],
            trace: None,
            violations: &v,
            catalog: &[],
            attributions: &[],
            action_dim: None,
            ontology: None,
            provenance: &p,
        };
        let a = build_episode_report(&ctx).markdown;
        let b = build_episode_report(&ctx).markdown;
        assert_eq!(a, b);
        assert!(a.find("a-rule").unwrap() < a.find("z-rule").unwrap());
    }

    fn test_provenance() -> Provenance {
        Provenance {
            run_id: "run-1".into(),
            git_commit: Some("abc123".into()),
            checkpoint_dir: "checkpoints".into(),
            checkpoint_digest: Some("0123456789abcdef".into()),
            ontology_version: "uav.ontology.v1".into(),
            ontology_digest: "fedcba9876543210".into(),
            episode: 3,
            action_dim: Some(1),
            sources: vec![
                crate::explain::provenance::SourceProvenance {
                    source: crate::explain::provenance::SourceKind::Trace,
                    method: "grad_input".into(),
                    ig_steps: None,
                    baseline: crate::explain::provenance::BaselineKind::Absent,
                    coverage: rl_agent::ontology::Coverage::Partial {
                        present: 5,
                        total: 19,
                    },
                    scope: "taken action (all dims), top-k".into(),
                },
                crate::explain::provenance::SourceProvenance {
                    source: crate::explain::provenance::SourceKind::IntegratedGradients,
                    method: "integrated_gradients".into(),
                    ig_steps: Some(20),
                    baseline: crate::explain::provenance::BaselineKind::EpisodeMean,
                    coverage: rl_agent::ontology::Coverage::Complete,
                    scope: "Pitch command, full".into(),
                },
            ],
        }
    }

    fn context<'a>(
        frames: &'a [Sample],
        names: &'a [String],
        bound: &'a rl_agent::ontology::BoundOntology,
        attributions: &'a [(u32, Vec<f32>)],
        provenance: &'a Provenance,
    ) -> ReportContext<'a> {
        ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "Episode 3",
            frames,
            feature_names: names,
            trace: None,
            violations: &[],
            catalog: &[],
            attributions,
            action_dim: Some(1),
            ontology: Some(bound),
            provenance,
        }
    }

    #[test]
    fn report_includes_provenance_concept_summary_and_limitations() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let mut v = vec![0.0f32; 19];
        v[0] = 0.5; // gyro_p
        v[1] = -0.2; // gyro_q
        let attrs = vec![(10u32, v)];
        let p = test_provenance();
        let md = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
        assert!(md.contains("## Provenance"), "{md}");
        assert!(md.contains("## Concept Summary"), "{md}");
        assert!(md.contains("Vehicle state"), "{md}");
        assert!(md.contains("## Decision Appendix"), "{md}");
        assert!(md.contains("## Limitations"), "{md}");
        assert!(
            md.contains("not proof of causation") || md.contains("not causation"),
            "{md}"
        );
    }

    #[test]
    fn report_without_attributions_says_unavailable_instead_of_blank() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let p = test_provenance();
        let md = build_episode_report(&context(&frames(), &names, &bound, &[], &p)).markdown;
        assert!(md.contains("No integrated-gradient attributions"), "{md}");
    }

    #[test]
    fn identical_inputs_produce_byte_identical_reports() {
        let names = rl_agent::contracts::feature_names_for(19);
        let bound = rl_agent::ontology::Ontology::embedded()
            .unwrap()
            .bind(&names)
            .unwrap();
        let attrs = vec![(10u32, vec![0.1f32; 19])];
        let p = test_provenance();
        let a = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
        let b = build_episode_report(&context(&frames(), &names, &bound, &attrs, &p)).markdown;
        assert_eq!(a, b);
    }

    #[test]
    fn attributions_without_an_ontology_are_reported_honestly() {
        let names = rl_agent::contracts::feature_names_for(19);
        let p = test_provenance();
        let ctx = ReportContext {
            run_dir: std::path::Path::new("unused"),
            title: "Episode 3",
            frames: &[],
            feature_names: &names,
            trace: None,
            violations: &[],
            catalog: &[],
            attributions: &[(10u32, vec![0.1f32; 19])],
            action_dim: Some(1),
            ontology: None,
            provenance: &p,
        };
        let md = build_episode_report(&ctx).markdown;
        assert!(md.contains("no ontology is bound"), "{md}");
        assert!(!md.contains("No integrated-gradient attributions"), "{md}");
    }
}
