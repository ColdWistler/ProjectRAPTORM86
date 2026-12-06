//! Conformance guidelines parser and frame evaluator.
//!
//! Guidelines are authored in TOML as a list of rules. Each rule has an id,
//! severity, description, and conditions that evaluate against stream::Frame fields.
//! The evaluator checks every frame against all rules and reports violations.

use crate::stream::Frame;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Complete guidelines file.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Guidelines {
    #[serde(rename = "rule")]
    pub rules: Vec<Rule>,
}

/// A single conformance rule.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct Rule {
    pub id: String,
    pub severity: Severity,
    pub description: String,
    /// All conditions must hold (AND).
    #[serde(default)]
    pub all: Vec<Condition>,
    /// At least one condition must hold (OR). Empty = no extra constraint.
    #[serde(default)]
    pub any: Vec<Condition>,
}

/// Rule severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

/// A single condition comparing a frame metric against a value.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Condition {
    pub metric: String,
    pub op: CmpOp,
    pub value: f64,
}

/// Comparison operator for conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    Less,
    Greater,
    AbsLess,
    AbsGreater,
}

/// Whitelisted metrics that can be used in conditions, mapping to Frame fields.
const METRIC_WHITELIST: &[&str] = &[
    "sim_time",
    "north",
    "east",
    "altitude",
    "agl",
    "airspeed",
    "alpha",
    "beta",
    "roll",
    "pitch",
    "yaw",
    "p",
    "q",
    "r",
    "throttle",
    "elevator_deg",
    "aileron_deg",
    "rudder_deg",
    "g_load",
    "phase",
    "reward",
    "baro_altitude",
    "airspeed_indicated",
];

/// Parse and validate a guidelines TOML file.
pub fn load_guidelines(path: &Path) -> Result<Guidelines, Box<dyn std::error::Error>> {
    let content =
        std::fs::read_to_string(path).map_err(|e| format!("guidelines {}: {e}", path.display()))?;
    let guidelines: Guidelines = toml::from_str(&content)?;

    // Validate each rule
    for rule in &guidelines.rules {
        // Rule must have at least one condition
        if rule.all.is_empty() && rule.any.is_empty() {
            return Err(format!(
                "rule '{}' must have at least one condition in 'all' or 'any'",
                rule.id
            )
            .into());
        }

        // Validate all metrics against whitelist
        for cond in rule.all.iter().chain(rule.any.iter()) {
            if !METRIC_WHITELIST.contains(&cond.metric.as_str()) {
                return Err(
                    format!("rule '{}' uses unknown metric '{}'", rule.id, cond.metric).into(),
                );
            }
        }
    }

    Ok(guidelines)
}

impl Guidelines {
    /// Evaluate all rules against a frame, returning the violated rules.
    pub fn evaluate(&self, frame: &Frame) -> Vec<&Rule> {
        self.rules
            .iter()
            .filter(|rule| self.rule_violates(rule, frame))
            .collect()
    }

    fn rule_violates(&self, rule: &Rule, frame: &Frame) -> bool {
        // All conditions in 'all' must hold
        let all_hold = rule.all.iter().all(|cond| self.eval_condition(cond, frame));
        if !all_hold {
            return false;
        }

        // At least one condition in 'any' must hold (if 'any' is non-empty)
        if !rule.any.is_empty() {
            rule.any.iter().any(|cond| self.eval_condition(cond, frame))
        } else {
            true
        }
    }

    fn eval_condition(&self, cond: &Condition, frame: &Frame) -> bool {
        let metric_val = match cond.metric.as_str() {
            "sim_time" => frame.sim_time as f64,
            "north" => frame.north as f64,
            "east" => frame.east as f64,
            "altitude" => frame.altitude as f64,
            "agl" => frame.agl as f64,
            "airspeed" => frame.airspeed as f64,
            "alpha" => frame.alpha as f64,
            "beta" => frame.beta as f64,
            "roll" => frame.roll as f64,
            "pitch" => frame.pitch as f64,
            "yaw" => frame.yaw as f64,
            "p" => frame.p as f64,
            "q" => frame.q as f64,
            "r" => frame.r as f64,
            "throttle" => frame.throttle as f64,
            "elevator_deg" => frame.elevator_deg as f64,
            "aileron_deg" => frame.aileron_deg as f64,
            "rudder_deg" => frame.rudder_deg as f64,
            "g_load" => frame.g_load as f64,
            "phase" => frame.phase as f64,
            "reward" => frame.reward as f64,
            "baro_altitude" => frame.baro_altitude as f64,
            "airspeed_indicated" => frame.airspeed_indicated as f64,
            _ => return false, // Should never happen due to validation at load time
        };

        match cond.op {
            CmpOp::Less => metric_val < cond.value,
            CmpOp::Greater => metric_val > cond.value,
            CmpOp::AbsLess => metric_val.abs() < cond.value,
            CmpOp::AbsGreater => metric_val.abs() > cond.value,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::Frame;

    fn temp_guidelines(content: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        use std::time::SystemTime;
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gl_{}_{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("g.toml");
        std::fs::write(&p, content).unwrap();
        (dir, p)
    }

    #[test]
    fn parses_valid_rule_file() {
        let (dir, p) = temp_guidelines(
            r#"
[[rule]]
id = "bank-near-terrain"
severity = "critical"
description = "No steep bank below 100 m AGL"
all = [
  { metric = "agl", op = "less", value = 100.0 },
  { metric = "roll", op = "abs_greater", value = 0.5236 },
]
"#,
        );
        let g = load_guidelines(&p).unwrap();
        assert_eq!(g.rules.len(), 1);
        assert_eq!(g.rules[0].all.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_metric_fails_at_load() {
        let (dir, p) = temp_guidelines(
            r#"
[[rule]]
id = "bad-rule"
severity = "warning"
description = "Uses unknown metric"
all = [
  { metric = "mach_number", op = "less", value = 1.0 },
]
"#,
        );
        let err = load_guidelines(&p).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bad-rule"), "error names the rule: {msg}");
        assert!(msg.contains("mach_number"), "error names the metric: {msg}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evaluate_flags_violations_with_abs_ops() {
        let (dir, p) = temp_guidelines(
            r#"
[[rule]]
id = "bank-near-terrain"
severity = "critical"
description = "No steep bank below 100 m AGL"
all = [
  { metric = "agl", op = "less", value = 100.0 },
  { metric = "roll", op = "abs_greater", value = 0.5236 },
]
"#,
        );
        let g = load_guidelines(&p).unwrap();

        // Frame A: agl 50, roll 0.7  -> violated (both conditions true)
        let frame_a = Frame {
            agl: 50.0,
            roll: 0.7,
            ..Default::default()
        };
        let violations = g.evaluate(&frame_a);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].id, "bank-near-terrain");

        // Frame B: agl 500, roll 0.7 -> not violated (agl condition false)
        let frame_b = Frame {
            agl: 500.0,
            roll: 0.7,
            ..Default::default()
        };
        let violations = g.evaluate(&frame_b);
        assert_eq!(violations.len(), 0);

        // Frame C: agl 50, roll 0.2 -> not violated (roll condition false)
        let frame_c = Frame {
            agl: 50.0,
            roll: 0.2,
            ..Default::default()
        };
        let violations = g.evaluate(&frame_c);
        assert_eq!(violations.len(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn any_conditions_or_semantics() {
        let (dir, p) = temp_guidelines(
            r#"
[[rule]]
id = "attitude-excursion"
severity = "warning"
description = "Roll or pitch exceeds 0.5 rad"
any = [
  { metric = "roll", op = "abs_greater", value = 0.5 },
  { metric = "pitch", op = "abs_greater", value = 0.5 },
]
"#,
        );
        let g = load_guidelines(&p).unwrap();

        // Frame with only pitch > 0.5
        let frame = Frame {
            pitch: 0.7,
            ..Default::default()
        };
        let violations = g.evaluate(&frame);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].id, "attitude-excursion");

        // Frame with neither exceeding
        let frame = Frame {
            roll: 0.1,
            pitch: 0.1,
            ..Default::default()
        };
        let violations = g.evaluate(&frame);
        assert_eq!(violations.len(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rule_with_no_conditions_fails() {
        let (dir, p) = temp_guidelines(
            r#"
[[rule]]
id = "empty-rule"
severity = "info"
description = "No conditions"
all = []
"#,
        );
        let err = load_guidelines(&p).unwrap_err();
        assert!(err.to_string().contains("empty-rule"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_guidelines_error_names_the_path() {
        let missing = std::path::Path::new("/definitely/not/here/rules.toml");
        let err = load_guidelines(missing).unwrap_err().to_string();
        assert!(
            err.contains("/definitely/not/here/rules.toml"),
            "got: {err}"
        );
    }
}
