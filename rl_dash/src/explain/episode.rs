#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    TerminatedCrash,
    TruncatedStepBudget,
    Unknown,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Outcome::TerminatedCrash => "TERMINATED (crash)",
            Outcome::TruncatedStepBudget => "TRUNCATED (step budget)",
            Outcome::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeOverview {
    pub steps: usize,
    pub duration_s: f64,
    pub outcome: Outcome,
    pub phase_counts: [usize; 3],
}

pub fn episode_overview(frames: &[crate::flight::wire::Sample]) -> EpisodeOverview {
    let steps = frames.len();
    let duration_s = frames.last().map(|f| f.sim_time).unwrap_or(0.0);
    let outcome = if frames.iter().any(|f| f.flags != 0) {
        if frames.last().map(|f| f.flags & 1 != 0).unwrap_or(false) {
            Outcome::TerminatedCrash
        } else {
            Outcome::TruncatedStepBudget
        }
    } else {
        Outcome::Unknown
    };
    let mut phase_counts = [0, 0, 0];
    for f in frames {
        if f.phase < 3 {
            phase_counts[f.phase as usize] += 1;
        }
    }
    EpisodeOverview {
        steps,
        duration_s,
        outcome,
        phase_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::{Sample, PHASE_NONE};

    fn frame(step: u32, flags: u32, phase: u32, sim_time: f64) -> Sample {
        Sample {
            step,
            episode: 1,
            flags: flags as u16,
            phase,
            sim_time,
            ..Sample::test_frame(1, step)
        }
    }

    #[test]
    fn empty_frames_are_unknown_and_zeroed() {
        let o = episode_overview(&[]);
        assert_eq!(o.steps, 0);
        assert_eq!(o.duration_s, 0.0);
        assert_eq!(o.outcome, Outcome::Unknown);
        assert_eq!(o.phase_counts, [0, 0, 0]);
    }

    #[test]
    fn crash_wins_when_the_last_frame_sets_the_low_flag_bit() {
        let frames = [frame(0, 0, 0, 0.0), frame(1, 1, 1, 1.5)];
        let o = episode_overview(&frames);
        assert_eq!(o.duration_s, 1.5);
        assert_eq!(o.outcome, Outcome::TerminatedCrash);
        assert_eq!(o.outcome.label(), "TERMINATED (crash)");
    }

    #[test]
    fn non_crash_flags_mean_the_step_budget_ran_out() {
        let frames = [frame(0, 0, 0, 0.0), frame(1, 2, 1, 0.5)];
        let o = episode_overview(&frames);
        assert_eq!(o.outcome, Outcome::TruncatedStepBudget);
        assert_eq!(o.outcome.label(), "TRUNCATED (step budget)");
    }

    #[test]
    fn zero_flags_mean_unknown_and_phases_count_only_known_phases() {
        let frames = [
            frame(0, 0, 0, 0.0),
            frame(1, 0, 1, 0.1),
            frame(2, 0, 2, 0.2),
            frame(3, 0, 3, 0.3),
            frame(4, 0, PHASE_NONE, 0.4),
        ];
        let o = episode_overview(&frames);
        assert_eq!(o.outcome, Outcome::Unknown);
        assert_eq!(o.outcome.label(), "UNKNOWN");
        assert_eq!(o.phase_counts, [1, 1, 1]);
        assert_eq!(o.steps, 5);
    }
}
