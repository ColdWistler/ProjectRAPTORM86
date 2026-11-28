use super::{CurriculumPhase, WeatherConfig, WeatherPreset, WeatherSeverity};


/// Curriculum-learning schedule: climb clear → light turbulence → rain →
/// storm, switching phase automatically every `steps_per_phase` environment
/// steps. `config(seed)` gives the [`WeatherConfig`] for the current phase.
#[derive(Debug, Clone)]
pub struct WeatherCurriculum {
    /// Environment steps per phase.
    pub steps_per_phase: usize,
    /// Total steps consumed by the curriculum so far.
    pub step_count: usize,
    /// Active phase.
    pub current: CurriculumPhase,
    /// True once the final (storm) phase has been entered-and-completed.
    pub done: bool,
}

impl WeatherCurriculum {
    pub fn new(steps_per_phase: usize) -> Self {
        Self {
            steps_per_phase: steps_per_phase.max(1),
            step_count: 0,
            current: CurriculumPhase::Phase1Clear,
            done: false,
        }
    }

    /// Increment the step counter; auto-advance the phase when the per-phase
    /// budget is exhausted. Returns `Some(phase)` when the phase changed.
    pub fn step(&mut self) -> Option<CurriculumPhase> {
        self.step_count += 1;
        self.advance_auto()
    }

    /// Advance `n` steps at once (e.g. at the end of an episode).
    pub fn advance(&mut self, n: usize) -> Option<CurriculumPhase> {
        self.step_count = self.step_count.saturating_add(n);
        self.advance_auto()
    }

    fn advance_auto(&mut self) -> Option<CurriculumPhase> {
        if self.done {
            return None;
        }
        let phase_idx = (self.step_count / self.steps_per_phase) as i32;
        if phase_idx <= self.current.index() {
            return None;
        }
        let next = CurriculumPhase::from_index(phase_idx);
        self.current = next;
        if next == CurriculumPhase::Phase4Storm {
            self.done = true;
        }
        Some(next)
    }

    /// Explicitly move to the next phase (used for manual curricula or the
    /// Godot bridge `next_phase()`). Returns the new phase.
    pub fn next_phase(&mut self) -> CurriculumPhase {
        let idx = (self.current.index() + 1).min(CurriculumPhase::Phase4Storm.index());
        self.current = CurriculumPhase::from_index(idx);
        if self.current == CurriculumPhase::Phase4Storm {
            self.done = true;
        }
        self.current
    }

    pub fn phase(&self) -> CurriculumPhase {
        self.current
    }

    pub fn is_complete(&self) -> bool {
        self.done && self.current == CurriculumPhase::Phase4Storm
    }

    /// Progress through the curriculum as a fraction `[0, 1]`.
    pub fn progress(&self) -> f64 {
        let total = 4.0 * self.steps_per_phase as f64;
        (self.step_count as f64 / total.max(1.0)).clamp(0.0, 1.0)
    }

    /// A fresh [`WeatherConfig`] for the currently active phase (seeded for
    /// reproducibility of each phase's episodes).
    pub fn config(&self, seed: u64) -> WeatherConfig {
        WeatherConfig::from_preset(self.current.preset(), seed)
    }
}

