#![allow(unused_imports)]
use std::path::Path;

/// Optional live-observation hooks for a training run.
///
/// A single struct rather than four separate parameters, because they all
/// describe the same concern — "let something outside the training loop watch
/// and influence the run" — and a caller enabling any of them almost always
/// wants all of them.
///
/// Everything here is optional and defaults to off, so existing callers
/// (`main`, tests) keep their current behaviour without edits. The guarantee
/// the trainer makes is narrow and deliberate:
///
/// - [`TrainObserver::on_step`] is called inside the rollout's innermost loop.
///   It must be non-blocking; the default implementation does nothing.
/// - [`TrainObserver::on_iteration`] is called once per iteration, at a clean
///   boundary after the update, where state is consistent.
pub struct TrainObserver {
    /// Where per-step flight frames are published.
    pub frames: crate::stream::FrameSink,
    /// Post-normalization observations for the v3 sidecar.
    pub obs: crate::stream::ObsSink,
    /// GUI→trainer command channel, polled once per iteration.
    pub control: crate::stream::ControlChannel,
    /// Writer thread handle. `None` when streaming is off or not yet bound.
    ///
    /// Field order matters for the drop sequence: `stream` is declared last so
    /// it is dropped *first*, and its `Drop` sets the stop flag and joins the
    /// writer. The sink's channel then disconnects and the writer drains. Both
    /// orders work, but this one means the writer is already gone by the time
    /// the sink drops, so no frame can be lost in the gap.
    pub stream: Option<crate::stream::FrameStream>,
    /// Feature flags retained until [`Self::bind`] supplies the run directory.
    ///
    /// The run directory is only known once the trainer has created it, so
    /// observation is configured in two steps: parse the flags (`pending`),
    /// then attach the real paths (`bind`). This avoids predicting the run id —
    /// which embeds a millisecond timestamp — and guessing wrong.
    wants_frames: bool,
    wants_control: bool,
}

impl TrainObserver {
    /// No streaming, no control. Equivalent to [`Default`].
    pub fn disabled() -> Self {
        Self {
            frames: crate::stream::FrameSink::disabled(),
            obs: crate::stream::ObsSink::disabled(),
            control: crate::stream::ControlChannel::disabled(),
            stream: None,
            wants_frames: false,
            wants_control: false,
        }
    }

    /// An observer with feature flags set but no run directory yet.
    pub fn pending(stream_frames: bool, accept_control: bool) -> Self {
        Self {
            wants_frames: stream_frames,
            wants_control: accept_control,
            ..Self::disabled()
        }
    }

    /// Attach the run directory, starting the writer thread if frames are on.
    ///
    /// Called by the trainer immediately after telemetry opens the run, since
    /// that is the first moment the directory exists. Binding twice is a no-op,
    /// so an already-live observer is safe to pass in.
    pub fn bind(&mut self, run_dir: &std::path::Path, obs_dim: usize) -> std::io::Result<()> {
        if self.frames.is_enabled() || run_dir.as_os_str().is_empty() {
            return Ok(());
        }
        if self.wants_frames {
            // Degrade to no streaming rather than failing the run: observation
            // must never be the reason training cannot start.
            if let Some((sink, obs_sink, stream)) =
                crate::stream::FrameStream::start_with_dim(run_dir, obs_dim)
            {
                self.frames = sink;
                self.obs = obs_sink;
                self.stream = Some(stream);
            }
        }
        if self.wants_control {
            self.control = crate::stream::ControlChannel::new(run_dir);
        }
        Ok(())
    }
}

impl Default for TrainObserver {
    fn default() -> Self {
        Self::disabled()
    }
}
