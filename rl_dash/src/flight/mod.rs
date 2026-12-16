//! Optional 3D flight-path visualisation for the live frame stream.
//!
//! The trainer writes fixed-stride `Frame` records to `frames.bin` and each
//! finished episode to `episodes/ep_NNNNNN.f32` (see `rl_agent::stream`).
//! This module decodes those files at the published layout; the rendering
//! lives in the GPUI view (`ui/flight.rs`).

pub mod obs;
pub mod reader;
pub mod tab;
pub mod view;
pub mod wire;

pub use tab::{FlightSource, FlightTab, ViewState};
