//! Simulated UAV avionics layer for reinforcement learning.
//!
//! This module provides a hardware-in-the-loop avionics stack that sits
//! between the RL agent and the 6-DOF physics engine. It simulates the
//! actual components found on a fixed-wing UAV — IMU, GPS, barometer,
//! magnetometer, airspeed sensor, servos, ESC, battery, and a PID flight
//! controller — so the agent learns to operate within real-world hardware
//! constraints.
//!
//! # Architecture
//! ```text
//! RL Agent
//!   │  commands: roll/pitch/yaw-rate/throttle
//!   ▼
//! ┌───────────────────────────────────┐
//! │  AvionicsSystem                   │
//! │  ┌──────────┐  ┌───────────────┐  │
//! │  │ Sensors  │  │ Flight        │  │
//! │  │ IMU/GPS/ │  │ Controller    │  │
//! │  │ Baro/Mag/│◄─│ PID loops     │  │
//! │  │ Airspeed │  │ Mixer         │  │
//! │  └──────────┘  └───────────────┘  │
//! │       │                ▲          │
//! │  observations      servo cmds    │
//! │       ▼                │          │
//! │  ┌──────────┐   ┌───────────┐    │
//! │  │ Battery  │   │ Actuators │    │
//! │  └──────────┘   └───────────┘    │
//! └───────────────────────────────────┘
//!   │  elevator/aileron/rudder/throttle
//!   ▼
//! flight_core 6-DOF Physics (unchanged)
//! ```
//!
//! # Design Principles
//! - **Trait-based**: every component implements `AvionicsComponent` (+ `Sensor` / `Actuator` / `Controller`)
//! - **Data bus**: components communicate only through `AvionicsBus`, never directly
//! - **Feature-gated**: each component compiles behind its own Cargo feature flag
//! - **Self-contained**: each component has its own file, config, and unit tests
//!
//! # Standards & Traceability
//! - Sensor degradation pipeline (lag → noise → drift → bias → gain → quantize)
//!   follows JSBSim's `FGSensor` model.
//! - IMU noise characteristics based on typical MEMS IMUs (ICM-42688-P / MPU-6000).
//! - PID controller architecture follows ArduPilot's `APM_Control` structure.
//! - Battery model is a simple internal-resistance Thevenin equivalent.

pub mod bus;
pub mod sensor_model;
pub mod system;
pub mod traits;

pub use bus::{AvionicsBus, FaultFlag, FaultFlags, FcMode};
pub use system::AvionicsSystem;
pub use traits::{Actuator, AvionicsComponent, Controller, Sensor};

#[cfg(feature = "imu")]
pub mod imu;

#[cfg(feature = "servo")]
pub mod actuator;

#[cfg(feature = "flight_controller")]
pub mod flight_controller;

#[cfg(feature = "gps")]
pub mod gps;

#[cfg(feature = "baro")]
pub mod baro;

#[cfg(feature = "magnetometer")]
pub mod magnetometer;

#[cfg(feature = "airspeed")]
pub mod airspeed;

#[cfg(feature = "esc")]
pub mod esc;

#[cfg(feature = "battery")]
pub mod battery;

#[cfg(feature = "imu")]
pub use imu::{ImuConfig, ImuSensor};

#[cfg(feature = "servo")]
pub use actuator::{ActuatorSuite, ServoActuator, ServoConfig};

#[cfg(feature = "flight_controller")]
pub use flight_controller::{FlightController, FlightControllerConfig, PidConfig};

#[cfg(feature = "gps")]
pub use gps::{GpsConfig, GpsSensor};

#[cfg(feature = "baro")]
pub use baro::{BaroConfig, BaroSensor};

#[cfg(feature = "magnetometer")]
pub use magnetometer::{MagConfig, MagnetometerSensor};

#[cfg(feature = "airspeed")]
pub use airspeed::{AirspeedConfig, AirspeedSensor};

#[cfg(feature = "esc")]
pub use esc::{Esc, EscConfig};

#[cfg(feature = "battery")]
pub use battery::{Battery, BatteryConfig};

/// Build the standard fixed-wing hardware stack with default characteristics:
/// IMU, GPS, barometer, magnetometer and airspeed sensors; attitude PID flight
/// controller; elevator/aileron/rudder servo suite; ESC and battery.
///
/// The returned system is **not** initialised; callers should invoke
/// [`AvionicsSystem::init`] before stepping it. Shared by the RL environment
/// and the Godot bridge so both fly the exact same hardware model.
#[cfg(feature = "full-avionics")]
pub fn standard_stack(dt: f64) -> AvionicsSystem {
    let mut sys = AvionicsSystem::new(dt);
    sys.add_sensor(Box::new(imu::ImuSensor::new(imu::ImuConfig::default())));
    sys.add_sensor(Box::new(gps::GpsSensor::new(gps::GpsConfig::default())));
    sys.add_sensor(Box::new(baro::BaroSensor::new(baro::BaroConfig::default())));
    sys.add_sensor(Box::new(magnetometer::MagnetometerSensor::new(
        magnetometer::MagConfig::default(),
    )));
    sys.add_sensor(Box::new(airspeed::AirspeedSensor::new(
        airspeed::AirspeedConfig::default(),
    )));
    sys.add_controller(Box::new(flight_controller::FlightController::new(
        flight_controller::FlightControllerConfig::default(),
    )));
    sys.add_component(Box::new(actuator::ActuatorSuite::new(
        actuator::ServoConfig::default(),
        actuator::ServoConfig::default(),
        actuator::ServoConfig::default(),
    )));
    sys.add_component(Box::new(esc::Esc::new(esc::EscConfig::default())));
    sys.add_component(Box::new(battery::Battery::new(
        battery::BatteryConfig::default(),
    )));
    sys
}
