//! High-level convenience wrapper for the flight dynamics engine.

use crate::aero::ControlInputs;
use crate::config::{load_config, AircraftConfig};
use crate::integrator::step_with_props;
use crate::props::PropPrimitive;
use crate::state::AircraftState;
use crate::terrain::Terrain;
use crate::water::WaterGrid;

/// A high-level convenience wrapper bundling the aircraft configuration
/// with its current dynamic state and providing the primary integration
/// API used by the Godot GDExtension front-end.
pub struct Simulator {
    pub config: AircraftConfig,
    pub state: AircraftState,
    /// Body-frame specific force (m/s²) from the last integration step.
    ///
    /// This is the non-gravitational (aerodynamic + thrust) force divided by
    /// mass, i.e. what a body-mounted accelerometer reads. Negating its `z`
    /// component and dividing by `g0` gives the signed normal load factor
    /// (body +Z points down, so level flight reads `-g`).
    pub last_specific_force_body: nalgebra::Vector3<f64>,
}

impl Simulator {
    /// Load the aircraft configuration from `config_path` and initialize
    /// a fresh trimmed level flight state (at 1000 m, 60 m/s).
    pub fn new(config_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let config = load_config(config_path)?;
        let mut state = AircraftState::default();
        state.trim_level_flight(&config, 1000.0, 60.0);
        Ok(Self {
            config,
            state,
            last_specific_force_body: nalgebra::Vector3::new(0.0, 0.0, -crate::aero::G),
        })
    }

    /// Reset the sim back to steady, level flight at 1000 m altitude and
    /// 60 m/s forward speed with exact aerodynamic equilibrium.
    pub fn reset(&mut self) -> (f64, f64) {
        self.last_specific_force_body = nalgebra::Vector3::new(0.0, 0.0, -crate::aero::G);
        self.state.trim_level_flight(&self.config, 1000.0, 60.0)
    }

    /// Trims the simulation to straight and level flight at specified altitude and speed.
    pub fn trim_level_flight(&mut self, altitude: f64, speed: f64) -> (f64, f64) {
        self.last_specific_force_body = nalgebra::Vector3::new(0.0, 0.0, -crate::aero::G);
        self.state.trim_level_flight(&self.config, altitude, speed)
    }

    /// Advance the simulation one time step of length `dt` seconds with
    /// full 6-DOF manual controls (elevator, aileron, rudder, throttle)
    /// plus trailing-edge flap deflection and normalized wing sweep, and an
    /// optional wind vector in the Earth NED frame (m/s). Pass `None` for
    /// still air. `wing_sweep` is 0 = unswept, 1 = fully swept.
    #[allow(clippy::too_many_arguments)]
    pub fn step_6dof(
        &mut self,
        elevator: f64,
        aileron: f64,
        rudder: f64,
        throttle: f64,
        flaps: f64,
        wing_sweep: f64,
        wind_earth: Option<&nalgebra::Vector3<f64>>,
        dt: f64,
        terrain: Option<&Terrain>,
        water: Option<&WaterGrid>,
    ) -> [f64; 12] {
        self.step_6dof_with_props(
            elevator,
            aileron,
            rudder,
            throttle,
            flaps,
            wing_sweep,
            wind_earth,
            dt,
            terrain,
            water,
            &[],
        )
    }

    /// Advance one 6-DOF step with a list of static prop primitives (placed
    /// buildings / airport props, v0.5.0 §6). Prop contacts are resolved as a
    /// soft impulse after the ground/water clamp (which is re-applied as the
    /// net). An empty `props` slice reduces exactly to [`step_6dof`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_6dof_with_props(
        &mut self,
        elevator: f64,
        aileron: f64,
        rudder: f64,
        throttle: f64,
        flaps: f64,
        wing_sweep: f64,
        wind_earth: Option<&nalgebra::Vector3<f64>>,
        dt: f64,
        terrain: Option<&Terrain>,
        water: Option<&WaterGrid>,
        props: &[PropPrimitive],
    ) -> [f64; 12] {
        let controls = ControlInputs {
            elevator,
            aileron,
            rudder,
            throttle,
            flap: flaps,
            wing_sweep,
        };
        self.last_specific_force_body = step_with_props(
            &mut self.state,
            &self.config,
            controls,
            wind_earth,
            dt,
            terrain,
            water,
            props,
        );
        self.state.to_observation_array()
    }
}
