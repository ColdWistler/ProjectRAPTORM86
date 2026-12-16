//! Perspective 3D camera + projection for a flight path.
//!
//! UI-free: the camera and its projection are pure math (`[f32; 3]` in, screen
//! fractions out), so the GPUI view in `ui/flight.rs` draws it and the tests
//! assert the geometry without a renderer.

use crate::flight::wire::Sample;

/// Camera around an orbit target, in display space.
///
/// Display axes: `x` = east, `y` = altitude, `z` = north. Samples store NED,
/// so the view converts once per point (`[east, altitude, north]`) and never
/// thinks about NED sign conventions again.
#[derive(Debug, Clone)]
pub struct Camera {
    /// Azimuth around the vertical axis (rad).
    pub yaw: f32,
    /// Elevation above the horizon (rad), clamped away from the poles.
    pub pitch: f32,
    /// Metres from the eye to the orbit target.
    pub distance: f32,
    pub target: [f32; 3],
    /// Vertical field of view (rad).
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.7,
            pitch: 0.5,
            distance: 1_500.0,
            target: [0.0, 1_000.0, 0.0],
            fov_y: 60f32.to_radians(),
        }
    }
}

impl Camera {
    /// Place the camera so `min..max` fills the view.
    pub fn fit(&mut self, min: [f32; 3], max: [f32; 3]) {
        self.target = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let dx = (max[0] - min[0]) as f64;
        let dy = (max[1] - min[1]) as f64;
        let dz = (max[2] - min[2]) as f64;
        let radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt() as f32;
        // A single point (or a vertical line) has no extent; keep a sane
        // stand-off instead of dividing by zero.
        self.distance = (radius / (self.fov_y * 0.5).tan() * 1.35).clamp(80.0, 2_000_000.0);
    }

    /// Orbit: `dx`/`dy` are pixel deltas of a drag.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.5, 1.5);
    }

    /// Zoom by a multiplicative factor (wheel).
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(20.0, 2_000_000.0);
    }

    /// The eye position for this camera.
    pub fn eye(&self) -> [f32; 3] {
        let cp = self.pitch.cos();
        [
            self.target[0] + self.distance * cp * self.yaw.sin(),
            self.target[1] + self.distance * self.pitch.sin(),
            self.target[2] + self.distance * cp * self.yaw.cos(),
        ]
    }

    /// View basis (forward, right, up).
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let eye = self.eye();
        let forward = normalize(sub(self.target, eye));
        let world_up = [0.0, 1.0, 0.0];
        let right = normalize(cross(forward, world_up));
        let up = cross(right, forward);
        (forward, right, up)
    }
}

/// A projector for one viewport `(width, height)` in pixels.
#[derive(Debug, Clone, Copy)]
pub struct Projector {
    pub size: (f32, f32),
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub focal: f32,
}

impl Camera {
    /// Build a projector for a viewport of `size` pixels.
    pub fn projector(&self, size: (f32, f32)) -> Projector {
        let (forward, right, up) = self.basis();
        Projector {
            size,
            eye: self.eye(),
            forward,
            right,
            up,
            focal: size.1 * 0.5 / (self.fov_y * 0.5).tan(),
        }
    }
}

impl Projector {
    /// Project a display-space point into the viewport.
    ///
    /// Returns `None` for points at or behind the eye, which a caller must skip
    /// rather than draw mirrored through the screen centre.
    pub fn project(&self, point: [f32; 3]) -> Option<((f32, f32), f32)> {
        let v = sub(point, self.eye);
        let depth = dot(v, self.forward);
        if depth <= 1.0 {
            return None;
        }
        let x = dot(v, self.right) / depth * self.focal;
        let y = dot(v, self.up) / depth * self.focal;
        Some((
            (self.size.0 * 0.5 + x, self.size.1 * 0.5 - y),
            depth,
        ))
    }
}

/// Display-space coordinates of a sample: `[east, altitude, north]`.
#[allow(dead_code)]
pub fn display_point(sample: &Sample) -> [f32; 3] {
    [
        sample.east as f32,
        sample.altitude as f32,
        sample.north as f32,
    ]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let len = dot(a, a).sqrt();
    if len < 1e-6 {
        [0.0, 0.0, 0.0]
    } else {
        [a[0] / len, a[1] / len, a[2] / len]
    }
}

/// Bounds of every path sample plus the latest one.
#[allow(dead_code)]
pub fn bounds(paths: &[&[Sample]], latest: Option<&Sample>) -> Option<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for sample in paths.iter().flat_map(|p| p.iter()).chain(latest) {
        let p = display_point(sample);
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
        any = true;
    }
    any.then_some((min, max))
}

/// Altitude range of a set of paths, for the colour ramp.
#[allow(dead_code)]
pub fn altitude_range(paths: &[&[Sample]]) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for sample in paths.iter().flat_map(|p| p.iter()) {
        let altitude = sample.altitude as f32;
        min = min.min(altitude);
        max = max.max(altitude);
    }
    if min.is_finite() && max.is_finite() {
        (min, max)
    } else {
        (0.0, 1.0)
    }
}

/// Path colour for a sample: mission phase wins, else an altitude ramp.
///
/// Generic over the fields it needs (rather than a whole `Sample`) so the GPUI
/// view — which receives decoded values, not records — can use it too.
/// Returned as `[r, g, b]` so the renderer stays backend-agnostic.
pub fn sample_color(altitude: f64, phase: u32, min_alt: f32, max_alt: f32) -> [u8; 3] {
    if phase != crate::flight::wire::PHASE_NONE {
        return match phase {
            0 => [80, 190, 255],
            1 => [255, 190, 70],
            2 => [110, 230, 130],
            _ => [240, 240, 240],
        };
    }
    let span = (max_alt - min_alt).max(1.0);
    let t = ((altitude as f32 - min_alt) / span).clamp(0.0, 1.0);
    [
        lerp_channel(40, 255, t),
        lerp_channel(160, 145, t),
        lerp_channel(200, 60, t),
    ]
}

fn lerp_channel(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size() -> (f32, f32) {
        (1_000.0, 800.0)
    }

    fn front_camera() -> Camera {
        Camera {
            yaw: 0.0,
            pitch: 0.0,
            distance: 1_000.0,
            target: [0.0, 0.0, 0.0],
            fov_y: 60f32.to_radians(),
        }
    }

    #[test]
    fn a_point_in_front_projects_inside_the_viewport() {
        let camera = front_camera();
        let projector = camera.projector(size());
        let ((x, y), depth) = projector.project([100.0, 100.0, 0.0]).unwrap();
        assert!(x >= 0.0 && x <= 1_000.0, "{x}");
        assert!(y >= 0.0 && y <= 800.0, "{y}");
        assert!(depth > 0.0);
        let ((cx, cy), _) = projector.project([0.0, 0.0, 0.0]).unwrap();
        assert!((cx - 500.0).abs() < 0.5, "{cx}");
        assert!((cy - 400.0).abs() < 0.5, "{cy}");
    }

    #[test]
    fn a_point_behind_the_eye_does_not_project() {
        let camera = front_camera();
        let projector = camera.projector(size());
        assert!(projector.project([0.0, 0.0, 2_000.0]).is_none());
        assert!(projector.project([0.0, 0.0, 1_000.0]).is_none());
    }

    #[test]
    fn fit_centres_the_bounds_and_stands_off() {
        let mut camera = Camera::default();
        camera.fit([-100.0, 1_000.0, -200.0], [100.0, 1_100.0, 200.0]);
        assert_eq!(camera.target, [0.0, 1_050.0, 0.0]);
        assert!(camera.distance.is_finite() && camera.distance > 100.0);
    }

    #[test]
    fn fit_of_a_single_point_stays_finite() {
        let mut camera = Camera::default();
        camera.fit([5.0, 1_000.0, 5.0], [5.0, 1_000.0, 5.0]);
        assert_eq!(camera.target, [5.0, 1_000.0, 5.0]);
        assert!(camera.distance.is_finite() && camera.distance >= 80.0);
    }

    #[test]
    fn bounds_cover_every_path_and_the_latest_sample() {
        let mut a = Sample::test_frame(0, 0);
        a.east = -50.0;
        a.altitude = 900.0;
        let mut b = Sample::test_frame(0, 1);
        b.east = 150.0;
        b.altitude = 1_200.0;
        let mut latest = Sample::test_frame(0, 2);
        latest.north = 300.0;
        let (min, max) = bounds(&[&[a, b][..]], Some(&latest)).unwrap();
        assert_eq!(min, [-50.0, 900.0, 0.0]);
        assert_eq!(max, [150.0, 1_200.0, 300.0]);
    }

    #[test]
    fn mission_phase_changes_the_path_colour() {
        let mut sample = Sample::test_frame(0, 0);
        sample.phase = 2;
        assert_eq!(
            sample_color(sample.altitude, sample.phase, 0.0, 1_000.0),
            [110, 230, 130]
        );
    }

    #[test]
    fn altitude_ramp_clamps_outside_the_range() {
        assert_eq!(sample_color(5_000.0, u32::MAX, 0.0, 1_000.0), [255, 145, 60]);
        assert_eq!(sample_color(-500.0, u32::MAX, 0.0, 1_000.0), [40, 160, 200]);
    }

    #[test]
    fn orbit_and_zoom_stay_in_range() {
        let mut camera = Camera::default();
        camera.orbit(300.0, 300.0);
        assert!(camera.pitch <= 1.5 && camera.pitch >= -1.5);
        camera.zoom(1e6);
        assert!(camera.distance <= 2_000_000.0);
        camera.zoom(1e-9);
        assert!(camera.distance >= 20.0);
    }
}