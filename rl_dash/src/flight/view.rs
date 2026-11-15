//! Perspective 3D view for a flight path, drawn with egui's painter.
//!
//! No GPU pipeline: every point is projected on the CPU and issued as a line
//! segment. That is fast enough for the few thousand points a live ring holds
//! and keeps the dashboard dependency-free.

use crate::flight::wire::{Sample, PHASE_NONE};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};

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

    /// Project a display-space point into `rect`.
    ///
    /// Returns `None` for points at or behind the eye, which a caller must
    /// skip rather than draw mirrored through the screen centre.
    fn projector(&self, rect: Rect) -> Projector {
        let cp = self.pitch.cos();
        let eye = [
            self.target[0] + self.distance * cp * self.yaw.sin(),
            self.target[1] + self.distance * self.pitch.sin(),
            self.target[2] + self.distance * cp * self.yaw.cos(),
        ];
        let forward = normalize(sub(self.target, eye));
        let world_up = [0.0, 1.0, 0.0];
        let right = normalize(cross(forward, world_up));
        let up = cross(right, forward);
        Projector {
            rect,
            eye,
            forward,
            right,
            up,
            focal: rect.height() * 0.5 / (self.fov_y * 0.5).tan(),
        }
    }
}

struct Projector {
    rect: Rect,
    eye: [f32; 3],
    forward: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    focal: f32,
}

impl Projector {
    fn project(&self, point: [f32; 3]) -> Option<(Pos2, f32)> {
        let v = sub(point, self.eye);
        let depth = dot(v, self.forward);
        if depth <= 1.0 {
            return None;
        }
        let x = dot(v, self.right) / depth * self.focal;
        let y = dot(v, self.up) / depth * self.focal;
        Some((self.rect.center() + Vec2::new(x, -y), depth))
    }
}

/// Text and status for the HUD.
pub struct FlightMeta {
    pub run: String,
    pub source: String,
    /// Short status line (frames skipped, "waiting", a schema error, …).
    pub note: String,
    /// A layout/read error. Drawn prominently and suppresses the scene.
    pub error: Option<String>,
}

/// Viewport state that survives between frames.
pub struct ViewState {
    pub camera: Camera,
    /// Fit the next non-empty data set, then stop (so user orbit sticks).
    pub auto_fit: bool,
    /// Keep the orbit target on the newest sample.
    pub follow: bool,
    pub show_grid: bool,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            auto_fit: true,
            follow: true,
            show_grid: true,
        }
    }
}

impl ViewState {
    /// Draw the flight path and HUD into the remaining space.
    pub fn draw(
        &mut self,
        ui: &mut egui::Ui,
        paths: &[&[Sample]],
        latest: Option<&Sample>,
        meta: &FlightMeta,
    ) {
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, egui::CornerRadius::ZERO, Color32::from_rgb(8, 12, 20));

        if let Some(error) = &meta.error {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                error,
                FontId::monospace(14.0),
                Color32::from_rgb(255, 120, 120),
            );
            return;
        }

        self.handle_input(ui, &response);
        if self.follow {
            if let Some(sample) = latest {
                self.camera.target = display_point(sample);
            }
        }
        if self.auto_fit {
            if let Some((min, max)) = bounds(paths, latest) {
                self.camera.fit(min, max);
                self.auto_fit = false;
            }
        }

        let projector = self.camera.projector(rect);
        if self.show_grid {
            draw_grid(&painter, &projector, &self.camera);
        }

        let (min_alt, max_alt) = altitude_range(paths);
        for path in paths {
            draw_segment(&painter, &projector, path, min_alt, max_alt);
        }
        if let Some(sample) = latest {
            draw_markers(&painter, &projector, sample);
            draw_aircraft(&painter, &projector, sample);
        }

        draw_hud(&painter, rect, latest, meta);
    }

    fn handle_input(&mut self, ui: &egui::Ui, response: &egui::Response) {
        if response.dragged() {
            let delta = response.drag_delta();
            self.camera.yaw -= delta.x * 0.008;
            self.camera.pitch = (self.camera.pitch + delta.y * 0.008).clamp(-1.5, 1.5);
            self.auto_fit = false;
        }
        if response.double_clicked() {
            self.auto_fit = true;
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.camera.distance =
                    (self.camera.distance * (-scroll * 0.0015).exp()).clamp(20.0, 2_000_000.0);
            }
        }
    }
}

fn display_point(sample: &Sample) -> [f32; 3] {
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

fn bounds(paths: &[&[Sample]], latest: Option<&Sample>) -> Option<([f32; 3], [f32; 3])> {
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

fn altitude_range(paths: &[&[Sample]]) -> (f32, f32) {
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

fn draw_segment(
    painter: &egui::Painter,
    projector: &Projector,
    path: &[Sample],
    min_alt: f32,
    max_alt: f32,
) {
    for pair in path.windows(2) {
        let (Some((a, _)), Some((b, _))) = (
            projector.project(display_point(&pair[0])),
            projector.project(display_point(&pair[1])),
        ) else {
            continue;
        };
        let color = sample_color(&pair[1], min_alt, max_alt);
        painter.line_segment([a, b], Stroke::new(1.6, color));
        // Mark the last frame of an episode: the crash site or the step-budget
        // cut-off. Without it a reset looks like a teleport.
        if pair[1].is_episode_end() {
            painter.circle_filled(b, 3.0, Color32::from_rgb(255, 90, 90));
        }
    }
}

fn sample_color(sample: &Sample, min_alt: f32, max_alt: f32) -> Color32 {
    if sample.phase != PHASE_NONE {
        return match sample.phase {
            0 => Color32::from_rgb(80, 190, 255),
            1 => Color32::from_rgb(255, 190, 70),
            2 => Color32::from_rgb(110, 230, 130),
            _ => Color32::from_rgb(240, 240, 240),
        };
    }
    let span = (max_alt - min_alt).max(1.0);
    let t = ((sample.altitude as f32 - min_alt) / span).clamp(0.0, 1.0);
    lerp_color(
        Color32::from_rgb(40, 160, 200),
        Color32::from_rgb(255, 145, 60),
        t,
    )
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let mix = |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * t) as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

fn draw_grid(painter: &egui::Painter, projector: &Projector, camera: &Camera) {
    let extent = (camera.distance * 1.2).clamp(1_000.0, 40_000.0);
    let cell = extent / 8.0;
    let cx = (camera.target[0] / cell).round() * cell;
    let cz = (camera.target[2] / cell).round() * cell;
    let stroke = Stroke::new(1.0, Color32::from_rgb(30, 42, 58));
    for i in -8..=8 {
        let offset = i as f32 * cell;
        for (a, b) in [
            (
                [cx + offset, 0.0, cz - extent],
                [cx + offset, 0.0, cz + extent],
            ),
            (
                [cx - extent, 0.0, cz + offset],
                [cx + extent, 0.0, cz + offset],
            ),
        ] {
            if let (Some((pa, _)), Some((pb, _))) = (projector.project(a), projector.project(b)) {
                painter.line_segment([pa, pb], stroke);
            }
        }
    }
}

fn draw_markers(painter: &egui::Painter, projector: &Projector, sample: &Sample) {
    if !sample.has_mission() {
        return;
    }
    let aircraft = display_point(sample);
    let home = [sample.home_east as f32, 0.0, sample.home_north as f32];
    let target = [
        sample.target_east as f32,
        sample.target_altitude as f32,
        sample.target_north as f32,
    ];

    if let (Some((from, _)), Some((to, _))) = (projector.project(aircraft), projector.project(home))
    {
        painter.line_segment([from, to], Stroke::new(1.0, Color32::from_rgb(70, 120, 90)));
    }
    if let (Some((from, _)), Some((to, _))) =
        (projector.project(aircraft), projector.project(target))
    {
        painter.line_segment(
            [from, to],
            Stroke::new(1.0, Color32::from_rgb(120, 100, 60)),
        );
    }

    if let Some((p, _)) = projector.project(home) {
        painter.circle_stroke(p, 5.0, Stroke::new(1.5, Color32::from_rgb(90, 220, 120)));
        painter.text(
            p + Vec2::new(8.0, -4.0),
            Align2::LEFT_BOTTOM,
            "HOME",
            FontId::monospace(9.0),
            Color32::from_rgb(90, 220, 120),
        );
    }
    if let Some((p, _)) = projector.project(target) {
        let diamond = vec![
            p + Vec2::new(0.0, -6.0),
            p + Vec2::new(6.0, 0.0),
            p + Vec2::new(0.0, 6.0),
            p + Vec2::new(-6.0, 0.0),
        ];
        painter.add(egui::Shape::convex_polygon(
            diamond,
            Color32::from_rgb(255, 190, 70),
            Stroke::new(1.0, Color32::from_rgb(255, 220, 140)),
        ));
        painter.text(
            p + Vec2::new(8.0, -4.0),
            Align2::LEFT_BOTTOM,
            "PICKUP",
            FontId::monospace(9.0),
            Color32::from_rgb(255, 190, 70),
        );
    }
}

fn draw_aircraft(painter: &egui::Painter, projector: &Projector, sample: &Sample) {
    let Some((p, _)) = projector.project(display_point(sample)) else {
        return;
    };
    // NED yaw: 0 points north, positive toward east.
    let heading = [sample.yaw.sin() as f32, 0.0, sample.yaw.cos() as f32];
    let nose = [
        display_point(sample)[0] + heading[0] * 80.0,
        display_point(sample)[1],
        display_point(sample)[2] + heading[2] * 80.0,
    ];
    if let Some((q, _)) = projector.project(nose) {
        painter.line_segment([p, q], Stroke::new(2.0, Color32::WHITE));
    }
    painter.circle_filled(p, 3.5, Color32::WHITE);
    painter.circle_stroke(p, 7.0, Stroke::new(1.0, Color32::from_rgb(180, 220, 255)));
}

fn draw_hud(painter: &egui::Painter, rect: Rect, latest: Option<&Sample>, meta: &FlightMeta) {
    let mut text = format!("{}\n{}", meta.run, meta.source);
    if let Some(sample) = latest {
        text.push_str(&format!(
            "\nspeed {:>5.0} m/s\nALT {:>6.0} m  AGL {:>5.0} m\nG {:>+5.1}",
            sample.airspeed, sample.altitude, sample.agl, sample.g_load
        ));
        if sample.phase != PHASE_NONE {
            let phase = match sample.phase {
                0 => "OUTBOUND",
                1 => "CAPTURE",
                2 => "RETURN",
                _ => "DONE",
            };
            text.push_str(&format!("\nphase {phase}"));
            if sample.captured() {
                text.push_str(" • captured");
            }
        }
    } else {
        text.push_str("\nwaiting for frames…");
    }
    painter.text(
        rect.left_top() + Vec2::new(12.0, 10.0),
        Align2::LEFT_TOP,
        text,
        FontId::monospace(12.0),
        Color32::from_rgb(210, 225, 240),
    );
    if !meta.note.is_empty() {
        painter.text(
            rect.left_bottom() + Vec2::new(12.0, -10.0),
            Align2::LEFT_BOTTOM,
            &meta.note,
            FontId::monospace(10.0),
            Color32::from_rgb(150, 165, 180),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::wire::Sample;

    fn rect() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1_000.0, 800.0))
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
    fn a_point_in_front_projects_inside_the_rect() {
        let camera = front_camera();
        let projector = camera.projector(rect());
        let (p, depth) = projector.project([100.0, 100.0, 0.0]).unwrap();
        assert!(rect().contains(p), "{p:?} is outside {:?}", rect());
        assert!(depth > 0.0);
        let (centre, _) = projector.project([0.0, 0.0, 0.0]).unwrap();
        assert!((centre - rect().center()).length() < 0.5);
    }

    #[test]
    fn a_point_behind_the_eye_does_not_project() {
        let camera = front_camera();
        let projector = camera.projector(rect());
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
        let color = sample_color(&sample, 0.0, 1_000.0);
        assert_eq!(color, Color32::from_rgb(110, 230, 130));
    }
}
