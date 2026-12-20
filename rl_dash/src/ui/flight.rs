//! 3D flight-path tab: live ring follow and episode replay, drawn with GPUI.
//!
//! The worker owns the ring reader, the episode cache and every decode; this
//! module only projects the already-decoded samples using the pure camera math
//! in `flight::view`. The camera itself is UI-local state, so dragging stays
//! responsive without a round trip through the worker.

use gpui::{div, prelude::*, px, App, Div, Point, Window};

use super::{
    cmd_button, cmd_option, label_muted, paint_polygon, paint_polyline, paint_rect, paint_text,
    BAD, CARD_BORDER, TEXT_MUTED,
};
use crate::flight::view::{self, Camera};
use crate::flight::ViewState;
use crate::state::{DashboardSnapshot, FlightSample, FlightSnapshot, UiCommand};

use super::root::RootView;

/// Mission-phase names, in the order `Sample::phase` numbers them.
const PHASE_NAMES: [&str; 3] = ["OUTBOUND", "CAPTURE", "RETURN"];

/// Flight tab panel.
pub fn flight_tab(
    snap: &DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &mut RootView,
) -> Div {
    let flight = &snap.flight;
    let mut col = div().flex().flex_col().gap_3().w_full();

    if flight.runs.is_empty() {
        return col.child(
            div()
                .p_4()
                .text_color(gpui::rgb(TEXT_MUTED))
                .child("No runs with telemetry yet. Start a run with --stream on."),
        );
    }

    let mut run_row = div().flex().flex_wrap().items_center().gap_2();
    run_row = run_row.child(label_muted("run"));
    for run in flight.runs.iter().rev() {
        let selected = flight.selected_run.as_deref() == Some(run.id.as_str());
        let text = if run.active {
            format!("{}  • live", run.id)
        } else {
            run.id.clone()
        };
        run_row = run_row.child(cmd_option(
            &format!("flight_run_{}", run.id),
            text,
            selected,
            UiCommand::FlightSelectRun(Some(run.id.clone())),
            view,
        ));
    }
    col = col.child(run_row).child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap_2()
            .child(label_muted("source"))
            .child(cmd_option(
                "flight_live",
                "Live".to_string(),
                flight.live,
                UiCommand::FlightSelectSourceLive,
                view,
            ))
            .child(super::action_selectable(
                "flight_episode",
                "Episode".to_string(),
                !flight.live,
                {
                    let view = view.clone();
                    move |cx: &mut App| {
                        view.update(cx, |v, _| {
                            // The episode list is newest-first; replay the
                            // newest episode, not the oldest of the 250.
                            let pick = v.snapshot.flight.episodes.first().map(|e| e.episode);
                            v.send(UiCommand::FlightSelectEpisode(pick));
                        })
                        .ok();
                    }
                },
                view,
            ))
            .child(cmd_button(
                "flight_fit",
                "Fit".to_string(),
                UiCommand::FlightFit,
                view,
            ))
            .child(super::action_selectable(
                "flight_follow",
                "Follow".to_string(),
                root.flight_view.follow,
                {
                    let view = view.clone();
                    move |cx: &mut App| {
                        view.update(cx, |v, cx| {
                            v.flight_view.follow = !v.flight_view.follow;
                            cx.notify();
                        })
                        .ok();
                    }
                },
                view,
            ))
            .child(super::action_selectable(
                "flight_grid",
                "Grid".to_string(),
                root.flight_view.show_grid,
                {
                    let view = view.clone();
                    move |cx: &mut App| {
                        view.update(cx, |v, cx| {
                            v.flight_view.show_grid = !v.flight_view.show_grid;
                            cx.notify();
                        })
                        .ok();
                    }
                },
                view,
            ))
            .child(label_muted(
                "drag = orbit · scroll = zoom · double-click = fit",
            )),
    );

    if !flight.live && !flight.episodes.is_empty() {
        col = col.child(
            div()
                .flex()
                .flex_wrap()
                .gap_2()
                .child(label_muted("episode"))
                // Newest first: the picker shows the 60 most recent episodes.
                .children(flight.episodes.iter().take(60).map(|ep| {
                    cmd_option(
                        &format!("flight_ep_{}", ep.episode),
                        format!(
                            "#{:06}  {:>4} steps  r={:+.1}  {}",
                            ep.episode, ep.steps, ep.reward_sum, ep.reason
                        ),
                        flight.selected_episode == Some(ep.episode),
                        UiCommand::FlightSelectEpisode(Some(ep.episode)),
                        view,
                    )
                })),
        );
    }

    col = col.child(viewport(snap, view, root));
    col
}

fn viewport(
    snap: &DashboardSnapshot,
    view: &gpui::WeakEntity<RootView>,
    root: &mut RootView,
) -> super::StatefulDiv {
    let flight = &snap.flight;
    // The camera math is pure, so it is advanced here rather than in the worker:
    // follow keeps the target on the newest sample, fit frames the whole path.
    // `advance` consumes the fit flag once it has fitted, and the result is
    // written back so a user's orbit survives the next frame.
    if flight.fit_requested || root.flight_auto_fit {
        root.flight_view.auto_fit = true;
        root.flight_auto_fit = false;
    }
    root.flight_view.advance(&flight.samples, flight.latest);
    let vs = root.flight_view.clone();

    div()
        .id("flight-viewport")
        .w_full()
        .h(px(520.0))
        .min_h(px(280.0))
        .rounded_sm()
        .bg(gpui::rgb(0x08_0c_14))
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .cursor_crosshair()
        .on_mouse_move({
            let view = view.clone();
            move |event: &gpui::MouseMoveEvent, _, cx| {
                view.update(cx, |v, cx| {
                    if event.dragging() {
                        let (x, y) = (f32::from(event.position.x), f32::from(event.position.y));
                        if let Some((lx, ly)) = v.flight_last_drag {
                            v.flight_view.camera.orbit(x - lx, y - ly);
                        }
                        v.flight_last_drag = Some((x, y));
                    } else {
                        v.flight_last_drag = None;
                    }
                    cx.notify();
                })
                .ok();
            }
        })
        .on_scroll_wheel({
            let view = view.clone();
            move |event: &gpui::ScrollWheelEvent, _, cx| {
                view.update(cx, |v, cx| {
                    let delta = match event.delta {
                        gpui::ScrollDelta::Lines(p) => p.y * 40.0,
                        gpui::ScrollDelta::Pixels(p) => f32::from(p.y),
                    };
                    v.flight_view.camera.zoom((delta * 0.0015).exp());
                    cx.notify();
                })
                .ok();
            }
        })
        .on_click({
            let view = view.clone();
            move |event: &gpui::ClickEvent, _, cx| {
                if event.click_count() >= 2 {
                    view.update(cx, |v, cx| {
                        v.flight_auto_fit = true;
                        cx.notify();
                    })
                    .ok();
                }
            }
        })
        .child(gpui::canvas(|_, _, _| {}, {
            // Project before the canvas: the paint closure moves only the
            // screen-space geometry, never a 24 k-sample clone.
            let scene = project_scene(flight, &vs);
            let hud = hud_lines(flight);
            let error = flight.error.clone();
            let note = flight.note.clone();
            move |bounds: gpui::Bounds<gpui::Pixels>, _, window: &mut Window, cx: &mut App| {
                draw_scene(
                    &scene,
                    &vs,
                    &hud,
                    error.as_deref(),
                    &note,
                    bounds,
                    window,
                    cx,
                )
            }
        }))
}

/// Screen-space geometry for one frame of the flight view.
struct FlightScene {
    /// One entry per drawn segment: `(from, to, colour)`.
    trail: Vec<([f32; 2], [f32; 2], [u8; 3])>,
    /// Red dots marking the end of each episode (crash or step budget).
    episode_ends: Vec<[f32; 2]>,
    /// `(home, pickup, aircraft)` projected positions, when the run has a
    /// mission.
    markers: Option<([f32; 2], [f32; 2], [f32; 2])>,
    /// Aircraft position plus the tip of its heading glyph.
    aircraft: Option<([f32; 2], [f32; 2])>,
}

/// Project the trail, the markers and the aircraft into screen space.
fn project_scene(flight: &FlightSnapshot, vs: &ViewState) -> FlightScene {
    let mut scene = FlightScene {
        trail: Vec::new(),
        episode_ends: Vec::new(),
        markers: None,
        aircraft: None,
    };
    if flight.error.is_some() {
        return scene;
    }
    // Project into viewport-independent camera space (NDC): the scene stores
    // tangent-plane coordinates, and `draw_scene` maps them to screen with the
    // *real* canvas size at paint time. Baking in a nominal size here is what
    // used to scale/centre the trail wrong and push lines off screen.
    let projector = vs.camera.projector((1.0, 1.0));
    let (min_alt, max_alt) = altitude_range(&flight.samples);

    for path in &flight.samples {
        for pair in path.windows(2) {
            let (Some((a, _)), Some((b, _))) = (
                project_ndc(&projector, &coords(&pair[0])),
                project_ndc(&projector, &coords(&pair[1])),
            ) else {
                continue;
            };
            let rgb = view::sample_color(pair[1].altitude, pair[1].phase, min_alt, max_alt);
            scene.trail.push((a, b, rgb));
            // Mark the last frame of an episode: the crash site or the
            // step-budget cut-off. Without it a reset looks like a teleport.
            if pair[1].episode_end {
                scene.episode_ends.push(b);
            }
        }
    }

    let Some(latest) = flight.hud else {
        return scene;
    };
    if latest.has_mission {
        let home = [latest.home_east, 0.0, latest.home_north];
        let pickup = [
            latest.target_east,
            latest.target_altitude,
            latest.target_north,
        ];
        let aircraft = [latest.east, latest.altitude, latest.north];
        if let (Some((home, _)), Some((pickup, _)), Some((aircraft, _))) = (
            project_ndc(&projector, &home),
            project_ndc(&projector, &pickup),
            project_ndc(&projector, &aircraft),
        ) {
            scene.markers = Some((home, pickup, aircraft));
        }
    }
    if let Some((p, _)) = project_ndc(&projector, &[latest.east, latest.altitude, latest.north]) {
        // NED yaw: 0 points north, positive toward east.
        let (sy, cy) = (latest.yaw.sin(), latest.yaw.cos());
        let nose = [
            latest.east + sy * 80.0,
            latest.altitude,
            latest.north + cy * 80.0,
        ];
        if let Some((q, _)) = project_ndc(&projector, &nose) {
            scene.aircraft = Some((p, q));
        }
    }
    scene
}

/// Screen-space projection for a size-aware projector (the ground grid).
fn project(projector: &view::Projector, p: &[f64; 3]) -> Option<([f32; 2], f32)> {
    projector
        .project([p[0] as f32, p[1] as f32, p[2] as f32])
        .map(|((x, y), depth)| ([x, y], depth))
}

/// Viewport-independent (NDC) projection for the trail scene.
fn project_ndc(projector: &view::Projector, p: &[f64; 3]) -> Option<([f32; 2], f32)> {
    projector
        .project_ndc([p[0] as f32, p[1] as f32, p[2] as f32])
        .map(|((x, y), depth)| ([x, y], depth))
}

/// Display-space coordinates of one decoded frame.
fn coords(sample: &FlightSample) -> [f64; 3] {
    [sample.east, sample.altitude, sample.north]
}

/// Altitude range of the path samples, for the colour ramp.
fn altitude_range(paths: &[Vec<FlightSample>]) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for path in paths {
        for p in path {
            if p.altitude.is_finite() {
                min = min.min(p.altitude as f32);
                max = max.max(p.altitude as f32);
            }
        }
    }
    if min.is_finite() && max.is_finite() {
        (min, max)
    } else {
        (0.0, 1.0)
    }
}

// Everything the scene needs: the decoded geometry, the camera state, the HUD
// lines, the error/note strings and the paint context.
#[allow(clippy::too_many_arguments)]
fn draw_scene(
    scene: &FlightScene,
    vs: &ViewState,
    hud: &[String],
    error: Option<&str>,
    note: &str,
    bounds: gpui::Bounds<gpui::Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let origin = bounds.origin;
    let w = f32::from(bounds.size.width);
    let h = f32::from(bounds.size.height);
    // Map viewport-independent NDC coords onto this canvas: the focal length and
    // centre come from the *real* bounds, so the trail, markers and grid share
    // one consistent projection and nothing lands off screen.
    let focal = h * 0.5 / (vs.camera.fov_y * 0.5).tan();
    let map =
        |p: [f32; 2]| origin + Point::new(px(w * 0.5 + focal * p[0]), px(h * 0.5 - focal * p[1]));

    if let Some(error) = error {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), px(h * 0.5)),
            error.to_string(),
            12.0,
            gpui::rgb(BAD).into(),
        );
        return;
    }

    if vs.show_grid {
        draw_grid(window, &vs.camera, (w, h));
    }

    for (a, b, rgb) in &scene.trail {
        let color = gpui::rgb(u32::from_be_bytes([0, rgb[0], rgb[1], rgb[2]])).into();
        paint_polyline(window, &[map(*a), map(*b)], color, 1.6);
    }
    for end in &scene.episode_ends {
        let at = map(*end);
        paint_rect(
            window,
            gpui::Bounds {
                origin: at + Point::new(px(-2.5), px(-2.5)),
                size: gpui::size(px(5.0), px(5.0)),
            },
            gpui::rgb(0xff_5a_5a).into(),
            2.5,
        );
    }
    if let Some((home, pickup, aircraft)) = scene.markers {
        let a = map(aircraft);
        for (to, color) in [
            (home, gpui::rgb(0x46_78_5a)),
            (pickup, gpui::rgb(0x78_64_3c)),
        ] {
            paint_polyline(window, &[a, map(to)], color.into(), 1.0);
        }
        let home_at = map(home);
        paint_rect(
            window,
            gpui::Bounds {
                origin: home_at + Point::new(px(-4.0), px(-4.0)),
                size: gpui::size(px(8.0), px(8.0)),
            },
            gpui::rgb(0x5a_dc_78).into(),
            4.0,
        );
        paint_text(
            window,
            cx,
            home_at + Point::new(px(8.0), px(-10.0)),
            "HOME",
            9.0,
            gpui::rgb(0x5a_dc_78).into(),
        );
        // Pickup diamond.
        let c = map(pickup);
        let diamond = [
            c + Point::new(px(0.0), px(-6.0)),
            c + Point::new(px(6.0), px(0.0)),
            c + Point::new(px(0.0), px(6.0)),
            c + Point::new(px(-6.0), px(0.0)),
        ];
        paint_polygon(window, &diamond, gpui::rgb(0xff_be_46).into());
        paint_text(
            window,
            cx,
            c + Point::new(px(8.0), px(-10.0)),
            "PICKUP",
            9.0,
            gpui::rgb(0xff_be_46).into(),
        );
    }
    if let Some((p, nose)) = scene.aircraft {
        let pc = map(p);
        paint_polyline(window, &[pc, map(nose)], gpui::white(), 2.0);
        paint_rect(
            window,
            gpui::Bounds {
                origin: pc + Point::new(px(-3.5), px(-3.5)),
                size: gpui::size(px(7.0), px(7.0)),
            },
            gpui::white(),
            3.5,
        );
        paint_rect(
            window,
            gpui::Bounds {
                origin: pc + Point::new(px(-6.5), px(-6.5)),
                size: gpui::size(px(13.0), px(13.0)),
            },
            gpui::rgb(0xb4_dc_ff).into(),
            6.5,
        );
    }

    // HUD
    let mut y = px(10.0);
    for line in hud {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), y),
            line.clone(),
            12.0,
            gpui::rgb(0xd2_e1f0).into(),
        );
        y += px(15.0);
    }
    if !note.is_empty() {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), px(h - 14.0)),
            note.to_string(),
            10.0,
            gpui::rgb(0x96_a5_b4).into(),
        );
    }
}

fn draw_grid(window: &mut Window, camera: &Camera, rect: (f32, f32)) {
    let (w, h) = rect;
    let extent = (camera.distance * 1.2).clamp(1_000.0, 40_000.0);
    let cell = extent / 8.0;
    let cx = (camera.target[0] / cell).round() * cell;
    let cz = (camera.target[2] / cell).round() * cell;
    let projector = camera.projector((w.max(1.0), h.max(1.0)));
    for i in -8..=8 {
        let offset = i as f32 * cell;
        for (a, b) in [
            (
                [f64::from(cx + offset), 0.0, f64::from(cz - extent)],
                [f64::from(cx + offset), 0.0, f64::from(cz + extent)],
            ),
            (
                [f64::from(cx - extent), 0.0, f64::from(cz + offset)],
                [f64::from(cx + extent), 0.0, f64::from(cz + offset)],
            ),
        ] {
            if let (Some((pa, _)), Some((pb, _))) =
                (project(&projector, &a), project(&projector, &b))
            {
                paint_polyline(
                    window,
                    &[
                        Point::new(px(pa[0]), px(pa[1])),
                        Point::new(px(pb[0]), px(pb[1])),
                    ],
                    gpui::rgb(0x1e_2a_3a).into(),
                    1.0,
                );
            }
        }
    }
}

/// The HUD text block: run, source, flight state and mission phase.
fn hud_lines(flight: &FlightSnapshot) -> Vec<String> {
    let run = flight
        .selected_run
        .clone()
        .unwrap_or_else(|| "—".to_string());
    let source = if flight.live {
        "live ring".to_string()
    } else {
        flight
            .selected_episode
            .map(|e| format!("episode {e:06}"))
            .unwrap_or_else(|| "episode".into())
    };
    let mut lines = vec![format!("run: {run}"), source];
    match flight.hud {
        Some(hud) => {
            lines.push(format!("speed {:>5.0} m/s", hud.airspeed));
            lines.push(format!(
                "ALT {:>6.0} m  AGL {:>5.0} m",
                hud.altitude, hud.agl
            ));
            lines.push(format!("G {:>+5.1}", hud.g_load));
            if let Some(phase) = phase_name(hud.phase) {
                let mut line = format!("phase {phase}");
                if hud.captured {
                    line.push_str(" • captured");
                }
                lines.push(line);
            }
        }
        None => lines.push("waiting for frames…".to_string()),
    }
    lines
}

/// Name of a mission phase, or `None` when the run has no mission.
fn phase_name(phase: u32) -> Option<&'static str> {
    if phase == crate::flight::wire::PHASE_NONE {
        return None;
    }
    Some(PHASE_NAMES.get(phase as usize).copied().unwrap_or("DONE"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(phase: u32) -> crate::state::FlightSample {
        crate::state::FlightSample {
            east: 10.0,
            altitude: 900.0,
            north: -20.0,
            phase,
            ..Default::default()
        }
    }

    #[test]
    fn altitude_range_covers_every_sample() {
        let paths = vec![vec![sample(0), {
            let mut s = sample(1);
            s.altitude = 1_200.0;
            s
        }]];
        assert_eq!(altitude_range(&paths), (900.0, 1_200.0));
        assert_eq!(altitude_range(&[vec![]]), (0.0, 1.0));
    }

    #[test]
    fn mission_phases_have_names_and_a_none_sentinel() {
        assert_eq!(phase_name(0), Some("OUTBOUND"));
        assert_eq!(phase_name(1), Some("CAPTURE"));
        assert_eq!(phase_name(2), Some("RETURN"));
        assert_eq!(phase_name(3), Some("DONE"));
        assert_eq!(
            phase_name(crate::flight::wire::PHASE_NONE),
            None,
            "a run without a mission has no phase to name"
        );
    }

    /// The viewport's fit path: a fit request is honoured even though the view
    /// already auto-fitted once, and an empty scene cannot panic.
    #[test]
    fn a_fit_request_frames_the_path_once() {
        use crate::flight::tab::ViewState;

        let paths = vec![vec![sample(0), {
            let mut s = sample(0);
            s.north = 500.0;
            s
        }]];
        let mut vs = ViewState::default();
        assert!(vs.auto_fit, "a fresh view auto-fits its first scene");
        vs.advance(&paths, None);
        assert!(!vs.auto_fit, "the fit flag is consumed by the fit");
        let fitted = vs.camera.distance;

        // Re-requesting a fit re-frames instead of leaving the stale camera.
        vs.auto_fit = true;
        vs.advance(&paths, None);
        assert_eq!(
            vs.camera.distance, fitted,
            "the same path fits the same way"
        );

        // An empty scene keeps the flag pending rather than dividing by zero.
        let mut empty = ViewState::default();
        empty.advance(&[], None);
        assert!(empty.auto_fit, "no data yet — try again next frame");
    }

    /// The episode picker reads the newest episodes first.
    #[test]
    fn the_episode_picker_shows_the_newest_episodes() {
        let flight = FlightSnapshot {
            episodes: (0..250u32)
                .rev()
                .map(|i| crate::state::FlightEpisodeSnapshot {
                    episode: i,
                    steps: 1,
                    reward_sum: 0.0,
                    reason: String::new(),
                })
                .collect(),
            ..Default::default()
        };
        let shown: Vec<u32> = flight.episodes.iter().take(60).map(|e| e.episode).collect();
        assert_eq!(shown.first(), Some(&249), "the newest episode leads");
        assert_eq!(shown.last(), Some(&190), "60 newest are offered");
        assert!(
            flight.episodes.len() > shown.len(),
            "older ones stay reachable"
        );
    }
}
