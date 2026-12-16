//! 3D flight-path tab: live ring follow and episode replay, drawn with GPUI.
//!
//! The worker owns the ring reader, the episode cache and every decode; this
//! module only projects the already-decoded samples using the pure camera math
//! in `flight::view`. The camera itself is UI-local state, so dragging stays
//! responsive without a round trip through the worker.

use gpui::{div, prelude::*, px, App, Div, Point, Window};

use super::{
    cmd_button, cmd_option, label_muted, paint_polyline, paint_rect, paint_text, BAD, CARD_BORDER,
    TEXT_MUTED,
};
use crate::flight::view::{self, Camera};
use crate::flight::ViewState;
use crate::state::{DashboardSnapshot, UiCommand};

use super::root::RootView;

/// Flight tab panel.
pub fn flight_tab(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>, root: &RootView) -> Div {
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
                            let pick = v.snapshot.flight.episodes.last().map(|e| e.episode);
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
            .child(label_muted("drag = orbit · scroll = zoom · double-click = fit")),
    );

    if !flight.live && !flight.episodes.is_empty() {
        col = col.child(
            div()
                .flex()
                .flex_wrap()
                .gap_2()
                .child(label_muted("episode"))
                .children(flight.episodes.iter().rev().take(60).map(|ep| {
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

fn viewport(snap: &DashboardSnapshot, view: &gpui::WeakEntity<RootView>, root: &RootView) -> super::StatefulDiv {
    let flight = snap.flight.clone();
    // The camera math is pure, so it is advanced here rather than in the worker:
    // follow keeps the target on the newest sample, fit frames the whole path.
    let mut vs = root.flight_view.clone();
    vs.advance(&flight.samples, flight.latest);
    vs.auto_fit = false;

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
        .child(gpui::canvas(
            {
                let flight = flight.clone();
                move |bounds: gpui::Bounds<gpui::Pixels>, window: &mut Window, cx: &mut App| {
                    draw_flight(&flight, &vs, bounds, window, cx);
                }
            },
            |_, _, _window: &mut Window, _cx: &mut App| {},
        ))
}

/// Altitude range of the path samples, for the colour ramp.
fn altitude_range(paths: &[Vec<[f64; 4]>]) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for path in paths {
        for p in path {
            if p[1].is_finite() {
                min = min.min(p[1] as f32);
                max = max.max(p[1] as f32);
            }
        }
    }
    if min.is_finite() && max.is_finite() {
        (min, max)
    } else {
        (0.0, 1.0)
    }
}

/// Bounds of every path sample, in display space (east, altitude, north).
#[allow(dead_code)]
pub fn bounds_of(paths: &[Vec<[f64; 4]>]) -> Option<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for path in paths {
        for p in path {
            for axis in 0..3 {
                let v = p[axis] as f32;
                if v.is_finite() {
                    min[axis] = min[axis].min(v);
                    max[axis] = max[axis].max(v);
                    any = true;
                }
            }
        }
    }
    any.then_some((min, max))
}

fn draw_flight(
    flight: &crate::state::FlightSnapshot,
    vs: &ViewState,
    bounds: gpui::Bounds<gpui::Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let origin = bounds.origin;
    let w = f32::from(bounds.size.width);
    let h = f32::from(bounds.size.height);

    if let Some(error) = &flight.error {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), px(h * 0.5)),
            error.clone(),
            12.0,
            gpui::rgb(BAD).into(),
        );
        return;
    }

    let projector = vs.camera.projector((w, h));
    if vs.show_grid {
        draw_grid(window, &projector, &vs.camera, (w, h));
    }

    // Colour the trail by mission phase, falling back to the altitude ramp
    // the egui view used when the run has no mission.
    let (min_alt, max_alt) = altitude_range(&flight.samples);
    for path in &flight.samples {
        for pair in path.windows(2) {
            let (Some((a, _)), Some((b, _))) = (
                projector.project([pair[0][0] as f32, pair[0][1] as f32, pair[0][2] as f32]),
                projector.project([pair[1][0] as f32, pair[1][1] as f32, pair[1][2] as f32]),
            ) else {
                continue;
            };
            let rgb = view::sample_color(pair[1][1], pair[1][3] as u32, min_alt, max_alt);
            let pa = origin + Point::new(px(a.0), px(a.1));
            let pb = origin + Point::new(px(b.0), px(b.1));
            let color = gpui::rgb(u32::from_be_bytes([0, rgb[0], rgb[1], rgb[2]])).into();
            paint_polyline(window, &[pa, pb], color, 1.6);
        }
    }

    if let Some(latest) = flight.latest {
        if let Some((point, _)) = projector.project([
            latest[0] as f32,
            latest[1] as f32,
            latest[2] as f32,
        ]) {
            let p = Point::new(px(point.0), px(point.1));
            paint_rect(
                window,
                gpui::Bounds {
                    origin: origin + Point::new(p.x - px(3.5), p.y - px(3.5)),
                    size: gpui::size(px(7.0), px(7.0)),
                },
                gpui::white().into(),
                3.5,
            );
        }
    }

    // HUD
    let mut y = px(10.0);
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
    for line in [format!("run: {run}"), source] {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), y),
            line,
            12.0,
            gpui::rgb(0xd2_e1_f0).into(),
        );
        y += px(15.0);
    }
    if let Some(latest) = flight.latest {
        for line in [
            "speed (see telemetry)".to_string(),
            format!("ALT {:>6.0} m", latest[1]),
            format!("E {:>6.0}  N {:>6.0}", latest[0], latest[2]),
        ] {
            paint_text(
                window,
                cx,
                origin + Point::new(px(12.0), y),
                line,
                12.0,
                gpui::rgb(0xd2_e1_f0).into(),
            );
            y += px(15.0);
        }
    } else {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), y),
            "waiting for frames…",
            12.0,
            gpui::rgb(TEXT_MUTED).into(),
        );
    }
    if !flight.note.is_empty() {
        paint_text(
            window,
            cx,
            origin + Point::new(px(12.0), px(h - 14.0)),
            flight.note.clone(),
            10.0,
            gpui::rgb(0x96_a5_b4).into(),
        );
    }
}

fn draw_grid(
    window: &mut Window,
    projector: &view::Projector,
    camera: &Camera,
    rect: (f32, f32),
) {
    let (w, h) = rect;
    let extent = (camera.distance * 1.2).clamp(1_000.0, 40_000.0);
    let cell = extent / 8.0;
    let cx = (camera.target[0] / cell).round() * cell;
    let cz = (camera.target[2] / cell).round() * cell;
    for i in -8..=8 {
        let offset = i as f32 * cell;
        for (a, b) in [
            ([cx + offset, 0.0, cz - extent], [cx + offset, 0.0, cz + extent]),
            ([cx - extent, 0.0, cz + offset], [cx + extent, 0.0, cz + offset]),
        ] {
            if let (Some((pa, _)), Some((pb, _))) = (projector.project(a), projector.project(b)) {
                let pa = Point::new(px(pa.0), px(pa.1));
                let pb = Point::new(px(pb.0), px(pb.1));
                paint_polyline(window, &[pa, pb], gpui::rgb(0x1e_2a_3a).into(), 1.0);
            }
        }
    }
    let _ = (w, h);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_in_front_projects_inside_the_viewport() {
        let camera = Camera::default();
        let projector = camera.projector((1_000.0, 800.0));
        let ((x, y), depth) = projector.project([0.0, 1_000.0, 0.0]).unwrap();
        assert!(depth > 0.0);
        assert!((0.0..=1_000.0).contains(&x), "{x}");
        assert!((0.0..=800.0).contains(&y), "{y}");
    }

    #[test]
    fn a_point_behind_the_eye_does_not_project() {
        let camera = Camera::default();
        let projector = camera.projector((1_000.0, 800.0));
        let eye = camera.eye();
        assert!(projector.project([eye[0] * 1.5, eye[1], eye[2] * 1.5]).is_none());
        assert!(projector.project(eye).is_none());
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
    fn altitude_range_covers_every_sample() {
        let paths = vec![vec![[-50.0, 900.0, 0.0, 0.0], [150.0, 1_200.0, 10.0, 0.0]]];
        assert_eq!(altitude_range(&paths), (900.0, 1_200.0));
        assert_eq!(altitude_range(&[vec![]]), (0.0, 1.0));
    }

    #[test]
    fn bounds_cover_every_sample() {
        let paths = vec![vec![[-50.0, 900.0, 0.0, 0.0], [150.0, 1_200.0, 10.0, 0.0]]];
        let (min, max) = bounds_of(&paths).expect("bounds");
        assert_eq!(min, [-50.0, 900.0, 0.0]);
        assert_eq!(max, [150.0, 1_200.0, 10.0]);
        assert!(bounds_of(&[vec![]]).is_none());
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