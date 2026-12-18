//! GPUI render layer for the dashboard.
//!
//! Everything here is *dumb drawing*: the panels read a [`DashboardSnapshot`]
//! and send [`UiCommand`]s. No file IO, JSON parsing, sysinfo refresh or flight
//! decode ever happens on this side of the worker boundary. Custom-drawn
//! widgets (charts, bars, heatmaps) use GPUI's canvas element and the low-level
//! paint API (`paint_quad`, `paint_path`, `paint_glyph`).

pub mod cards;
pub mod charts;
pub mod explain;
pub mod flight;
pub mod root;
pub mod system;

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    div, prelude::*, px, App, Div, Hsla, PathBuilder, Pixels, Point, SharedString, Stateful, Window,
};

/// A div with an element id, which is what interactivity and scrolling need.
pub type StatefulDiv = Stateful<Div>;

pub use root::RootView;

use crate::state::UiCommand;

// ── palette ────────────────────────────────────────────────────────────

// Grouped to dodge clippy's mistyped-literal-suffix lint: a trailing `_16`
// reads like a forgotten `i16` suffix.
pub const WINDOW_BG: u32 = 0x09_0f16;
pub const PANEL_BG: u32 = 0x0e_15_20;
pub const CARD_BG: u32 = 0x18_1f_2c;
pub const CARD_BORDER: u32 = 0x37_48_60;
pub const TEXT: u32 = 0xd7_e2_eb;
pub const TEXT_MUTED: u32 = 0x9a_ab_c0;
pub const ACCENT: u32 = 0x4d_a6_f2;
pub const GOOD: u32 = 0x73_d9_86;
pub const WARN: u32 = 0xf2_cc_4d;
pub const BAD: u32 = 0xf2_73_66;
pub const INTERACTIVE: u32 = 0x2d_5a_8c;
pub const INTERACTIVE_HOVER: u32 = 0x32_64_96;
pub const SELECTED: u32 = 0x2c_6e_b4;
pub const EVAL_MARKER: u32 = 0xf2_cc_4d;
pub const CKPT_MARKER: u32 = 0xd7_8c_f2;

/// Series colours, cycling exactly like the old egui `PALETTE`.
pub const PALETTE: [u32; 10] = [
    0x4d_a6_f2, 0xf2_73_66, 0x73_d9_86, 0xf2_cc_4d, 0xd7_8c_f2, 0x4d_d9_d9, 0xf2_9a_33, 0x8c_d9_73,
    0xf2_73_b4, 0x9a_a6_f2,
];

pub fn palette_color(i: usize) -> Hsla {
    gpui::rgb(PALETTE[i % PALETTE.len()]).into()
}

/// The boxed closure a [`Callback`] hands to the listener it wraps.
pub type CallbackFn = Box<dyn FnMut(&mut App)>;

/// A `FnOnce`/`FnMut` callback that can cross a `'static` listener boundary.
#[derive(Clone)]
pub struct Callback(Rc<RefCell<Option<CallbackFn>>>);

impl Callback {
    pub fn new(f: impl FnMut(&mut App) + 'static) -> Self {
        Self(Rc::new(RefCell::new(Some(Box::new(f) as CallbackFn))))
    }

    pub fn run(&self, cx: &mut App) {
        // End the borrow before invoking: a re-entrant `run` would otherwise
        // panic on the guard this `if let` used to hold for its whole body.
        let taken = self.0.borrow_mut().take();
        if let Some(mut f) = taken {
            f(cx);
        }
    }
}

/// Notify the enclosing view after an interaction so the change paints at once.
pub fn poke(view: &gpui::WeakEntity<RootView>, cx: &mut App) {
    view.update(cx, |_, cx| cx.notify()).ok();
}

// ── buttons ────────────────────────────────────────────────────────────

/// A button that sends a `UiCommand` to the worker.
pub fn cmd_button(
    key: &str,
    label: impl Into<SharedString>,
    cmd: UiCommand,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(move |cx: &mut App| {
        cb_view.update(cx, |v, _| v.send(cmd.clone())).ok();
    });
    button_widget(key, label, cb, &view)
}

/// A button running a custom action with app access.
pub fn action_button(
    key: &str,
    label: impl Into<SharedString>,
    action: impl FnMut(&mut App) + 'static,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    button_widget(key, label, Callback::new(action), view)
}

fn button_widget(
    key: &str,
    label: impl Into<SharedString>,
    cb: Callback,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    div()
        .id(SharedString::from(format!("btn:{key}")))
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(gpui::rgb(INTERACTIVE))
        .text_color(gpui::white())
        .text_sm()
        .cursor_pointer()
        .hover(|s| s.bg(gpui::rgb(INTERACTIVE_HOVER)))
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(label.into())
}

/// A toggle row that sends a `UiCommand`.
pub fn cmd_toggle(
    key: &str,
    label: impl Into<SharedString>,
    on: bool,
    cmd: UiCommand,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(move |cx: &mut App| {
        cb_view.update(cx, |v, _| v.send(cmd.clone())).ok();
    });
    toggle_widget(key, label, on, cb, &view)
}

fn toggle_widget(
    key: &str,
    label: impl Into<SharedString>,
    on: bool,
    cb: Callback,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let marker = if on { "✓" } else { "·" };
    div()
        .id(SharedString::from(format!("tgl:{key}")))
        .flex()
        .items_center()
        .gap_1()
        .px_2()
        .py_1()
        .rounded_sm()
        .cursor_pointer()
        .text_sm()
        .when(on, |s| s.bg(gpui::rgb(SELECTED)).text_color(gpui::white()))
        .when(!on, |s| s.text_color(gpui::rgb(TEXT_MUTED)))
        .hover(|s| s.bg(gpui::rgb(INTERACTIVE)))
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(
            div()
                .w(px(10.0))
                .text_color(gpui::rgb(TEXT_MUTED))
                .child(marker),
        )
        .child(label.into())
}

/// A selectable option inside a pop-over list.
pub fn cmd_option(
    key: &str,
    label: impl Into<SharedString>,
    selected: bool,
    cmd: UiCommand,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(move |cx: &mut App| {
        cb_view.update(cx, |v, _| v.send(cmd.clone())).ok();
    });
    option_widget(key, label, selected, cb, &view)
}

/// A selectable row that also closes the enclosing pop-over.
pub fn cmd_option_close(
    key: &str,
    label: impl Into<SharedString>,
    selected: bool,
    cmd: UiCommand,
    close: &'static str,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(move |cx: &mut App| {
        cb_view
            .update(cx, |v, cx| {
                v.send(cmd.clone());
                match close {
                    "metric" => v.metric_menu = false,
                    "sort" => v.sort_menu = false,
                    _ => {}
                }
                cx.notify();
            })
            .ok();
    });
    option_widget(key, label, selected, cb, &view)
}

fn option_widget(
    key: &str,
    label: impl Into<SharedString>,
    selected: bool,
    cb: Callback,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    div()
        .id(SharedString::from(format!("opt:{key}")))
        .px_2()
        .py_1()
        .rounded_sm()
        .text_sm()
        .cursor_pointer()
        .when(selected, |s| {
            s.bg(gpui::rgb(SELECTED)).text_color(gpui::white())
        })
        .when(!selected, |s| {
            s.text_color(gpui::rgb(TEXT))
                .hover(|s| s.bg(gpui::rgb(INTERACTIVE)))
        })
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(label.into())
}

/// A tab-like selectable strip.
pub fn cmd_selectable(
    key: &str,
    label: impl Into<SharedString>,
    selected: bool,
    cmd: UiCommand,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(move |cx: &mut App| {
        cb_view.update(cx, |v, _| v.send(cmd.clone())).ok();
    });
    div()
        .id(SharedString::from(format!("sel:{key}")))
        .px_2()
        .py_1()
        .rounded_sm()
        .text_sm()
        .cursor_pointer()
        .when(selected, |s| {
            s.bg(gpui::rgb(SELECTED)).text_color(gpui::white())
        })
        .when(!selected, |s| {
            s.text_color(gpui::rgb(TEXT))
                .hover(|s| s.bg(gpui::rgb(INTERACTIVE)))
        })
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(label.into())
}

/// A clickable strip that toggles UI-local state (pop-overs).
pub fn action_selectable(
    key: &str,
    label: impl Into<SharedString>,
    selected: bool,
    action: impl FnMut(&mut App) + 'static,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(action);
    div()
        .id(SharedString::from(format!("sel:{key}")))
        .px_2()
        .py_1()
        .rounded_sm()
        .text_sm()
        .cursor_pointer()
        .when(selected, |s| {
            s.bg(gpui::rgb(SELECTED)).text_color(gpui::white())
        })
        .when(!selected, |s| {
            s.text_color(gpui::rgb(TEXT))
                .hover(|s| s.bg(gpui::rgb(INTERACTIVE)))
        })
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(label.into())
}

/// A clickable row that focuses a text field.
pub fn text_field(
    key: &str,
    text: &str,
    placeholder: &str,
    focused: bool,
    action: impl FnMut(&mut App) + 'static,
    view: &gpui::WeakEntity<RootView>,
) -> StatefulDiv {
    let view = view.clone();
    let cb_view = view.clone();
    let _ = &cb_view;
    let cb = Callback::new(action);
    div()
        .id(SharedString::from(format!("field:{key}")))
        .flex_1()
        .min_w(px(60.0))
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(gpui::rgb(0x12_18_22))
        .border_1()
        .border_color(gpui::rgb(if focused { ACCENT } else { CARD_BORDER }))
        .text_sm()
        .text_color(gpui::rgb(TEXT))
        .cursor_text()
        .on_click(move |_, _, cx| {
            cb.run(cx);
            poke(&view, cx);
        })
        .child(if text.is_empty() {
            div()
                .text_color(gpui::rgb(TEXT_MUTED))
                .child(placeholder.to_string())
        } else {
            div().child(text.to_string())
        })
}

// ── shapes ─────────────────────────────────────────────────────────────

/// A horizontal progress bar.
pub fn bar(fraction: f32, color: u32, height: f32) -> Div {
    div()
        .w_full()
        .h(px(height))
        .rounded_sm()
        .bg(gpui::rgb(0x12_18_22))
        .child(
            div()
                .h_full()
                .w(gpui::relative(fraction.clamp(0.0, 1.0)))
                .rounded_sm()
                .bg(gpui::rgb(color)),
        )
}

/// A scrollable region with a stable element id.
pub fn scroll(id: &str, max_height: f32, child: Div) -> StatefulDiv {
    div()
        .id(SharedString::from(format!("scroll:{id}")))
        .flex()
        .flex_col()
        .gap_1()
        .max_h(px(max_height))
        .overflow_scroll()
        .child(child)
}

/// A titled card surface.
pub fn card(title: &str, body: Div) -> Div {
    div()
        .flex()
        .flex_col()
        .rounded_md()
        .border_1()
        .border_color(gpui::rgb(CARD_BORDER))
        .bg(gpui::rgb(CARD_BG))
        .p_3()
        .gap_2()
        .child(label_strong(title.to_string()))
        .child(body)
}

pub fn label(text: impl Into<SharedString>) -> Div {
    div()
        .text_sm()
        .text_color(gpui::rgb(TEXT))
        .child(text.into())
}

pub fn label_muted(text: impl Into<SharedString>) -> Div {
    div()
        .text_xs()
        .text_color(gpui::rgb(TEXT_MUTED))
        .child(text.into())
}

pub fn label_strong(text: impl Into<SharedString>) -> Div {
    div()
        .text_sm()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(gpui::rgb(TEXT))
        .child(text.into())
}

pub fn label_colored(text: impl Into<SharedString>, color: u32) -> Div {
    div()
        .text_sm()
        .text_color(gpui::rgb(color))
        .child(text.into())
}

pub fn divider() -> Div {
    div().h(px(1.0)).w_full().bg(gpui::rgb(CARD_BORDER))
}

// ── paint helpers (used inside canvas paint callbacks) ──────────────────

/// Draw a single line of text.
pub fn paint_text(
    window: &mut Window,
    cx: &mut App,
    origin: Point<Pixels>,
    text: impl Into<SharedString>,
    size: f32,
    color: Hsla,
) {
    let text: SharedString = text.into();
    let len = text.len();
    let line = window.text_system().shape_line(
        text,
        px(size),
        &[gpui::TextRun {
            len,
            font: gpui::font(""),
            color,
            background_color: None,
            underline: None,
            strikethrough: None,
        }],
        None,
    );
    let _ = line.paint(origin, px(size * 1.35), window, cx);
}

/// Paint a filled rectangle with rounded corners.
pub fn paint_rect(window: &mut Window, bounds: gpui::Bounds<Pixels>, color: Hsla, radius: f32) {
    window.paint_quad(gpui::fill(bounds, color).corner_radii(px(radius)));
}

/// Paint a stroked polyline.
pub fn paint_polyline(window: &mut Window, points: &[Point<Pixels>], color: Hsla, width: f32) {
    if points.len() < 2 {
        return;
    }
    let mut builder = PathBuilder::stroke(px(width));
    builder.move_to(points[0]);
    for p in &points[1..] {
        builder.line_to(*p);
    }
    if let Ok(path) = builder.build() {
        window.paint_path(path, color);
    }
}

/// Paint a filled polygon (used for the seed mean±std bands).
pub fn paint_polygon(window: &mut Window, points: &[Point<Pixels>], color: Hsla) {
    if points.len() < 3 {
        return;
    }
    let mut builder = PathBuilder::fill();
    for (i, p) in points.iter().enumerate() {
        if i == 0 {
            builder.move_to(*p);
        } else {
            builder.line_to(*p);
        }
    }
    builder.close();
    if let Ok(path) = builder.build() {
        window.paint_path(path, color);
    }
}
