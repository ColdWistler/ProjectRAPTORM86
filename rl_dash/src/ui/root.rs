//! The root view: left control panel, main content, status bar and the
//! snapshot pump that keeps the UI in sync with the worker.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use gpui::{
    div, prelude::*, px, App, Context, IntoElement, KeystrokeEvent, Pixels, Point, Render,
    Subscription, WeakEntity, Window,
};

use crate::state::{
    DashboardSnapshot, DetailTab, GroupMode, RunSnapshot, SortKey, UiCommand, ViewMode, XMode,
};
use crate::{friendly_run_label, short_run_label, METRICS};

use super::cards;
use super::charts;
use super::explain as explain_panel;
use super::flight as flight_panel;
use super::system as system_panel;
use super::{
    action_button, action_selectable, cmd_button, cmd_option_close, cmd_selectable, cmd_toggle,
    divider, label_colored, label_muted, label_strong, text_field, ACCENT, BAD, CARD_BG,
    CARD_BORDER, GOOD, PANEL_BG, TEXT, TEXT_MUTED, WARN, WINDOW_BG,
};

/// Which text field the keyboard is editing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EditField {
    Filter,
    CheckpointDir,
    OntologyPath,
}

pub struct RootView {
    pub runs_root: PathBuf,
    pub commands: Sender<UiCommand>,
    pub snapshots: Receiver<DashboardSnapshot>,
    /// The latest snapshot, shared by reference: a render clones the handle,
    /// never the runs' series.
    pub snapshot: Rc<DashboardSnapshot>,
    /// Chart id the mouse is over, plus its window-space position.
    pub hover_chart: Option<String>,
    pub hover_pos: Option<Point<Pixels>>,
    /// Manifest note the pointer is hovering over, if any.
    pub chart_note: Option<String>,
    pub left_open: bool,
    pub metric_menu: bool,
    pub sort_menu: bool,
    pub edit: Option<EditField>,
    pub edit_buffer: String,
    /// UI-local flight view (pure camera math over the worker's samples).
    pub flight_view: crate::flight::ViewState,
    pub flight_last_drag: Option<(f32, f32)>,
    pub flight_auto_fit: bool,
    keystrokes: Option<Subscription>,
}

impl RootView {
    /// Build the view and start the snapshot pump.
    pub fn new(
        runs_root: PathBuf,
        // Launch-time metric, already seeded in the worker: the view reads the
        // selected one from the snapshot instead of holding a stale copy.
        _metric: usize,
        commands: Sender<UiCommand>,
        snapshots: Receiver<DashboardSnapshot>,
        cx: &Context<Self>,
    ) -> Self {
        // Drain the worker's snapshot channel on a timer and repaint only when
        // a snapshot actually arrived. Repaints are event-driven, so the UI thread
        // never polls the filesystem.
        let this = cx.weak_entity();
        let task = cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(Duration::from_millis(100))
                .await;
            let live = this.update(cx, |view, cx| {
                let mut latest = None;
                while let Ok(snap) = view.snapshots.try_recv() {
                    latest = Some(snap);
                }
                if let Some(snap) = latest {
                    view.snapshot = Rc::new(snap);
                    cx.notify();
                }
                true
            });
            match live {
                Ok(true) => {}
                _ => break,
            }
        });
        task.detach();
        let _ = this;
        Self {
            runs_root,
            commands,
            snapshots,
            snapshot: Rc::new(DashboardSnapshot::default()),
            hover_chart: None,
            hover_pos: None,
            chart_note: None,
            left_open: true,
            metric_menu: false,
            sort_menu: false,
            edit: None,
            edit_buffer: String::new(),
            flight_view: crate::flight::ViewState::default(),
            flight_last_drag: None,
            flight_auto_fit: false,
            keystrokes: None,
        }
    }

    pub fn send(&self, cmd: UiCommand) {
        let _ = self.commands.send(cmd);
    }

    fn visible_runs<'a>(&'a self, snap: &'a DashboardSnapshot) -> Vec<&'a RunSnapshot> {
        crate::state::visible_run_ids(snap)
            .iter()
            .filter_map(|id| snap.runs.iter().find(|r| &r.id == id))
            .collect()
    }

    fn run_in_active_group(&self, snap: &DashboardSnapshot, run: &RunSnapshot) -> bool {
        snap.active_group
            .as_deref()
            .is_none_or(|g| run.mission == g)
    }

    fn checked(&self, snap: &DashboardSnapshot, id: &str) -> bool {
        snap.visible.get(id).copied().unwrap_or(false) && self.run_in_active_group_of(snap, id)
    }

    fn run_in_active_group_of(&self, snap: &DashboardSnapshot, id: &str) -> bool {
        snap.runs
            .iter()
            .find(|r| r.id == id)
            .is_none_or(|r| self.run_in_active_group(snap, r))
    }
}

impl Render for RootView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity().downgrade();
        if self.keystrokes.is_none() {
            self.keystrokes = Some(cx.observe_keystrokes(
                move |this: &mut RootView,
                      event: &KeystrokeEvent,
                      window: &mut Window,
                      cx: &mut Context<Self>| {
                    let ks = event.keystroke.clone();
                    this.on_keystroke(ks, window, cx);
                },
            ));
        }

        let snap = self.snapshot.clone();
        let mut root = div()
            .flex()
            .flex_col()
            .size_full()
            .bg(gpui::rgb(WINDOW_BG))
            .text_color(gpui::rgb(TEXT))
            .text_sm();
        root = root.child(self.top_bar(&snap, &view));
        let mut body = div().flex().flex_1().min_h(px(0.0)).w_full();
        if self.left_open {
            body = body.child(self.left_panel(&snap, &view));
        }
        body = body.child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w(px(0.0))
                .id("content-scroll")
                .p_2()
                .gap_2()
                .overflow_scroll()
                .child(self.banner(&snap))
                .child(cards::group_tabs(&snap, &view))
                .child(self.content(&snap, &view)),
        );
        root = root.child(body);
        root = root.child(self.status_bar(&snap));
        root
    }
}

impl RootView {
    fn top_bar(&self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> gpui::Div {
        let mut header = div()
            .flex()
            .flex_col()
            .w_full()
            .bg(gpui::rgb(PANEL_BG))
            .border_b_1()
            .border_color(gpui::rgb(CARD_BORDER));

        let mut row_a = div().flex().items_center().gap_2().px_3().py_1().w_full();
        row_a = row_a
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w(px(0.0))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .child("RL Agent"),
                    )
                    .child(label_muted("Native Dashboard"))
                    .child(
                        div()
                            .max_w(px(420.0))
                            .child(label_muted(self.runs_root.display().to_string())),
                    ),
            )
            .child(div().flex_1())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(cmd_selectable(
                        "view_main",
                        "Main".to_string(),
                        snap.view == ViewMode::Main,
                        UiCommand::SetView(ViewMode::Main),
                        view,
                    ))
                    .child(cmd_selectable(
                        "view_detail",
                        "Detailed".to_string(),
                        snap.view == ViewMode::Detail,
                        UiCommand::SetView(ViewMode::Detail),
                        view,
                    ))
                    .child(cmd_selectable(
                        "view_all",
                        "All metrics".to_string(),
                        snap.view == ViewMode::AllCharts,
                        UiCommand::SetView(ViewMode::AllCharts),
                        view,
                    )),
            )
            .child(div().w(px(1.0)).h(px(18.0)).bg(gpui::rgb(CARD_BORDER)))
            .child(action_selectable(
                "panel_toggle",
                if self.left_open {
                    "Hide controls".to_string()
                } else {
                    "Show controls".to_string()
                },
                self.left_open,
                {
                    let view = view.clone();
                    move |cx: &mut App| {
                        view.update(cx, |v, cx| {
                            v.left_open = !v.left_open;
                            cx.notify();
                        })
                        .ok();
                    }
                },
                view,
            ))
            .child(self.status_chips(snap, view));

        header = header.child(row_a);

        if snap.view == ViewMode::Detail {
            let mut row_b = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap_1()
                .px_3()
                .pt_1()
                .pb_1()
                .w_full()
                .child(label_muted("Tab"));

            for tab in DetailTab::ALL {
                row_b = row_b.child(cmd_selectable(
                    &format!("tab_{tab:?}"),
                    tab.label().to_string(),
                    snap.detail_tab == tab,
                    UiCommand::SetDetailTab(tab),
                    view,
                ));
            }
            header = header.child(row_b);
        }
        header
    }

    fn status_chips(&self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> gpui::Div {
        let visible = snap
            .runs
            .iter()
            .filter(|r| self.checked(snap, &r.id))
            .count();
        let live = snap
            .runs
            .iter()
            .filter(|r| r.is_live && self.checked(snap, &r.id))
            .count();
        div()
            .flex()
            .items_center()
            .gap_2()
            .child(label_muted(format!(
                "{visible}/{total} runs · {live} live · {}ms",
                snap.last_poll_ms_ago,
                total = snap.runs.len()
            )))
            .child(cmd_selectable(
                "follow",
                if snap.follow_live {
                    "Following live".to_string()
                } else {
                    "Follow off".to_string()
                },
                snap.follow_live,
                UiCommand::ToggleFollowLive,
                view,
            ))
    }

    fn run_actions(&self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> gpui::Div {
        div()
            .flex()
            .flex_wrap()
            .gap_2()
            .child(cmd_button(
                "rescan",
                "Rescan".to_string(),
                UiCommand::Rescan,
                view,
            ))
            // The visibility map is worker-owned: writing it here would be
            // overwritten by the next publish within one poll tick, so both
            // buttons send a command scoped to the active tab.
            .child(cmd_button(
                "select_all",
                "Select all".to_string(),
                UiCommand::SetVisibleAll(true),
                view,
            ))
            .child(cmd_button(
                "uncheck_all",
                "Uncheck all".to_string(),
                UiCommand::SetVisibleAll(false),
                view,
            ))
            .child(cmd_button(
                "clear",
                "Clear data".to_string(),
                UiCommand::ClearData,
                view,
            ))
            .child(label_muted(format!("{} runs", snap.runs.len())))
    }

    fn left_panel(
        &self,
        snap: &DashboardSnapshot,
        view: &WeakEntity<RootView>,
    ) -> super::StatefulDiv {
        div()
            .flex()
            .flex_col()
            .w(px(300.0))
            .min_w(px(240.0))
            .max_w(px(340.0))
            .h_full()
            .bg(gpui::rgb(PANEL_BG))
            .border_r_1()
            .border_color(gpui::rgb(CARD_BORDER))
            .id("left-panel")
            .p_2()
            .gap_2()
            .overflow_scroll()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(label_strong("Control panel"))
                    .child(label_muted(format!("runs: {}", self.runs_root.display()))),
            )
            .child(self.run_actions(snap, view))
            .child(divider())
            .child(self.metric_picker(snap, view))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(label_muted("x-axis"))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_1()
                            .children(XMode::ALL.iter().map(|mode| {
                                cmd_selectable(
                                    &format!("xmode_{mode:?}"),
                                    mode.label().to_string(),
                                    snap.x_mode == *mode,
                                    UiCommand::SetXMode(*mode),
                                    view,
                                )
                            })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(label_muted(format!(
                        "smoothing: {}",
                        if snap.window == 0 {
                            "off".to_string()
                        } else {
                            format!("window {}", snap.window)
                        }
                    )))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_1()
                            .children([1u32, 5, 20, 50].iter().map(|w| {
                                cmd_selectable(
                                    &format!("smooth_{w}"),
                                    w.to_string(),
                                    snap.window == *w,
                                    UiCommand::SetWindow(*w),
                                    view,
                                )
                            }))
                            .child(cmd_selectable(
                                "smooth_0",
                                "off".to_string(),
                                snap.window == 0,
                                UiCommand::SetWindow(0),
                                view,
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(cmd_toggle(
                        "best",
                        "Best-so-far".to_string(),
                        snap.show_best,
                        UiCommand::ToggleBest,
                        view,
                    ))
                    .child(cmd_toggle(
                        "logy",
                        "Log y".to_string(),
                        snap.log_y,
                        UiCommand::ToggleLogY,
                        view,
                    ))
                    .child(cmd_toggle(
                        "evals",
                        "Evaluations".to_string(),
                        snap.show_evals,
                        UiCommand::ToggleEvals,
                        view,
                    ))
                    .child(cmd_toggle(
                        "ckpts",
                        "Checkpoints".to_string(),
                        snap.show_checkpoints,
                        UiCommand::ToggleCheckpoints,
                        view,
                    ))
                    .child(cmd_toggle(
                        "bands",
                        "Seed bands".to_string(),
                        snap.seed_bands,
                        UiCommand::ToggleSeedBands,
                        view,
                    ))
                    .child(cmd_toggle(
                        "summary",
                        "Run summary".to_string(),
                        snap.show_summary,
                        UiCommand::ToggleSummary,
                        view,
                    ))
                    .child(cmd_toggle(
                        "kpis",
                        "KPIs".to_string(),
                        snap.show_kpis,
                        UiCommand::ToggleKpis,
                        view,
                    )),
            )
            .child(divider())
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_1()
                    .child(label_muted("group by"))
                    .children(GroupMode::ALL.iter().map(|mode| {
                        cmd_selectable(
                            &format!("group_mode_{mode:?}"),
                            mode.label().to_string(),
                            snap.group_mode == *mode,
                            UiCommand::SetGroupMode(*mode),
                            view,
                        )
                    })),
            )
            .child(label_strong("Sort & filter"))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .child(action_button(
                        "sort_menu",
                        format!("sort: {} ▾", snap.sort_by.label()),
                        {
                            let view = view.clone();
                            move |cx: &mut App| {
                                view.update(cx, |v, cx| {
                                    v.sort_menu = !v.sort_menu;
                                    cx.notify();
                                })
                                .ok();
                            }
                        },
                        view,
                    ))
                    .children(self.sort_menu(snap, view))
                    .child(cmd_toggle(
                        "sort_desc",
                        "desc".to_string(),
                        snap.sort_desc,
                        UiCommand::ToggleSortDesc,
                        view,
                    ))
                    .child(cmd_toggle(
                        "hide_done",
                        "hide completed".to_string(),
                        snap.hide_completed,
                        UiCommand::ToggleHideCompleted,
                        view,
                    ))
                    .child(cmd_toggle(
                        "hide_int",
                        "hide interrupted".to_string(),
                        snap.hide_interrupted,
                        UiCommand::ToggleHideInterrupted,
                        view,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(label_muted("filter"))
                    .child(text_field(
                        "filter",
                        &snap.filter_text,
                        "substring of run id",
                        self.edit == Some(EditField::Filter),
                        {
                            let view = view.clone();
                            move |cx: &mut App| {
                                view.update(cx, |v, cx| {
                                    v.edit = Some(EditField::Filter);
                                    v.edit_buffer = v.snapshot.filter_text.clone();
                                    cx.notify();
                                })
                                .ok();
                            }
                        },
                        view,
                    )),
            )
            .child(label_strong("Runs"))
            .children(self.run_list(snap, view))
    }

    fn sort_menu(
        &self,
        snap: &DashboardSnapshot,
        view: &WeakEntity<RootView>,
    ) -> Vec<super::StatefulDiv> {
        if !self.sort_menu {
            return Vec::new();
        }
        SortKey::ALL
            .iter()
            .map(|key| {
                cmd_option_close(
                    &format!("sort_{key:?}"),
                    key.label().to_string(),
                    snap.sort_by == *key,
                    UiCommand::SetSort(*key),
                    "sort",
                    view,
                )
            })
            .collect()
    }

    fn metric_picker(&self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> gpui::Div {
        let mut col = div().flex().flex_col().gap_1();
        col = col.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(label_muted("metric"))
                .child(action_button(
                    "metric_menu_l",
                    format!(
                        "{} ▾",
                        METRICS[snap.selected_metric.min(METRICS.len() - 1)].1
                    ),
                    {
                        let view = view.clone();
                        move |cx: &mut App| {
                            view.update(cx, |v, cx| {
                                v.metric_menu = !v.metric_menu;
                                cx.notify();
                            })
                            .ok();
                        }
                    },
                    view,
                )),
        );
        if self.metric_menu {
            let options = div()
                .flex()
                .flex_col()
                .gap_1()
                .p_1()
                .rounded_sm()
                .bg(gpui::rgb(CARD_BG))
                .border_1()
                .border_color(gpui::rgb(CARD_BORDER))
                .children(METRICS.iter().enumerate().map(|(i, (_, l))| {
                    cmd_option_close(
                        &format!("metric_{i}"),
                        l.to_string(),
                        snap.selected_metric == i,
                        UiCommand::SetMetric(i),
                        "metric",
                        view,
                    )
                }));
            col = col.child(super::scroll("metric-menu", 240.0, options));
        }
        col
    }

    fn run_list(&self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> Vec<gpui::Div> {
        let runs = self.visible_runs(snap);
        if runs.is_empty() {
            return vec![div()
                .text_xs()
                .text_color(gpui::rgb(TEXT_MUTED))
                .p_2()
                .child("No runs found. Start training with rl_agent or click Rescan.")];
        }
        let newest = snap.runs.iter().map(|r| r.id.clone()).max();
        runs.iter()
            .map(|run| {
                let checked = snap.visible.get(&run.id).copied().unwrap_or(false);
                let color = if run.is_live && run.stale_secs.unwrap_or(u64::MAX) > 30 {
                    WARN
                } else if run.is_live {
                    GOOD
                } else if run.status == "completed" {
                    0x96_aa_c8
                } else {
                    0xf2_9a_33
                };
                let stale_text = if run.is_live {
                    match run.stale_secs {
                        Some(s) if s > 30 => format!("stale {s}s"),
                        Some(s) => format!("\u{2009}{s}s ago"),
                        None => "live".into(),
                    }
                } else {
                    run.status.clone()
                };
                let is_newest = newest.as_deref() == Some(run.id.as_str());
                let title = friendly_run_label(&run.id);
                let mut card = div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_sm()
                    .bg(gpui::rgb(CARD_BG))
                    .border_1()
                    .border_color(gpui::rgb(CARD_BORDER))
                    .child(cmd_toggle(
                        &format!("run_{}", run.id),
                        format!("{}{}", if is_newest { "◀ " } else { "" }, title),
                        checked,
                        UiCommand::ToggleRun(run.id.clone()),
                        view,
                    ))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .child(label_colored(format!("● {stale_text}"), color))
                            .child(label_muted(format!("{} pts", run.iters)))
                            .child(label_muted(run.algo.clone()))
                            .child(label_muted(format!("id: {}", short_run_label(&run.id)))),
                    );
                if let Some(err) = &run.error {
                    card = card.child(label_colored(err.clone(), BAD));
                }
                card
            })
            .collect()
    }

    fn banner(&self, snap: &DashboardSnapshot) -> gpui::Div {
        match (&snap.banner, &snap.status) {
            (Some(b), _) => label_colored(b.clone(), WARN),
            (None, Some(s)) => label_colored(s.clone(), ACCENT),
            _ => div(),
        }
    }

    fn content(&mut self, snap: &DashboardSnapshot, view: &WeakEntity<RootView>) -> gpui::Div {
        match snap.view {
            ViewMode::Main => cards::command_center(snap, view, self),
            ViewMode::Detail => match snap.detail_tab {
                DetailTab::Chart => cards::detail_chart(snap, view, self),
                DetailTab::Heatmap => cards::heatmap_panel(snap, view),
                DetailTab::Table => cards::table_panel(snap, view),
                DetailTab::Bar => cards::bar_panel(snap, view),
                DetailTab::Scatter => cards::scatter_panel(snap, view),
                DetailTab::System => system_panel::system_tab(snap, view, self),
                DetailTab::Flight => flight_panel::flight_tab(snap, view, self),
                DetailTab::Explain => explain_panel::explain_tab(snap, view, self),
            },
            ViewMode::AllCharts => cards::all_charts(snap, view, self),
        }
    }

    fn status_bar(&self, snap: &DashboardSnapshot) -> gpui::Div {
        let sys = &snap.system;
        div()
            .flex()
            .items_center()
            .gap_3()
            .px_3()
            .py_1()
            .bg(gpui::rgb(PANEL_BG))
            .border_t_1()
            .border_color(gpui::rgb(CARD_BORDER))
            .child(label_muted(format!(
                "last poll {}ms ago",
                snap.last_poll_ms_ago
            )))
            .child(label_muted(format!(
                "cpu {:.0}%",
                sys.cpu_per_core.first().copied().unwrap_or(0.0)
            )))
            .child(label_muted(format!(
                "ram {} / {} MB",
                sys.mem_used_mb, sys.mem_total_mb
            )))
            .child(div().flex_1())
            .child(label_muted(
                "space = follow · r = rescan · h = main/detail · ←/→ = metric",
            ))
    }

    fn on_keystroke(
        &mut self,
        keystroke: gpui::Keystroke,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // The arrow keys step through the *worker's* selection, so the label
        // and the chart cannot disagree after a click in the metric list.
        let snap_selected = self.snapshot.selected_metric.min(METRICS.len() - 1);
        if let Some(_field) = self.edit {
            let ch = keystroke.key_char.clone();
            match keystroke.key.as_str() {
                "escape" => {
                    self.edit = None;
                    self.edit_buffer.clear();
                    cx.notify();
                    return;
                }
                "enter" => {
                    self.apply_edit(cx);
                    return;
                }
                "backspace" => {
                    self.edit_buffer.pop();
                    self.apply_edit(cx);
                    return;
                }
                _ => {}
            }
            if let Some(ch) = ch.filter(|c| c.len() == 1 && !c.chars().any(char::is_control)) {
                if keystroke.modifiers.secondary() || keystroke.modifiers.control {
                    return;
                }
                self.edit_buffer.push_str(&ch);
                self.apply_edit(cx);
                return;
            }
        }
        match keystroke.key.as_str() {
            " " => self.send(UiCommand::ToggleFollowLive),
            "r" => self.send(UiCommand::Rescan),
            "h" => {
                let next = if self.snapshot.view == ViewMode::Main {
                    ViewMode::Detail
                } else {
                    ViewMode::Main
                };
                self.send(UiCommand::SetView(next));
            }
            "arrowleft" => {
                let next = if snap_selected == 0 {
                    METRICS.len() - 1
                } else {
                    snap_selected - 1
                };
                self.send(UiCommand::SetMetric(next));
            }
            "arrowright" => {
                self.send(UiCommand::SetMetric((snap_selected + 1) % METRICS.len()));
            }
            _ => {
                let _ = window;
                return;
            }
        }
        let _ = window;
        cx.notify();
    }

    fn apply_edit(&mut self, cx: &mut Context<Self>) {
        let value = self.edit_buffer.clone();
        match self.edit {
            Some(EditField::Filter) => self.send(UiCommand::SetFilterText(value)),
            Some(EditField::CheckpointDir) => self.send(UiCommand::SetCheckpointDir(value)),
            // The ontology path has its own command; sending the checkpoint-dir
            // one overwrote the checkpoint directory instead.
            Some(EditField::OntologyPath) => self.send(UiCommand::ExplainSetOntologyPath(value)),
            None => {}
        }
        cx.notify();
    }

    /// Build a chart for an arbitrary metric key.
    pub fn chart_for(
        &self,
        snap: &DashboardSnapshot,
        id: &str,
        key: &str,
        label: &str,
        height: f32,
        view: &WeakEntity<RootView>,
    ) -> gpui::Div {
        self.chart_spec(
            snap,
            id,
            &cards::metric_spec(snap, key, label),
            height,
            view,
        )
    }

    /// Draw an already-built chart spec (so a caller that has to test for
    /// emptiness does not build it twice).
    pub fn chart_spec(
        &self,
        snap: &DashboardSnapshot,
        id: &str,
        spec: &charts::ChartSpec,
        height: f32,
        view: &WeakEntity<RootView>,
    ) -> gpui::Div {
        let details = if spec.series.is_empty() && spec.bands.is_empty() {
            spec.empty_note.clone()
        } else {
            cards::chart_subtitle(snap, spec)
        };
        // Hovering the details line shows the run's manifest, the way the old
        // details strip did: nothing under the chart has to grow.
        let note = manifest_note(snap);
        let chart = charts::metric_chart(
            id,
            spec,
            height,
            self.hover_chart.as_deref(),
            self.hover_pos,
            view,
            details,
            note.as_deref(),
        );
        let mut wrap = div().flex().flex_col().w_full().child(chart);
        if let Some(note) = &self.chart_note {
            wrap = wrap.child(
                div()
                    .text_xs()
                    .text_color(gpui::rgb(TEXT_MUTED))
                    .whitespace_nowrap()
                    .child(note.clone()),
            );
        }
        wrap
    }

    /// Chart for the selected metric.
    pub fn metric_chart(
        &self,
        snap: &DashboardSnapshot,
        key: &str,
        label: &str,
        height: f32,
        view: &WeakEntity<RootView>,
    ) -> gpui::Div {
        self.chart_for(
            snap,
            &format!("selected:{}", snap.selected_metric),
            key,
            label,
            height,
            view,
        )
    }
}

/// The manifest summary the details line shows on hover: status, timestamps,
/// algorithm, backend and the git commit of the first overlaid run.
fn manifest_note(snap: &DashboardSnapshot) -> Option<String> {
    let run = snap
        .runs
        .iter()
        .find(|r| {
            snap.visible.get(&r.id).copied().unwrap_or(false)
                && snap.active_group.as_deref().is_none_or(|g| r.mission == g)
                && !r.series.is_empty()
        })
        .or_else(|| snap.runs.first())?;
    Some(format!(
        "{}\nstatus    {}\nstarted   {}\nended     {}\nalgo      {}\nbackend   {}\ngit       {}",
        crate::friendly_run_short(&run.id),
        run.status,
        run.started_utc.as_deref().unwrap_or("?"),
        run.ended_utc.as_deref().unwrap_or("—"),
        run.algo,
        crate::model::short_backend(Some(&run.backend)),
        run.git_commit.as_deref().unwrap_or("—"),
    ))
}

impl SortKey {
    const ALL: [SortKey; 4] = [
        SortKey::Name,
        SortKey::Iters,
        SortKey::LatestReward,
        SortKey::Status,
    ];

    fn label(self) -> &'static str {
        match self {
            SortKey::Name => "Name",
            SortKey::Iters => "Iterations",
            SortKey::LatestReward => "Latest reward",
            SortKey::Status => "Status",
        }
    }
}

impl XMode {
    const ALL: [XMode; 3] = [XMode::Iteration, XMode::EnvSteps, XMode::WallClock];

    pub(crate) fn label(self) -> &'static str {
        match self {
            XMode::Iteration => "iteration",
            XMode::EnvSteps => "cumulative env steps",
            XMode::WallClock => "wall clock (s)",
        }
    }
}
