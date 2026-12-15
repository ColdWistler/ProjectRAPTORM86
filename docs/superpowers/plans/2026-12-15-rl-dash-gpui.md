# rl_dash GPUI Full-Parity Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `rl_dash`'s `eframe/egui` UI with a GPUI (Zed-style) UI that keeps full dashboard feature parity while moving all IO/parse/sysinfo/flight decode off the UI thread for responsiveness.

**Architecture:** In-place rewrite of the `rl_dash` crate on branch `feat/rl-dash-gpui`. Keep UI-free logic (`model.rs`, `flight/{reader,wire,obs}.rs`, explain compute/export/data) and replace the render/bootstrap layer with GPUI views. A background worker owns canonical mutable state (run discovery/tailing, sysinfo, flight ring/episode loading, explain export/compute coordination) and publishes immutable `DashboardSnapshot`s over a channel; the GPUI UI renders snapshots and sends `UiCommand`s back. Charts/3D are custom GPUI-drawn components (no egui_plot).

**Tech Stack:** Rust (workspace), `gpui` (pinned, Linux X11/Wayland verified), `serde`/`serde_json`, `sysinfo`, `rl_agent` (existing dep), std threads + `mpsc`.

**Spec:** `docs/superpowers/specs/2026-12-15-rl-dash-gpui-design.md`

## Global Constraints

- Full parity (option B): run discovery/rescan/follow-live, visibility/sort/filter/group, chart controls (metric, smoothing, log-y, best-so-far, eval/checkpoint markers+dots, seed mean±std bands, x-axis modes), summary/KPI/headline/alerts/leaderboard/latest-values/reward-bars/health, system CPU/mem/disk/net/process histories, flight live ring + episode replay + camera orbit/zoom/fit/follow + HUD/status/errors + capped trail, explain trace/timeline/details/heatmap/counterfactuals/conformance/ontology/tree/export.
- Responsiveness: no file IO, JSON parsing, sysinfo refresh, or flight/episode decode on the UI thread; worker owns canonical state; UI sends commands and renders snapshots only (`docs/superpowers/specs/2026-12-15-rl-dash-gpui-design.md`).
- GPUI baseline: pin the latest `gpui` crates.io release verified to build on Linux (X11/Wayland); record exact version in Task 1. Known baseline `gpui = "0.2.2"`; fall back to pinned git rev of `zed-industries/gpui` only if 0.2.2 cannot support the port.
- Chart interaction parity (functional): hover crosshair + value readout, legend/labels, tooltips, resize responsiveness, and all data features/markers/toggles. Drag-pan/box-zoom/selection-zoom may be omitted and documented as a limitation.
- Dirty worktree: do NOT revert unrelated dirty files. Base rewrite on current working contents; preserve existing local edits in `rl_dash/src/explain.rs`. Do not touch `flight_gd/*`, `.agents/`, `.cargo/`, `scripts/`, `skills-lock.json`. Commit only intended `rl_dash`/spec/plan/docs changes.
- CLI preserved: `cargo run -p rl_dash -- --runs <dir> --metric <key>`.
- Keep explain heatmap computation off the UI thread.

## Review Focus

- Live-follow + tailing while training: a new run appearing after launch is discovered and its `metrics.jsonl`/flight ring updates render without freezing the UI (worker polls, UI only receives snapshots).
- Malformed/partial telemetry input: a torn/partial JSONL line, missing `metrics.jsonl`, or invalid flight manifest does not crash the app; it surfaces status/error and retries on next poll (same tolerance as current `RunModel`/flight readers).
- Large run/long session: many runs or long metric histories do not make repaint cost scale with file IO (no UI-thread reads) and do not panic on empty/NaN/zero ranges (log scale, smoothing, best-so-far, heatmap bounds).
- Explain actions (export/heatmap/counterfactual) while data is missing or changing: missing checkpoint/episode/trace produces a user-visible status/error, never a panic; results from an old selection are not shown as current.
- Flight attach/replay edges: empty ring, writer restart/cursor wrap, episode file missing/partial, and capped trail do not panic and keep the HUD/status coherent.

---
### Task 1: Pin GPUI and boot an empty window

**Files:**
- Modify: `rl_dash/Cargo.toml`
- Modify: `rl_dash/src/main.rs`
- Keep (compile later): `rl_dash/src/app.rs`, `rl_dash/src/model.rs`, `rl_dash/src/panels_*.rs`, `rl_dash/src/flight/*.rs`, `rl_dash/src/explain*.rs`

**Interfaces:**
- Consumes: existing CLI args (`--runs <dir>`, `--metric <key>`).
- Produces: `fn main()` launches a GPUI `Application` window titled `"RL Agent — Native Dashboard"` (or equivalent) on Linux; `cargo run -p rl_dash -- --runs ./runs` opens a window. GPUI version is pinned explicitly in `rl_dash/Cargo.toml`.

- [ ] **Step 1: Record baseline and create a compile checkpoint**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash --lib -- --list 2>&1 | tail -10`
Expected: existing tests list (or current compile state noted). Record failures only as baseline; do not fix unrelated dirty-area issues.

- [ ] **Step 2: Replace eframe/egui deps with pinned gpui**

Edit `rl_dash/Cargo.toml`: remove `eframe` and `egui_plot`; add `gpui = "=0.2.2"` (exact pin). If 0.2.2 fails to compile on this Linux/toolchain in Step 4, change to a pinned git dependency `gpui = { git = "https://github.com/zed-industries/gpui", rev = "<verified-rev>", package = "gpui" }` and record the rev in a comment in `Cargo.toml`. Keep other deps unchanged.

- [ ] **Step 3: Write a minimal GPUI bootstrap in `rl_dash/src/main.rs`**

Implement:
```rust
fn parse_args() -> (std::path::PathBuf, usize) { /* keep existing --runs/--metric behavior */ }
fn main() {
    let (runs_root, metric) = parse_args();
    // gpui::Application::new().run(|cx: &mut gpui::App| { open window with root view })
}
```
Root view can be a placeholder `struct RootView;` implementing `gpui::Render` that draws "rl_dash loading..." and stores `(runs_root, metric)`. Use only GPUI APIs that compile with the pinned version.

- [ ] **Step 4: Build**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo check -p rl_dash 2>&1 | tail -40`
Expected: compiles (or only errors from old egui modules still referenced). If egui modules block compile, temporarily narrow `main.rs` module graph to `mod model; mod flight;` (UI-free) plus new `mod ui;` and comment out old egui-only modules with a `// TODO(port):` marker; do not delete logic files.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/Cargo.toml rl_dash/src/main.rs
git commit -m "feat(rl_dash): bootstrap gpui application shell"
```

### Task 2: Define snapshot/command boundary and worker skeleton

**Files:**
- Create: `rl_dash/src/state.rs`
- Create: `rl_dash/src/worker.rs`
- Modify: `rl_dash/src/main.rs`
- Modify: `rl_dash/src/model.rs` (only if needed to make it UI-free/clone-friendly)

**Interfaces:**
- Produces:
```rust
pub enum UiCommand { Rescan, SetMetric(usize), SetWindow(u32), ToggleRun(String), /* filter/sort/view/group/select actions */ ClearData(String), FlightSelectRun(Option<String>), FlightSelectSourceLive, FlightSelectEpisode(u32), ExplainSelectIteration(Option<usize>), ExplainSelectEpisode(Option<u32>), ExplainComputeHeatmap, ExplainExport { dir: std::path::PathBuf }, SetCheckpointDir(String), Quit }
pub struct DashboardSnapshot { pub banner: Option<String>, pub runs: Vec<RunSnapshot>, pub visible: BTreeMap<String,bool>, pub selected_metric: usize, pub window: u32, pub view: ViewMode, pub detail_tab: DetailTab, pub group_mode: GroupMode, pub active_group: Option<String>, pub x_mode: XMode, pub log_y: bool, pub show_best: bool, pub show_evals: bool, pub show_checkpoints: bool, pub seed_bands: bool, pub show_summary: bool, pub sort_by: SortKey, pub sort_desc: bool, pub filter_text: String, pub hide_completed: bool, pub hide_interrupted: bool, pub last_poll_ms_ago: u128, pub system: SystemSnapshot, pub flight: FlightSnapshot, pub explain: ExplainSnapshot, pub status: Option<String> }
pub fn spawn_worker(runs_root: PathBuf, metric: usize) -> (std::sync::mpsc::Sender<UiCommand>, std::sync::mpsc::Receiver<DashboardSnapshot>);
```
(Names may be adjusted to existing types, but command-in/snapshot-out and worker-owned state are required.)
- Consumes: `RunModel`, `METRICS`, flight/explain data types.

- [ ] **Step 1: Write failing unit tests for pure snapshot decisions**

Add to `rl_dash/src/state.rs` (`#[cfg(test)]`):
```rust
#[test]
fn command_toggle_run_flips_visibility() { /* apply ToggleRun to state, assert visible map */ }
#[test]
fn snapshot_carries_last_poll_age() { /* build snapshot with known instant, assert ms age field */ }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash state:: -v 2>&1 | tail -20`
Expected: FAIL (module/functions missing).

- [ ] **Step 3: Implement state types and pure reducers**

Implement `UiCommand`, `DashboardSnapshot`, `RunSnapshot` (id, manifest fields needed, records summary/series cache inputs, status, active), `SystemSnapshot`, `FlightSnapshot`, `ExplainSnapshot`, and `fn apply_command(state: &mut WorkerState, cmd: UiCommand)` for state-only commands (toggles/filters/sort/selection). No file IO in reducers.

- [ ] **Step 4: Implement worker loop**

In `worker.rs`, spawn a thread that owns `WorkerState` (includes `BTreeMap<String, RunModel>`, sysinfo, flight/explain state). Loop: drain commands non-blocking; every `POLL_MS` run discovery/tail poll/sysinfo/flight poll equivalent to old `poll_all()`; emit snapshot after changes or on poll tick. Use `mpsc::channel` for commands and snapshots.

- [ ] **Step 5: Run tests**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash state:: -v 2>&1 | tail -20`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/state.rs rl_dash/src/worker.rs rl_dash/src/main.rs rl_dash/src/model.rs
git commit -m "feat(rl_dash): add worker-owned snapshot state boundary"
```

### Task 3: GPUI root layout and run-list controls (parity shell)

**Files:**
- Create: `rl_dash/src/ui/mod.rs`
- Create: `rl_dash/src/ui/root.rs`
- Modify: `rl_dash/src/main.rs`

**Interfaces:**
- Consumes: `spawn_worker` -> `(Sender<UiCommand>, Receiver<DashboardSnapshot>)`.
- Produces: GPUI root view that renders left/control panel (runs root, rescan, follow-live, run list with visibility, sort/filter/group controls, metric selector, view/detail tabs) and a main content placeholder. User actions send `UiCommand`s; a periodic UI timer drains latest snapshot and calls `cx.notify()`.

- [ ] **Step 1: Write a pure helper test for run-label/sort mapping used by UI**

Add in `rl_dash/src/state.rs` or `rl_dash/src/ui/mod.rs` tests:
```rust
#[test]
fn visible_runs_respects_filter_and_hide_flags() { /* use existing model/run snapshot fields */ }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash visible_runs_respects -v 2>&1 | tail -20`
Expected: FAIL.

- [ ] **Step 3: Implement root view**

`RootView` holds command sender, snapshot receiver, latest `DashboardSnapshot`, and UI-local ephemeral state only when unavoidable. Render with GPUI `div()` layout: left panel (scroll) + right panel. Wire controls to `UiCommand` values. Drain snapshots on a timer (`cx.spawn`/executor loop) and notify.

- [ ] **Step 4: Build and smoke run**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo check -p rl_dash 2>&1 | tail -30`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/ui rl_dash/src/main.rs
git commit -m "feat(rl_dash): add gpui root layout and controls"
```

### Task 4: Port metric series charts (main chart + trend cards)

**Files:**
- Create: `rl_dash/src/ui/charts.rs`
- Modify: `rl_dash/src/ui/root.rs`
- Modify: `rl_dash/src/model.rs` (reuse/extend series helpers; keep pure)

**Interfaces:**
- Consumes: `RunSnapshot` series data, `METRICS`, `smooth`, `best_so_far`, `log10_pts`, `lower_is_better`, `value_color`, palette constants.
- Produces: chart renderer functions/components for line charts (multi-run), reward/policy/trend cards, eval dots, checkpoint/eval vertical guides, best-so-far dashed line, seed mean±std band, hover crosshair + value readout tooltip, legend/labels, responsive resize.

- [ ] **Step 1: Write failing tests for chart geometry/scale helpers**

```rust
#[test]
fn chart_scale_maps_y_range() { assert_eq!(map_y(0.0, 0.0, 10.0, 100.0), 100.0); }
#[test]
fn hover_index_picks_nearest_point() { /* nearest x within radius */ }
```

- [ ] **Step 2: Run tests (expect fail)**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash charts:: -v 2>&1 | tail -20`

- [ ] **Step 3: Implement chart core**

In `ui/charts.rs`: define `ChartFrame { bounds, x_range, y_range, log_y }`, point projection, polyline path builder, marker/guide drawing, band polygon, and hover hit-test. Use GPUI canvas/path primitives available in pinned version; if unavailable, use element painting APIs (`paint_quad`, `Path`, etc.) from that version. Keep all math pure where possible.

- [ ] **Step 4: Wire charts into main/detail views**

Render main metric chart panel and trend cards with existing semantics (smoothing window, x-mode iteration/env-steps/wall-clock, log-y, best-so-far, show evals/checkpoints, seed bands). No file IO.

- [ ] **Step 5: Run tests + check**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash charts:: -v 2>&1 | tail -20`
Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo check -p rl_dash 2>&1 | tail -20`
Expected: PASS / compiles.

- [ ] **Step 6: Commit**

```bash
git add rl_dash/src/ui/charts.rs rl_dash/src/ui/root.rs rl_dash/src/model.rs
git commit -m "feat(rl_dash): port metric charts to gpui"
```

### Task 5: Port summary/KPI/alerts/leaderboard/heatmap cards

**Files:**
- Modify: `rl_dash/src/ui/root.rs`
- Modify: `rl_dash/src/ui/charts.rs` (or create `rl_dash/src/ui/cards.rs`)

**Interfaces:**
- Consumes: snapshot run metrics/summaries and existing pure helpers (`fmt`, `fmt_duration`, `friendly_run_*`, `short_run_label`, value/alert rules).
- Produces: parity for `DashCard` content: RewardBars, LatestValues, Leaderboard, Headline KPI, Alerts, Health, Snapshot/heatmap-style summary cards as present in current `panels_charts.rs`.

- [ ] **Step 1: Port pure card-selection logic tests**

Move/adapt existing tests that compute alert/band/summary behavior (from old egui modules) into pure tests in `state.rs`/`model.rs` as needed.

- [ ] **Step 2: Run tests (expect fail after module moves)**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash -v 2>&1 | tail -30`

- [ ] **Step 3: Implement card views**

Render cards using GPUI layout primitives (flex/rows/cols/scroll). Preserve semantics and formatting. Keep alert severity/rules identical.

- [ ] **Step 4: Run tests + check**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash -v 2>&1 | tail -30`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/ui rl_dash/src/model.rs rl_dash/src/state.rs
git commit -m "feat(rl_dash): port dashboard summary and alert cards"
```

### Task 6: Port system panel

**Files:**
- Create: `rl_dash/src/ui/system.rs`
- Modify: `rl_dash/src/worker.rs`
- Modify: `rl_dash/src/ui/root.rs`

**Interfaces:**
- Consumes: `SystemSnapshot { cpu_histories, mem_history, swap_history, disk_history, net_rx_history, net_tx_history, per_core_latest, total/used mem, disk info, processes }`.
- Produces: system panel parity (CPU per-core bars + history plot, RAM/swap, disk, network rx/tx, process list) rendered from snapshot; worker samples sysinfo on poll cadence.

- [ ] **Step 1: Write failing test for system snapshot downsampling/bounds**

```rust
#[test]
fn system_history_is_capped() { /* push > HISTORY_LEN, assert capped */ }
```

- [ ] **Step 2: Run test (expect fail)**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash system_history_is_capped -v 2>&1 | tail -20`

- [ ] **Step 3: Implement worker sys sampling + snapshot fields**

Move sysinfo refresh into worker (`poll_system` equivalent). No sysinfo calls in UI.

- [ ] **Step 4: Implement system view**

Render using chart helpers and progress/bar rows in GPUI.

- [ ] **Step 5: Run tests/check/commit**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash -v 2>&1 | tail -20`
```bash
git add rl_dash/src/ui/system.rs rl_dash/src/worker.rs rl_dash/src/ui/root.rs rl_dash/src/state.rs
git commit -m "feat(rl_dash): port system monitor to gpui worker snapshots"
```

### Task 7: Port flight tab (live + episode replay)

**Files:**
- Modify: `rl_dash/src/flight/view.rs` (make rendering backend-agnostic or add GPUI draw path)
- Modify: `rl_dash/src/flight/tab.rs` / create `rl_dash/src/ui/flight.rs`
- Modify: `rl_dash/src/worker.rs`
- Keep: `rl_dash/src/flight/{reader,wire,obs}.rs` (UI-free; preserve tests)

**Interfaces:**
- Consumes: `FlightSnapshot { runs, selected_run, source, episodes, selected_episode, samples/paths, latest, note, error, camera, follow, auto_fit }`.
- Produces: flight tab parity: run selector, live/episode source, live ring follow, episode list/replay, camera orbit/zoom/fit/follow, HUD/status/errors, capped trail (`MAX_TRAIL`).

- [ ] **Step 1: Run existing flight tests (must stay green)**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash flight:: -v 2>&1 | tail -30`
Expected: PASS.

- [ ] **Step 2: Move flight polling/loading to worker**

Worker owns `LiveRing`/episode cache/list logic; UI sends select/poll commands or worker polls active selection on cadence. Ensure no `poll`/file read in UI render.

- [ ] **Step 3: Reimplement flight drawing in GPUI**

Extract projection math from `view.rs` into pure helpers (`project`, `display_point`, bounds). Render lines/markers/HUD via GPUI path/text primitives. Handle mouse drag/wheel for orbit/zoom and double-click fit.

- [ ] **Step 4: Run flight tests + check**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash flight:: -v 2>&1 | tail -30`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/flight rl_dash/src/ui/flight.rs rl_dash/src/worker.rs rl_dash/src/state.rs
git commit -m "feat(rl_dash): port flight tab to gpui"
```

### Task 8: Port explain tab (functional parity)

**Files:**
- Modify: `rl_dash/src/explain.rs` (preserve local edits; remove egui coupling by moving render to ui module)
- Modify: `rl_dash/src/explain/{charts,tree_view,ontology_view}.rs` (make pure/render-agnostic as needed)
- Create: `rl_dash/src/ui/explain.rs`
- Modify: `rl_dash/src/worker.rs`, `rl_dash/src/state.rs`

**Interfaces:**
- Consumes: explain state (checkpoint dir, selected iteration/episode, heatmap data/result/error, counterfactual patches/result, ontology binding, trace rows, conformance).
- Produces: explain tab parity for all listed capabilities: iteration/episode selection, checkpoint dir, decision trace/timeline/details, heatmap compute+view, counterfactuals, conformance, ontology/tree, export actions, status/errors. Heavy compute/export runs in worker/background thread; UI only dispatches commands and renders snapshot.

- [ ] **Step 1: Preserve/port existing explain pure tests**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash explain:: -v 2>&1 | tail -40`
Expected: existing pure tests still pass (or fail only on removed egui imports). Fix by isolating pure logic from rendering.

- [ ] **Step 2: Move explain UI state transitions behind commands**

Add commands for selection changes, compute heatmap, run counterfactual, export. Worker updates explain snapshot/status.

- [ ] **Step 3: Implement GPUI explain views**

Render controls, timeline, heatmap grid, decision tree/ontology, counterfactual panel, conformance summary, export buttons/status. Reuse pure helpers from `explain/charts.rs` and `explain/tree_view.rs`.

- [ ] **Step 4: Run explain tests + full crate tests**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash explain:: -v 2>&1 | tail -30`
Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash -v 2>&1 | tail -30`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/src/explain.rs rl_dash/src/explain rl_dash/src/ui/explain.rs rl_dash/src/worker.rs rl_dash/src/state.rs
git commit -m "feat(rl_dash): port explain tab to gpui"
```

### Task 9: Remove dead egui code, docs, and final verification

**Files:**
- Delete or gut old egui-only modules no longer used: `rl_dash/src/panels_charts.rs`, `rl_dash/src/panels_system.rs` (after port complete)
- Modify: `rl_dash/src/main.rs`, `rl_dash/src/app.rs` (remove legacy eframe path or repurpose as thin compat layer only if still used)
- Modify: `README.md` only if it documents rl_dash launch/stack and needs update
- Modify: `Cargo.lock` (only as produced by cargo)

**Interfaces:**
- Produces: no `eframe`/`egui_plot` dependency in `rl_dash/Cargo.toml`; `rg "eframe|egui_plot" rl_dash/Cargo.toml` returns nothing.

- [ ] **Step 1: Prove no egui UI dependency remains**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && rg -n "eframe|egui_plot" rl_dash/Cargo.toml rl_dash/src || true`
Expected: no matches (or only a historical comment removed).

- [ ] **Step 2: Run full tests**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo test -p rl_dash -v 2>&1 | tail -40`
Expected: PASS.

- [ ] **Step 3: Build release**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo build -p rl_dash --release 2>&1 | tail -20`
Expected: builds.

- [ ] **Step 4: Manual smoke (document result)**

Run: `cd /home/soggygenus/Documents/GitHub/ProjectRAPTORM86 && cargo run -p rl_dash -- --runs ./runs`
Expected: GPUI window opens; runs list loads; selecting metric updates chart; system/flight/explain tabs render; no UI freeze during polling.

- [ ] **Step 5: Commit**

```bash
git add rl_dash/Cargo.toml rl_dash/src README.md Cargo.lock
git commit -m "feat(rl_dash): complete gpui rewrite and remove egui stack"
```
