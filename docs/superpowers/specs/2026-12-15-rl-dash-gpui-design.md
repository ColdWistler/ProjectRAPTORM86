# rl_dash GPUI Full-Parity Rewrite — Design

**Date:** 2026-12-15  
**Branch:** `feat/rl-dash-gpui` (from `main`)  
**Status:** Approved (user: “yes”, picked option B full parity, approach 2 in-place)

## Goal

Rewrite the native `rl_dash` training dashboard from `eframe/egui` to **GPUI** (Zed’s GPU-accelerated Rust UI framework) for better UI responsiveness, while preserving full feature parity. The rewrite is done in-place in the `rl_dash` crate on a new branch.

## Current state (baseline)

- Crate: `rl_dash/` (Rust, ~14.9k LOC). UI: `eframe 0.35` + `egui_plot 0.36` + `glow` OpenGL.
- Modules:
  - `main.rs` — eframe bootstrap, CLI (`--runs`, `--metric`), chart/summary drawing helpers.
  - `app.rs` — `DashApp` state, 200ms poll loop, run discovery/rescan, sysinfo sampling, view/group/filter state.
  - `model.rs` — `RunModel` (run.json manifest + `metrics.jsonl` tail-read), metric series, grouping/filter/sort helpers (UI-free logic + serde types).
  - `panels_charts.rs` — metric charts, heatmap, KPI/headline/alerts, leaderboard, summary.
  - `panels_system.rs` — CPU/memory/disk/network/process panels.
  - `flight/` — `reader.rs|wire.rs|obs.rs` (ring/episode decode, UI-free) + `tab.rs|view.rs` (egui 3D painter, camera, HUD).
  - `explain/` — decision trace, attribution heatmaps, counterfactuals, conformance, ontology/tree/export; heatmap compute already offloaded to a worker thread.
- Responsiveness problem: `poll_all()` runs on the UI tick path and performs file read/parse, sysinfo refresh, and flight refresh/decoding on that path. (~600 egui/eframe references total.)

## Non-goals / constraints

- No behavior/metric semantic changes; this is a UI stack + responsiveness rewrite.
- No changes to trainer/telemetry formats (`run.json`, `metrics.jsonl`, flight ring/episode files, explain sidecars).
- Do not touch unrelated dirty worktree files (`rl_dash/src/explain.rs` local edits, `Cargo.lock`, `README.md`, `flight_gd/*`, `.agents/`, `.cargo/`, `scripts/`, `skills-lock.json`).
- GPUI is pre-1.0; API may churn. No `egui_plot` drop-in — charts/3D are reimplemented.

## Approach (chosen: 2, in-place)

Port `rl_dash` in place to GPUI. Preserve UI-free logic modules (`model.rs`, `flight/{reader,wire,obs}.rs`, explain compute/export/data types) and replace UI/render/bootstrap modules with GPUI equivalents. Refactor only where needed to separate data/compute from rendering.

## Architecture

### 1) Threading / responsiveness (required)

- **UI thread (GPUI):** renders only from an immutable `DashboardSnapshot` held in GPUI view/entity state. No file IO, JSON parsing, sysinfo refresh, or flight/episode decode on the render path.
- **Worker thread:** owns run discovery + `RunModel` polling/tailing, sysinfo sampling, flight ring polling/episode list/load, and explain background-result integration. Runs on the existing ~200ms cadence (`POLL_MS`), builds/publishes snapshots (or incremental updates) over a channel.
- **UI wakeup:** on snapshot receipt, update state and call `cx.notify()` (GPUI) to repaint. Repaints are event-driven, not busy-polling.
- **Explain compute:** keep heatmap computation off the UI thread (existing worker pattern preserved/adapted).

`DashboardSnapshot` (conceptual): runs metadata + selected/visible ids, per-metric series/summary values, alert/leaderboard/kpi derivations needed by views, system histories/latest samples, flight latest samples/paths + metadata/error, explain tab state/results, status/banner/last-poll info.

### 2) Module mapping

| Current | GPUI port |
|---|---|
| `main.rs` (eframe bootstrap) | `main.rs` GPUI `Application::new().run(...)`, window/options, root view mount, CLI arg parsing kept. |
| `app.rs` (`DashApp` + poll_all) | `app.rs` GPUI app state/entity + worker spawn/channel + snapshot application + user actions (select/filter/sort/toggles). |
| `model.rs` | kept (UI-free). Remove egui coupling if any; remain the telemetry/run model + series logic. |
| `panels_charts.rs` | chart/summary/heatmap/KPI/alerts/leaderboard views drawn with GPUI primitives; same metric semantics (`METRICS`, smoothing, best-so-far, log10, eval/checkpoint markers, seed bands, lower-is-better). |
| `panels_system.rs` | system view (CPU/mem/disk/net/process) from snapshot histories; bars + line plots via GPUI primitives. |
| `flight/{reader,wire,obs}.rs` | kept (UI-free). |
| `flight/{tab,view}.rs` | GPUI flight view; retain CPU projection/camera math and path logic, draw via GPUI painter/path primitives; live ring follow + episode replay preserved. |
| `explain/*` data/compute/export | kept/adapted (UI-free where possible). |
| `explain/*` UI (`charts/tree_view/ontology_view` rendering in egui) | GPUI views/components with equivalent interactions. |

### 3) Charts / 3D rendering

- Reimplement line charts, bars, heatmap, and markers as GPUI-drawn components (paths/rects/text). No external plot crate required.
- Preserve: x-modes (iteration/env-steps/wall-clock as currently supported), smoothing window, log scale, best-so-far, eval dots/guides, checkpoint guides, seed mean±std bands, palette semantics, lower-is-better.
- 3D flight: keep existing projection math/state machine; render lines/markers/HUD in GPUI. Functional parity (orbit/pan/zoom/follow/fit, live + episode, status/error) over pixel identity.

### 4) Dependencies

- Replace `eframe`/`egui_plot` with `gpui` (pin a specific released version verified to build on Linux X11/Wayland; record the chosen version in the implementation plan). Keep `serde/serde_json/sysinfo/rl_agent`.
- Confirm Linux system deps required by GPUI (document in README/run notes if changed).

## Full parity checklist (acceptance)

- [ ] CLI: `cargo run -p rl_dash -- --runs <dir> --metric <key>` works.
- [ ] Run discovery/rescan, follow-live newest run, visibility toggles, sort/filter/group modes, active-group tabs.
- [ ] Main chart with metric selection, smoothing, log-y, best-so-far, eval markers/dots, checkpoint markers, seed mean±std bands, x-axis modes.
- [ ] Summary/KPI/headline/alerts/leaderboard/latest-values/reward-bars/health cards as in current dashboard.
- [ ] System panel: per-core CPU, RAM/swap, disk, network rx/tx, process list, rolling histories.
- [ ] Flight tab: live ring attach/poll/follow, episode list/replay, camera orbit/zoom/fit/follow, HUD/status/errors, capped trail.
- [ ] Explain tab: iteration/episode selection, checkpoint dir, decision trace/timeline/details, attribution heatmap (worker), counterfactuals, conformance, ontology/tree, export actions.
- [ ] Live updates render without UI-thread blocking (IO/parse/sysinfo/flight decode off UI thread).
- [ ] Existing model/reader/wire tests pass (adapted only where API surface changed).

## Risks

- **GPUI pre-1.0 / Linux backend quirks:** pin version; isolate platform-specific code.
- **Large in-place swap:** module-by-module port; keep crate compiling by landing vertical slices (but expect intermediate breakage inside the rewrite commits per approach 2).
- **Chart/3D reimplementation size:** biggest effort; mitigate by porting data model first, then charts, then flight, then explain.
- **Performance regression if work leaks to UI thread:** enforce snapshot/worker boundary; keep explain heatmap off-thread.

## Resolved decisions (builder check)

1. **Dirty worktree:** base the rewrite on current working file contents (do NOT revert). `rl_dash/src/explain.rs` already has local edits and is preserved as the port baseline. Do not touch unrelated dirty files (`flight_gd/*`, `.agents/`, `.cargo/`, `scripts/`, `skills-lock.json`). `Cargo.lock`/`README.md` changes only when required by the port and committed intentionally.
2. **Chart interaction parity (functional):** keep hover crosshair + value readout, legend/labels, tooltips, resize responsiveness, and all existing data features/markers/toggles. Omit drag-pan/box-zoom/selection-zoom unless trivial (custom GPUI charts); document as limitation.
3. **GPUI baseline:** pin the latest `gpui` crates.io release verified to build on Linux (X11/Wayland); record the exact version in the plan. Known published baseline is 0.2.2; 0.3.0 was announced on the new `zed-industries/gpui` repo. Fall back to a pinned git rev of `zed-industries/gpui` only if the crates.io release cannot support the port.
4. **UI/worker contract:** worker owns canonical state. UI sends commands over a channel (`Rescan`, `ClearData`, selection/filter changes that need reload, flight episode load, explain export, heatmap compute, etc.). Worker performs all IO/parse/sysinfo/flight decode/export and emits snapshots/status; UI renders only. Clear/export are async commands with status surfaced in snapshot.
5. **Explain fidelity:** functional parity for every listed capability/control (iteration/episode selection, checkpoint dir, trace/timeline/details, heatmap compute+view, counterfactuals, conformance, ontology/tree, export, status/errors) with equivalent interactions; visual layout may differ from egui.

## Verification

- `cargo test -p rl_dash` passes.
- Manual: `cargo run -p rl_dash --release -- --runs ./runs` shows runs, live-updates, charts respond to controls, system panel updates, flight live+episode renders, explain heatmap/counterfactual/export function.
- Confirm no blocking poll on UI thread by code inspection (worker owns IO/sysinfo/flight decode).

## Implementation handoff

After this design doc is committed and builder-checked, invoke `writing-plans` to produce the step-by-step execution plan (worktree/branch already set: `feat/rl-dash-gpui`).
