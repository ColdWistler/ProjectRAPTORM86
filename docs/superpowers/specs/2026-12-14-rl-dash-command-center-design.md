# rl_dash Command Center Dashboard Design

## Goal

Redesign the native `rl_dash` (egui/eframe) main view into a Streamlit/Thingsboard-style command center: multiple visual panels visible at once, clear KPI cards, and a structured card/grid layout, while preserving existing detail tabs and telemetry behavior.

## Context

- Dashboard: `rl_dash/` native desktop app (`cargo run -p rl_dash --release`).
- Data source: `runs/<run_id>/run.json` + `runs/<run_id>/metrics.jsonl` (same as today).
- Current state: side panel + Main (single chart + summary) + Detail tabs (Chart/Heatmap/Table/Bar/Scatter/System/3D Flight/Explain).
- Constraint: no new crates/dependencies; keep changes isolated to UI layout/rendering; do not break polling, run selection, explain/flight/system panels.

## Approved Direction (B: Command Center)

### Main View Layout

```text
[ Status strip / cards ]
  Live runs | Visible runs | Active tab | Last update | Follow/Rescan hint

[ KPI cards row ]
  Reward/step | Best reward | Iterations | Env steps | Avg SPS | Crash rate | Eval reward | Entropy | Wall time

[ Chart card: Reward / step (large, primary) ]    [ Chart card: Policy loss ]
[ Chart card: Entropy ]                            [ Chart card: Eval reward (fallback: Crash rate) ]

[ Run leaderboard / status table (wide card) ]     [ Latest-values comparison card ]
```

### Behavior

- **Status strip:** computed from existing run state (`runs`, `visible`, active tab, `last_update`, `follow_live`). Shows live/stale/checked counts and last poll/update context. Uses compact card frames.
- **KPI row:** reuses existing KPI values/sparklines from `kpi_strip` logic but presents them as consistent dashboard tiles (label, value, small context/sparkline). No new metrics required.
- **Command-center charts (2x2):** fixed metrics for at-a-glance monitoring:
  1. `mean_reward_per_step` (primary)
  2. `policy_loss`
  3. `entropy`
  4. `eval_reward`, falling back to `crash_rate` when no visible eval data exists
  Each chart card shows title, latest value context, and uses existing plot semantics (x-axis mode, smoothing, log-y, best-so-far, eval/checkpoint markers, seed bands, run selection). Charts are rendered at a compact dashboard height.
- **Bottom row:**
  - Left: existing run summary/leaderboard table (status, iters, wall, env steps, SPS, final/best reward, crash, backend).
  - Right: compact latest-values comparison for visible runs (selected key metrics) to make multi-run comparison readable without switching tabs.
- **Detail view:** unchanged except it may reuse the extracted chart-render helper.
- **System monitor:** remains in System detail tab; Main keeps existing lightweight CPU/RAM status bar only.
- **Empty states:** clear messaging when no runs/visible data exist (“No visible runs — tick a run on the left” / “Waiting for telemetry data”).

## Visual / UX Notes

- Use consistent card frames (`egui::Frame`) with padding, subtle border/fill, and section headings.
- Establish hierarchy: status/KPIs first, primary chart largest, secondary charts equal, table/comparison last.
- Preserve existing color meanings (green live/good, amber stale/warn, red bad/crash) and run palette.
- Keep layout responsive within available width using `ui.columns`/horizontal wrapping; avoid clutter on narrower windows by stacking/wrapping cards.
- Avoid adding decorative motion; keep it functional and readable.

## Code Changes

### `rl_dash/src/panels_charts.rs`
- Extract chart rendering into a reusable helper (e.g. `metric_chart_panel` / `plot_metric_panel`) that takes metric key/label and desired height; reuse existing series/band/eval/checkpoint construction.
- Add `command_center_panel(&mut self, ui)` to render status strip, KPI cards, 2x2 chart grid, and bottom row.
- Add small helpers for card headers / latest-values comparison panel.
- Keep `plot_panel()` as a thin wrapper or reuse the helper for the Detail Chart tab.

### `rl_dash/src/app.rs`
- In `ViewMode::Main`, render `command_center_panel()` instead of only `plot_panel()`.
- Keep existing side panel, tab bar, detail tab switching, keyboard shortcuts, and polling behavior.
- Optionally factor a small status-strip helper if it keeps `ui()` readable.

### `rl_dash/src/main.rs` / other files
- No schema changes. Only touch if a small shared formatting/helper is needed (prefer local helpers).

## Risks / Mitigations

- **UI clutter/perf:** fixed 4 charts and compact heights; reuse existing downsampled/series logic and no extra polling.
- **Layout regressions:** keep Detail tabs unchanged and isolate new layout to Main view.
- **Missing eval data:** eval chart falls back to crash rate.

## Verification

- `cargo check -p rl_dash`
- Manual run: `cargo run -p rl_dash -- --runs runs` and confirm:
  - Main view shows status strip, KPI cards, 2x2 charts, leaderboard, comparison panel.
  - Side panel controls (metric-independent options, follow/rescan/select, filters) still work.
  - Detail tabs still render (Chart/Heatmap/Table/Bar/Scatter/System/3D Flight/Explain).
  - Empty/no-run state renders cleanly.
