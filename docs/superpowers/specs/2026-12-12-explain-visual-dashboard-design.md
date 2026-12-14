# Explain Tab Visual Dashboard — Design Spec

**Project:** ProjectRAPTORM86
**Date:** 2026-12-12
**Status:** Implemented (2026-12-12)
**Scope:** `rl_dash` Explain tab only. No telemetry, stream, model, or export-format
changes.

---

## 1. Intent and the why

The Explain tab currently answers "why did the UAV do that?" mostly in words:
an indented monospace concept tree, text rows for the concept summary, a text
list of notable decisions, and a text top-driver list. The one genuinely
visual surface is the attribution heatmap, plus the concept reliance line chart.

The operator-facing question is a chain: *this command happened → these
concepts carried the attribution → these raw channels produced those
concepts.* A reader has to reconstruct that chain from indentation today.

This change turns the Explain tab into a visual dashboard built on the data
that already ships: a drawn ontology tree per decision, ranked concept bars,
a clickable decision timeline, and the existing charts, with honest
source/fidelity labels preserved.

**Interpretation confirmed with the requester:** the drawn tree explains one
decision (one `(episode, rollout step, action dimension)` cell), not a
branching model of the policy. Episode-level navigation stays on the heatmap,
timeline, and phase grouping; there is no separate "policy decision tree".

---

## 2. What exists today

All data below is already collected; this design adds no storage.

- `HeatmapData` — `data[step][dim]` summed IG, `full[step][dim][channel]`,
  `feature_names`, `ig_steps`, `action_labels`, `row_steps`; IG is **complete
  per action dimension**, episode-mean baseline.
- `BoundOntology::attribute_series` / `ontology_view::card_tree` /
  `episode_summary` — concept roll-up with `net`, `magnitude`, `coverage`.
- `DecisionTrace` — top-k features per sampled step; **partial and joint over
  the taken action**, never per dimension.
- `notable_decisions(...)` — sorted, deduplicated entries for entropy spikes,
  conformance violations, and largest IG magnitudes; each carries
  `(iteration, rollout step, episode)` and a placeable flag.
- `concept_trend(...)` — per-iteration concept magnitude from traces.
- `episode_violations(...)` — iteration-safe violation joins.
- `export_report(...)` — Markdown/HTML audit (unchanged by this work).
- Existing widgets to keep: header toolbar, heatmap grid, counterfactual
  presets, violations trend lines, export button, `pending`/error states.

Current layout is a single vertical stack of collapsing sections with no
scroll container; tall content is clipped. The redesign replaces that stack.

---

## 3. Approaches considered

**A. Visual upgrades in place.** Keep the collapsible section stack; give each
text panel a chart/tree. Lowest risk, but the tab still reads as a form, and
the decision tree competes for width with everything below it. Rejected:
it does not deliver the "visual dashboard" the requester asked for.

**B. Visual dashboard (chosen).** One screen: a compact toolbar, an overview
strip of charts, a wide main area with the heatmap and the drawn decision tree
side by side, a decision timeline under it, and a collapsed Details section for
diagnostics. Responsive stacking below a width threshold. This puts the
decision chain at the centre and makes every existing surface visual where a
visual reading is better than text.

**C. Two-tier: dashboard shell now, inline charts later.** Delay the tree and
timeline; ship layout only. Rejected: the tree is the core request; a shell
without it would be an empty redesign.

---

## 4. Goals, non-goals, anti-goals

### Goals
1. Draw the ontology attribution chain for a selected decision as a readable
   node-link tree: root → concepts → sub-concepts → channels, with signed
   values and magnitude.
2. Make determinism and fidelity visible: every visual names its source
   (IG complete per dim vs trace partial/joint) and its coverage.
3. Convert the concept summary and top drivers into ranked bar charts; turn
   notable decisions into a clickable timeline chart.
4. Keep all values derived from stored data; add no numbers the run does not
   contain.
5. Keep the tab usable at 1024 px wide and in a short window (vertical
   scrolling, capped canvas height).

### Non-goals
- No metrics/frames/obs/stream schema changes; old runs must parse.
- No new crate dependency (egui painter + existing `egui_plot` only).
- No new attribution algorithm (no CART, SHAP, counterfactual tree).
- No PDF export, no 3D views for concepts.
- No per-step ontology time series; the tree is per selected step.
- No episode-level decision tree grouped by phase (navigation stays on
  heatmap/timeline).

### Anti-goals
- A graph that renders trace top-k as if it were a complete per-dimension
  chain, or vice versa.
- Colour as the only encoding of sign; numbers must carry it too.
- Values invented for unplaced or untraced steps.
- A canvas that silently clips deep branches or hides overflow without a
  count.

---

## 5. Layout

```
┌ Toolbar: run · checkpoint · ontology · iteration · episode · action dim · IG steps · [Compute] [Export] ┐
├ Overview strip                                                                                          ┤
│  Episode snapshot (steps/duration/outcome/phases)   Concept reliance trend (line, trace/partial)         │
│  Violations per rule (sparkline)                                                                        │
├ Main area — two columns when width ≥ 1000 px, stacked otherwise                                         ┤
│  ┌ Heatmap + legend ─────────────────────┐   ┌ Decision tree canvas ────────────────────────────┐     │
│  │ steps × action dim grid, click a cell │   │ ontology node-link tree for the selected cell     │     │
│  │ ── Concept summary bars (ranked) ─────│   │ dim switcher · IG/complete/coverage badge         │     │
│  └───────────────────────────────────────┘   │ empty / flat-channel fallback states              │     │
│                                              └───────────────────────────────────────────────────┘     │
├ Decision timeline (clickable markers: entropy · violation · magnitude)                                  ┤
├ Details (collapsed): Quick rationale bars · Counterfactual explorer · Violations list · Export status    ┤
└                                                                                                         ┘
```

The whole tab renders inside one vertical `ScrollArea`. Toolbar and overview
strip are compact (one wrapped row / one two-panel band). Details is a
collapsing section at the bottom so the dashboard stays focused.

### 5.1 Toolbar
Reuse the current header controls and ordering. Add no new inputs except the
dimension switcher in the tree panel (see 5.4), which writes the same
`action_dim` state the header combo shows.

### 5.2 Overview strip
- **Episode snapshot** (left): steps, simulated duration, outcome from flags,
  and phase counts. Derived by one shared pure helper
  (`explain/episode.rs: episode_overview(&[Sample])`) that the export report
  also uses, so the snapshot and the report cannot drift; shows
  "no replay frames" explicitly when absent.
- **Concept reliance trend** (right): the existing line chart, moved here.
  Header label keeps **"top-k trace, taken action (all dims) — partial"**.
- **Violations per rule**: keep the existing trend lines but constrain to a
  compact sparkline row; the full per-rule table stays in Details.

### 5.3 Heatmap and concept summary
- Grid unchanged in meaning: rows = rollout steps, columns = action dims.
  Keep cell colours, selection outline, and hover tooltip.
- Clicking a cell sets the **focus**: `(row, dim)` and syncs `action_dim`.
- Under the grid, the episode summary becomes **ranked horizontal bars**:
  one row per top-level concept, bar length = `magnitude / root.magnitude`,
  colour = sign of `net`, text = `label  net ±x.xxx  magnitude x.xxx  (coverage)`.
  Top 5 by magnitude, with "+N more concepts" labelled and expandable.
- Header keeps the exact fidelity line
  `integrated gradients, {ig_steps} steps, episode-mean baseline — {action} command, complete`.
- Unmapped channels remain a labelled warning line, not a bar.

### 5.4 Decision tree canvas (the core view)
**This panel is the decision card, drawn.** It replaces the text card rather
than sitting beside it: the current card's unique fields move into the panel
header so no operator-facing information is lost —
`Decision — episode {e}, rollout step {s}, {action} command, {phase}`,
`source: IG, {action} command: complete`, `policy: entropy … · μ[dim] …`
(or "not traced"), and the step's conformance lines. The panel therefore owns
what `render_decision_card` renders today; no separate text card is planned.

**Data:** `ontology_view::card_tree(heatmap, row, dim, bound)` for the
focused cell. If no cell is selected, the canvas shows "Click a heatmap cell
to explain a decision."

**Dimension switcher:** segmented control built from one helper,
`action_labels_for(heatmap)` — the heatmap's own `action_labels` when a
heatmap exists (including `action {n}` past the known four), otherwise the
built-in four via `action_label`. The header combo uses the same helper, so
tree, heatmap, and report never disagree structurally. Changing the
dimension updates the focus, header combo, and concept summary together.

**Layout algorithm (pure, testable):**
1. Build the node list from the `AttributionTree` root (root excluded from
   drawing; its children are the top concepts).
2. Left-to-right layered layout: depth = x layer; leaves stacked vertically
   in declaration order; each parent centred on its children.
3. Node size from text metrics with a minimum; channel leaves are small
   pills. Long labels ellipsized at 28 chars with full label in tooltip.
4. Compute a uniform scale to fit available width; if the tree is wider than
   the canvas, the canvas gets a horizontal scrollbar rather than scaling
   text below readability. Vertical extent is in a capped (~460 px)
   `ScrollArea` with a count of hidden rows if clipped.

**Encoding:**
- Node fill: diverging colour by signed `net` (green-leaning positive,
  red-leaning negative), text always shows the signed number and `magnitude`.
- Edge width: proportional to child `magnitude` share of root (1–6 px).
- Edge colour: parent-child net sign, low alpha.
- Coverage: node badge `complete` / `partial (n/m)`; root badge mirrors the
  tree's coverage.

**Interaction:** click a node to focus its subtree (dim others; click again or
"Show all" to clear). Hover shows label, net, magnitude, coverage. No
free-form pan/zoom in v1; fit + scroll only. Keyboard: the canvas is focusable
and arrow keys move focus between siblings (nice-to-have; builder may defer
if it risks the plan).

**Fallbacks (honest, never substituted):**
- Heatmap not computed → "Compute the heatmap to see the attribution tree."
- No ontology bound → flat **channel attribution bars** from
  `full[row][dim]` with `feature_names`, labelled
  "no ontology bound — flat channel attribution (IG, complete per dim)".
- No attribution vector for the cell → explicit "no stored attribution."

### 5.5 Decision timeline
Convert the Notable Decisions list into a **lane chart**. The chart and the
text fallback list render the **same entries** from one call to
`notable_decisions(..., top_n = 5)` (one shared constant), so a marker never
exists without a row and vice versa:
- x = rollout step (with iteration shown on hover and in ticks when the entry
  came from a different iteration), lanes = entropy spike / violation /
  magnitude.
- Markers are clickable; a placeable marker sets the focus cell (jumping the
  tree). An unplaceable entry keeps the current behaviour: labelled
  `unplaced (iteration i, step s)` and not clickable into a guessed cell.
- Source label: "trace (partial, joint) · IG (complete per dim)" according to
  the marker kinds present.
- Keep the text list as an expandable fallback under the chart for
  accessibility and copyability.

### 5.6 Details section
Collapsed by default, contains:
- **Quick rationale bars** — top drivers for the traced sample matching the
  focused step `(iteration, step)`, else the newest traced sample with a step
  selector. Mini horizontal bars, signed, with the exact feature names.
  Label **"top-k trace, taken action (all dims) — partial"**.
- Counterfactual explorer (unchanged).
- Full violations table (rule, severity, description, latest step).
- Export row and status (unchanged behaviour, unchanged report format).

---

## 6. Selection and state

Add to `ExplainTab`:
- `focus: Option<Focus>` where `Focus { row: usize, dim: usize }` replaces
  `selected_cell` (same meaning, extended to drive the summary and tree).
  `selected_cell` may be kept as an alias during implementation.
- `tree_view: TreeViewState { collapsed: BTreeSet<node_id>, hidden_count,
  scroll offset }` — per-focus collapse state keyed by a deterministic node
  path id.
- `tree_layout_cache: Option<(FocusKey, TreeScene)>` where `TreeScene` is the
  pure layout result (node rects, edges, labels) for the current focus,
  heatmap generation, and ontology binding. Invalidate on new heatmap result,
  episode change, action dim change, or ontology rebind.

Focus changes from: heatmap click, timeline marker click, dimension switcher,
episode switch (clears focus), and a fresh heatmap result (clears focus).

---

## 7. Data fidelity rules (binding)

- IG visuals (tree, summary bars, Decision Appendix references) are
  **complete per action dimension** and always carry the action name and the
  IG step count.
- Trace visuals (reliance trend, quick rationale bars) are **partial and
  joint over the taken action** and always carry that label.
- No visual mixes the two in one encoding. If a trace step has no IG cell,
  say so; do not substitute.
- Unplaced entries and missing sidecars keep their current explicit
  messages; no invented coordinates, values, or iterations.
- Determinism: layout, ordering (declaration order; magnitude desc with id
  tie-break), and label generation are stable for identical inputs. No
  wall-clock timestamps anywhere in the UI state used by export.

---

## 8. Accessibility and usability

- Colour is never the only sign channel: every value is printed.
- Minimum text size stays at egui defaults; no text scaled below 11 px.
- Hover information is duplicated in labels or the Details section.
- Selections have a visible outline, not only a colour shift.
- At narrow widths (< 1000 px) the main columns stack: tree above heatmap or
  heatmap above tree, both full width; the details section remains below.

---

## 9. Modules and files

- `rl_dash/src/explain.rs` — layout shell, toolbar, overview strip, heatmap,
  focus/state wiring, Details section; thin render functions calling the
  modules below.
- `rl_dash/src/explain/tree_view.rs` (new) — pure tree layout
  (`layout_tree(&AttributionTree, constraints) -> TreeScene`), scene→painter
  rendering, hit-testing, fallback flat bars. Unit tests on layout.
- `rl_dash/src/explain/charts.rs` (new) — ranked concept bars, quick-driver
  bars, timeline lane builder and hit-testing. Unit tests on scale/mapping.
- `rl_dash/src/explain/episode.rs` (new) — `episode_overview` (steps,
  duration, outcome, phase counts) shared by the snapshot and the report.
- `rl_dash/src/explain/ontology_view.rs` — unchanged data helpers; may gain a
  `concept_bars(tree, n)` pure helper.
- `rl_dash/src/explain/narrative.rs` — one small refactor to consume
  `episode_overview` for its Overview section. Report bytes must not change
  (asserted by the existing byte-identical and section tests).
- `rl_dash/src/explain/provenance.rs` — untouched.
- No `rl_agent` changes.

---

## 10. Testing

- Pure layout tests: layered ordering, no node overlap at minimum width,
  parent centring, scale-to-fit bounds, deterministic output for identical
  input, collapsed subtrees omitted from the scene with a hidden count.
- Encoding tests: bar length ratio = magnitude share; sign mapping from net;
  edge width clamped 1–6 px.
- Interaction tests: heatmap cell → focus → tree scene for the right
  `(row, dim)`; dimension switch changes focus and summary; timeline marker
  → placeable focus or unplaced label; empty states render their message.
- Fidelity tests: trace visuals contain the partial/joint label; IG visuals
  contain "complete"; no code path renders trace data in the tree.
- Widget tests where cheap: existing `egui` unit-test patterns for labels;
  no pixel snapshots.
- Consistency tests: `episode_overview` output matches what the report's
  Overview section prints (same steps/duration/outcome/phase counts); the
  dimension helper returns the heatmap's labels past four dims and the
  built-in four otherwise; the timeline chart and fallback list derive from
  the same entry vec.
- Whole gate: `cargo fmt --all --check`, clippy for `rl_agent` (both feature
  sets) and `rl_dash` with `-D warnings`, all three test commands.

---

## 11. Risks and open items (left to the builder)

- **Tree width.** 35 channels across ~4 top concepts can exceed the canvas.
  Mitigation: horizontal scroll plus ellipsis; builder decides the exact
  breakpoint and whether to default-collapse depths > 2.
- **Timeline x-axis with iterations.** Entries can come from different
  iterations; the builder picks the mapping (rollout step with iteration in
  the hover/label, or per-iteration lanes). Default: rollout step, iteration
  on hover, and an iteration tick when it changes within the episode.
- **Quick rationale sample selection.** Default: sample matching the focused
  step, else the newest sample; builder may add a step picker if it fits.
- **Layout cache vs recompute.** Node counts are small (~50); the builder may
  skip the cache if profiling shows no win.
- **Keyboard navigation** on the canvas is nice-to-have and may be deferred.
- **Existing `selected_cell` semantics** are preserved for the export and
  the (drawn) card; the builder keeps them working while adding `focus`.
- **Resolved calls** (were open, now decided): the decision card becomes the
  tree panel's header rather than a second panel; action labels come from
  `action_labels_for(heatmap)` everywhere; timeline chart and list share one
  top-5 entry set; `episode_overview` is shared with the report and its
  bytes are pinned by test.

---

## 12. Rollout

One feature branch, one plan, staged commits:
1. Pure layout/encoding modules + tests (no UI wiring).
2. Dashboard shell: scroll container, toolbar, overview strip, responsive
   split, focus state.
3. Tree canvas rendering and fallbacks.
4. Concept bars, timeline, Details consolidation.
5. Docs update (explainability guide) and final gate.

No telemetry, checkpoint, or report-format changes at any stage.
