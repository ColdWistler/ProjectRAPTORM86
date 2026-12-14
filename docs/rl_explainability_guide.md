# Decision Tracing & Explainability Guide

> New in **0.3.0**. Everything here ships in the release; the limitations at the
> end are the ones that are genuinely still open.

This guide covers the four pieces that answer "*why did the policy do that?*":

| Piece | Where it lives | When it runs |
|---|---|---|
| **Decision trace** | `rl_agent` → telemetry v2 in `metrics.jsonl` | every training iteration, <1% overhead |
| **Conformance guidelines** | `rl_agent::guidelines`, TOML files | every rollout step, live in the trainer |
| **Observation sidecar** | stream v3, `runs/<id>/obs.bin` | every step the stream is on |
| **Attribution engine** | `rl_agent::explain`, cargo feature `explain` | on demand, after the run |

The trainer records *what happened*; the dashboard (`rl_dash` Explain tab) and the
engine explain it. Everything joins on **`(episode, step)`** — never on an array
index, because frames and observations arrive over lossy, bounded channels.

---

## 1. Decision trace

Each training iteration appends a record to `runs/<run_id>/metrics.jsonl`. When
tracing is on (the default) that record carries a `decision_trace` object:

```json
"decision_trace": {
  "sample_steps":        [0, 512, 1024, 1536, 2047],
  "sample_episodes":     [0, 0, 0, 1, 1],
  "sample_episode_steps":[0, 512, 1024, 0, 511],
  "topk_features":       [[[5, 0.42], [3, 0.31], ...], ...],
  "entropy_per_step":    [1.20, 1.18, ...],
  "action_stats":        [[0.11, 0.03, 0.02, 0.09, -1.9, -2.0, ...], ...],
  "method": "grad_input",
  "obs_dim": 19
}
```

- **`sample_steps`** is the rollout-global step index.
- **`sample_episodes` / `sample_episode_steps`** identify which episode, and the
  **0-based step within that episode**. The two differ as soon as an episode
  starts partway through a rollout — the last two rows above show an episode
  beginning at rollout step 1536. A frame replay joins on
  `(episode, sample_steps)`, because a frame records the rollout step it was
  captured at; the episode-relative step is what a reader reports to a human.
- **`topk_features[i]`** is the top-k `(feature index, gradient×input)` pairs for
  sample `i`, descending by absolute value. Feature indices are offsets into the
  observation vector; `run.json` carries their names.
- **`action_stats`** is the policy distribution in the action's own units:
  PPO/A2C `[μ(4), log σ(4)]`, SAC `[μ(4), σ(4)]`, TD3 `[μ(4), 0(4)]`, D3QN the
  Q-values of the four output heads.

### It describes the policy that acted

The trace is computed **before** `agent.update`, not after. This was a real bug
(in the pre-0.3.0 history the trace was taken after the update, so it explained a
policy that had already moved on) and it is now guarded by
`trainer::tests::decision_trace_runs_before_the_update`.

### Flags

```
--no-trace            disable per-iteration decision tracing   (default ON)
--trace-samples N     rollout steps sampled per iteration      (default 5)
--trace-top-k K       salient features kept per sample         (default 5)
```

Sampling spreads `min(N, rollout_steps)` indices evenly, so `--rollout 4` with the
default five samples no longer divides by zero.

Read the newest trace off a finished run:

```bash
jq -c 'select(.decision_trace) | .decision_trace.sample_episodes' runs/<run_id>/metrics.jsonl | tail -1
```

---

## 2. Conformance guidelines

Rules are authored in TOML and evaluated against `stream::Frame` fields on **every
rollout step**, live in the trainer — not retro-fitted afterwards.

```toml
# rl_agent/guidelines/default.toml

[[rule]]
id = "bank-near-terrain"
severity = "critical"
description = "No steep bank below 100 m AGL"
all = [
  { metric = "agl", op = "less", value = 100.0 },
  { metric = "roll", op = "abs_greater", value = 0.5236 },
]

[[rule]]
id = "stall-margin"
severity = "warning"
description = "AoA above 15 degrees (0.26 rad)"
all = [
  { metric = "alpha", op = "greater", value = 0.26 },
]
```

### Rule schema

| Field | Values |
|---|---|
| `id` | unique rule name, reported with every violation |
| `severity` | `info` \| `warning` \| `critical` |
| `description` | human text, surfaced in telemetry and reports |
| `all` | conditions that must **all** hold (AND) |
| `any` | conditions of which **at least one** must hold (OR); empty = no extra constraint |

A condition is `{ metric, op, value }`. The operators are:

| `op` | Meaning |
|---|---|
| `less` | `metric < value` |
| `greater` | `metric > value` |
| `abs_less` | `\|metric\| < value` |
| `abs_greater` | `\|metric\| > value` |

**Valid metrics** (whitelisted, mapped to `Frame` fields): `sim_time`, `north`,
`east`, `altitude`, `agl`, `airspeed`, `alpha`, `beta`, `roll`, `pitch`, `yaw`,
`p`, `q`, `r`, `throttle`, `elevator_deg`, `aileron_deg`, `rudder_deg`,
`g_load`, `phase`, `reward`, `baro_altitude`, `airspeed_indicated`.

A rule naming a metric that is not on that list **fails at load time with the
rule id and metric**, and a rule with no conditions is rejected too. Nothing is
silently skipped — a typo'd rule is a loud error, not a quiet no-op.

### Flags and defaults

```
--guidelines PATH     TOML file with conformance rules
                      (default: guidelines/default.toml, if it exists)
--guidelines ""       disable the checks entirely
```

### What lands in telemetry

Each iteration's `metrics.jsonl` record gains a `conformance` block: the rule
catalog (id, severity, description), `violations_per_rule` counts, and the
`violating_steps` list. Runs without it read "No conformance data in this run."
rather than a fabricated zero.

---

## 3. Observation sidecar (stream v3)

A frame says *where the aircraft was*; it does not say *what the policy saw*.
Stream v3 records the **post-normalization observation vector the policy actually
consumed**, keyed by `(episode, step)`.

Written into `runs/<run_id>/` whenever `--stream on` (the default):

```
obs.bin                  fixed-size ring of post-normalization observations
obs_head.bin             little-endian u64 write cursor into obs.bin
episodes/ep_NNNNNN.obs.f32   observations for that episode, keyed (episode, step)
```

Observations are drained **alongside** frames from the same bounded channel, so a
burst cannot fill an 8192-slot buffer and drop records, and the in-flight episode
is chosen by the *observation's own* episode field rather than the frame's.

**The frame layout is unchanged** — still 160 bytes, 41 fields, identical offsets.
`stream.json` now also publishes `obs_dim`, `obs_bytes_per_frame` and
`obs_ring_slots`. Both readers (`rl_dash` and the Godot panel) accept v2 and v3
manifests, so old runs keep working.

---

## 4. The Explain tab (`rl_dash`)

Open the dashboard, pick a run, switch to the **Explain** tab:

```bash
cargo run -p rl_dash --release          # watches ./runs
```

Selecting an iteration selects the newest trace; selecting an episode selects the
first stored replay.

The tab is a **visual dashboard**: a toolbar, an overview strip, a wide main area,
a decision timeline, and a collapsed **Details** section. Everything sits inside
one vertical scroll area. Above 1000 px the heatmap and the drawn decision tree sit
side by side; below that they stack, each full width.

Clicking a heatmap cell focuses a decision for the tree and the concept bars.

### Toolbar

The wrapped toolbar carries run, checkpoint directory, ontology path, iteration,
episode, action dimension, IG steps, **Compute Heatmap**, and **Export Report**. A
successful ontology bind is reported as `Ontology bound: <version> (N channels)`; a
bind failure is shown in full instead of a guessed tree. The Compute button names
the missing prerequisite (checkpoint or obs sidecar) rather than sitting enabled
and doing nothing.

### Overview strip

- **Episode snapshot** — one line: `N steps · S s · outcome · phases a/b/c`, from
  the loaded replay frames. No replay frames says so explicitly.
- **Concept reliance trend** — one line per top-level concept across iterations,
  from the summed trace-sample magnitude per concept, normalized by sample count.
  Labelled **top-k trace, taken action (all dims) — partial**; a run with no traces
  says so.
- **Violations in this episode** — a ranked bar per rule with how many times it
  fired, plus the total. No violations says so. This renders **what
  `metrics.jsonl` recorded** — see the limitations.

### Attribution heatmap

Integrated-gradients attribution over the observation for **each action
dimension**: rows are episode steps, columns are the action dimensions. With the
default policy those are `Roll`, `Pitch`, `Yaw`, `Throttle`; a wider policy uses
its own labels, and dimensions past the fourth are `action {n}`. Click a cell to
focus that `(step, dimension)` decision for the tree and concept bars.

The engine is loaded and run on a **worker thread** — Burn tensors are not `Send`,
so a `Result` message is the only thing that crosses the thread boundary. A
failure clears the `computing` flag and reports the error, which is why the button
can no longer wedge itself permanently.

It needs two things, and says which one is missing:

- a **checkpoint directory** (seeded from the run's manifest, editable), and
- a run recorded with the **observation sidecar** (stream v3).

Runs recorded before v3 or with `--stream off` get an explicit "no obs sidecar"
message — never a substituted computation.

### Concept summary bars

Under the heatmap, for the selected action dimension:

- Each leaf's `magnitude` is summed across every computed step, rolled up the tree,
  and the top-level concepts are ranked.
- The top five render as horizontal bars: length = share of root magnitude, colour =
  sign of `net`, text = `label  net ±x.xxx  magnitude x.xxx  (coverage)`.
- **+N more concepts** expands the remaining bars. Unmapped channels are listed as a
  labelled warning, not a bar.
- Fidelity line: `integrated gradients, {ig_steps} steps, episode-mean baseline —
  {action} command, complete`.
- Source/fidelity: **IG, complete per action dimension, episode-mean baseline**.

### Ontology

The Explain tab includes an **Ontology** path field (default `embedded`).
- `embedded` loads the built-in `uav.ontology.v1` tree (`rl_agent/ontology/uav.toml`).
- Any other value is treated as a TOML path; if the path is invalid the error is
  shown and the flat channel list is displayed instead of a guessed tree.
- The default ontology has two contracts: **19 avionics channels** or **35 avionics+
  mission channels**. Binding is contract-aware: exactly the 19 avionics names →
  avionics contract; exactly the 19 + 16 mission names → avionics + mission contract.
  Any other cardinality or a mismatched channel-to-node assignment produces a loud
  error naming the offending channel and node id.
- When feature names are absent from a run, the flat channel list is rendered instead
  of a guessed tree — no silent fallback to an unnamed hierarchy.

### Decision tree canvas

This is the **decision card, drawn**. Clicking a heatmap cell (or a placeable
timeline marker) selects `(row step, action dimension)`; the panel header keeps
the card's fields:

- `Decision — episode {e}, step {s}, {action} command`, then a line with episode,
  rollout step, action, and phase (known, `phase none`, or unknown when no replay
  frame exists).
- `source: IG, {action} command: complete`.
- `policy: entropy … · μ[{action}] …`, or `policy: not traced`.
- The step's conformance lines, with rule severity and description from the catalog.

A segmented **dimension switcher** uses the same labels as the heatmap and the
toolbar. Changing it moves the focus, header combo, and concept summary together.

Layout and encoding:

- The root is excluded; its children are the top concepts. Left-to-right layered
  layout: depth is the x layer, leaves stack vertically in declaration order, and
  parents centre on their children.
- Long labels are ellipsized at 28 characters; hovering a node prints the full
  label, net, magnitude, and coverage underneath the tree.
- Fill colour is diverging by signed `net`; the signed `net` and `magnitude` are
  always printed, so colour is never the only sign channel. Edge width is
  proportional to the child's magnitude share (1–6 px) and edge colour follows the
  parent–child net sign at low alpha.
- Coverage shows as a `complete` / `partial (n/m)` badge per node.
- Clicking a node collapses or expands its subtree. **Show all** clears the
  collapse state; `{n} hidden by collapsed branches` reports anything hidden, so a
  branch never disappears without a count.
- The tree fits the available width, gets a horizontal scrollbar when wider, and
  sits in a vertical scroll area capped at 460 px.
- Source/fidelity: **IG, complete per dimension**.

Fallbacks are explicit and never substituted:

- No cell focused → `Click a heatmap cell to explain a decision.`
- Heatmap not computed → `Compute the heatmap to see the attribution tree.`
- No ontology bound → flat **channel attribution bars** from the focused cell's
  per-channel vector, labelled `no ontology bound — flat channel attribution (IG,
  complete per dim)`.
- No attribution for that cell → `no stored attribution for this cell`.

### Decision timeline

The notable-decisions chart has three lanes: **entropy**, **violation**, and **IG
magnitude**. x is the rollout step. Markers are clickable: a placeable marker sets
the focus and jumps the tree. Unplaceable entries are never drawn into a guessed
cell; the expandable **entries** list below the chart shows them as weak labels
with `unplaced (iteration i, step s)` and their iteration/rollout step.

The chart and the list render the **same five entries** from one
`notable_decisions` call (`NOTABLE_TOP_N = 5`), so a marker and a row always agree.
Sources are labelled **trace (partial, joint) · IG (complete per dim)** according
to the marker kinds present. Entries are the selected iteration's entropy spikes,
iteration-keyed conformance violations, and the largest IG concept magnitudes for
the selected dimension:

- **Entropy spikes** — from the *selected iteration's* `DecisionTrace`, filtered to
  `sample_episodes == selected episode`, using `entropy > 2× mean`. The entry keeps
  the trace's `sample_episodes` and `sample_steps` (rollout step). It opens a cell
  only when a heatmap row with that `(episode, rollout step)` exists.
- **Conformance violations** — the record's `iteration` is part of the key. A
  violation `(step, rule)` in the record for iteration *i* joins to a frame with
  `frame.iteration == i && frame.step == step`; the matching frame's `episode`
  selects the episode. Filtering on `step` alone is forbidden because rollout step
  numbers restart each iteration.
- **Largest concept magnitudes** — the top N steps by root magnitude for the
  selected dimension, when the heatmap is computed.
- Source/fidelity: entries derived from trace (partial, joint) or IG (complete per
  dim); unplaceable entries are labelled with iteration/step, never guessed.

### Details (collapsed)

Collapsed by default:

- **Quick Rationale bars** — the traced sample nearest the focused step, else the
  newest sample. Signed horizontal bars with the exact feature names, plus entropy
  and the policy mean/log σ. Labelled **top-k trace, taken action (all dims) —
  partial**. Instant; telemetry already in memory, no engine.
- **Counterfactual explorer** — patch channels of a stored observation and compare
  the policy mean before and after. Two presets ship:
  - **Zero control surface deflections** — writes a normalized `0`, the channel's
    running **mean**, not a literal zero deflection. The label says so because the
    distinction is invisible raw.
  - **Zero mission features** — zeroes the mission channels. On an avionics run it
    says the run has no mission channels instead of silently comparing the policy
    against itself.

  There is no per-channel edit UI yet; the presets are what ships.
- **Violations** — the full per-rule trend lines plus the latest violating steps,
  each labelled with its severity and description. This renders **what
  `metrics.jsonl` recorded** — see the limitations.
- **Export status** — the last export result, if any.

### Export

**Export Report** writes a Markdown and an HTML decision audit for the selected
episode:

```
runs/<run_id>/explain/ep_NNNNNN.md
runs/<run_id>/explain/ep_NNNNNN.html
```

The report contains five sections (rendered in order):

- **`## Provenance`** — run id, git commit, checkpoint directory + digest,
  ontology version + content hash, episode, action dimension, and one `SourceProvenance`
  entry per source used. No wall-clock generation time; stable and sorted so two exports
  of the same inputs are byte-identical.
- **`## Concept Summary`** — the ranked concept summary (magnitude, net, coverage).
  If the heatmap has not been computed, an explicit line says "compute the heatmap
  first; this run has no stored attributions".
- **`## Decision Appendix`** — for notable steps, the concept tree as nested Markdown
  bullets with net/magnitude. Uses the same `AttributionTree` values as the drawn
  decision tree.
- **`## Limitations`** — attribution is not causation; top-k traces are partial and
  joint over the taken action; the report supports assurance review but does not
  certify the policy.
- **Trace-vs-IG source disclosure** — each section labels its source: the trace is
  "top-k trace, taken action (all dims), partial"; IG is "IG, <action> command:
  complete". Mixed reports list both sources explicitly; the provenance block records
  the per-source baseline and coverage.
- **Byte-identical guarantee** — no generation timestamp in the body, deterministic
  node ordering, sorted provenance, and FNV-1a hashes stable across runs. Two exports
  of identical inputs produce byte-identical output.

The conformance section still has rules sorted by id — so two runs with the same
violations produce byte-identical reports.

---

## 5. Attribution engine (`rl_agent::explain`)

Behind the `explain` cargo feature:

```bash
cargo test -p rl_agent --features explain -q
cargo clippy -p rl_agent --all-targets --features explain -- -D warnings
```

| API | What it returns |
|---|---|
| `Engine::load(dir)` | loads a checkpoint; **rejects an unsupported observation width with the width in the message** |
| `saliency(obs, dim)` | gradient×input per feature, for one action dimension |
| `integrated_gradients(obs, dim, steps)` | IG attributions for one action dimension |
| `counterfactual(obs, patches)` | the policy mean after patching channels (before/after) |
| `normalized_saliency` / `normalized_ig` / `normalized_counterfactual` | the same in **normalized** space, for values already stored in `obs.bin` |

**`dim` selects which action dimension is explained.** This is deliberate: for a
Gaussian policy, `log π(a|s)` is constant in the observation, so attributing a
*fixed* action yields an exactly-zero gradient. These methods attribute the
**per-action-dimension policy mean**, which is the same target the IG heatmap uses.

Two numeric tests assert real numbers rather than `is_finite()`: a
finite-difference check of the gradient and an integrated-gradients completeness
check.

---

## 6. Known limitations

These ship as-is in 0.3.0. Nothing here is claimed to work.

- **Attribution is not causation.** Correlation from attribution does not imply
  causal effect; the report supports assurance review but does not certify the policy.
- **Heavy attribution needs a recorded observation sidecar.** Runs recorded
  before stream v3, or with `--stream off`, have no `obs.bin`; the Explain tab
  says so explicitly.
- **The dashboard does not re-check old runs against guidelines.**
  `Guidelines::evaluate` reads only `stream::Frame` fields, so it can be pointed
  at any old `frames.bin` — as an API. No dashboard control invokes it, so the
  Violations panel renders what `metrics.jsonl` recorded. A retroactive
  "re-check this old run" control is a follow-up.
- **The heatmap is an episode summary; the tree explains one step.** The heatmap
  renders one summed cell per `(episode step, action dimension)`, with hover
  tooltips showing the stored cell value and the concept roll-up. The drawn tree
  explains the selected step only; there is no per-step concept time series yet.
- **The engine uses the run's final normalizer.** Raw-unit counterfactuals use the
  final statistics; stored observations are already normalized, so IG and saliency
  on them are exact.
- **KernelSHAP, CART surrogates, and PDF export are not implemented.**
- **No per-channel counterfactual edit UI** — presets only.
- **The IG heatmap's latency budget is not asserted by a test.** It is known to
  run on a worker thread and known to be correct, but no test asserts a
  wall-clock bound.
- **Top-k traces are partial and joint over the taken action.** They are never
  per-dimension and should not be rendered or exported as complete attribution.

---

## See also

- [`docs/rl_agent_guide.md`](rl_agent_guide.md) — full CLI reference, telemetry
  schema, stream layout
- [`docs/superpowers/specs/2026-12-04-rl-decision-tracing-design.md`](superpowers/specs/2026-12-04-rl-decision-tracing-design.md) — the design this implements
- [`CHANGELOG.md`](../CHANGELOG.md) §0.3.0 — what changed in the release