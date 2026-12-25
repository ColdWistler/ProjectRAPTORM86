# Airport Mission Scenario — Spec-Compliance Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring commit `aa272f8` (§7 airport mission scenario) into compliance with the v0.5.0 design spec so airport phases are reachable, evaluated, flown by a heuristic, and genuinely tested.

**Architecture:** Add a typed scenario kind to `MissionScenario`, drive `MissionEnvironment::step` from it (not from `id.contains("airport")`), expose a separate `airport_scenarios()` suite behind `--mission-suite airport`, unify phase-index encoding in one helper, implement AGL/vertical-speed/footprint/dwell touchdown on a deterministic origin grid, and add real Rust tests as the verification harness.

**Tech Stack:** Rust (`flight_core`, `rl_agent`), Godot GDScript (`godot/tests/`), cargo test / cargo clippy / cargo fmt.

**Spec:** `docs/superpowers/specs/2026-12-20-terrain-world-0.5.0-design.md` §7 (lines 122-150) and Verification (lines 154-163).

**Issues:** #57 (tracking), #51, #52, #53, #54, #55, #56.

## Global Constraints

- `MISSION_FEATURE_DIM == 16` and `MISSION_OBS_DIM == 35` unchanged; no contract version bump; no checkpoint invalidation.
- Skyhook encoding (0/1/2 for Outbound/Capture/Return) unchanged; `Capture`'s cable-tension logic untouched.
- `default_scenarios()` stays exactly 30 spread scenarios; `imitate.rs` BC dataset untouched.
- Airport scenarios are opt-in only, never in `default_scenarios()`.
- Everything seed-deterministic; airport headless terrain is fixed and seed-independent.
- `main_menu.gd` (§8 UI) is on the user's stash — do not edit it.

## Review Focus

Five failure modes the review found that no current test exercises; each has a pinned test below:

1. **Dead feature / unreachable branches** — no scenario activates `Approach`/`Landing`. → Task 1 `airport_scenarios` + CLI test, Task 6 Rust opt-in test.
2. **Crash landing accepted as touchdown** — high sink rate or outside runway footprint currently completes. → Task 3 touchdown rejection tests.
3. **Skyhook regression from phase re-indexing** — `Done` silently re-indexed in `stats.rs`. → Task 2 compatibility test.
4. **Eval misreports airport success** — `run_eval_suite` hardcodes `CapturedAndReturned`. → Task 5 scenario-aware eval test.
5. **Vacuous or crashing validation** — `validate_mission.gd` calls nonexistent `place_props`. → Task 6 Godot gate test / deletion.

---

### Task 1: Typed opt-in scenario mode + `airport_scenarios()` + CLI flag (#51)

**Files:**
- Modify: `flight_core/src/mission.rs:130-144` (`MissionScenario`), `flight_core/src/lib.rs` (exports)
- Modify: `rl_agent/src/eval.rs:10-46` (`default_scenarios`), `rl_agent/src/main.rs:225-245` and `:513-520`
- Test: `flight_core/src/mission.rs` tests module, `rl_agent/src/eval.rs` tests module

**Interfaces:**
- Produces: `pub enum MissionKind { Skyhook, Airport }` with `#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]`, `#[serde(rename_all = "snake_case")]`, `#[default] Skyhook`; `MissionScenario { ..., #[serde(default)] pub kind: MissionKind }`; `pub fn airport_scenarios() -> Vec<MissionScenario>` in `rl_agent/src/eval.rs`; `--mission-suite default|airport` CLI key in `rl_agent/src/main.rs`.

- [ ] **Step 1: Write failing tests** in `flight_core/src/mission.rs` tests and `rl_agent/src/eval.rs` tests:
  - `airport_scenario_kind_is_opt_in`: default `MissionScenario::default().kind == MissionKind::Skyhook`; `MissionScenario { kind: MissionKind::Airport, .. }` round-trips through serde JSON.
  - `airport_scenarios_are_separate_from_default`: `airport_scenarios().len() > 0`, every `s.kind == MissionKind::Airport`, every `s.id != "exam_*"`, and `default_scenarios()` still has `EXAM_SCENARIOS == 30` with `kind == Skyhook`.
- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p flight_core --lib mission:: && cargo test -p rl_agent --lib eval::`
Expected: FAIL with unresolved `MissionKind` / `airport_scenarios`.

- [ ] **Step 3: Implement `MissionKind` field on `MissionScenario`** with `#[serde(default)]` so existing scenario JSON files deserialize unchanged; add `airport_scenarios()` with runway-aligned origin-apron gates (`id: "airport_NNN"`, `kind: Airport`, `initial_phase: Outbound`).
- [ ] **Step 4: Add `mission-suite` to `rl_agent/src/main.rs`** allowed-keys array (line ~225) and to `--mode eval-suite` scenario selection (line ~513): `default` → `default_scenarios()`, `airport` → `airport_scenarios()`, `None` → `default_scenarios()`; reject unknown values with a clear error.
- [ ] **Step 5: Run tests to verify pass**

Run: `cargo test -p flight_core --lib mission:: && cargo test -p rl_agent --lib eval::`
Expected: PASS, including existing "exactly 30 spread scenarios" test.

- [ ] **Step 6: Replace all `self.scenario.id.contains("airport")` checks** in `flight_core/src/mission.rs` with `self.scenario.kind == MissionKind::Airport`.
- [ ] **Step 7: Commit**

```bash
git add flight_core/src/mission.rs flight_core/src/lib.rs rl_agent/src/eval.rs rl_agent/src/main.rs
git commit -m "feat(mission): typed opt-in airport scenario kind, airport_scenarios(), --mission-suite"
```

---

### Task 2: Unify phase-index encoding & restore skyhook stats compatibility (#53)

**Files:**
- Modify: `flight_core/src/mission.rs:902` (feature `phase` match)
- Modify: `rl_agent/src/learned_gate.rs:27-50`, `rl_agent/src/selector.rs:23-31`, `rl_agent/src/stream.rs:263-270`, `rl_agent/src/trainer/stats.rs:253-261`
- Test: `rl_agent/src/learned_gate.rs` tests module, `rl_agent/src/trainer/stats.rs` tests module

**Interfaces:**
- Produces: `flight_core::mission_phase_index(p: MissionPhase) -> usize` (builder call, single source of truth). Fixed values: `Outbound => 0, Capture => 1, Return => 2, Done => 2` (preserve skyhook and existing checkpoints), `Approach => 3, Landing => 4` (scenario-scoped, no collision with 0/1/2). `phase_from_idx`/`idx_from_phase` in `rl_agent/src/learned_gate.rs` wrap this helper; `PHASE_LABELS: [&str; 5] = ["outbound", "capture", "return", "approach", "landing"]` is indexed by `mission_phase_index` (Done shares Return's index 2, matching skyhook).

- [ ] **Step 1: Write failing compatibility test** in `rl_agent/src/learned_gate.rs` tests:
  - `phase_indices_match_across_all_encoders`: for every `MissionPhase` variant, `idx_from_phase(p) == flight_core::mission_phase_index(p)`, `phase_from_idx(idx_from_phase(p)) == p` for distinct phases (Outbound/Capture/Return/Approach/Landing), `Frame::apply_mission` writes the same index, and `trainer::stats::phase_index` agrees; `Outbound=0, Capture=1, Return=2` unchanged; `Done` keeps skyhook index 2.
- [ ] **Step 2: Run test to verify failure**

Run: `cargo test -p rl_agent --lib phase_indices_match_across_all_encoders`
Expected: FAIL on current mismatched encodings.

- [ ] **Step 3: Add `mission_phase_index` in `flight_core/src/mission.rs`**, export in `lib.rs`, replace the hardcoded feature `phase` match (line ~902) with `mission_phase_index(self.phase) as f64`.
- [ ] **Step 4: Update all four `rl_agent` mapping sites** to call `mission_phase_index`, and restore `stats.rs` to `Return | Done => 2` (no skyhook `Done` re-index).
- [ ] **Step 5: Run tests to verify pass**

Run: `cargo test -p flight_core -p rl_agent --lib`
Expected: PASS, zero regressions in skyhook tests.

- [ ] **Step 6: Commit**

```bash
git add flight_core/src/mission.rs flight_core/src/lib.rs rl_agent/src/learned_gate.rs rl_agent/src/selector.rs rl_agent/src/stream.rs rl_agent/src/trainer/stats.rs
git commit -m "fix(mission): single phase-index builder, preserve skyhook encoding and stats compat"
```

---

### Task 3: Correct airport flow and touchdown semantics (#52)

**Files:**
- Modify: `flight_core/src/mission.rs:44-51` (`MissionTermination`), `:155-175` (`MissionConfig`), `:930-1050` (`step`)
- Test: `flight_core/src/mission.rs` tests module

**Interfaces:**
- Consumes: `MissionKind::Airport`, `mission_phase_index`, terrain AGL from the configured terrain (Task 4).
- Produces: `MissionTermination::Landed` added to the enum for airport touchdown completion (skyhook `CapturedAndReturned` untouched; Task 5's eval path treats `Landed` as airport success); `MissionConfig` runway constants: `runway_bearing_rad`, `runway_half_width_m`, `runway_half_length_m`, `touchdown_agl_m`, `touchdown_max_sink_ms`, `touchdown_dwell_steps`, `glide_slope_rad`.

- [ ] **Step 1: Write failing Rust tests** in `flight_core/src/mission.rs` tests:
  - `airport_flow_skips_capture_and_return`: airport scenario with `initial_phase: Outbound` reaches `Approach`, then `Landing`, then `Done` without ever entering `Capture` or `Return`.
  - `touchdown_rejects_high_sink_rate`: at origin within footprint and AGL ≤ threshold but sink rate above `touchdown_max_sink_ms` ⇒ stays `Landing`, no success.
  - `touchdown_rejects_outside_runway_footprint`: at correct AGL and sink rate but outside `runway_half_width_m`/`runway_half_length_m` ⇒ stays `Landing`.
  - `touchdown_requires_dwell`: satisfies AGL/sink/footprint for `dwell_steps - 1` ⇒ not done; `dwell_steps` ⇒ `Done` + airport success termination.
  - `skyhook_flow_unchanged`: existing 24 mission tests remain green.
- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p flight_core --lib mission::`
Expected: FAIL on new airport tests.

- [ ] **Step 3: Implement runway-aligned airport branch** in `MissionEnvironment::step`:
  - `Outbound` (Airport): when aligned to `runway_bearing_rad` and within approach gate ⇒ `Approach` (no `Capture`).
  - `Approach`: glide-slope descent toward origin apron; when AGL ≤ threshold + low sink + footprint ⇒ `Landing`.
  - `Landing`: enforce `touchdown_agl_m`, `touchdown_max_sink_ms`, runway footprint, then dwell `touchdown_dwell_steps` ⇒ `Done` + `MissionTermination::Landed`.
  - Remove the duplicated `if airport {...} else {...}` in `Landing`; hoist shared `home_dist` calculation once at top of `step`.
  - Keep `Capture`'s cable-tension logic byte-for-byte unchanged for `MissionKind::Skyhook`.
- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test -p flight_core --lib mission::`
Expected: PASS (24 existing + 5 new).

- [ ] **Step 5: Commit**

```bash
git add flight_core/src/mission.rs
git commit -m "feat(mission): runway-aligned airport flow with AGL, sink-rate, footprint and dwell touchdown"
```

---

### Task 4: Deterministic origin-region terrain for headless airport env (#55)

**Files:**
- Modify: `flight_core/src/terrain.rs:172-188`, `flight_core/src/mission.rs` (`MissionEnvironment` / `MissionConfig`)
- Create (if committed grid chosen): `flight_core/assets/airport_origin_grid.json` + loader
- Test: `flight_core/src/terrain.rs` tests module, `flight_core/src/mission.rs` tests module

**Interfaces:**
- Consumes: `Terrain::from_grid`, `MissionKind::Airport`.
- Produces: `Terrain::airport_origin() -> Terrain` returning either the committed precomputed coarse origin grid loaded from `assets/airport_origin_grid.json`, or `Terrain::flat()` with an explicit `AIRPORT_TERRAIN_IS_FLAT_FALLBACK` doc constant; wired into `MissionEnvironment` for airport scenarios so touchdown AGL uses it.

- [ ] **Step 1: Decide and document the terrain source** in a comment on `airport_origin()` plus `.superpowers/sdd/2026-12-22-prop-collision/progress.md`: committed coarse grid (preferred per spec) or documented flat fallback. Remove the misleading "committed origin-region grid export" comment from the current dead `airport_grid()`.
- [ ] **Step 2: Write failing test** `airport_env_uses_deterministic_origin_terrain`: two `MissionEnvironment::new` instances with `MissionKind::Airport` report identical `terrain().height(n, e)` at sample origin points; when committed grid is chosen, heights are non-uniform; when flat fallback is chosen, heights are 0 and `AIRPORT_TERRAIN_IS_FLAT_FALLBACK` is true.
- [ ] **Step 3: Run test to verify failure**

Run: `cargo test -p flight_core --lib airport_env_uses_deterministic_origin_terrain`
Expected: FAIL (no terrain wired into `MissionEnvironment`).

- [ ] **Step 4: Implement `airport_origin()` and wire into `MissionEnvironment::reset_with_scenario`** when `scenario.kind == MissionKind::Airport`; delete dead `airport_grid()`.
- [ ] **Step 5: Run tests to verify pass**

Run: `cargo test -p flight_core --lib`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add flight_core/src/terrain.rs flight_core/src/mission.rs
git commit -m "feat(mission): deterministic origin terrain for headless airport env"
```

---

### Task 5: Scenario-aware eval path + heuristic approach/landing branch (#54, part of #51)

**Files:**
- Modify: `rl_agent/src/eval.rs:152-265` (`run_eval_suite`), `rl_agent/src/policy.rs:340-460` (`HeuristicPolicy::act`)
- Test: `rl_agent/src/eval.rs` tests module, `rl_agent/src/policy.rs` tests module

**Interfaces:**
- Consumes: `MissionKind`, `MissionPhase::{Approach, Landing}`, airport termination from Task 3, `airport_scenarios()` from Task 1.
- Produces: `run_eval_suite` computes `captured`, `returned`, `success` via a `match s.kind` (airport: `termination == MissionTermination::Landed`; skyhook: existing `Return|Done` + `CapturedAndReturned`); `HeuristicPolicy::act` handles `Approach` (runway bearing alignment, glide-slope descent, speed bleed) and `Landing` (flare, centreline, touchdown speed).

- [ ] **Step 1: Write failing tests** in `rl_agent/src/eval.rs` and `rl_agent/src/policy.rs`:
  - `eval_suite_airport_success_matches_airport_termination`: an airport scenario ending in `Done`/`Landed` reports `success == true` under `run_eval_suite`, not `false` from hardcoded `CapturedAndReturned`.
  - `eval_suite_skyhook_success_unchanged`: skyhook suite success semantics byte-identical to before.
  - `heuristic_completes_airport_episode`: `HeuristicPolicy` finishes an `airport_scenarios()[0]` episode via `Approach`/`Landing` without `GroundImpact` or `Timeout`.
- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p rl_agent --lib eval:: && cargo test -p rl_agent --lib policy::`
Expected: FAIL (hardcoded success semantics, no heuristic branch).

- [ ] **Step 3: Implement scenario-aware `run_eval_suite`** with `match s.kind` for `captured`/`returned`/`success`, plus `Approach`/`Landing` cross-track tracking.
- [ ] **Step 4: Implement `HeuristicPolicy::act` approach/landing branches** (eval-only; no changes to checkpoint or training code).
- [ ] **Step 5: Run tests to verify pass**

Run: `cargo test -p rl_agent --lib`
Expected: PASS, all existing tests green.

- [ ] **Step 6: Commit**

```bash
git add rl_agent/src/eval.rs rl_agent/src/policy.rs
git commit -m "feat(rl_agent): scenario-aware airport eval semantics and heuristic approach/landing"
```

---

### Task 6: Real Rust verification + fix/remove `validate_mission.gd` (#56)

**Files:**
- Modify: `flight_core/src/mission.rs` (tests — consolidate Task 1-4 tests, add opt-in gating + failure matrix)
- Modify or Delete: `godot/tests/validate_mission.gd` (and `godot/tests/validate_mission.gd.uid` if kept)

**Interfaces:**
- Consumes: everything from Tasks 1-5.

- [ ] **Step 1: Write the opt-in gating test** in `flight_core/src/mission.rs` tests:
  - `airport_phases_never_activate_for_skyhook`: run a skyhook scenario through the exact flight profile that triggers `Approach`/`Landing` in an airport scenario; assert phase stays in `{Outbound, Capture, Return, Done}` and `Approach`/`Landing` never appear.
- [ ] **Step 2: Run Rust mission test suite**

Run: `cargo test -p flight_core --lib mission::`
Expected: PASS with airport-phase tests that would fail if `aa272f8`'s dead code were restored.

- [ ] **Step 3: Repair or delete `godot/tests/validate_mission.gd`**:
  - If kept: use `world_props.gd::rebuild()` + `get_placed()` (pattern from `godot/tests/validate_props.gd:42-54`), assert real airport prop facts (runway markers, hangar, tower), remove vacuous `_check(failure_count >= 0, ...)` and nonexistent `mission_phase`/`termination` reads, add `.uid` sibling.
  - If deleted: rely on `cargo test -p flight_core` for mission logic (headless Godot cannot drive Rust `MissionEnvironment`) and note this in `progress.md`.
- [ ] **Step 4: Run full gate**

Run: `cargo fmt --check && cargo clippy --workspace -- -D warnings && cargo test -p flight_core -p rl_agent -p flight_gd --lib`
Expected: PASS, zero warnings.

- [ ] **Step 5: Commit**

```bash
git add flight_core/src/mission.rs godot/tests/validate_mission.gd
git commit -m "test(mission): real airport-phase verification, repair Godot validation gate"
```

---

### Task 7: Update tracking docs and close issues

- [ ] **Step 1:** Update `.superpowers/sdd/2026-12-22-prop-collision/progress.md` with final §7 status, chosen terrain source (committed grid vs flat fallback), and phase-index table.
- [ ] **Step 2:** Close #51, #52, #53, #54, #55, #56 and #57 with commit references.
- [ ] **Step 3:** Commit docs change on `feat/v0.5.0-terrain-world` and push.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-23-airport-mission-spec-fixes.md`. Ready for execution on another model (Qwen4) via **subagent-driven** or **native** execution; tasks are ordered by interface dependencies (#51 → #53 → #52 → #55 → #54 → #56).
