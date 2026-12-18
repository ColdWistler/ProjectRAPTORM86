#!/usr/bin/env python3
"""Generate a run directory with real Explain-tab data so the tab can be
exercised without a live trainer.

The dashboard's Explain tab reads four things a normal telemetry run does not
always carry:

  * `decision_trace` inside `metrics.jsonl` (telemetry v2) — top-k feature
    attributions, per-step entropy, action statistics and sample keys,
  * `conformance` inside `metrics.jsonl` — the rule catalog and its violations,
  * the observation sidecar (`stream.json` + `episodes/ep_NNNNNN.obs.f32`) —
    the post-normalisation observations the policy actually consumed, which the
    integrated-gradients heatmap attributes,
  * `run.json`'s `trainer.checkpoint_dir` pointing at a loadable policy, plus
    `feature_names` for the ontology binding.

Every run in this repo predates telemetry v2, so the tab is empty for all of
them. This script writes one run that carries all four, so the tab renders
populated: overview bars, the ontology decision tree, the notable-decision
timeline, the per-episode violations and the decision card.

Usage:
    scripts/make_explain_fixture.py                 # writes runs/<id>
    scripts/make_explain_fixture.py --out runs/x    # explicit directory

The checkpoint directory is resolved to an absolute path so the heatmap works
whatever the dashboard's working directory is.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── Wire constants (mirrors rl_dash/src/flight/wire.rs) ──────────────────
FRAME_BYTES = 160
FIELD_COUNT = 41
FIELD_OFFSETS = list(range(0, FRAME_BYTES, 4))
FIELD_NAMES = [
    "iteration", "step", "episode", "worker_id", "flags", "sim_time",
    "north", "east", "altitude", "vel_north", "vel_east", "vel_down",
    "roll", "pitch", "yaw", "p", "q", "r", "airspeed", "alpha", "beta",
    "action_roll", "action_pitch", "action_yaw_rate", "action_throttle",
    "elevator_deg", "aileron_deg", "rudder_deg", "throttle",
    "baro_altitude", "airspeed_indicated", "reward", "g_load", "agl",
    "target_north", "target_east", "target_altitude", "target_vel_north",
    "target_vel_east", "target_airspeed",
]
# `iteration`/`step`/`episode`/`worker_id` are integer, the rest float.
INT_FIELDS = {"iteration", "step", "episode", "worker_id"}

# ── Observation sidecar (mirrors rl_agent::stream) ───────────────────────
# MISSION_OBS_DIM = 35 storage slots; only the first `obs_dim` are meaningful.
OBS_SLOTS = 35
OBS_DIM = 19                       # matches rl_agent/checkpoints/net.json
OBS_BYTES = 4 + 4 + OBS_SLOTS * 4  # episode, step, values

# ── Feature names (rl_agent::contracts::AVIONICS_FEATURE_NAMES) ───────────
FEATURE_NAMES = [
    "gyro_p", "gyro_q", "gyro_r", "accel_x", "accel_y", "accel_z",
    "gps_north", "gps_east", "gps_altitude", "gps_fix_quality",
    "baro_altitude", "airspeed_indicated", "battery_voltage",
    "battery_capacity_pct", "actual_elevator_deg", "actual_aileron_deg",
    "actual_rudder_deg", "actual_esc_output", "sim_time",
]

# The embedded ontology's node structure, for attributions that land on a real
# branch rather than an arbitrary channel index.
ONTOLOGY_ROOTS = ["Attitude", "Navigation", "Propulsion", "AirData"]

RULES = [
    ("R001", "critical", "Roll angle stays inside the certified envelope"),
    ("R002", "major", "Airspeed holds above stall at the current altitude"),
    ("R003", "major", "Altitude tracks the target within tolerance"),
    ("R004", "minor", "Control surface rate stays inside the actuator limit"),
    ("R005", "info", "Battery reserve above the return-home threshold"),
    ("R006", "info", "Throttle command within the scheduled band"),
]


# ── Frames ───────────────────────────────────────────────────────────────

def make_frame(step: int, episode: int, iteration: int, t: float, rng: random.Random) -> bytes:
    """One 160-byte flight frame: a shallow orbit slowly climbing out."""
    buf = bytearray(FRAME_BYTES)
    phase = t * 0.4
    values = {
        "iteration": iteration,
        "step": step,
        "episode": episode,
        "worker_id": 0,
        "flags": 0,
        "sim_time": t,
        "north": 400.0 * math.cos(phase),
        "east": 400.0 * math.sin(phase),
        "altitude": 1000.0 + 60.0 * t / 60.0,
        "vel_north": -17.0 * math.sin(phase),
        "vel_east": 17.0 * math.cos(phase),
        "vel_down": 0.4,
        "roll": 0.35 * math.sin(phase) + rng.gauss(0, 0.02),
        "pitch": 0.05 + rng.gauss(0, 0.01),
        "yaw": phase % (2 * math.pi),
        "p": 0.02 * math.cos(phase),
        "q": 0.01,
        "r": 0.03 * math.sin(phase),
        "airspeed": 62.0 + 3.0 * math.sin(phase * 0.5),
        "alpha": 0.05 + rng.gauss(0, 0.01),
        "beta": rng.gauss(0, 0.01),
        "action_roll": 0.3 * math.sin(phase),
        "action_pitch": 0.05,
        "action_yaw_rate": 0.1,
        "action_throttle": 0.62,
        "elevator_deg": -2.0,
        "aileron_deg": 2.5 * math.sin(phase),
        "rudder_deg": 0.5,
        "throttle": 0.62,
        "baro_altitude": 1000.0 + 60.0 * t / 60.0 + rng.gauss(0, 0.3),
        "airspeed_indicated": 62.0 + rng.gauss(0, 0.5),
        "reward": -0.02 + 0.0015 * t,
        "g_load": 1.05,
        "agl": 1000.0,
        "target_north": 400.0 * math.cos(phase + 0.05),
        "target_east": 400.0 * math.sin(phase + 0.05),
        "target_altitude": 1200.0,
        "target_vel_north": -17.0 * math.sin(phase),
        "target_vel_east": 17.0 * math.cos(phase),
        "target_airspeed": 62.0,
    }
    for name, offset in zip(FIELD_NAMES, FIELD_OFFSETS):
        v = values[name]
        if name in INT_FIELDS:
            packed = struct.pack("<i", int(v))
        else:
            packed = struct.pack("<f", float(v))
        buf[offset:offset + len(packed)] = packed
    return bytes(buf)


def make_obs_record(episode: int, step: int, t: float, rng: random.Random) -> bytes:
    """One observation record: post-normalisation vector, 19 of 35 slots used."""
    phase = t * 0.4
    values = [0.0] * OBS_SLOTS
    # Keept small so a normalised channel reads as "near its mean".
    values[0] = 0.2 * math.sin(phase) + rng.gauss(0, 0.05)   # gyro_p
    values[1] = 0.05 + rng.gauss(0, 0.02)                    # gyro_q
    values[2] = 0.1 * math.sin(phase)                        # gyro_r
    values[3] = rng.gauss(0, 0.05)                           # accel_x
    values[4] = 0.15                                        # accel_y
    values[5] = 0.98 + rng.gauss(0, 0.02)                    # accel_z
    values[6] = 400.0 * math.cos(phase) / 400.0              # gps_north
    values[7] = 400.0 * math.sin(phase) / 400.0              # gps_east
    values[8] = (1000.0 + t) / 1500.0                       # gps_altitude
    values[9] = 0.9                                         # gps_fix_quality
    values[10] = (1000.0 + t) / 1500.0                       # baro_altitude
    values[11] = 62.0 / 80.0                                 # airspeed_indicated
    values[12] = 22.0 - 0.05 * t                             # battery_voltage
    values[13] = 1.0 - 0.0005 * t                            # battery_capacity_pct
    values[14] = -2.0 / 25.0                                 # actual_elevator_deg
    values[15] = 2.5 * math.sin(phase) / 25.0                # actual_aileron_deg
    values[16] = 0.5 / 25.0                                  # actual_rudder_deg
    values[17] = 0.62                                        # actual_esc_output
    values[18] = t / 400.0                                   # sim_time
    return struct.pack("<II", episode, step) + struct.pack(
        "<" + "f" * OBS_SLOTS, *values
    )


# ── Telemetry records ─────────────────────────────────────────────────────

def decision_trace(sample_steps: list[int], sample_episodes: list[int],
                   episode_steps: list[int], rng: random.Random) -> dict:
    """A trace whose attributions drift across the episode: early decisions
    lean on navigation, later ones on attitude — so the timeline and the
    ranked bars show something other than one flat ordering."""
    n = len(sample_steps)
    topk = []
    entropy = []
    action_stats = []
    for i in range(n):
        # A decaying exploration schedule.
        e = 3.6 * math.exp(-2.4 * i / n) + 0.35
        entropy.append(max(0.25, e + rng.gauss(0, 0.05)))
        # Which channels dominate flips as the episode progresses.
        nav = [5, 6, 7, 8, 9]
        att = [0, 1, 2, 13, 14]
        pool = nav if i < n // 2 else att
        chosen = rng.sample(pool, 5)
        weights = [rng.uniform(0.2, 1.0) for _ in chosen]
        top = sorted(
            ((idx, w * math.exp(-(j - i) / n)) for j, (idx, w) in enumerate(zip(chosen, weights))),
            key=lambda p: -p[1],
        )[:5]
        topk.append([[idx, round(max(1e-4, w), 6)] for idx, w in top])
        # Per-action (mean, std) for roll, pitch, yaw, throttle.
        # Flat per-sample statistics: PPO writes [mu(4), log_sigma(4)] — the
        # means first, so a reader indexing 0..4 reads the action means.
        action_stats.append([
            round(0.30 * math.sin(i), 4),               # mu roll
            round(0.04 + 0.01 * i / n, 4),             # mu pitch
            round(0.10, 4),                            # mu yaw rate
            round(0.62 - 0.02 * i / n, 4),             # mu throttle
            round(-1.9, 4),                            # log sigma roll
            round(-2.4, 4),                            # log sigma pitch
            round(-2.1, 4),                            # log sigma yaw
            round(-2.0, 4),                            # log sigma throttle
        ])
    return {
        "sample_steps": sample_steps,
        "sample_episodes": sample_episodes,
        "sample_episode_steps": episode_steps,
        "topk_features": topk,
        "entropy_per_step": [round(v, 6) for v in entropy],
        "action_stats": action_stats,
        "method": "ig_topk",
        "obs_dim": OBS_DIM,
    }


def conformance(step_base: int, rng: random.Random) -> dict:
    """A rule catalog with a handful of violations, including two of the same
    rule so `violations_per_rule` has a non-unit bucket."""
    violations = [
        ("R002", 6),
        ("R003", 4),
        ("R001", 2),
        ("R006", 3),
        ("R007", 1),   # a rule outside the catalog: exercises the unmatched path
        ("R004", 2),
    ]
    per_rule = [[rid, n] for rid, n in violations]
    # Two violations of the same rule, at steps spread through the episode.
    violating_steps = []
    for i, (rid, _) in enumerate(violations):
        base = step_base[i % len(step_base)] if step_base else 0
        violating_steps.append([base + 3, rid])
    return {
        "rules_checked": 64,
        "violations_per_rule": per_rule,
        "violating_steps": violating_steps,
        "rules": [{"id": rid, "severity": sev, "description": f"{desc} (rule {rid})"}
                  for rid, sev, desc in RULES],
    }


def env_block(samples: int, t: float, rng: random.Random) -> dict:
    return {
        "samples": samples,
        "alt_mean": 1000.0 + 60.0 * t / 60.0,
        "alt_min": 998.0,
        "alt_max": 1060.0 + 5.0 * math.sin(t),
        "airspeed_mean": 62.0 + 3.0 * math.sin(t * 0.5),
        "airspeed_min": 55.0,
        "airspeed_max": 70.0,
        "climb_mean": 0.4,
        "climb_min": -1.2,
        "climb_max": 1.8,
        "ground_speed_mean": 62.0,
        "roll_abs_mean": 0.18,
        "pitch_abs_mean": 0.07,
        "aoa_mean": 0.05,
        "sideslip_abs_mean": 0.02,
        "wind_mean": 4.0,
        "wind_max": 9.0,
        "throttle_mean": 0.62,
        "surface_effort_mean": 3.8,
        "baro_err_abs_mean": 0.4,
        "airspeed_err_abs_mean": 0.3,
        "battery_pct_min": 100.0 - 0.05 * t,
    }


def metric_record(i: int, rng: random.Random, total: int) -> dict:
    """One iteration of telemetry, with traces and conformance on the last few."""
    t = 0.5 * (i + 1)
    rec = {
        "iteration": i,
        "elapsed_s": round(t, 6),
        "steps_per_s": round(1050.0 + 120.0 * math.sin(i / 9.0), 2),
        "policy_loss": round(0.06 * math.exp(-2.0 * i / total) + rng.gauss(0, 0.002), 6),
        "value_loss": round(42.0 * math.exp(-1.5 * i / total) + rng.gauss(0, 1.0), 4),
        "entropy": round(3.6 * math.exp(-2.2 * i / total) + 0.35 + rng.gauss(0, 0.02), 6),
        "advantage_mean": round(-0.6 + 0.4 * i / total + rng.gauss(0, 0.05), 6),
        "advantage_std": round(2.8 * math.exp(-0.8 * i / total) + 0.4, 6),
        "mean_reward_per_step": round(-2.6 * math.exp(-1.6 * i / total) + 0.85, 6),
        "mean_episode_steps": float(120 + 60 * i / total),
        "crash_rate": round(max(0.0, 0.08 * math.exp(-3.0 * i / total) + rng.gauss(0, 0.004)), 6),
        "episodes_completed": 8,
        "checkpoint": i % 25 == 0,
        "env": env_block(1200, t, rng),
    }
    if i % 10 == 0:
        rec["eval"] = {
            "alt_err": round(40.0 * math.exp(-1.2 * i / total) + 2.0, 3),
            "spd_err": round(11.0 * math.exp(-1.4 * i / total) + 1.0, 3),
            "total_reward": round(-380.0 * math.exp(-1.5 * i / total) - 6.0, 3),
            "crashes": 0 if i > 20 else 1,
            "episodes": 4,
            "mean_steps": float(140 + 80 * i / total),
        }
    # Traces and conformance on the tail, so "newest available" is populated.
    if i >= total - 4:
        n = 24
        steps = list(range(0, n))
        rec["decision_trace"] = decision_trace(
            steps, [0] * n, steps, rng
        )
        rec["conformance"] = conformance(steps[::5], rng)
    return rec


# ── Output ───────────────────────────────────────────────────────────────

def write_run(out: Path, checkpoint_dir: Path, iters: int, steps: int) -> Path:
    rng = random.Random(20261215)
    out = out.resolve()
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    # stream.json — v3, advertising the sidecar the Explain tab needs.
    (out / "stream.json").write_text(json.dumps({
        "schema": "rl_agent.stream.v3",
        "frame_bytes": FRAME_BYTES,
        "ring_slots": 65536,
        "field_offsets": FIELD_OFFSETS,
        "obs_dim": OBS_DIM,
        "obs_bytes_per_frame": OBS_BYTES,
        "obs_ring_slots": 65536,
    }, indent=2))

    # metrics.jsonl
    with (out / "metrics.jsonl").open("w") as f:
        for i in range(iters):
            f.write(json.dumps(metric_record(i, rng, iters)) + "\n")

    # episodes: one full orbit, one short crashed attempt.
    episodes = []
    for ep, n_steps in ((0, steps), (1, 64)):
        frames = bytearray()
        obs = bytearray()
        for s in range(n_steps):
            t = s / 30.0
            frames += make_frame(ep * 100_000 + s, ep, max(0, iters - 4), t, rng)
            obs += make_obs_record(ep, s, t, rng)
        (out / "episodes" / f"ep_{ep:06d}.f32").write_bytes(bytes(frames))
        (out / "episodes" / f"ep_{ep:06d}.obs.f32").write_bytes(bytes(obs))
        if ep == 0:
            episodes.append({
                "episode": 0, "iteration": iters - 4, "steps": n_steps,
                "duration_s": round(n_steps / 30.0, 6),
                "reward_sum": round(sum(-0.02 for _ in range(n_steps)), 4),
                "terminated": False, "truncated": True,
                "termination": "step_budget",
                "env": env_block(n_steps, n_steps / 30.0, rng),
            })
        else:
            episodes.append({
                "episode": 1, "iteration": iters - 3, "steps": n_steps,
                "duration_s": round(n_steps / 30.0, 6),
                "reward_sum": -22.4,
                "terminated": True, "truncated": False,
                "termination": "altitude_below_minimum",
                "env": env_block(n_steps, n_steps / 30.0, rng),
            })
    (out / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n"
    )

    # run.json — feature names plus the checkpoint the heatmap loads.
    now = datetime.now(timezone.utc)
    (out / "run.json").write_text(json.dumps({
        "run_id": out.name,
        "status": "completed",
        "started_utc": "2026-12-15T11:58:04Z",
        "ended_utc": "2026-12-15T12:14:51Z",
        "algo": "ppo",
        "backend": "burn_ndarray::backend::NdArrayDevice",
        "git_commit": "58cb76b",
        "command_line": [
            "cargo", "run", "-p", "rl_agent", "--", "--mode", "train",
            "--algo", "ppo", "--name", "explain-demo",
        ],
        "trainer": {
            "checkpoint_dir": str(checkpoint_dir),
            "algo": "ppo",
            "obs_dim": OBS_DIM,
            "action_dim": 4,
            "seed": 42,
        },
        "network": {"hidden": 128, "obs_dim": OBS_DIM, "action_dim": 4},
        "algorithm": {"lr": 3e-4, "gamma": 0.99, "gae_lambda": 0.95},
        "feature_names": FEATURE_NAMES,
    }, indent=2))

    # The live ring, so the 3D Flight tab can attach too.
    ring = bytearray(65536 * FRAME_BYTES)
    for s in range(2048):
        ring[s * FRAME_BYTES:(s + 1) * FRAME_BYTES] = make_frame(
            s, 0, iters - 4, s / 30.0, rng
        )
    (out / "frames.bin").write_bytes(bytes(ring))
    (out / "stream_head.bin").write_bytes(struct.pack("<Q", 2048))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None,
                    help="run directory to write (default: runs/<timestamped id>)")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--checkpoints", type=Path, default=None,
                    help="checkpoint dir the heatmap loads "
                         "(default: <repo>/rl_agent/checkpoints)")
    ap.add_argument("--iterations", type=int, default=96)
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    ckpt = (args.checkpoints or repo / "rl_agent" / "checkpoints").resolve()
    if not ckpt.is_dir():
        print(f"error: checkpoint dir {ckpt} not found — the heatmap needs a "
              f"loadable policy", file=sys.stderr)
        return 1

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_000_ppo_seed42_explain"
    out = args.out or args.runs_root / run_id
    write_run(out, ckpt, args.iterations, args.steps)

    obs_records = args.steps
    print(f"wrote {out}")
    print(f"  decision_trace on its last 4 iterations, {args.steps}-step episode")
    print(f"  conformance rule catalog with {len(RULES)} rules")
    print(f"  observation sidecar: obs_dim={OBS_DIM}, {obs_records} records")
    print(f"  heatmap checkpoint: {ckpt}")
    print()
    print("open it with:")
    print(f"  cargo run -p rl_dash -- --runs {args.runs_root}")
    print("then switch to Detailed Analysis -> Explain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())