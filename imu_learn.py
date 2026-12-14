"""
imu_learn.py  --  run many episodes and let the IMU correction learn between them.

Put it next to lab.py (repo root) and run, e.g.:

    python imu_learn.py --runs 20 --fresh          (finds the run config itself)
    python imu_learn.py --config path\\to\\config.yaml --runs 20 --fresh

Each run: random actuation (so the arm visits different curls), the arm's IMUs
are logged against ground truth, then the correction is refitted from ALL runs so
far and used in the next one.  At the end it prints the learning curve (also in
imu_learning/imu_runs.csv).

Options
  --runs N        number of episodes (default 20)
  --steps N       control steps per episode (default 2000 = 20 s at 100 Hz)
  --fresh         delete earlier learning first (start from run 0)
  --no-correct    record only, never apply the correction (baseline curve)
  --board-seed S  which physical board (default 123); same seed = same sensors
  --allow-grasp   let the grasp reflex fire (off by default: it changes the motion)
  --mode M        "tip" (default: chain model + learned residual) or "angle"
  --noise-scale X 0 = ideal sensors (isolates error that is NOT the sensors), 1 = real
  --filter-tau S  low-pass the IMU angles with time constant S seconds (default: config)
  --fusion F      "static" (accel+mag only) or "mahony" (gyro-aided; rejects ringing)
  --point-gyro    use PyBullet's instantaneous angular velocity as the gyro (old
                  behaviour) instead of the average rate over each step

If your lab.py already has a function that builds the env, replace make_env().
"""
import argparse
import csv
import importlib
import os

import numpy as np
import yaml


def find_config(path):
    """Use `path` if it exists, else search below the current folder for a yaml
    that looks like an OctopusArm run config (has gravity_factor and
    observation_flags)."""
    if path and os.path.exists(path):
        return path
    hits = []
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in (".git", "venv", ".venv", "__pycache__", "node_modules")]
        for fn in files:
            if fn.lower().endswith((".yaml", ".yml")):
                full = os.path.join(root, fn)
                try:
                    with open(full) as f:
                        d = yaml.safe_load(f)
                except Exception:
                    continue
                if isinstance(d, dict) and "gravity_factor" in d and "observation_flags" in d:
                    hits.append(full)
    if not hits:
        raise SystemExit(
            "Could not find a run config. Pass it with --config <path>.\n"
            "In PowerShell, this lists candidates:  Get-ChildItem -Recurse -Include *.yaml | "
            "Select-String -Pattern gravity_factor -List | Select-Object Path"
        )
    if len(hits) > 1:
        print("Several run configs found:")
        for h in hits:
            print("   ", h)
        print("Using the first. Pick another with --config <path>.")
    print("Using config:", hits[0])
    return hits[0]


def make_env(cfg):
    mod = importlib.import_module("environments.OctopusArm.OctopusArm")
    return mod.OctopusArm(run_config=cfg, render=False)


def random_action_fn(u, rng, steps, dt):
    """A smooth ramp to a random amplitude, different every episode."""
    ramp = rng.uniform(8.0, 15.0)  # seconds to reach full amplitude
    if u.thermal is not None:
        amp = rng.uniform(0.0, 1.0, 3) * u.thermal.params.I_limit
        if rng.random() < 0.5:
            amp[rng.integers(3)] = 0.0  # sometimes leave one channel off
    else:
        amp = rng.uniform(-1.0, 1.0, 2)

    def act(i):
        x = min(i * dt / ramp, 1.0)
        return amp * 0.5 * (1.0 - np.cos(np.pi * x))

    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="run config yaml (searched for if omitted)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-correct", action="store_true")
    ap.add_argument("--board-seed", type=int, default=123)
    ap.add_argument("--allow-grasp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="tip", choices=["tip", "angle"])
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--filter-tau", type=float, default=None)
    ap.add_argument("--fusion", default=None, choices=["static", "mahony"])
    ap.add_argument("--point-gyro", action="store_true")
    a = ap.parse_args()

    with open(find_config(a.config)) as f:
        cfg = yaml.safe_load(f)
    cfg["imu_mode"] = "tilt"
    cfg["imu_learn"] = True
    cfg["imu_learn_apply"] = not a.no_correct
    cfg["imu_board_seed"] = a.board_seed
    cfg["imu_learn_mode"] = a.mode
    if a.noise_scale is not None:
        cfg["imu_noise_scale"] = a.noise_scale
    if a.point_gyro:
        cfg["imu_gyro_avg"] = False
    if a.fusion is not None:
        cfg["imu_fusion"] = a.fusion
    if a.filter_tau is not None:
        cfg["imu_filter_tau"] = a.filter_tau

    u = make_env(cfg)
    if a.fresh:
        u.learner.reset_learning()
    if not a.allow_grasp:
        u.grasp_threshold = -1.0  # never triggers
    rng = np.random.default_rng(a.seed + u.learner.n_runs)

    for k in range(a.runs):
        u.reset()
        act = random_action_fn(u, rng, a.steps, u.action_time)
        for i in range(a.steps):
            _, _, done, _ = u.step(act(i))
            if done:
                break
        row = u.learner.n_runs
        print("run %d done (learned correction %s, trained on %d earlier runs)"
              % (row, "ON" if (u.learner.active or u.learner.tip_active) else "off", row))
    u.learner.end_run()

    print("\nlearning curve  (%s)" % u.learner.runs_path)
    print(" run | learned | angle err raw -> used (deg) | tip err: chain only | used mean / max")
    with open(u.learner.runs_path) as f:
        for r in csv.DictReader(f):
            print(" %3s | %7s | %8.3f -> %-8.3f       | %8.3f            | %.3f / %.3f" % (
                r["run"], "yes" if int(r["correction_on"]) else "no",
                float(r["angle_err_raw_deg"]), float(r["angle_err_used_deg"]),
                float(r["tip_err_chain_only"]), float(r["tip_err_mean"]),
                float(r["tip_err_max"])))
    print("\nNext: python imu_diagnose.py   (how much of this error is learnable?)")


if __name__ == "__main__":
    main()
