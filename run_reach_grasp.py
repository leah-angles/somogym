"""Closed-loop reach-and-grasp using ONLY the observation (target + IMUs).

Mirrors the flowchart: read target -> read tip estimate from IMUs -> adjust ->
repeat; when the estimated distance is under the threshold the environment's
grasp reflex latches (hold base, curl tip).

Run from the repo root:  python run_reach_grasp.py -n 10
Add --render to watch it.

STATUS: written but not yet run. The controller gains and the Jacobian below are
starting guesses from the six fixed-action tests, so expect to tune them.
"""
import argparse
import os

import gym
import numpy as np
import yaml

import environments.OctopusArm  # registers OctopusArm-v0

# Observation layout for the OctopusArm run config (16 values)
TARGET = slice(0, 2)    # target (y, z)
TORQUES = slice(2, 4)   # last applied torques
ANGLES = slice(4, 8)    # IMU angles
GYRO = slice(8, 12)     # IMU gyro rates
DIST = slice(12, 14)    # target - estimated tip (y, z)
EST_TIP = slice(14, 16)  # estimated tip (y, z)

# Rough d(tip y, tip z) / d(base, tip command), from the fixed-action tests:
#   base+ -> (-5.02, -3.01) from relaxed; tip+ -> (-1.83, -0.99) from relaxed.
# The two columns point almost the same way, so J is nearly singular and the
# damped least-squares step below is used instead of a plain inverse.
J = np.array([[-5.02, -1.83], [-3.01, -0.99]])
DAMPING = 0.5
GAIN = 0.05


def controller_step(obs, u):
    """One closed-loop update of the (base, tip) command from the observation."""
    err = obs[DIST]  # where the target is relative to the estimated tip
    du = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(2), err)
    u = u + GAIN * du
    u[0] = np.clip(u[0], 0.0, 1.0)    # base portion is one-sided
    u[1] = np.clip(u[1], -1.0, 1.0)   # tip portion is signed (TR/TL pair)
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=5, help="number of episodes")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    path = os.path.join("environments", "OctopusArm", "benchmark_run_config.yaml")
    with open(path) as f:
        run_config = yaml.safe_load(f)

    env = gym.make("OctopusArm-v0", run_config=run_config, render=args.render)

    n_grasp = n_true = n_held = 0
    for ep in range(args.n):
        obs = env.reset()
        assert len(obs) == 16, f"expected 16 observation values, got {len(obs)}"
        u = np.zeros(2)
        info = {}
        for _ in range(args.steps):
            u = controller_step(obs, u)
            obs, reward, done, info = env.step(u.copy())
            if done:
                break

        grasped = bool(info.get("grasped"))
        true_d = info.get("grasp_true_dist_at_trigger")
        est_d = info.get("grasp_est_dist")
        held = bool(info.get("grasp_held"))
        n_grasp += grasped
        n_true += bool(grasped and true_d is not None and true_d <= run_config["grasp_success_radius"])
        n_held += held
        if grasped:
            print(f"ep {ep}: grasp triggered, est dist {est_d:.2f}, true dist {true_d:.2f}, held at end: {held}")
        else:
            print(f"ep {ep}: no grasp triggered, final est dist {np.linalg.norm(obs[DIST]):.2f}")

    print(f"\n{n_grasp}/{args.n} triggered | {n_true}/{args.n} true-dist OK at trigger | {n_held}/{args.n} still within radius at end")
    env.close()


if __name__ == "__main__":
    main()
