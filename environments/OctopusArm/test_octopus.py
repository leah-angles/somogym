import os
import numpy as np
import yaml
import gym
import environments.OctopusArm

path = os.path.join("environments", "OctopusArm", "benchmark_run_config.yaml")
with open(path) as f:
    run_config = yaml.safe_load(f)

env = gym.make("OctopusArm-v0", run_config=run_config, render=True)
u = env.unwrapped

settings = {
    "relaxed":     [0.0, 0.0],
    "base +":      [1.0, 0.0],
    "tip +":       [0.0, 1.0],
    "tip -":       [0.0, -1.0],
    "base+ tip+":  [1.0, 1.0],
    "base+ tip-":  [1.0, -1.0],
}

for name, action in settings.items():
    obs = env.reset()
    print(f"obs length: {len(obs)}")
    for _ in range(60):
        obs, reward, done, info = env.step(np.array(action, dtype=float))
        if done:
            break
    true_tip = np.array(u.manipulators[0].get_backbone_positions())[-1][1:]
    angles, _ = u.get_imu_readings(noisy=False)
    est_tip = u.estimate_tip_position(angles)
    err = np.linalg.norm(true_tip - est_tip)
    print(f"{name:12s} true tip {true_tip.round(2)}  est {est_tip.round(2)}  error {err:.3f}")

env.close()
