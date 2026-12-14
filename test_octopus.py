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

def tip_and_estimate():
    true_tip = np.array(u.manipulators[0].get_backbone_positions())[-1][1:]
    angles, _ = u.get_imu_readings(noisy=False)
    return true_tip, u.estimate_tip_position(angles)

for name, action in settings.items():
    obs = env.reset()
    print(f"\n=== {name}  action={action}  obs length={len(obs)} ===")
    for i in range(300):
        obs, reward, done, info = env.step(np.array(action, dtype=float))
        if i % 100 == 99:
            true_tip, est_tip = tip_and_estimate()
            print(f"  step {i+1:3d}: true tip {true_tip.round(2)}  est {est_tip.round(2)}")
        if done:
            print("  episode ended early at step", i + 1)
            break
    true_tip, est_tip = tip_and_estimate()
    err = np.linalg.norm(true_tip - est_tip)
    print(f"  final: true {true_tip.round(2)}  est {est_tip.round(2)}  error {err:.3f}")
    input("  Look at the arm, then press Enter for the next setting...")

env.close()
