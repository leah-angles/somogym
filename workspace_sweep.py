import os
import numpy as np
import yaml
import gym
import pybullet as p
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import environments.OctopusArm

path = os.path.join("environments", "OctopusArm", "benchmark_run_config.yaml")
with open(path) as f:
    run_config = yaml.safe_load(f)

env = gym.make("OctopusArm-v0", run_config=run_config, render=False)
u = env.unwrapped

tips, targets = [], []
for b in np.linspace(0, 1, 5):
    for t in np.linspace(-1, 1, 5):
        env.reset()
        for _ in range(100):
            _, _, done, _ = env.step(np.array([b, t]))
            if done:
                break
        tip = np.array(u.manipulators[0].get_backbone_positions())[-1][1:]
        tgt = np.array(
            p.getBasePositionAndOrientation(u.target_id, physicsClientId=u.physics_client)[0]
        )[1:]
        tips.append(tip)
        targets.append(tgt)
        print(f"base={b:.2f} tip={t:+.2f}  tip at {tip.round(2)}  target at {tgt.round(2)}")

tips = np.array(tips)
targets = np.array(targets)
plt.figure(figsize=(6, 7))
plt.scatter(tips[:, 0], tips[:, 1], label="reachable tip positions")
plt.scatter(targets[:, 0], targets[:, 1], marker="x", color="red", label="target positions")
plt.xlabel("y")
plt.ylabel("z")
plt.axis("equal")
plt.legend()
plt.savefig("workspace.png", dpi=120)
print("saved workspace.png")
env.close()
