import os
import numpy as np
import yaml
import gym
import environments.OctopusArm

path = os.path.join("environments", "OctopusArm", "benchmark_run_config.yaml")
with open(path) as f:
    run_config = yaml.safe_load(f)

env = gym.make("OctopusArm-v0", run_config=run_config, render=False)
u = env.unwrapped

tips = []
for b in np.linspace(0, 1, 9):
    for t in np.linspace(-1, 1, 9):
        env.reset()
        for _ in range(100):
            _, _, done, _ = env.step(np.array([b, t]))
            if done:
                break
        tip = np.array(u.manipulators[0].get_backbone_positions())[-1][1:]
        if tip[1] > 2.0:
            tips.append(tip)

tips = np.array(tips)
np.save(os.path.join("environments", "OctopusArm", "env_utils", "reachable_tips.npy"), tips)
print("saved", len(tips), "tips; y range", tips[:, 0].min().round(2), tips[:, 0].max().round(2),
      "z range", tips[:, 1].min().round(2), tips[:, 1].max().round(2))
env.close()
