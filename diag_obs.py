import os, yaml, gym
import environments.OctopusArm
import environments.OctopusArm.OctopusArm as mod

print("module file:", mod.__file__)
with open(os.path.join("environments", "OctopusArm", "benchmark_run_config.yaml")) as f:
    run_config = yaml.safe_load(f)
print("flags in file:", list(run_config["observation_flags"].keys()))

env = gym.make("OctopusArm-v0", run_config=run_config, render=False)
u = env.unwrapped
print("flags in env :", list(u.run_config["observation_flags"].keys()))
print("expected shape:", u.get_observation_shape())
print("space shape   :", u.observation_space.shape)
print("reset obs len :", len(env.reset()))
print("get_observation len:", len(u.get_observation()))
env.close()
