import sys

from gym.envs.registration import register

default_max_episode_steps = 100

register(
    id="OctopusArm-v0",
    entry_point="environments.OctopusArm.OctopusArm:OctopusArm",
    max_episode_steps=default_max_episode_steps,
)
