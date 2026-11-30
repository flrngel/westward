"""Gymnasium adapter. Install gymnasium, numpy and Pillow to use it."""
import io

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from .westward import Experiment


class WestwardEnv(gym.Env):
    """One independent simulator per instance. Observations contain synchronized RGB images."""

    metadata = {"render_modes": []}

    def __init__(self, worker, cameras=("front-main",), width=160, ticks=6, gear_control=False, **scenario):
        super().__init__()
        self.client = Experiment(worker)
        self.cameras = tuple(cameras)
        self.width = width
        self.ticks = ticks
        self.scenario = scenario
        if width not in (160, 320, 640) or not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Choose width 160, 320 or 640 and at least one distinct camera")
        self.observation_space = spaces.Dict({
            name: spaces.Box(0, 255, (width * 9 // 16, width, 3), dtype=np.uint8)
            for name in self.cameras
        })
        # Signed longitudinal demand represents throttle with positive values and braking with negatives.
        self.gear_control = gear_control
        self.pedals_and_steer = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.action_space = spaces.Dict({"control": self.pedals_and_steer, "gear": spaces.Discrete(2)}) if gear_control else self.pedals_and_steer

    def _rgb(self, cameras):
        obs = {}
        for camera, data in cameras.items():
            with Image.open(io.BytesIO(data)) as image:
                pixels = np.asarray(image.convert("RGB"))
            if pixels.shape != self.observation_space[camera].shape:
                raise ValueError(f"Camera {camera} resolution changed during the episode")
            obs[camera] = pixels
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**32, dtype=np.uint64))
        settings = self.scenario | (options or {})
        if {"seed", "width", "cameras"}.intersection(settings):
            raise ValueError("Use reset(seed=...) and choose camera space when constructing the environment")
        row = self.client.reset(seed=seed, cameras=self.cameras, width=self.width, **settings)
        return self._rgb(row.observation), dict(row.info, frame=row.frame)

    def step(self, action):
        gear = {}
        if self.gear_control:
            if not self.action_space.contains(action):
                raise ValueError("Expected control=[steer, demand] and gear=0 (Drive) or 1 (Reverse)")
            gear = {"gear": ("D", "R")[int(action["gear"])]}
            action = action["control"]
        action = np.asarray(action, dtype=np.float32)
        if not self.pedals_and_steer.contains(action):
            raise ValueError("Expected finite [steer, longitudinal demand] values from -1 to 1")
        steer, demand = map(float, action)
        row = self.client.step({"steer": steer, "throttle": max(0, demand), "brake": max(0, -demand), **gear},
                               ticks=self.ticks)
        return self._rgb(row.observation), row.reward, row.terminated, row.truncated, dict(row.info, frame=row.frame)
