"""A shared visual encoder estimates the first occupied interval along a camera lane."""

import mlx.core as mx
from mlx import nn


class DepthNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
        )
        self.patch = nn.Sequential(nn.Linear(2 * 5 * 24, 40), nn.ReLU())
        self.scene = nn.Sequential(
            nn.Linear(9 * 40 + 6, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def __call__(self, pixels, geometry):
        h = self.visual(pixels.reshape(-1, 10, 20, 9))
        h = self.patch(h.reshape(-1, 240)).reshape(-1, 9 * 40)
        return self.scene(mx.concatenate([h, geometry], axis=-1))


_NETWORK = None


def network():
    global _NETWORK
    if _NETWORK is None:
        from pathlib import Path

        candidate = DepthNetwork()
        candidate.load_weights(str(Path(__file__).with_name("lane-depth.safetensors")))
        candidate.eval()
        mx.eval(candidate.parameters())
        _NETWORK = candidate
    return _NETWORK
