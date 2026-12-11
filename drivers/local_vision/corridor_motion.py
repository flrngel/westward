"""Predict occupied distance in three ego-relative strips from video and wheel instruments."""

import mlx.core as mx
from mlx import nn

HORIZONS = (0.0, 0.8, 1.6)
SIDES = (-3.2, 0.0, 3.2)


class CorridorMotion(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=3, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 24, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.frame = nn.Sequential(
            nn.Linear(5 * 11 * 24, 72), nn.LayerNorm(72), nn.ReLU()
        )
        self.readout = nn.Sequential(
            nn.Linear(3 * 72 + 13, 112),
            nn.LayerNorm(112),
            nn.ReLU(),
            nn.Linear(112, 27),
        )

    def __call__(self, video, wheel):
        batch = video.shape[0]
        v = self.visual(video.reshape(-1, 108, 256, 3))
        v = self.frame(v.reshape(3 * batch, -1)).reshape(batch, 3, -1)
        # Each image is independently embedded by a shared encoder. Signed changes are causal.
        s = mx.concatenate(
            [v[:, 2, :], v[:, 2, :] - v[:, 1, :], v[:, 1, :] - v[:, 0, :], wheel],
            axis=1,
        )
        h = self.readout(s).reshape(batch, 3, 3, 3)
        gap = wheel[:, 10] * 36
        speed = wheel[:, 6] * 20
        lead = mx.maximum(0, speed - wheel[:, 11] * 12)
        prior = mx.clip(gap[:, None] + lead[:, None] * mx.array(HORIZONS), 0, 36) / 36
        constant = mx.ones_like(prior) * 0.47
        center = mx.stack([constant, prior, constant], axis=2) + h[:, :, :, 1] * 0.25
        lo = center - 0.28 * nn.softplus(h[:, :, :, 0])
        hi = center + 0.28 * nn.softplus(h[:, :, :, 2])
        return mx.stack([lo, center, hi], axis=-1)
