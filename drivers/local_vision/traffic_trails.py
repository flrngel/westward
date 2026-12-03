"""Estimate a bend from recent vehicle trajectories in camera and odometry coordinates."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class ObservedPass:
    track_id: int
    low: float
    high: float
    origin: float
    coefficients: np.ndarray
    start: float
    end: float

    def sample(self, station):
        if not self.low - 1 <= station <= self.high + 1:
            return None
        u = (station - self.origin) / 10
        intercept, slope, bend = self.coefficients
        time = self.end + (self.start - self.end) * (station - self.low) / (self.high - self.low)
        return intercept + u * (slope + bend * u), (slope + 2 * bend * u) / 10, time


def fit_pass(track_id, history, origin, rotation):
    if len(history) < 5:
        return None
    samples = np.asarray(history)
    x, z = ((samples[:, 1:] - origin) @ rotation).T
    if z[0] - z[-1] < 11 or np.max(np.diff(z)) > 1 or z.min() > 29 or z.max() < 2:
        return None
    station = z.mean()
    u = (z - station) / 10
    design = np.column_stack((np.ones_like(u), u, u * u))
    fit = np.linalg.lstsq(design, x, rcond=None)[0]
    kept = abs(design @ fit - x) < 0.55
    if kept.sum() < 5 or kept.mean() < 0.78 or np.ptp(z[kept]) < 10:
        return None
    fit = np.linalg.lstsq(design[kept], x[kept], rcond=None)[0]
    if abs(fit[2]) > 0.85 or np.std(design[kept] @ fit - x[kept]) > 0.25:
        return None
    times = samples[kept, 0]
    return ObservedPass(track_id, z[kept].min(), z[kept].max(), station, fit, times[0], times[-1])


def pass_consensus(passes, station):
    measurements = [p for path in passes if (p := path.sample(station)) is not None]
    if len(measurements) < 2:
        return None
    sides, slopes, times = np.asarray(measurements).T
    # Fragments from the same pass cannot corroborate one another.
    if np.ptp(times) < 0.75 or np.ptp(sides) > 0.95 or np.ptp(slopes) > 0.18:
        return None
    return np.median(sides), np.median(slopes)


def forecast(passes, shape, vx, vz):
    x, z = shape['center']
    if not 4 < z < 39 or vz >= -2.5 or len(passes) < 2:
        return None
    initial = pass_consensus(passes, z)
    if initial is None:
        return None
    base, slope = initial
    yaw = (shape['axisDeg'] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    drift = vx - vz * slope
    if abs(x - base) > 0.68 or abs(yaw) > 11 or abs(drift) > 0.8:
        return None
    lateral, tangent, previous_z = 0.0, slope, z
    motion = []
    for i in range(1, 13):
        t = i * 0.25
        at = z + vz * t
        section = pass_consensus(passes, at)
        if section is None and at > 0:
            return None
        new_tangent = tangent if section is None else section[1]
        # Integrate directions where the contributing tracks change at a seam.
        lateral += (at - previous_z) * (tangent + new_tangent) / 2
        residual = drift * 0.9 * (1 - math.exp(-t / 0.9))
        turn = math.degrees(math.atan(new_tangent) - math.atan(slope))
        motion.append([round(lateral + residual, 3), round(t * vz, 3), round(turn, 2)])
        previous_z, tangent = at, new_tangent
    return motion if abs(motion[7][0] - 2 * vx) > 0.35 and max(abs(p[2]) for p in motion) > 2 else None


class TrafficTrails:
    def __init__(self):
        self.history = {}

    def update(self, tracks, origin, rotation, now, speed):
        self.history = {k: h for k, h in self.history.items() if now - h[-1][0] < 12}
        approaching = []
        for track in tracks:
            body = track.get('body')
            if (track['kind'] not in ('car', 'truck', 'bus') or track['ageS'] > 0 or not body
                    or body.get('boxIoU', 0) < 0.72 or body.get('cameraCount', 0) < 2
                    or body.get('axisDeg') is None or track['relativeForwardMps'] is None):
                continue
            x, z = body['center']
            vz = track['relativeForwardMps'] + speed
            if vz > -1.8 or not -15 < z < 42 or not -14 < x < -0.7:
                continue
            history = self.history.setdefault(track['id'], deque(maxlen=50))
            if history and now - history[-1][0] > 0.65:
                history.clear()
            history.append((now, *(origin + rotation @ [x, z])))
            if 4 < z < 39 and vz < -2.5:
                approaching.append((track, vz))
        if not approaching or len(self.history) < 3:
            return
        passes = [path for k, h in self.history.items() if (path := fit_pass(k, h, origin, rotation)) is not None]
        for track, vz in approaching:
            others = [p for p in passes if p.track_id != track['id']]
            motion = forecast(others, track['body'], track['relativeRightMps'], vz)
            if motion:
                track['observedPassMotion'] = motion
