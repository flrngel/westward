"""Measure an open roadside beside a clipped side camera using calibrated stereo."""

from functools import lru_cache

import cv2
import numpy as np

from .side_clearance import paired_edge


def camera_frame(spec):
    yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    axes = np.array([[cy, 0, -sy], [-sy*sp, cp, -cy*sp], [sy*cp, sp, cy*cp]])
    x, y, z = spec["position"]
    return np.array([-x, y, z]), axes, 160 / np.tan(np.radians(spec["hfov"] / 2))


@lru_cache(maxsize=4)
def rectification(first, second):
    def unpack(key):
        name, position, yaw, pitch, hfov = key
        return name, *camera_frame(dict(position=position, yaw=yaw, pitch=pitch, hfov=hfov))

    a, b = unpack(first), unpack(second)
    baseline = np.linalg.norm(b[1] - a[1])
    right = (b[1] - a[1]) / baseline
    forward = np.cross(right, [0., 1., 0.])
    bearing = a[2][2] + b[2][2]
    if forward @ bearing < 0:
        a, b = b, a
        forward, right = -forward, -right
    forward /= np.linalg.norm(forward)
    up = np.cross(forward, right)
    width, height, focal = 400, 200, 155
    v, u = np.indices((height, width))
    # Center the rectified image on the intersecting fields of view. Rear
    # cameras have a large longitudinal baseline as well as a lateral offset.
    u = (u - width/2) / focal + (bearing @ right) / (bearing @ forward)
    v = (height/2 - v) / focal
    rays = (u[..., None]*right + v[..., None]*up + forward).astype(np.float32)
    views = []
    for name, origin, axes, lens in (a, b):
        optical = rays @ axes.T
        x = 160 + lens*optical[:, :, 0]/optical[:, :, 2]
        y = 90 - lens*optical[:, :, 1]/optical[:, :, 2]
        inside = (optical[:, :, 2] > .05) & (x >= 2) & (x < 318) & (y >= 2) & (y < 178)
        views.append((name, origin, x.astype("f"), y.astype("f"), inside))
    return views, rays, baseline*focal


def stereo_samples(cameras, rig, pair):
    keys = [(n, tuple(rig[n]["position"]), rig[n]["yaw"], rig[n]["pitch"], rig[n]["hfov"]) for n in pair]
    views, rays, scale = rectification(*keys)
    images = []
    for name, _, u, v, inside in views:
        image = cv2.remap(cv2.resize(cameras[name], (320, 180)), u, v, cv2.INTER_LINEAR)
        image[~inside] = 0
        images.append(image)
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    disparities = []
    for left, right, minimum in [(0, 1, 0), (1, 0, -128)]:
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=128, blockSize=5,
            P1=80, P2=450, uniquenessRatio=11, speckleWindowSize=18, speckleRange=2, disp12MaxDiff=1)
        disparities.append(matcher.compute(gray[left], gray[right]).astype("f")/16)
    d, reverse = disparities
    y, x = np.indices(d.shape)
    other = np.clip(np.rint(x-d).astype(int), 0, d.shape[1]-1)
    texture = cv2.morphologyEx(gray[0], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    diff = np.abs(images[0].astype(np.int16) - images[1][y, other]).mean(axis=2)
    good = ((d > 1) & views[0][4] & views[1][4][y, other]
            & (np.abs(d+reverse[y, other]) < .7) & (texture > 3) & (diff < 8))
    yy, xx = np.where(good)
    # A consistent stereo disparity can still land metres behind a smooth
    # hillside. Search competing patches along each epipolar line. Use the
    # nearest plausible match plus a range reserve solely to carve free rays.
    max_disparity = d[good].copy()
    for shift in range(1, 128):
        delta = cv2.absdiff(images[0][:, shift:], images[1][:, :-shift]).max(axis=2)
        cost = cv2.boxFilter(delta, cv2.CV_32F, (7, 5))
        valid = (xx >= shift+4) & views[1][4][yy, np.maximum(0, xx-shift)]
        idx = np.flatnonzero(valid)
        column = xx[idx]-shift
        agree = (cost[yy[idx], column] < 5) & (delta[yy[idx], column] < 8)
        idx = idx[agree]
        max_disparity[idx] = np.maximum(max_disparity[idx], shift+1.2)
    pts = views[0][1] + rays[good]*(scale/d[good, None])
    range_fraction = .65*d[good]/max_disparity
    return pts, range_fraction, images[0][good], images[1][yy, other[good]], (views[0][1], views[1][1])


def measure_roadside(side, markings, color, cameras, rig):
    edge = paired_edge(markings, side, slope_tolerance=.07)
    if edge is None:
        return None
    sign = 1 if side == "right" else -1
    coverage = np.zeros((2, 12, 8), np.int32)
    face_stations = []
    color = np.asarray(color, dtype=np.float32)
    for pair in [(side+"-pillar", "front-wide"), (side+"-repeater", "rear")]:
        pts, range_fraction, left, right, origins = stereo_samples(cameras, rig, pair)
        lateral, y, z = sign*pts[:, 0], pts[:, 1], pts[:, 2]
        upright = (y > .30) & (y < 1.7) & (z > -5) & (z < 15) & (lateral > .85)
        if np.count_nonzero(upright & (lateral < 4.5)) >= 8:
            return None
        same_face = (np.abs(left-color).max(axis=1) < 24) & (np.abs(right-color).max(axis=1) < 24)
        face_stations.extend(z[upright & same_face & (lateral > 5) & (lateral < 20) & (z > 2)])
        for origin in origins:
            dx = lateral - sign*origin[0]
            for i, radius in enumerate((1.27, 1.42)):
                ratio = (radius-sign*origin[0])/np.maximum(.001, dx)
                valid = (dx > 0) & (ratio > 0) & (ratio < range_fraction)
                cross = origin + (pts[valid]-origin)*ratio[valid, None]
                bins, _, _ = np.histogram2d(cross[:, 2], cross[:, 1],
                    bins=(np.linspace(-2.5, 3.5, 13), np.linspace(.15, 1.75, 9)))
                coverage[i] += bins.astype(np.int32)
    # Two independently sampled lateral planes must have clear rays at more
    # than one height in every half-metre bin beside both bumpers.
    if np.any((coverage > 3).sum(axis=2) < 2) or len(face_stations) < 80:
        return None
    samples, _ = np.histogram(face_stations, bins=np.arange(2, 17, 2))
    if np.count_nonzero(samples >= 12) < 3:
        return None
    offset, slope, end = edge
    return dict(paintM=round(offset, 3), slope=round(slope, 4), endM=round(min(end, 12), 2),
                bodySideLimitM=1.27, observedSpanM=[-2.5, 3.5])
