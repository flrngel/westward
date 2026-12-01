"""Lane position, obstacle range and ego motion estimated from four calibrated RGB cameras."""
import math

import cv2
import numpy as np


WIDTH, HEIGHT = 320, 180
FOCAL = WIDTH / (2 * math.tan(math.radians(50 / 2)))
HORIZON = HEIGHT / 2 - FOCAL * math.tan(math.radians(1.5))
CAMERA_HEIGHT = 1.36
FORWARD_RANGE_M = 50.
CAMERA_TO_BUMPER_M = 1.67
ROWS = np.arange(HEIGHT)
DEPTH = FOCAL * CAMERA_HEIGHT / np.maximum(1., ROWS - HORIZON)
# X grows toward the driver's right. Geometry is approximate on grades.
GROUND_X = (np.arange(WIDTH) - WIDTH / 2)[None, :] * DEPTH[:, None] / FOCAL


def paint_center(light, road_light, previous):
    # Model each candidate stripe on the ground plane so a nearby paint
    # sample and a distant sample constrain the same lane heading.
    samples = []
    for y in range(105, 177, 3):
        painted = light[y] > road_light + 52
        starts, ends = np.flatnonzero(np.diff(np.r_[False, painted, False])).reshape(-1, 2).T
        depth = DEPTH[y]
        predicted = previous[0] + previous[1] * depth
        stripes = [(GROUND_X[y, a] + GROUND_X[y, b - 1]) / 2 for a, b in zip(starts, ends)
                   if .045 <= (b - a) * depth / FOCAL <= .40]
        for side in (-1, 1):
            expected = predicted + side * 1.65
            if stripes:
                nearest = min(stripes, key=lambda x: abs(x - expected))
                if abs(nearest - expected) < .85:
                    samples.append((depth, nearest - side*1.65))
    if len(samples) < 8:
        return None
    z, x = np.asarray(samples).T
    # A robust line fit rejects isolated bright car parts and crosswalk bars.
    differences = z[:, None] - z
    far = np.abs(differences) > 3
    if not far.any():
        return None
    slope = float(np.median((x[:, None] - x)[far] / differences[far]))
    intercept = float(np.median(x - z*slope))
    fit = np.abs(x - (intercept + slope*z)) < .28
    if fit.sum() < 7 or np.ptp(z[fit]) < 3.5:
        return None
    return intercept, slope, float(fit.mean())


def longitudinal_paint(light_difference, near):
    # A white stripe can reach the bottom of the picture beside the bumper.
    # Its projected width stays narrow over metres of pavement. Remove just
    # those bright pixels; feet, tires and shadows alongside remain visible.
    bright = ((light_difference > 28) & near[:, None]).astype(np.uint8)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(bright)
    paint = np.zeros_like(bright)
    for index, (x, y, w, h, _) in enumerate(boxes[1:], 1):
        if h < 10 or DEPTH[y] - DEPTH[y+h-1] < 3.:
            continue
        mask = labels[y:y+h, x:x+w] == index
        widths = mask.sum(axis=1) * DEPTH[y:y+h] / FOCAL
        if np.quantile(widths, .8) < .45:
            paint[y:y+h, x:x+w][mask] = 1
    return cv2.dilate(paint, np.ones((3, 3), dtype=np.uint8)).astype(bool)


def visible_obstacle(lab, reference):
    # Find upright, non-pavement regions with ground contact in the swept
    # vehicle corridor. Lane paint and flat shadows have different profiles.
    light, a, b = lab.transpose(2, 0, 1)
    dl = light - reference[0]
    color = np.hypot(a - reference[1], b - reference[2])
    foreign = (color > 7) | (dl < -21) | (dl > 31)
    # Separate thin paint from vertical objects; legs and wheels may be thin
    # at distance, so test the component's size in projected metres below.
    near = (DEPTH > 2.4) & (DEPTH < FORWARD_RANGE_M)
    paint = longitudinal_paint(dl, near)
    mask = foreign & ~(paint & (dl > 5)) & near[:, None] & (np.abs(GROUND_X) < 2.15)
    n, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    distance = None
    for index, (x, y, w, h, area) in enumerate(boxes[1:n], 1):
        foot = y + h - 1
        z = DEPTH[foot]
        if h*z/FOCAL < .32 or w*z/FOCAL < .12 or area < 10:
            continue
        # Accept only components that occupy space inside the path at the
        # bottom, excluding continuous lane stripes and the adjacent sidewalk.
        fx = np.flatnonzero(labels[foot, x:x+w] == index) + x
        if not len(fx) or np.min(np.abs(GROUND_X[foot, fx])) > 1.18:
            continue
        if foot >= HEIGHT-2 and (abs(GROUND_X[foot, x+w//2])>1.0 or h/w > 4):
            continue
        distance = z if distance is None else min(distance, z)
    return None if distance is None else float(distance)


# Calibrations correspond to the four exterior cameras in src/rig.js.
# The rectangular patches sample only RGB pixels a known distance below
# each lens. Their longitudinal translation supplies a metric speed estimate.
SCALE = 24  # ground-patch pixels per metre


def ground_projection(x_extent, z_extent, mount_x, mount_z, height, yaw_deg, pitch_deg, fov_deg):
    yaw, pitch, fov = map(math.radians, (yaw_deg, pitch_deg, fov_deg))
    focal = 320 / math.tan(fov / 2)
    z, x = np.mgrid[z_extent[0]:z_extent[1]:1/SCALE, x_extent[0]:x_extent[1]:1/SCALE].astype(np.float32)
    dx, dz = x - mount_x, z - mount_z
    along = dx * math.sin(yaw) + dz * math.cos(yaw)
    right = dx * math.cos(yaw) - dz * math.sin(yaw)
    depth = np.maximum(.1, along * math.cos(pitch) - height * math.sin(pitch))
    u = 320 + focal * right / depth
    v = 180 + focal * (height * math.cos(pitch) + along * math.sin(pitch)) / depth
    return u.astype(np.float32), v.astype(np.float32)


PROJECTIONS = {
    "front-main": ground_projection((-2.8, 2.8), (4.8, 18.), 0, .66, 1.36, 0, -1.5, 50),
    "right-pillar": ground_projection((2, 9), (-1.5, 11), .87, -.12, 1.19, 67, -3, 90),
    "left-pillar": ground_projection((-9, -2), (-1.5, 11), -.87, -.12, 1.19, -67, -3, 90),
    "rear": ground_projection((-3, 3), (-16., -3.4), 0, -2.32, .84, 180, -8, 110),
}


def ground_matches(previous, current, dt):
    matches = []
    back, ahead = int(3 * dt * SCALE) + 1, int(17 * dt * SCALE) + 2
    for y in range(back + 3, current.shape[0] - ahead - 24, 38):
        for x in range(8, current.shape[1] - 25, 31):
            patch = current[y:y+24, x:x+19]
            if patch.std() < 2 or patch.min() < 2:
                continue
            search = previous[y-back:y+24+ahead, x-5:x+24]
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (i, j) = cv2.minMaxLoc(scores)
            if peak < .67 or i in (0, 10):
                continue
            scores[max(0, j-3):j+4] = 0
            if peak - scores.max() >= .04:
                matches.append((j - back, peak))
    return matches


def image_speed(matches, dt):
    if len(matches) < 3:
        return None
    shift, weight = np.asarray(matches).T
    agree = np.abs(shift[:, None] - shift) <= max(2., SCALE * dt * .75)
    consensus = agree[np.argmax(agree @ weight)]
    if consensus.sum() < max(3., len(matches) * .2):
        return None
    return float(np.median(shift[consensus]) / (SCALE * dt))


class RoadPerception:
    def __init__(self):
        self.lane = (0., 0.)
        self.ground = {}
        self.time = None

    def update(self, cameras, now):
        def pixels(name):
            source = cameras[name]
            return source if isinstance(source, np.ndarray) else cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        front = pixels("front-main")
        frame = cv2.resize(front, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        road = np.median(lab[139:176, 132:188].reshape(-1, 3), axis=0)
        measured = paint_center(lab[:, :, 0], road[0], self.lane)
        if measured is not None:
            self.lane = measured[:2]
        dt = now - self.time if self.time is not None else 0
        matches = []
        for name, projection in PROJECTIONS.items():
            gray = (cv2.cvtColor(front, cv2.COLOR_BGR2GRAY) if name == "front-main" else
                    cv2.cvtColor(pixels(name), cv2.COLOR_BGR2GRAY))
            if gray.shape != (360, 640):
                gray = cv2.resize(gray, (640, 360))
            ground = cv2.remap(gray, *projection, cv2.INTER_LINEAR)
            if name in self.ground and 0 < dt <= .5:
                matches.extend(ground_matches(self.ground[name], ground, dt))
            self.ground[name] = ground
        speed = image_speed(matches, dt)
        self.time = now
        steer = None
        if measured is not None:
            offset, heading = self.lane
            aim = offset + 7.5*heading
            steer = float(np.clip(math.degrees(math.atan2(2*2.85*aim, 7.5**2+aim**2)) * 14.5/450, -.65, .65))
        return {"steer": steer, "speedMps": speed, "obstacleM": visible_obstacle(lab, road),
                "laneOffsetM": None if measured is None else float(measured[0]),
                "laneHeadingDeg": None if measured is None else math.degrees(math.atan(measured[1])),
                "laneInlierFraction": None if measured is None else measured[2]}
