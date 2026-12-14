"""Camera-based, bounded reverse recovery shared by the local visual drivers."""
import io
import numpy as np

from PIL import Image


FRONT = {
    "maneuver": "The car is stuck, faces a physical obstruction, or needs room to reposition.",
    "wait": "We are waiting in traffic, at a signal, or for a person. Stay in place.",
    "open": "There is an open drivable path in front of the bumper.",
}
REAR = {
    "clear": "There is open space directly behind the bumper for a slow one-metre reverse. Distant objects and a parallel railing are outside the path.",
    "blocked": "A person, bicycle, vehicle or solid obstacle is close in the reversing path, or the space cannot be seen.",
}


EXIT = {
    "left": "The usable traffic lane is to the left. Curve left to rejoin it.",
    "right": "The usable traffic lane is to the right. Curve right to rejoin it.",
    "ahead": "Clear asphalt for motor traffic extends straight out from the camera bumper, with the car centered between the painted lane boundaries.",
    "wait": "A person or obstruction blocks the way, or there is no visible path back to a travel lane. Hold position.",
}


def classify(model, jpeg, prompt, criteria):
    with Image.open(io.BytesIO(jpeg)) as image:
        view = image.convert("RGB").resize((400, 225), Image.Resampling.BILINEAR)
    question = {"type": "choice", "instructions": prompt, "criteria": criteria}
    return model.system_one(prompt, {"scene": question}, media=[view])["answers"]["scene"]


def road_image(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        gray = np.asarray(image.convert("L").resize((96, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    return gray[28:60].reshape(4, 8, 8, 12).transpose(0, 2, 1, 3).reshape(32, 8, 12)


def stationary(before, after):
    # Compare textured near-field patches so passing traffic can occupy part
    # of a view without masking stationary lane paint or road edges.
    textured = before.std(axis=(1, 2)) > 7
    if np.count_nonzero(textured) < 4:
        return False
    difference = np.abs(before[textured] - after[textured]).mean(axis=(1, 2))
    return np.quantile(difference, .4) < .65


class ReverseRecovery:
    def __init__(self):
        self.image = None
        self.last_time = None
        self.pushing = False
        self.still = 0.
        self.phase = "drive"
        self.until = self.retry_after = 0.

    def command(self, now, cameras, forward, model):
        views = (road_image(cameras["front-main"]), road_image(cameras["rear"]))
        dt = 0. if self.last_time is None else now - self.last_time
        if self.image is None or not self.pushing or dt < 0 or dt > 1.1:
            self.still = 0.
            self.image, self.last_time = views, now
        elif dt >= .39:
            stopped = all(stationary(a, b) for a, b in zip(self.image, views))
            self.still = self.still + dt if stopped else 0.
            self.image, self.last_time = views, now
        self.pushing = False
        audit = {}
        if self.phase == "drive" and now >= self.retry_after and self.still >= 3 - 1e-6:
            audit["front"] = classify(model, cameras["front-main"], "Forward camera. We applied throttle but did not move. Should we wait for traffic or is room needed to reposition?", FRONT)
            self.retry_after = now + 1.
            if audit["front"]["choice"] != "wait" and forward["throttle"] > 0 and not forward["brake"]:
                self.phase = "reverse"
                self.until = now + 1.5
        if self.phase == "reverse":
            if now < self.until - 1e-6:
                audit["rear"] = classify(model, cameras["rear"], "Rear bumper camera. Is the space directly behind the car clear for backing up?", REAR)
                if audit["rear"]["choice"] == "clear" and audit["rear"]["confidence"] >= .6:
                    return dict(forward, gear="R", steer=0, throttle=.48, brake=0, indicator="off"), dict(audit, phase="reverse")
            self.phase = "brake"
            self.until = now + 1.
        if self.phase == "brake":
            if now < self.until - 1e-6:
                # Drive is engaged by the simulator only after the car stops.
                return dict(forward, gear="D", steer=0, throttle=0, brake=1, indicator="off"), dict(audit, phase="brake")
            self.phase = "exit"
        if self.phase == "exit":
            prompt = ("Forward camera after backing away from a blockage. Where is the nearest accessible "
                      "motor vehicle travel lane relative to our front bumper? A sidewalk or cycle lane is unsuitable.")
            exit_view = classify(model, cameras["front-main"], prompt, EXIT)
            audit["exit"] = exit_view
            side = exit_view["choice"]
            if side in ("left", "right"):
                prompt = f"{side.title()} side camera. Is there clear space immediately beside the car to turn slowly into the lane?"
                audit["side"] = classify(model, cameras[side + "-pillar"], prompt, {
                    "clear": "The adjacent ground is clear immediately alongside the vehicle.",
                    "occupied": "A vehicle, pedestrian, cyclist, barrier or unseen area occupies the adjacent path."})
                if audit["side"]["choice"] == "clear" and audit["side"]["confidence"] >= .65 and forward["brake"] == 0:
                    return dict(forward, gear="D", throttle=.29, brake=0, steer=-.55 if side=="left" else .55,
                                indicator=side), dict(audit, phase="rejoin")
            elif side == "ahead" and exit_view["confidence"] >= .75 and forward["brake"] == 0:
                self.phase = "drive"
                self.retry_after = now + 3.
            if self.phase == "exit":
                return dict(forward, gear="D", throttle=0, brake=1, steer=0), dict(audit, phase="wait")
        self.pushing = forward["throttle"] > .15 and not forward["brake"] and forward.get("gear", "D") == "D"
        return forward, dict(audit, phase="drive")
