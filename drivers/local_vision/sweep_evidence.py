"""Camera-only features for the uncertainty of a predicted three-second lane conflict."""

import math
import numpy as np

RELATIONS = (
    "ahead in lane",
    "alongside left",
    "alongside right",
    "behind",
    "rear left",
    "rear right",
    "crossing path",
    "blocking front left",
    "blocking front right",
)
VIEWS = (
    "front-main",
    "front-wide",
    "front-narrow",
    "rear",
    "left-repeater",
    "right-repeater",
    "left-pillar",
    "right-pillar",
)


def features(actor, conflict, ego, near_crossing, junction, reach):
    a = actor
    shape = a["footprint"]
    x, z = shape["center"]
    age = a["ageS"]
    evidence = a.get("trackEvidence") or {}
    motion = evidence.get("motionMps")
    vx, vz = motion or (0.0, 0.0)
    yaw = math.radians(shape["axisDeg"] or 0.0)
    t = conflict["timeS"]
    ev = shape.get("observedFootprint") or a.get("observedFootprint") or shape
    last = a.get("forecast") or []
    dx, dz = (
        (last[-1][0] - a["at"][0], last[-1][1] - a["at"][1]) if last else (0.0, 0.0)
    )
    return np.array(
        [
            ego,
            t,
            reach,
            x,
            z,
            abs(x),
            abs(z),
            a["at"][0] - x,
            a["at"][1] - z,
            shape["widthM"],
            shape["lengthM"],
            shape.get("heightM", 0),
            math.sin(2 * yaw),
            math.cos(2 * yaw),
            float(shape["axisDeg"] is not None),
            shape.get("boxIoU", 0),
            shape.get("worstViewIoU", 0),
            shape.get("cameraCount", 0),
            a["confidence"],
            age,
            evidence.get("geometryWeight", 0),
            evidence.get("weight", 0),
            min(8.0, evidence.get("observedForS", 0)),
            min(40, evidence.get("exposures", 0)),
            min(4, evidence.get("axisAgeS") or 0),
            vx,
            vz,
            vz - ego,
            float(motion is not None),
            dx,
            dz,
            x + vx * t,
            z + (vz - ego) * t,
            ev["center"][0] - x,
            ev["center"][1] - z,
            near_crossing,
            junction,
            *(float(a["relation"] == v) for v in RELATIONS),
            *(float(v in a["views"]) for v in VIEWS),
            *(
                float(a["kind"] == v)
                for v in ("car", "truck", "bus", "pedestrian", "bicycle", "motorcycle")
            ),
        ],
        dtype="f8",
    )


class SweepEvidence:
    def __init__(self, path):
        from safetensors.numpy import load_file

        self.a = load_file(str(path))
        a = self.a
        self.ids = np.arange(len(a["feature"]))
        if (
            a["criteria"].shape != (2,)
            or a["children"].shape != (*a["feature"].shape, 2)
            or a["values"].shape != (*a["feature"].shape, 3)
        ):
            raise ValueError("Invalid camera sweep checkpoint")

    def scores(self, x):
        a = self.a
        i = self.ids
        n = np.zeros(len(i), dtype=int)
        x = np.asarray(x, "f4")
        for _ in range(40):
            f = a["feature"][i, n]
            live = f >= 0
            if not live.any():
                return a["values"][i, n].mean(0)
            child = a["children"][
                i, n, (x[np.maximum(f, 0)] > a["cuts"][i, n]).astype(int)
            ]
            if (child[live] < 0).any():
                raise ValueError("Broken sweep tree")
            n = np.where(live, child, n)
        raise ValueError("Excessive sweep tree depth")
