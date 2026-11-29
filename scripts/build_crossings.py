# /// script
# requires-python = ">=3.11"
# dependencies = ["osmium>=4,<5", "shapely>=2,<3", "pillow>=11,<13", "numpy>=2,<3"]
# ///
"""Extract mapped sidewalks and marked/signal-controlled crossings for the bundled road graph."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import osmium

from build_map import clipped_ways, number


def crossing_tags(tags):
    """A positive sign does not override an explicit 'no markings' on either feature."""
    legacy = set(tags.get("crossing", "").split(";"))
    marks = tags.get("crossing:markings", "")
    excluded = bool({"unmarked", "no", "separate"} & legacy) or marks in ("no", "none")
    signals = tags.get("crossing:signals", "")
    controlled = signals in ("yes", "shared", "dedicated") or (
        signals != "no" and ("traffic_signals" in legacy or tags.get("highway") == "traffic_signals")
    )
    if not marks and legacy & {"zebra", "tiger"}:
        marks = next(iter(sorted(legacy & {"zebra", "tiger"})))
    if not marks and legacy & {"marked", "uncontrolled"}:
        marks = "yes"
    return {"excluded": excluded, "marks": marks if marks not in ("unknown", "no", "none") else "",
            "signals": controlled, "layer": int(number(tags.get("layer"), 0)) if tags.get("layer") else None}


def compatible(road, feature, layer):
    if layer is not None and layer != road["layer"]:
        return False
    for attribute in ("bridge", "tunnel"):
        if feature.get(attribute) and not road[attribute]:
            return False
    return True


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def direction(a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz)
    return (dx / length, dz / length) if length else (0, 0)


def ends_for(index, path, road_nodes):
    # Use adjacent node-to-node geometry as the local tangent on curved crossings.
    # Reach a curb/sidewalk at the way endpoint or split two carriageways at
    # their midpoint to avoid drawing the whole street twice.
    result = []
    for step in (-1, 1):
        last = len(path["p"]) - 1 if step == 1 else 0
        if index == last:
            continue
        end = path["p"][last]
        for k in range(index + step, last + step, step):
            if path["ids"][k] in road_nodes:
                end = [round((a + b) / 2, 1) for a, b in zip(path["p"][index], path["p"][k])]
                break
        if math.dist(path["p"][index], end) > 0.3:
            result.append(end)
    return result


def build(pbf, scene):
    road_nodes = defaultdict(list)
    for road_index, road in enumerate(scene["roads"]):
        for index, node_id in enumerate(road["ids"]):
            road_nodes[node_id].append((road_index, index))
    points, sidewalks, ways = {}, [], []
    walker_tags = osmium.filter.KeyFilter("highway", "footway", "path", "cycleway", "crossing", "crossing:markings")
    objects = osmium.FileProcessor(pbf).with_locations().with_filter(walker_tags)
    for obj in objects:
        tags = obj.tags
        if obj.is_node():
            if obj.id in road_nodes and (tags.get("highway") == "crossing" or tags.get("crossing") or tags.get("crossing:markings")):
                points[obj.id] = crossing_tags(tags)
            continue
        if not obj.is_way() or tags.get("foot") in ("no", "private") or tags.get("access") in ("no", "private"):
            continue
        kind = tags.get("highway")
        if kind not in ("footway", "path", "cycleway", "pedestrian"):
            continue
        subtype = tags.get("footway") or tags.get("path") or tags.get("cycleway")
        if subtype not in ("sidewalk", "crossing"):
            continue
        if kind == "cycleway" and tags.get("foot") not in ("yes", "designated", "permissive"):
            continue
        for group in clipped_ways(obj):
            feature = {"wayId": obj.id, "ids": [n for n, _ in group], "p": [p for _, p in group],
                       "layer": int(number(tags.get("layer"), 0))}
            for flag in ("bridge", "tunnel"):
                if tags.get(flag, "no") != "no":
                    feature[flag] = True
            if subtype == "sidewalk":
                sidewalks.append(feature)
            else:
                ways.append((feature, crossing_tags(tags)))
    candidates = defaultdict(list)
    for way_index, (path, info) in enumerate(ways):
        for i, node_id in enumerate(path["ids"]):
            if node_id in road_nodes:
                candidates[node_id].append((way_index, i))
    crossings, accepted = [], defaultdict(dict)
    for node_id in sorted(set(points) | set(candidates)):
        point = points.get(node_id, {})
        if point.get("excluded"):
            continue
        roads = [(r, i) for r, i in road_nodes[node_id] if compatible(scene["roads"][r], {}, point.get("layer"))]
        connected = []
        for way_index, i in candidates[node_id]:
            path, info = ways[way_index]
            if any(compatible(scene["roads"][r], path, info["layer"]) for r, _ in roads):
                connected.append((way_index, i, info))
        if not roads or any(info["excluded"] for _, _, info in connected):
            continue
        tag_sets = [point, *(info for _, _, info in connected)]
        signals = any(t.get("signals") for t in tag_sets)
        markings = next((m for t in tag_sets if (m := t.get("marks")) and m != "yes"), None)
        markings = markings or next((t["marks"] for t in tag_sets if t.get("marks")), None)
        if not (markings or signals):
            continue
        endpoints = [end for k, i, _ in connected for end in ends_for(i, ways[k][0], road_nodes)]
        r, i = roads[0]
        center = scene["roads"][r]["p"][i]
        sides = [(a, b) for j, a in enumerate(endpoints) for b in endpoints[j + 1:]]
        ends = min(sides, key=lambda ab: dot(direction(center, ab[0]), direction(center, ab[1])), default=None)
        if ends and dot(direction(center, ends[0]), direction(center, ends[1])) > -0.35:
            ends = None
        if connected:
            allowed = [(r, i) for r, i in roads if any(compatible(scene["roads"][r], ways[k][0], info["layer"])
                                                          for k, _, info in connected)]
            roads = allowed
        if ends:
            axis = direction(*ends)

            def alignment(choice):
                r, i = choice
                coords = scene["roads"][r]["p"]
                return abs(dot(axis, direction(coords[max(i - 1, 0)], coords[min(i + 1, len(coords) - 1)])))

            r, i = min(roads, key=alignment)
        else:
            r, i = roads[0]
        road = scene["roads"][r]
        record = {"nodeId": node_id, "roadIndex": r, "p": center, "signalized": signals,
                  "layer": road["layer"], "markings": markings or "unknown"}
        if ends:
            record["ends"] = ends
        crossings.append(record)
        for k, _, info in connected:
            if compatible(road, ways[k][0], info["layer"]):
                accepted[k][node_id] = record

    paths = []
    for k, matched in sorted(accepted.items()):
        path, info = ways[k]
        # Every carriageway along a walking path must qualify at this grade.
        road_hits = {n for n in path["ids"] if n in road_nodes}
        if road_hits != matched.keys() or len({record["layer"] for record in matched.values()}) != 1:
            continue
        records = list(matched.values())
        path.update(layer=records[0]["layer"], signalized=any(record["signalized"] for record in records),
                    markings=info["marks"] or records[0]["markings"])
        paths.append(path)
    return {"crossings": crossings, "sidewalks": sidewalks, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--map", type=Path, default=Path("public/data/portland.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("public/data/crossings.json.gz"))
    args = parser.parse_args()
    with gzip.open(args.map, "rt") as file:
        scene = json.load(file)
    result = build(args.pbf, scene)
    encoded = json.dumps(result, separators=(",", ":")).encode()
    with args.output.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as output:
        output.write(encoded)
    print({k: len(v) for k, v in result.items()}, f"{args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
