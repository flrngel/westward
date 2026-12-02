# /// script
# requires-python = ">=3.11"
# dependencies = ["osmium>=4,<5", "shapely>=2,<3", "pillow>=11,<13", "numpy>=2,<3"]
# ///
"""Build the offline Portland scene. Usage: uv run scripts/build_map.py portland.osm.pbf"""
import argparse
import gzip
import io
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import osmium
import shapely
from PIL import Image
from shapely.geometry import LineString, Point, box
from shapely.ops import polygonize, unary_union

ORIGIN = -122.68, 45.52
LON_M = 111320 * math.cos(math.radians(ORIGIN[1]))
LAT_M = 111320
# Includes the Fremont Bridge, east bank, Sylvan, Cedar Hills and downtown Beaverton.
BBOX = -122.832, 45.470, -122.650, 45.546
BOUNDS = box(*BBOX)
ROAD_CLASSES = set("motorway trunk primary secondary tertiary motorway_link trunk_link primary_link secondary_link tertiary_link unclassified residential living_street service".split())
FALLBACK_LANES = {"motorway": 3, "trunk": 3, "service": 1}

# These undivided Murray ways have no OSM lane count. OSIP 2024 imagery
# shows two through lanes each way, bike lanes and a central turn pocket.
# Never replace a subsequently mapped count or apply this to the frontage roads.
MURRAY_PROFILES = {58690317, 58690329, 159429993, 159429994}


def apply_corridor_profile(road, tags):
    if (road["wayId"] in MURRAY_PROFILES and not road["oneway"]
            and road["kind"] == "primary" and "lanes" not in tags
            and not any(k in road for k in ("forwardLanes", "backwardLanes", "centerLanes"))):
        road.update(lanes=5, forwardLanes=2, backwardLanes=2, centerLanes=1)
        if tags.get("cycleway") == "lane":
            road.update(leftBikeLane=True, rightBikeLane=True)
LANDMARK_NAMES = {"portlandia", "white stag sign", "portland oregon sign", "union station", "pioneer courthouse square", "pioneer courthouse", "powell's city of books", "us bancorp tower", "pittock mansion", "jamison square", "the fields park", "lovejoy fountain", "keller fountain", "mill ends park", "portland building", "westside commons", "patricia reser center for the arts"}


def project(lon, lat):
    return [round((lon - ORIGIN[0]) * LON_M, 1), round((ORIGIN[1] - lat) * LAT_M, 1)]


def to_metres(coords):
    return (coords - np.array(ORIGIN)) * [LON_M, -LAT_M]


def inside(lon, lat):
    return BBOX[0] <= lon <= BBOX[2] and BBOX[1] <= lat <= BBOX[3]


def number(value, default):
    match = re.match(r"-?\d+(?:\.\d+)?", value or "")
    return float(match.group()) if match else default


def lane_metadata(tags, oneway):
    result = {}
    if tags.get("tunnel", "no") != "no" and tags.get("bicycle") in ("yes", "designated", "permissive"):
        result["bikeTunnel"] = True
    center = tags.get("lanes:both_ways")
    if center and center.isdigit():
        result["centerLanes"] = int(center)
    for direction in ("forward", "backward"):
        suffix = ":" + direction
        count = tags.get("lanes" + suffix)
        if count and count.isdigit():
            result[direction + "Lanes"] = int(count)
        with_way = oneway == (1 if direction == "forward" else -1)
        def lane_tags(key):
            value = tags.get(key + ":lanes" + suffix)
            if value is None and with_way:
                value = tags.get(key + ":lanes")
            return (value or "").split("|")
        access = lane_tags("motor_vehicle")
        if access == [""]:
            access = lane_tags("access")
        buses = lane_tags("bus")
        mask = 0
        for i, bus in enumerate(buses):
            if bus == "designated" and (i >= len(access) or access[i] not in ("yes", "permissive")):
                mask |= 1 << i  # OSM lists lanes from the median toward the curb.
        if mask:
            result[direction + "BusMask"] = mask
        elif tags.get("lanes:bus" + suffix) == "1" and tags.get("busway:right") == "lane":
            result[direction + "CurbBus"] = True
    for side in ("left", "right"):
        cycle = tags.get("cycleway:" + side, tags.get("cycleway:both"))
        if cycle == "lane":
            result[side + "BikeLane"] = True
    access = tags.get("motorcar", tags.get("motor_vehicle", tags.get("vehicle", tags.get("access"))))
    if access in ("no", "private", "psv", "bus"):
        result["restrictedCars"] = True
    return result


def landmark_kind(tags):
    if not (name := tags.get("name")):
        return None
    if tags.get("tourism") == "artwork":
        return tags.get("artwork_type", "artwork")
    if tags.get("historic") in ("monument", "memorial") or name.lower() in LANDMARK_NAMES:
        return tags.get("historic") or tags.get("leisure") or "landmark"
    return None


def area_kind(tags):
    if tags.get("building") not in (None, "no", "roof"):
        return "building"
    if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
        return "water"
    if tags.get("natural") in ("wood", "scrub") or tags.get("landuse") == "forest":
        return "wood"
    if tags.get("leisure") in ("park", "garden", "golf_course", "pitch", "nature_reserve") or tags.get("landuse") in ("grass", "recreation_ground", "village_green", "meadow", "cemetery"):
        return "park"
    if tags.get("amenity") == "parking" and tags.get("parking") not in ("underground", "multi-storey"):
        return "parking"
    return None


def building_height(tags, kind, area):
    height = tags.get("height")
    if height:
        metres = number(height, 0)
        if re.search(r"ft|feet|'", height):
            metres *= 0.3048
        if 1 <= metres <= 400:
            return round(metres, 1)
    levels = number(tags.get("building:levels"), 0)
    if levels > 0:
        return round(levels * 3.25, 1)
    defaults = {"house": 5.8, "detached": 5.8, "garage": 3.0, "garages": 3.0, "shed": 3.0, "apartments": 12, "commercial": 10.5, "retail": 6.5, "industrial": 8, "office": 15}
    return defaults.get(kind, 6.0 if area < 230 else 9.0)


def ring_points(ring):
    return [[round(x, 1), round(z, 1)] for x, z in list(ring.coords)[:-1]]


def clipped_ways(way):
    # Keep original IDs at both ends of every segment. This preserves junction
    # topology, including stacked ramps whose projected coordinates coincide.
    group = []
    for node in way.nodes:
        if node.location.valid() and inside(node.lon, node.lat):
            group.append((node.ref, project(node.lon, node.lat)))
        else:
            if len(group) >= 2:
                yield group
            group = []
    if len(group) >= 2:
        yield group


class Extract:
    def __init__(self):
        self.roads = []
        self.rails = []
        self.buildings = []
        self.areas = []
        self.signals = []
        self.stops = []
        self.trees = []
        self.landmarks = []
        self.factory = osmium.geom.WKBFactory()

    def node(self, obj):
        t = obj.tags
        lon, lat = obj.lon, obj.lat
        if not inside(lon, lat):
            return
        if t.get("highway") == "traffic_signals":
            self.signals.append(project(lon, lat))
        if t.get("highway") == "stop":
            self.stops.append(project(lon, lat))
        if t.get("natural") == "tree":
            self.trees.append(project(lon, lat))
        if kind := landmark_kind(t):
            self.landmarks.append({"name": t["name"], "p": project(lon, lat), "kind": kind})

    def way(self, obj):
        t = obj.tags
        kind, rail = t.get("highway"), t.get("railway")
        if kind not in ROAD_CLASSES and rail not in ("tram", "light_rail", "rail"):
            return
        if kind in ROAD_CLASSES:
            if t.get("area") == "yes" or t.get("motor_vehicle") in ("no", "private") or t.get("access") in ("no", "private"):
                return
            # Retain public alleys, drive aisles and usable through streets.
            if kind == "service" and t.get("service") in ("driveway", "parking_aisle", "drive-through", "emergency_access"):
                return
        for group in clipped_ways(obj):
            points = [pt for _, pt in group]
            if rail in ("tram", "light_rail", "rail"):
                self.rails.append({"p": points, "kind": rail, "layer": int(number(t.get("layer"), 0))})
            if kind not in ROAD_CLASSES:
                continue
            ow = t.get("oneway", "yes" if kind in ("motorway", "motorway_link") or t.get("junction") == "roundabout" else "no")
            oneway = -1 if ow == "-1" else int(ow in ("yes", "true", "1"))
            default_lanes = FALLBACK_LANES.get(kind, 1 if oneway else 2)
            speed = t.get("maxspeed", "")
            mph = number(speed, 0)
            if "mph" not in speed:
                mph /= 1.609344
            road = {"wayId": obj.id, "name": t.get("name") or t.get("ref", ""), "kind": kind, "p": points, "ids": [i for i, _ in group],
                    "oneway": oneway, "lanes": max(1, min(10, int(number(t.get("lanes"), default_lanes)))),
                    "layer": int(number(t.get("layer"), 0)), "bridge": t.get("bridge", "no") != "no",
                    "tunnel": t.get("tunnel", "no") != "no"}
            road.update(lane_metadata(t, oneway))
            apply_corridor_profile(road, t)
            if "lanes" not in t and "forwardLanes" in road and "backwardLanes" in road:
                road["lanes"] = max(1, road["forwardLanes"] + road["backwardLanes"] + road.get("centerLanes", 0))
            if mph:
                road["speedMph"] = round(mph)
            if t.get("ref"):
                road["ref"] = t["ref"]
            self.roads.append(road)

    def area(self, obj):
        t = obj.tags
        kind, mark = area_kind(t), landmark_kind(t)
        if not kind and not mark:
            return
        # Reject small, out-of-area features without allocating a GEOS polygon.
        outer = next(iter(obj.outer_rings()), None)
        if outer is None:
            return
        first = outer[0]
        if not inside(first.lon, first.lat):
            # A riverbank/park can begin far beyond our local window.
            if kind not in ("water", "wood", "park"):
                return
        try:
            geom = shapely.from_wkb(bytes.fromhex(self.factory.create_multipolygon(obj)))
            if not geom.intersects(BOUNDS):
                return
            if not BOUNDS.covers(geom):
                geom = shapely.intersection(shapely.make_valid(geom), BOUNDS)
            if geom.is_empty:
                return
            geom = shapely.transform(geom, to_metres)
        except (RuntimeError, shapely.errors.GEOSException):
            return
        if mark:
            c = geom.representative_point()
            self.landmarks.append({"name": t["name"], "p": [round(c.x, 1), round(c.y, 1)], "kind": mark})
        if not kind:
            return
        for poly in shapely.get_parts(geom):
            if poly.geom_type != "Polygon" or poly.area < (15 if kind == "building" else 30):
                continue
            poly = poly.simplify(0.4 if kind == "building" else 1, preserve_topology=True)
            feature = {"p": ring_points(poly.exterior)}
            if t.get("name"):
                feature["name"] = t["name"]
            holes = [ring_points(ring) for ring in poly.interiors]
            if holes:
                feature["holes"] = holes
            if kind == "building":
                subtype = t.get("building", "yes")
                feature.update(h=building_height(t, subtype, poly.area), kind=subtype)
                if color := t.get("building:colour"):
                    feature["color"] = color
                self.buildings.append(feature)
            else:
                feature["kind"] = kind
                self.areas.append(feature)


def add_willamette(areas, pbf):
    # The relation extends far beyond the city PBF. The local banks are
    # complete, but osmium cannot assemble the full upstream river polygon.
    # Polygonize the clipped original bank lines against the study boundary.
    burnside = Point(-122.669, 45.523)
    local_burnside = Point(*project(burnside.x, burnside.y))
    if any(shapely.Polygon(a["p"], a.get("holes")).covers(local_burnside)
           for a in areas if a["kind"] == "water"):
        return
    relation_id = 215160
    members = set()
    for relation in osmium.FileProcessor(pbf, osmium.osm.RELATION):
        if relation.id == relation_id:
            members = {m.ref for m in relation.members if m.type == "w" and m.role in ("outer", "inner")}
            break
    banks = [BOUNDS.boundary]
    processor = osmium.FileProcessor(pbf).with_locations()
    processor.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.IdFilter(members))
    for way in processor:
        if not all(node.location.valid() for node in way.nodes):
            continue
        clipped = LineString([(node.lon, node.lat) for node in way.nodes]).intersection(BOUNDS)
        if not clipped.is_empty:
            banks.append(clipped)
    polygon = next((face for face in polygonize(unary_union(banks)) if face.contains(burnside)), None)
    if not polygon or len(polygon.exterior.coords) < 10:
        raise RuntimeError("The local Willamette shoreline could not be assembled")
    water = shapely.transform(polygon, to_metres).simplify(0.8, preserve_topology=True)
    areas.append({"kind": "water", "name": "Willamette River", "p": ring_points(water.exterior),
                  "holes": [ring_points(ring) for ring in water.interiors]})


def terrain():
    zoom, step = 12, 80
    west, north = project(BBOX[0], BBOX[3])
    east, south = project(BBOX[2], BBOX[1])
    x, z = math.floor(west / step) * step, math.floor(north / step) * step
    w, h = math.ceil((east - x) / step) + 1, math.ceil((south - z) / step) + 1
    span = 256 * 2 ** zoom
    lons = ORIGIN[0] + (x + np.arange(w) * step) / LON_M
    lats = ORIGIN[1] - (z + np.arange(h) * step) / LAT_M
    px = np.floor((lons + 180) / 360 * span).astype(int)
    py = np.floor((1 - np.arcsinh(np.tan(np.radians(lats))) / np.pi) / 2 * span).astype(int)

    def fetch(pair):
        tx, ty = pair
        req = Request(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{tx}/{ty}.png",
                      headers={"User-Agent": "PortlandDrivingSimulatorMapBuilder/1"})
        with urlopen(req, timeout=30) as response:
            rgb = np.asarray(Image.open(io.BytesIO(response.read())).convert("RGB"), dtype=float)
        return pair, rgb[:, :, 0] * 256 + rgb[:, :, 1] + rgb[:, :, 2] / 256 - 32768

    pairs = [(tx, ty) for tx in set(px // 256) for ty in set(py // 256)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tiles = dict(pool.map(fetch, pairs))
    values = [round(tiles[(xx // 256, yy // 256)][yy % 256, xx % 256], 1) for yy in py for xx in px]
    return {"x": x, "z": z, "step": step, "w": w, "h": h, "values": values}


def turn_restrictions(pbf, roads):
    ways = {road["wayId"] for road in roads}
    nodes = {node for road in roads for node in road["ids"]}
    result = []
    for rel in osmium.FileProcessor(pbf, osmium.osm.RELATION):
        tags = rel.tags
        if tags.get("type") != "restriction" or {"motorcar", "motor_vehicle", "vehicle"} & set(tags.get("except", "").split(";")):
            continue
        rule = tags.get("restriction:motorcar") or tags.get("restriction:motor_vehicle") or tags.get("restriction", "")
        if not rule.startswith(("only_", "no_")):
            continue
        via = [m.ref for m in rel.members if m.role == "via" and m.type == "n"]
        if len(via) != 1 or via[0] not in nodes:
            continue
        for a in (m.ref for m in rel.members if m.role == "from" and m.type == "w" and m.ref in ways):
            for b in (m.ref for m in rel.members if m.role == "to" and m.type == "w" and m.ref in ways):
                result.append([via[0], a, b, rule])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("public/data/portland.json.gz"))
    args = parser.parse_args()
    ext = Extract()
    processor = osmium.FileProcessor(args.pbf).with_locations().with_areas()
    processor.with_filter(osmium.filter.KeyFilter("highway", "railway", "building", "natural", "waterway", "landuse", "leisure", "amenity", "tourism", "historic", "name"))
    for obj in processor:
        if obj.is_node():
            ext.node(obj)
        elif obj.is_way():
            ext.way(obj)
        elif obj.is_area():
            ext.area(obj)
    with osmium.io.Reader(str(args.pbf)) as reader:
        data_timestamp = reader.header().get("osmosis_replication_timestamp") or reader.header().get("timestamp")
    add_willamette(ext.areas, args.pbf)
    result = {"origin": ORIGIN, "bbox": BBOX, "timestamp": data_timestamp, "roads": ext.roads, "turnRestrictions": turn_restrictions(args.pbf, ext.roads), "buildings": ext.buildings, "areas": ext.areas, "signals": ext.signals, "stops": ext.stops,
              "landmarks": ext.landmarks, "rails": ext.rails, "trees": ext.trees, "terrain": terrain()}
    result["terrain"]["patches"] = [json.loads(Path(__file__).with_name(name).read_text())
                                    for name in ("burnside-ground.json", "burnside-i405-ground.json")]
    with gzip.open(Path(__file__).with_name("west-hills-ground.json.gz")) as samples:
        result["terrain"]["patches"].extend(json.load(samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=8, mtime=0) as writer:
        writer.write(json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode())
    print({key: len(value) for key, value in result.items() if isinstance(value, list)}, args.output.stat().st_size, file=sys.stderr)


if __name__ == "__main__":
    main()
