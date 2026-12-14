# /// script
# requires-python = ">=3.11"
# dependencies = ["rasterio>=1.4,<2", "numpy>=2,<3"]
# ///
"""Extract 5 m terrain tiles along the Nike route from the USGS Portland Metro 1 m DEM."""
import argparse
import gzip
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window


def open_tunnel_approaches(patches, roads):
    # The bare-earth surface includes the hillside over the Burnside tunnel.
    # Estimate its road grade from open pavement on either side of the portals.
    ways = {r["wayId"]: r["p"] for r in roads}
    west = np.asarray(ways[32654068][-1])
    begin, end = np.asarray(ways[123617268][-2]), np.asarray(ways[27479657][1])
    axis = (end-begin)/np.linalg.norm(end-begin)
    length = np.dot(end-begin, axis)
    by_tile = {(p["x"], p["z"]): p for p in patches}

    def height(point):
        x, z = point
        p = by_tile[(math.floor(x/320)*320, math.floor(z/320)*320)]
        u, v = (x-p["x"])/p["step"], (z-p["z"])/p["step"]
        i, j = math.floor(u), math.floor(v)
        a, b, c, d = np.array(p["values"]).reshape(p["h"], p["w"])[j:j+2, i:i+2].ravel()
        u, v = u-i, v-j
        return a+(b-a)*u+(c-a)*v if u+v<=1 else d+(c-d)*(1-u)+(b-d)*(1-v)

    base, top = height(begin), height(end)
    portal = np.dot(west-begin, axis)
    for p in patches:
        if not (p["x"]-100 < west[0] < p["x"]+420 and p["z"]-100 < west[1] < p["z"]+420):
            continue
        row, col = np.indices((p["h"], p["w"]))
        dx, dz = p["x"]+col*p["step"]-begin[0], p["z"]+row*p["step"]-begin[1]
        station = dx*axis[0]+dz*axis[1]
        lateral = abs(dx*axis[1]-dz*axis[0])
        floor = base+(top-base)*station/length
        # Keep the crossing street and the hillside directly over the bore.
        # The east portal already meets the observed pavement. Excavating it
        # would pull the adjacent upper-level NW Barnes Road into the cut.
        mouth = station-portal+12
        weight = np.clip(np.minimum.reduce([station+8, length+8-station, 20-lateral, mouth])/8, 0, 1)
        # Protect every DEM vertex used by the upper streets and the service
        # drive. Interpolating a changed vertex also affects adjacent cells.
        for way_id, buffer in ((5541152, 10), (5521461, 10), (1160763744, 8)):
            for a, b in zip(ways[way_id], ways[way_id][1:]):
                vx, vz = b[0]-a[0], b[1]-a[1]
                xx, zz = dx+begin[0]-a[0], dz+begin[1]-a[1]
                along = np.clip((xx*vx+zz*vz)/(vx*vx+vz*vz), 0, 1)
                distance = np.hypot(xx-along*vx, zz-along*vz)
                weight = np.minimum(weight, np.clip((distance-buffer)/3, 0, 1))
        dem = np.asarray(p["values"]).reshape(row.shape)
        p["values"] = np.round(dem-weight*np.maximum(0, dem-floor), 2).ravel().tolist()


def extract(roads, route, sources):
    # One surrounding base cell leaves room to blend at the outside of the corridor.
    ways = {w for leg in route["legs"] if leg["name"] in
            ("W Burnside Street", "W Burnside Road", "SW Barnes Road") for w in leg["wayIds"]}
    tiles = set()
    size, step = 320, 5
    for road in roads:
        if road["wayId"] not in ways:
            continue
        for (x, z), (bx, bz) in zip(road["p"], road["p"][1:]):
            count = max(1, math.ceil(math.hypot(bx-x, bz-z)/20))
            for i in range(count+1):
                px, pz = x+(bx-x)*i/count, z+(bz-z)*i/count
                if px > -1500:
                    continue
                for tx in range(math.floor((px-80)/size), math.floor((px+80)/size)+1):
                    for tz in range(math.floor((pz-80)/size), math.floor((pz+80)/size)+1):
                        tiles.add((tx, tz))
    n = size//step+1
    patches = []
    with ExitStack() as stack:
        rasters = [stack.enter_context(rasterio.open(path)) for path in sources]
        for tx, tz in sorted(tiles):
            x, z = tx*size, tz*size
            rows, cols = np.indices((n, n))
            lon = -122.68+(x+step*cols.ravel())/(111320*math.cos(math.radians(45.52)))
            lat = 45.52-(z+step*rows.ravel())/111320
            heights = np.full(n*n, np.nan)
            for raster in rasters:
                east, north = transform("EPSG:4326", raster.crs, lon, lat)
                row, col = map(np.asarray, rasterio.transform.rowcol(raster.transform, east, north))
                valid = (row>=0) & (row<raster.height) & (col>=0) & (col<raster.width)
                if not valid.any():
                    continue
                r, c = row[valid], col[valid]
                block = raster.read(1, window=Window(c.min(), r.min(), np.ptp(c)+1, np.ptp(r)+1), masked=True)
                values = block[r-r.min(), c-c.min()].filled(np.nan)
                heights[np.where(valid)[0][np.isfinite(values)]] = values[np.isfinite(values)]
            if not np.isfinite(heights).all() or heights.min() < -20 or heights.max() > 600:
                raise ValueError(f"Missing DEM coverage at {x}, {z}")
            patches.append(dict(x=x, z=z, w=n, h=n, step=step, group="west-hills",
                                values=np.round(heights, 2).tolist()))
    open_tunnel_approaches(patches, roads)
    return patches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geotiff", nargs="+", type=Path)
    args = parser.parse_args()
    public = Path(__file__).resolve().parents[1]/"public/data"
    with gzip.open(public/"portland.json.gz") as f:
        roads = json.load(f)["roads"]
    route = json.loads((public/"nike-routes.json").read_bytes())["alternatives"][2]
    result = extract(roads, route, args.geotiff)
    output = Path(__file__).with_name("west-hills-ground.json.gz")
    output.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))
    print(len(result), "terrain tiles")
