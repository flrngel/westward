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
