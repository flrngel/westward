"""Compare the audited Nike corridor to PortlandMaps street centerlines and OSRM.

Run after node scripts/audit-routes.mjs --manifest /tmp/corridor.json.
Network requests happen only in this offline research tool. The simulator uses
its bundled map. Save a raw reference snapshot with --cache DIR to repeat it.
"""
import argparse
import collections
import gzip
import json
import math
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CITY = 'https://www.portlandmaps.com/arcgis/rest/services/Public/Street_Centerlines/MapServer/0/query'
OSRM = 'https://router.project-osrm.org/route/v1/driving/'
LON_M = 111320 * math.cos(math.radians(45.52))


def get(base, args):
    request = Request(base + '?' + urlencode(args), headers={'User-Agent':'WestwardPortlandResearch/1.0'})
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    if 'error' in result:
        raise ValueError(result['error'])
    return result


def reference(cache, filename, fetch):
    path = cache / filename if cache else None
    if path and path.is_file():
        return json.loads(path.read_text())
    value = fetch()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    return value


def municipal():
    bounds = dict(geometry='-122.83,45.485,-122.663,45.54', geometryType='esriGeometryEnvelope',
                  inSR=4326, spatialRel='esriSpatialRelIntersects', where='1=1', f='json')
    total = get(CITY, dict(**bounds, returnCountOnly='true'))['count']
    records = []
    for i in range(0, total, 700):
        page = get(CITY, dict(**bounds, resultOffset=i, resultRecordCount=700, orderByFields='OBJECTID ASC',
                              returnGeometry='true', outFields='OBJECTID,FULL_NAME,STREETNAME', outSR=4326, geometryPrecision=7))
        records.extend(page['features'])
    if len({r['attributes']['OBJECTID'] for r in records}) != total:
        raise ValueError('Incomplete municipal centerline response')
    return records


def xy(point):
    lon, lat = point
    return ((lon + 122.68)*LON_M, (45.52-lat)*111320)


def municipal_segments(features):
    by_name = collections.defaultdict(list)
    for f in features:
        a = f['attributes']
        name = 'RAMP' if 'RAMP' in (a['FULL_NAME'] or '') else a['STREETNAME']
        for path in f.get('geometry', {}).get('paths', []):
            points = list(map(xy, path))
            for (x,z), (ex,ez) in zip(points, points[1:]):
                dx, dz = ex-x, ez-z
                length = math.hypot(dx,dz)
                if length:
                    by_name[name].append((x,z,dx/length,dz/length,length))
    return by_name


def reference_key(road):
    if road['kind'].endswith('_link'):
        return 'RAMP'
    ref = road.get('ref')
    if ref in ('US 26','I 405','OR 217'):
        return {'US 26':'SUNSET','I 405':'I405','OR 217':'HWY 217'}[ref]
    name = re.sub(r'^(Northwest|Northeast|Southwest|Southeast|West|East) ', '', road['name'])
    return re.sub(r' (Street|Road|Avenue|Boulevard|Bridge|Highway|Drive|Way)$','',name).upper()


def edge_sequence(roads, report, route):
    for w in route['ways']:
        record = next(r for r in roads[w['id']] if w['from'] in r['ids'] and w['to'] in r['ids'])
        start, end = record['ids'].index(w['from']), record['ids'].index(w['to'])
        step = 1 if w['forward'] else -1
        for i in range(start, end, step):
            j = i+step
            a, b = record['p'][i], record['p'][j]
            lo = report['origin']['fraction'] if record['ids'][i]==report['origin']['fromNode'] and record['ids'][j]==report['origin']['toNode'] else 0
            hi = report['destination']['fraction'] if record['ids'][i]==report['destination']['fromNode'] and record['ids'][j]==report['destination']['toNode'] else 1
            yield record, a, b, lo, hi


def compare(roads, report, route, refs):
    station, next_sample = 0., 0.
    matches, missing, ramp_boundaries = [], [], []
    edges = list(edge_sequence(roads, report, route))
    keys = [reference_key(r) for r, *_ in edges]
    for i, (road, a, b, lo, hi) in enumerate(edges):
        valid_keys = {keys[i]}
        if keys[i] == 'RAMP':
            # Two providers often assign the ramp/mainline boundary to different
            # nodes. Also measure the adjacent named roads; keep the strict result.
            for direction in (-1, 1):
                j = i
                while 0 <= j < len(keys) and keys[j] == 'RAMP':
                    j += direction
                if 0 <= j < len(keys):
                    valid_keys.add(keys[j])
        candidates = [(key, seg) for key in valid_keys for seg in refs.get(key, [])]
        dx,dz = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx,dz)
        segment = length*(hi-lo)
        while next_sample < station+segment:
            t = lo+(next_sample-station)/length
            x, z = a[0]+t*dx, a[1]+t*dz
            best, strict = math.inf, math.inf
            for key, (ex,ez,ux,uz,size) in candidates:
                # Match along a similarly oriented centerline. The municipal file
                # includes single centerlines for some dual carriageways.
                if abs((dx*ux+dz*uz)/length) < .77:
                    continue
                fx,fz = x-ex,z-ez
                along = max(0,min(size,fx*ux+fz*uz))
                error = math.hypot(fx-along*ux,fz-along*uz)
                if key == keys[i]:
                    strict = min(strict, error)
                best = min(best, error)
            if keys[i]=='RAMP' and strict>best+1:
                ramp_boundaries.append((strict, best, road['wayId']))
            if math.isfinite(best):
                matches.append((best,round(next_sample),road['wayId'],road['name']))
            else:
                missing.append(round(next_sample))
            next_sample += 25
        station += segment
    matches.sort()
    def quantile(p):
        return round(matches[math.ceil(len(matches)*p)-1][0],2)
    return dict(route=route['number'],samples=len(matches)+len(missing),unmatched=len(missing),
                medianM=quantile(.5),p95M=quantile(.95),maximumM=quantile(1),
                worstStationM=matches[-1][1],worstOsmWay=matches[-1][2],worstStreet=matches[-1][3],
                strictRampWorstM=round(max((x[0] for x in ramp_boundaries),default=0),2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--cache',type=Path)
    args = parser.parse_args()
    report = json.loads(args.manifest.read_text())
    data = json.load(gzip.open(ROOT/'public/data/portland.json.gz','rt'))
    roads = collections.defaultdict(list)
    for road in data['roads']:
        roads[road['wayId']].append(road)
    city = municipal_segments(reference(args.cache,'city.json',municipal))
    comparisons = [compare(roads,report,r,city) for r in report['alternatives']]
    coords = ';'.join(','.join(f'{v:.6f}' for v in report[k]['lonLat']) for k in ('origin','destination'))
    options = dict(bearings='270,35;205,30',steps='true',overview='full',geometries='geojson',alternatives='true',annotations='nodes')
    osrm = reference(args.cache,'reference.json',lambda:get(OSRM+coords,options))
    if osrm['code']!='Ok':
        raise ValueError(osrm['code'])
    route = osrm['routes'][0]
    print(json.dumps(dict(municipal=comparisons,osrm=dict(url=OSRM+coords+'?'+urlencode(options),
        meters=route['distance'],modeledSeconds=route['duration'],steps=[
            dict(name=s['name'],ref=s.get('ref'),maneuver=s['maneuver']['type'],exit=s.get('exits'),meters=s['distance'])
            for s in route['legs'][0]['steps']])),indent=2))


if __name__=='__main__':
    main()
