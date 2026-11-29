# Portland map data

The bundled `portland.json.gz` is a local derivative of OpenStreetMap. It covers longitude −122.832 to −122.650 and latitude 45.470 to 45.546. This includes central Portland, Slabtown, the Pearl, the east waterfront, the West Hills, Cedar Hills and central Beaverton. The scene does not contact a map server during a drive.

- Street centerlines, directions, bridges, tunnels, building footprints, tagged heights, greenspace, water, traffic controls, railway lines, trees and public artwork are © OpenStreetMap contributors, licensed under the [Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright).
- The source was the [BBBike Portland metro PBF extract](https://download.bbbike.org/osm/bbbike/Portland/Portland.osm.pbf), retrieved November 29, 2026, SHA-256 `c5743a3d769f71bb3e0c134acdb44a62e155ef92dfc3b4248511112d2e5217fb`. The download URL follows the latest extract, so later rebuilds can differ.
- Elevations are sampled at 80 m intervals from [Mapzen Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/) in Terrarium encoding. United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey. See [Mapzen's source attributions](https://github.com/tilezen/joerd/blob/master/docs/attribution.md).

## Rebuilding

Download the PBF into a scratch directory. From the repository root, run `uv run scripts/build_map.py /path/to/Portland.osm.pbf`. The script declares its Python dependencies inline. It fetches the small set of elevation tiles covering the extract and emits a gzip-compressed UTF-8 JSON file. Give the operator a visible “© OpenStreetMap contributors” credit with the copyright link anywhere a map is shown.

The local coordinate origin is 45.520° N, 122.680° W. Distances are metres. Positive x points east and positive z points south. The projection scales longitude by the cosine of the origin latitude. Building rings omit the closing duplicate vertex; interior rings are recorded in `holes`. Road ways retain the original OSM node IDs, allowing junctions to be distinguished from grade-separated crossings at the same location.

The geometry represents a map snapshot. Building heights use tagged height, then tagged levels, then a use/size estimate. Directional lane counts, shared center turn lanes, motor-vehicle turn restrictions at individual junction nodes, bus-lane restrictions and marked left/right bicycle lanes come from the snapshot where available. Missing lane counts use class and direction defaults. Lane widths and tapers are modeled. Median, curb and through-lane geometry share cross sections on adjoining approaches, including when a mapped way reverses direction. [OSM shared-lane tags](https://wiki.openstreetmap.org/wiki/Key:lanes:both_ways) · [OSM turn restrictions](https://wiki.openstreetmap.org/wiki/Relation:restriction) The existing bridge has an eastbound bus lane and bicycle lanes in both directions. [Portland Bureau of Transportation project](https://www.portland.gov/transportation/pbot-projects/ccim/construction/burnside-bridge-bus-bike-lane-project) Private drives and parking aisles are excluded. The extract includes unconditional motor-vehicle turn restrictions with one via node. Via-way relations, temporary restrictions and surveyed lane outlines are outside this dataset. Traffic-light positions come from map data; signal phasing is simulated.

## Aerial textures

Studio rendering uses Oregon Statewide Imagery Program (OSIP) 2024 summer aerial photography on the terrain and footprint roofs. The bundled metro and downtown WebP mosaics are downsampled RGB exports, reproduced with `python3 scripts/build_imagery.py` (Python, curl and ImageMagick). The 2024 imagery and the 2026 OSM extract have different capture dates. Building walls and moving objects are modeled. [Oregon 2024 orthophotography service](https://imagery.oregonexplorer.info/arcgis/rest/services/OSIP_2024/OSIP_2024_SL/ImageServer) · [State imagery program](https://www.oregon.gov/eis/geo/Pages/imagery_data.aspx)

The Burnside Bridge profile uses the county's published closed-span clearance of 64 ft. The rendered water datum, deck thickness and approach curves are approximations. [Multnomah County bridge clearances](https://multco.us/services/request-bridge-opening)

## Pedestrian network

`crossings.json.gz` uses the same OpenStreetMap snapshot, geographic window and metre coordinates as the street map. Rebuild it with `uv run scripts/build_crossings.py /path/to/Portland.osm.pbf` after building `portland.json.gz`. The assets share original OSM node IDs.

- `sidewalks` contains mapped, pedestrian-accessible sidewalk ways with their node IDs, polylines and layers. `paths` contains crossing ways whose intersected road nodes qualify as marked or signal-controlled. A walking route can join ways at a shared node. Mapping is incomplete where sidewalks are represented only by attributes on a road.
- Each `crossings` record has the road node ID, position, crossed road's index and layer, signal flag and markings. Optional `ends` follow the crossing way; an undivided, through-mapped crossing extends to both mapped approach endpoints. Adjacent carriageways split the span between their centerlines. Point-only crossings can supply a position without a pedestrian path.
- Known unmarked crossings, explicit “no markings” and conflicting grades are excluded. A mapped signalized crossing can have `markings: "unknown"` when its pavement marking style was not recorded. Signal flags describe mapped control equipment; phase timing is simulated. [OpenStreetMap marking tags](https://wiki.openstreetmap.org/wiki/Key:crossing:markings) · [OpenStreetMap crossing signal tags](https://wiki.openstreetmap.org/wiki/Key:crossing:signals)

## Verified training corridor

The Nike World Headquarters preset ends on southbound SW Murray Boulevard at the SW Bowerman Drive entrance. The [route manifest](nike-routes.json) identifies every traversed way in the three offered routes, including ramp ways. The [corridor audit](nike-corridor.md) gives the public-road itinerary and independent comparisons against PortlandMaps centerlines and OSRM.
