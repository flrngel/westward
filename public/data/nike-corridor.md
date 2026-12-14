# Burnside Bridge to Nike World Headquarters

The scenario starts in the westbound travel lane on Burnside Bridge at **45.523116° N, 122.667768° W**. It ends in the southbound curbside travel lane on SW Murray Boulevard at **45.507136° N, 122.824782° W**, 21.3 m from the mapped SW Bowerman Drive entrance junction. Nike lists **One Bowerman Drive** for the campus. Its visitor directions identify the turn from Murray onto Bowerman. The end of the episode stays on the public approach. [Nike headquarters address](https://about.nike.com/en/company) · [Nike visitor directions](https://s1.q4cdn.com/806093406/files/doc_downloads/2019/Admission-Ticket.pdf) · [OpenStreetMap entrance junction](https://www.openstreetmap.org/node/333990124)

## Every road in the three offered itineraries

Distances below measure the portion of each mapped street used from the starting station to the final station. They are rounded to the nearest metre independently. Travel times use the simulator’s speed and junction costs. The westbound bridge to Nike route is selectable in **Navigation → Edit trip**. The planner can offer different routes after the vehicle moves.

| In travel order | I-405 approach · 16.096 km · 16.4 min | Couch / 13th approach · 15.316 km · 16.6 min | West Hills approach · 14.454 km · 20.9 min |
|---:|---|---|---|
| 1 | Burnside Bridge · 290 m | Burnside Bridge · 290 m | Burnside Bridge · 290 m |
| 2 | W Burnside St · 68 m | W Burnside St · 68 m | W Burnside St · 2,830 m |
| 3 | NW 2nd Ave · 153 m | NW 2nd Ave · 74 m | W Burnside Rd · 3,368 m |
| 4 | NW Davis St · 996 m | NW Couch St · 921 m | SW Barnes Rd · 2,875 m |
| 5 | NW 14th Ave · 240 m | NW 13th Ave · 79 m | Connector from Barnes to OR 217 · 370 m |
| 6 | NW Glisan St · 158 m | SW 13th Ave · 881 m | Beaverton-Tigard Freeway (OR 217) · 962 m |
| 7 | NW 16th Ave · 158 m | US 26 west entrance ramp · 391 m | Walker Road exit ramp · 425 m |
| 8 | I-405 south entrance ramp · 398 m | Sunset Hwy (US 26) · 7,239 m | SW Walker Rd · 2,897 m |
| 9 | I-405 south · 412 m | NW Sunset Hwy (US 26) · 2,837 m | SW Murray Blvd to Bowerman · 437 m |
| 10 | I-405 to US 26 west ramp · 612 m | Exit 67 ramp to Murray · 590 m | |
| 11 | Sunset Hwy (US 26) · 7,239 m | NW Murray Blvd · 338 m | |
| 12 | NW Sunset Hwy (US 26) · 2,837 m | SW Murray Blvd to Bowerman · 1,606 m | |
| 13 | Exit 67 ramp to Murray · 590 m | | |
| 14 | NW Murray Blvd · 338 m | | |
| 15 | SW Murray Blvd to Bowerman · 1,606 m | | |

The machine-readable manifest contains 77, 72 and 170 ordered OSM way runs respectively, including each connector and each way boundary within a named street. A run records its way ID, direction, first node and last node. The first and last edges have partial-edge fractions. These identify the exact subpaths in the bundled map, including direction on a divided street. The file also records the hashes of both map assets. [Full route manifest](nike-routes.json)

## Local navigation checks

All **30 ordered origin–destination pairs** among the six preset places returned three alternatives. Across those 90 paths, the offline audit checked **363,126 lane-path stations**. Every sampled position had supporting pavement, all planned lane indices permitted car travel, no ordinary road sample exceeded the 3 cm burial tolerance, and adjoining path pieces met within 1 cm. The route endpoints matched the spawned lane positions to measurement precision. The three Nike alternatives contributed **19,577** of those samples.

The combination matters at junctions. The initial wider sweep caught five positions outside the two adjoining road surfaces on other preset trips, even though the three Nike trips passed. The finalized intersection geometry supplies the shared pavement under those turns. This audit covers graph and geometric continuity in the dated simulator map. Driving policy performance requires its own closed-loop episodes.

## Geographic cross-checks

**An independent routing engine returned 15.326 km.** OSRM’s public car endpoint was queried with westbound departure and southbound arrival bearings. It approached NW Couch on **NW 4th Ave**; the simulator's 15.316 km option used **NW 2nd Ave**. Both continued south on 13th to US 26 west, took exit 67 and arrived on Murray. OSRM grouped the NW-to-SW 13th and NW-to-SW Murray name changes into its maneuver steps. The routers share OpenStreetMap as a source and have different cost models. Neither result includes current traffic. [OSRM query for these endpoints](https://router.project-osrm.org/route/v1/driving/-122.667768,45.523116;-122.824782,45.507136?bearings=270%2C35%3B205%2C30&steps=true&overview=false) · [OSRM routing API](https://project-osrm.org/docs/v5.24.0/api/#route-service)

**Independent centerline check.** On November 29, 2026, we compared the bundled November 28 OSM extract against the City of Portland’s regional street-centerline GIS. Samples fell every 25 m along the directed OSM centerline. Candidate municipal segments had matching street names or freeway aliases and compatible orientations. At ramp transitions we also checked the two adjoining named roads because the providers change feature classes at different points. All 1,836 stations found a candidate. [PortlandMaps regional street centerlines](https://www.portlandmaps.com/arcgis/rest/services/Public/Street_Centerlines/MapServer/0)

| Route | Stations | Median separation | 95th percentile | Largest separation |
|---|---:|---:|---:|---:|
| I-405 approach | 644 | 0.92 m | 5.49 m | 7.17 m |
| Couch / 13th approach | 613 | 0.96 m | 5.55 m | 7.21 m |
| West Hills approach | 579 | 1.10 m | 5.52 m | 10.81 m |

The largest residual was on the Barnes–OR 217 connector, near station 9.625 km. Restricting comparisons to municipal features explicitly named as ramps increases the maximum to **51.63 m**. At station 9.675 km, the nearest compatible OR 217 southbound mainline is 7.0 m away. At the US 26 merge on the other routes this naming-boundary effect accounts for strict ramp offsets of up to 25.85 m. These measurements describe centerlines. Lane widths, curvature within intersections and traffic phases are modeled. Field surveys would be needed to establish lane-level accuracy. [OSM Barnes connector](https://www.openstreetmap.org/way/30326234) · [OSM Sunset merge](https://www.openstreetmap.org/way/444604936)

Current construction is especially relevant at the destination. Washington County documents the Walker/Murray intersection project, a temporary speed reduction and work on the southbound right-turn approach to Bowerman. The simulator reproduces its dated road extract and does not ingest temporary closures or construction phasing. [Washington County project and construction updates](https://www.washingtoncountyor.gov/lut/projects/walker-road-and-murray-boulevard)

## Repeat the audits

Run these commands from the repository root.

```sh
node scripts/audit-routes.mjs --manifest /tmp/nike-routes.json --geojson /tmp/nike-routes.geojson
python3 scripts/compare-corridor.py /tmp/nike-routes.json --cache /tmp/westward-road-reference
node scripts/audit-road-alignment.mjs
```

The first command loads the same map, pedestrian controls, route planner, lane paths and road surface functions as the simulator. It checks every ordered pair among the six preset places and each returned alternative, verifies partial-edge distances, permitted lanes, one-way travel, consecutive node joins and supported via-node turn restrictions, and checks the two ends against the spawned lane coordinates. It samples the lane path at geometry stations and at intervals of at most 3 m along each mapped edge. It checks the seam between successive lane paths and requires supporting pavement on the current or adjoining route edges. The optional GeoJSON export contains the three Nike lane paths in WGS84 for inspection in GIS software.

The second command contacts the two public reference services and caches their responses. Use the same cache to repeat a comparison against a fixed retrieval. The third streams the renderer’s road faces across the entire bundled road network and checks their vertical relationship to terrain, pavement contacts and paint. All three audits run outside the browser. The simulator loads the route manifest only when a user opens the file.
