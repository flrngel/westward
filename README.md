# Westward Driving Lab

Drive between downtown Portland and Beaverton in a web-based 3D simulator, or connect an AI driver that uses the vehicle cameras.

## Run locally

Use Node.js 22.12 or later and a browser with WebGL 2 support.

```sh
npm ci
npm run build
npm start
```

Open the **Operator** link printed in the terminal. It grants local operator access. By default, the operator console uses port 4173 and the driver API uses port 4174. Use `npm run dev` for UI development.

Use **WASD or the arrow keys** to accelerate, steer, and brake. Space also brakes. Q and E toggle the turn signals. When stopped, use P, R, N, or 1 (Drive) to shift, or select a gear in the console.

The overhead view keeps the vehicle centered with its nose pointing up, including while reversing. The compass shows geographic north. Zoom with the mouse wheel or the +/− buttons, and drag to orbit. Press B to return to the overhead view. V switches between the overhead view and a vehicle camera. Click a camera feed to expand it. Use **Edit route** to choose a starting point and destination from Burnside Bridge, the Pearl District, Slabtown, Pioneer Square, and Downtown Beaverton.

## Map and driving model

- Routing follows OpenStreetMap road connections and one-way restrictions. The vehicle uses a kinematic bicycle model with a fixed 60 Hz time step, one-pedal deceleration, reverse, grades, and different braking on wet roads.
- Studio adds Oregon aerial imagery, detailed storefronts and bridge structures, higher-resolution shadows, and a longer view distance. Atlas renders the same roads and vehicle state with simpler materials and a reduced scene. Driving settings include clear weather, rain, dusk, and traffic density.
- City traffic allows up to 106 nearby cars, vans, and buses. Lane counts and road class determine the flow in each direction. Drivers slow for other vehicles, signals, stop signs, and pedestrians at crossings. Traffic volumes are scenario settings. Pedestrians follow mapped sidewalks and crosswalks and check signals and approaching traffic before crossing. AI and manual drivers use the same controls.
- Leaving the road puts the car on the terrain with reduced traction. A bridge supports the car across its deck and walkways. Railing sections stop light contact and can give way on harder impacts. A car leaving a raised deck carries its momentum under gravity and can land on a lower road, strike the ground, or splash into mapped water and sink. Severe collisions, hard landings, and submersion end the drive with **WASTED**. Select **Restart drive** or press Enter to respawn at the route origin. These are game physics.
- The camera rig follows the legacy Model 3 layout with three forward cameras, two B-pillar cameras, two fender cameras, and one rear camera. Adjust mounting position, yaw, pitch, and horizontal field of view in `src/rig.js`. Optical distortion, factory calibration, FSD behavior, tire deformation, and crash deformation are outside the model. Building facades and landmarks approximate their real locations. The simulation omits mapped turn restrictions, streetcar timetables, construction, and live road conditions. [Tesla camera layout](https://www.tesla.com/ownersmanual/2017_2023_model3/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html) · [Map and imagery sources](public/data/SOURCES.md)

## Camera-only AI driver

Open **AI driver**, choose **AI · cameras only**, and select **Apply**. Keep the operator page open to run the simulation and renderer. Run an external driver in a process or container isolated from the operator browser and filesystem. Give it only the driver URL and token. HTTP requests require `Authorization: Bearer <driver token>`. The default listeners use loopback. When connecting a remote driver, forward only the driver port.

| Method | Endpoint | Response or example request |
| --- | --- | --- |
| GET | `/v1/cameras` | Sensor IDs, mounting positions, and horizontal fields of view |
| GET | `/v1/observation` | Eight synchronized 640×360 JPEGs, frame number, and simulation time |
| GET | `/v1/observation?cameras=front-main,rear` | Frames from the requested vehicle cameras |
| GET | `/v1/telemetry` | Optional vehicle speed, steering, pedals, gear, odometer, damage (0–1), and disabled state |
| POST | `/v1/control` | `{"throttle":0.2,"brake":0,"steer":-0.1,"gear":"D","holdMs":800}` |

Steering ranges from −1 (left) to +1 (right). Pedals range from 0 to 1. The optional turn signal accepts `off`, `left`, `right`, or `hazard`. Commands last 800 ms by default, up to two seconds. The vehicle brakes when a command expires. Observations exclude speed, map data, actor lists, and the overhead view. The simulation advances between commands and rejects control while paused or disabled.

Copy the driver token from **AI driver** into the `WESTWARD_AGENT_TOKEN` environment variable. The example saves eight camera frames and sends a brake command.

```sh
python3 examples/driver.py --output /tmp/westward-frames
```

The hosted simulator also supports browser policies. Under **AI driver**, select **Choose policy file (.js)** and then **Apply**. The JavaScript worker runs in a separate-origin sandbox with network access blocked. Receive `{frame,time,cameras}` through `self.onmessage` and reply using `self.postMessage({steer,throttle,brake})`. [Example braking policy](public/brake-policy.js)

## Control individual actors

On the operator port, use `GET /operator/actors` to read actor IDs, speeds, and signals. Send an intent such as `{"id":"npc-7","pace":0.6,"turn":"right","seconds":4}` to `POST /operator/intent`. Requests require the operator cookie or an operator bearer token. An external LLM service can send intents to individual actors through this API. In the simulator, use `sim.setActorPolicy(id, async state => intent)`. Actors resume their default behavior when an intent expires. Restarting a session reassigns actor IDs. Bring your own model provider or weights.
