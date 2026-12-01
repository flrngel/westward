// Legacy Model 3 eight-camera exterior layout. Tesla's 2017–2023 manual
// identifies the windshield triple, B-pillars, fender repeaters and rear plate:
// https://www.tesla.com/ownersmanual/2017_2023_model3/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html
// These are simulator extrinsics and rectilinear horizontal fields of view.
// Individual vehicle calibration, distortion and sensor crop can differ.
// Local metres: +Z forward, +X to the driver's left, Y above ground contact.
// Yaw increases toward the driver's right. Pitch increases above the horizon.
export { default as CAMERAS } from "./rig.json" with { type: "json" };
