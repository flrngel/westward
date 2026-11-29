// Legacy Model 3 eight-camera exterior layout. Tesla's 2017–2023 manual
// identifies the windshield triple, B-pillars, fender repeaters and rear plate:
// https://www.tesla.com/ownersmanual/2017_2023_model3/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html
// These are simulator extrinsics and rectilinear horizontal fields of view.
// Individual vehicle calibration, distortion and sensor crop can differ.
// Local metres: +Z forward, +X to the driver's left, Y above ground contact.
// Yaw increases toward the driver's right. Pitch increases above the horizon.
export const CAMERAS = [
  { id: 'front-main', label: 'Front main', short: 'F MAIN', position: [0, 1.36, 0.66], yaw: 0, pitch: -1.5, hfov: 50 },
  { id: 'front-wide', label: 'Front wide', short: 'F WIDE', position: [0.035, 1.36, 0.66], yaw: 0, pitch: -2, hfov: 120 },
  { id: 'front-narrow', label: 'Front narrow', short: 'F NAR', position: [-0.035, 1.36, 0.66], yaw: 0, pitch: 0, hfov: 35 },
  { id: 'left-pillar', label: 'Left pillar', short: 'L PILLAR', position: [0.87, 1.19, -0.12], yaw: -67, pitch: -3, hfov: 90 },
  { id: 'right-pillar', label: 'Right pillar', short: 'R PILLAR', position: [-0.87, 1.19, -0.12], yaw: 67, pitch: -3, hfov: 90 },
  { id: 'left-repeater', label: 'Left repeater', short: 'L REPT', position: [0.945, 0.82, 1.04], yaw: -151, pitch: -6, hfov: 80 },
  { id: 'right-repeater', label: 'Right repeater', short: 'R REPT', position: [-0.945, 0.82, 1.04], yaw: 151, pitch: -6, hfov: 80 },
  { id: 'rear', label: 'Rear', short: 'REAR', position: [0, 0.84, -2.32], yaw: 180, pitch: -8, hfov: 110 }
];
