// Load in the AI driver panel. Worker input: synchronized vehicle JPEGs under observation.cameras.
// This example holds the brake while the developer inspects the camera stream.
self.onmessage = ({data: observation}) => {
  if (observation.cameras?.['front-main']) {
    self.postMessage({throttle: 0, brake: 1, steer: 0});
  }
};
