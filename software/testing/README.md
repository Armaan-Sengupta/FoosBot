# Testing

Hardware checks that sit outside the simulator.

## Kinect color feed (macOS)

The Azure Kinect SDK does not run on macOS. `kinect/` opens the color sensor as a USB camera. Depth is not available. The viewer locks the fastest mode macOS exposes: 1920×1080 at 30 fps. The sensor has no faster color mode.

```bash
software/testing/kinect/build.sh
open "$HOME/Applications/Azure Kinect Viewer.app"
```

The first launch asks for camera permission. The device is listed as **Azure Kinect 4K Camera**.
