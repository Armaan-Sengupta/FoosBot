#!/bin/bash
# Build the macOS color viewer. The Azure Kinect SDK does not run on macOS;
# this opens the color sensor as a USB camera (up to 1080p, no depth).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
APP="${1:-$HOME/Applications/Azure Kinect Viewer.app}"

mkdir -p "$APP/Contents/MacOS"
cp "$ROOT/Info.plist" "$APP/Contents/Info.plist"
swiftc -O -parse-as-library \
  -o "$APP/Contents/MacOS/AzureKinectViewer" \
  "$ROOT/Viewer.swift" \
  -framework AVFoundation \
  -framework AppKit \
  -framework CoreMedia
codesign --force --deep --sign - "$APP"
echo "Built $APP"
