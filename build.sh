#!/bin/bash
# Build script for TurbulenceLab.
# Compiles the Swift package in release mode and assembles a standalone
# TurbulenceLab.app bundle in ./dist that can be launched from Finder.
#
# Usage:
#   ./build.sh          release build + .app bundle
#   ./build.sh run      build and launch immediately
#   ./build.sh clean    remove build artifacts

set -euo pipefail
cd "$(dirname "$0")"

APP_NAME="TurbulenceLab"
BUNDLE_ID="com.makarovmm.turbulencelab"
VERSION="1.0.0"
DIST_DIR="dist"
APP_DIR="${DIST_DIR}/${APP_NAME}.app"

if [[ "${1:-}" == "clean" ]]; then
    echo "Cleaning build artifacts..."
    rm -rf .build "${DIST_DIR}"
    echo "Done."
    exit 0
fi

echo "Building ${APP_NAME} (release)..."
swift build -c release

BIN_PATH="$(swift build -c release --show-bin-path)"
EXECUTABLE="${BIN_PATH}/${APP_NAME}"
RESOURCE_BUNDLE="${BIN_PATH}/${APP_NAME}_${APP_NAME}.bundle"

if [[ ! -f "${EXECUTABLE}" ]]; then
    echo "Error: executable not found at ${EXECUTABLE}" >&2
    exit 1
fi

echo "Assembling ${APP_NAME}.app..."
rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"

cp "${EXECUTABLE}" "${APP_DIR}/Contents/MacOS/${APP_NAME}"

# SPM resource bundle (contains Shaders.metal). The generated Bundle.module
# accessor looks in Bundle.main.resourceURL and next to the executable,
# so we place a copy in both locations to be safe.
if [[ -d "${RESOURCE_BUNDLE}" ]]; then
    cp -R "${RESOURCE_BUNDLE}" "${APP_DIR}/Contents/Resources/"
    cp -R "${RESOURCE_BUNDLE}" "${APP_DIR}/Contents/MacOS/"
else
    echo "Warning: resource bundle not found at ${RESOURCE_BUNDLE}" >&2
fi

cat > "${APP_DIR}/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
PLIST

# Ad-hoc signature so Gatekeeper allows launching the bundle locally.
codesign --force --deep --sign - "${APP_DIR}" 2>/dev/null || \
    echo "Warning: ad-hoc codesign failed, the app may still run via right-click > Open" >&2

echo ""
echo "Build complete:"
echo "  Binary:  ${EXECUTABLE}"
echo "  Bundle:  ${APP_DIR}"

if [[ "${1:-}" == "run" ]]; then
    echo "Launching..."
    open "${APP_DIR}"
fi
