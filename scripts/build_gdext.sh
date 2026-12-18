#!/usr/bin/env bash
# Build the flight_gd GDExtension against the local Godot engine (Godot 4.8).
#
# godot-rust must compile against the extension API JSON of the engine that will
# load the extension. The `api-custom` feature dumps that JSON from a local Godot
# binary at build time, so the bindings always match the running engine.
#
# Usage:
#   scripts/build_gdext.sh             # debug build (what the editor loads)
#   scripts/build_gdext.sh --release   # release build (exports)
#
# Requires: `godot` in PATH, or export GDRUST_GODOT_BIN=/path/to/godot.
set -euo pipefail

cd "$(dirname "$0")/.."

GODOT_BIN="${GDRUST_GODOT_BIN:-$(command -v godot || true)}"
if [[ -z "$GODOT_BIN" ]]; then
    echo "error: 'godot' not found in PATH; export GDRUST_GODOT_BIN=/path/to/godot" >&2
    exit 1
fi
export GDRUST_GODOT_BIN="$GODOT_BIN"

PROFILE="debug"
if [[ "${1:-}" == "--release" ]]; then
    PROFILE="release"
elif [[ -n "${1:-}" ]]; then
    echo "error: unknown argument '$1' (use --release)" >&2
    exit 1
fi

GODOT_VERSION="$("$GODOT_BIN" --version)"
echo "Building flight_gd ($PROFILE) against Godot $GODOT_VERSION..."

if [[ "$PROFILE" == "release" ]]; then
    cargo build -p flight_gd --release
    cp target/release/libflight_gd.so godot/bin/libflight_gd.release.so
else
    cargo build -p flight_gd
    cp target/debug/libflight_gd.so godot/bin/libflight_gd.debug.so
fi

echo "OK: godot/bin/libflight_gd.$PROFILE.so (engine: $GODOT_VERSION)"