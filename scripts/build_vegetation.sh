#!/usr/bin/env bash
# Build vegetation GLB assets from sculta sources (build-time only; sculta is
# never called at runtime). Requires sculta >= 0.4 on PATH.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/tools/vegetation"
OUT="$ROOT/godot/assets/vegetation"
mkdir -p "$OUT"
ASSETS=(conifer_tall conifer_short broadleaf_oak shrub_bush rock_boulder)
for name in "${ASSETS[@]}"; do
  src="$SRC/$name.sculta"
  glb="$OUT/$name.glb"
  png="$OUT/$name.render.png"
  echo "== $name =="
  sculta lint --strict "$src"
  sculta eval --strict --out "$glb" "$src"
  sculta render --out "$png" --view iso --size 320 "$src" || true
  sculta inspect "$glb" 2>&1 | tail -2
done
echo "vegetation assets built -> $OUT"
