#!/usr/bin/env bash
# Build prop GLB assets + collision manifests from sculta sources (build-time
# only; sculta is never called at runtime). Requires sculta >= 0.4 on PATH.
# Emits per-asset: <name>.glb, <name>.render.png, <name>.collide.json (AABB
# primitive in asset-local metres, Z-up, origin at base center).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/tools/props"
OUT="$ROOT/godot/assets/props"
mkdir -p "$OUT"

if ! command -v sculta >/dev/null 2>&1; then
  echo "error: sculta not found on PATH (build-time only tool)" >&2
  exit 1
fi

shopt -s nullglob
assets=("$SRC"/*.sculta)
if [ ${#assets[@]} -eq 0 ]; then
  echo "error: no .sculta sources in $SRC" >&2
  exit 1
fi

for src in "${assets[@]}"; do
  name="$(basename "$src" .sculta)"
  glb="$OUT/$name.glb"
  png="$OUT/$name.render.png"
  manifest="$OUT/$name.collide.json"
  echo "== $name =="
  sculta lint --strict "$src"
  sculta eval --strict --out "$glb" "$src" >/dev/null
  sculta render --out "$png" --view iso --size 320 "$src" >/dev/null 2>&1 || true
  sculta inspect --json "$glb" | python3 -c "
import json, sys, math
d = json.load(sys.stdin)
f = d['features']
mn = f['bbox_min']; mx = f['bbox_max']
cx = (mn[0]+mx[0])/2.0; cy = (mn[1]+mx[1])/2.0; cz = (mn[2]+mx[2])/2.0
hx = (mx[0]-mn[0])/2.0; hy = (mx[1]-mn[1])/2.0; hz = (mx[2]-mn[2])/2.0
m = {
  'name': '$name',
  'source': 'tools/props/$name.sculta',
  'units': d.get('unit','m'),
  'axis': 'Z-up',
  'primitives': [
    {'type': 'box', 'center': [cx,cy,cz], 'half_extents': [hx,hy,hz]}
  ]
}
json.dump(m, open('$manifest','w'), indent=2)
print('  manifest:', m['primitives'][0]['type'], 'half_extents=', [round(v,4) for v in m['primitives'][0]['half_extents']])
"
done
echo "props built -> $OUT ($(ls "$OUT"/*.glb 2>/dev/null | wc -l) glb)"
