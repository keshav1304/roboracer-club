#!/bin/bash
# Download the 3D track models (AutoDRIVE-RoboRacer-Racetracks, BSD 2-Clause) and convert them to OBJ with assimp
# (brew install assimp). Output: benchmark/models/ (not in git).
set -e
cd "$(dirname "$0")"; mkdir -p models
for t in "SRL 2024 IROS Track" "SRL 2024 CDC Track" "SRL 2025 ICRA Track" "SRL 2025 CDC-TF Track" \
         "SRL 2026 ICRA Track" "SRL 2026 IROS Track"; do
  f=models/$(echo "$t" | tr ' ' '_')
  p=$(python3 -c 'import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1]))' "Sim Racing Tracks/$t/$t.fbx")
  gh api "repos/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Racetracks/contents/$p" -H "Accept: application/vnd.github.raw" > "$f.fbx"
  assimp export "$f.fbx" "$f.obj" > /dev/null
  echo "$f.obj"
done
