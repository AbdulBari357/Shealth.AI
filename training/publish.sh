#!/bin/sh
# Copy trained models, scores and figures to where the app reads them. Run from the project folder.
set -e
for m in results/CT results/MR results/XR; do
  [ -f "$m/metrics.json" ] || continue
  k=$(basename "$m"); l=$(echo "$k" | tr 'A-Z' 'a-z')
  mkdir -p "app/models" "app/results/$k"
  cp "$m/$l.onnx" "$m/$l.json" app/models/
  cp "$m/metrics.json" "$m"/*.png "app/results/$k/"
done
cp results/metadata_comparison.json app/results/
