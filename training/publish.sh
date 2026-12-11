#!/bin/sh
# Copy the trained models into the app. The app reads scores and figures from results/. Run from the project folder.
set -e
for m in results/CT results/MR results/XR; do
  [ -f "$m/metrics.json" ] || continue
  l=$(basename "$m" | tr 'A-Z' 'a-z')
  cp "$m/$l.onnx" "$m/$l.json" app/models/
done
