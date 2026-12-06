#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./models}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

WORK_DIR="$(mktemp -d -t yolo-onnx-export.XXXXXX)"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required (try 'nix develop .#edge-anonymizer')." >&2
  exit 1
fi

if [ -n "${NIX_LD_LIBRARY_PATH:-}" ]; then
  export LD_LIBRARY_PATH="${NIX_LD_LIBRARY_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Nix-packaged python3 uses Nix's glibc interpreter rather than nix-ld, so PyPI
# wheels (onnxruntime, opencv-python) need libstdc++/libz/libGL on LD_LIBRARY_PATH.
if [ -e /etc/NIXOS ] && command -v nix >/dev/null 2>&1; then
  for pkg in libglvnd stdenv.cc.cc.lib zlib; do
    if p="$(nix build --no-link --print-out-paths "nixpkgs#${pkg}" 2>/dev/null)" && [ -d "$p/lib" ]; then
      export LD_LIBRARY_PATH="$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  done
fi

export YOLO_CONFIG_DIR="$WORK_DIR/ultralytics"

echo "Exporting YOLOv8n seg & pose ONNX models (1x3x640x640, opset 17, simplified)..."
echo "Working directory: $WORK_DIR"
echo "Output directory:  $OUT_DIR"

(
  cd "$WORK_DIR"
  uv run --no-project \
    --with ultralytics \
    --with onnx \
    --with onnxslim \
    --with onnxruntime \
    python3 - "$OUT_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

import onnxruntime as ort
from ultralytics import YOLO

out_dir = Path(sys.argv[1])

specs = [
    (
        "yolov8n-seg.pt",
        "yolov8n-seg.onnx",
        [1, 3, 640, 640],
        [[1, 116, 8400], [1, 32, 160, 160]],
    ),
    (
        "yolov8n-pose.pt",
        "yolov8n-pose.onnx",
        [1, 3, 640, 640],
        [[1, 56, 8400]],
    ),
]

for pt_name, onnx_name, expected_in, expected_outs in specs:
    print(f"\n=== Exporting {pt_name} ===")
    model = YOLO(pt_name)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=640,
            opset=17,
            dynamic=False,
            simplify=True,
        )
    )
    dest = out_dir / onnx_name
    shutil.copy2(exported_path, dest)

    sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()

    assert len(inputs) == 1, f"{onnx_name}: expected 1 input, got {len(inputs)}"
    in_shape = inputs[0].shape
    assert in_shape == expected_in, (
        f"{onnx_name}: expected input shape {expected_in}, got {in_shape}"
    )

    out_shapes = [o.shape for o in outputs]
    assert sorted(out_shapes) == sorted(expected_outs), (
        f"{onnx_name}: expected output shapes {expected_outs}, got {out_shapes}"
    )

    print(f"Verified {dest}:")
    print(f"  input : {inputs[0].name} -> {in_shape} ({inputs[0].type})")
    for o in outputs:
        print(f"  output: {o.name} -> {o.shape} ({o.type})")
PY
)

echo ""
echo "=== Hashes for Nix fetchurl pinning ==="
for name in yolov8n-seg.onnx yolov8n-pose.onnx; do
  f="$OUT_DIR/$name"
  if command -v nix >/dev/null 2>&1; then
    hash_val="$(nix hash file --sri "$f")"
  else
    hash_val="$(sha256sum "$f" | awk '{print $1}')"
  fi
  echo "  $name: $hash_val"
done

cat <<EOF

Next steps (one-time manual prerequisite):
  1. Upload $OUT_DIR/yolov8n-seg.onnx and $OUT_DIR/yolov8n-pose.onnx to a GitHub Release
     in gasthuberj-arch/nixos-config (e.g., tag 'edge-anonymizer-models-v1').
  2. Pin the release URLs and SRI hashes above via pkgs.fetchurl in pkgs/edge-anonymizer/.
EOF
