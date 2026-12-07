# edge-anonymizer

Zero-persistence real-time `1920x1080@30fps` video anonymizer and kinematic telemetry pipeline built with Rust, GStreamer, TensorRT 10.7 / ONNX Runtime, and CUDA SM `8.7`.

## Design Guarantees (DSGVO / BetrVG Compliance)

- **Zero Disk Persistence:** Raw frames and intermediate `f32` inference tensors stay strictly in volatile RAM (`ZeroizeOnDrop`) and volatile GPU memory (`cudaMemsetAsync(..., 0, ...)` immediately after kernels/inference and on drop). Compiled TensorRT engines reside strictly on `/mnt/ramdisk` (`tmpfs`), with swap and core dumps disabled.
- **Strict Fail-Closed Drops:** Any inference failure, postprocessing error, or inference budget overrun (`> --max-inference-ms`, default `33 ms`) immediately zeroes and drops the frame rather than passing unmasked video downstream.
- **Pose Bounding-Box Fallback:** If `yolov8n-pose` detects a subject missed by `yolov8n-seg`, the bounding box is filled into the mask before dilation and RGB wiping `(128, 128, 128)`.
- **No Persistent Biometric Tracking:** MQTT JSON telemetry (`robotics/telemetry/kinematics` at 30 Hz) contains only normalized COCO-17 keypoints with ephemeral left-to-right `subject_index: 0..N`.

## Dual Postprocessing Backends

Every frame's preprocessing (1080p RGB24 -> `1x3x640x640` NCHW), proto evaluation + bilinear upsampling, `8px` morphological dilation, and `(128,128,128)` pixel wipe can run on either implementation via `--postproc`:

- `cpu-simd` *(default for `--postproc auto` and NixOS module)*: ARM64 NEON / x86_64 AVX2+SSSE3 kernels with exact run-based bilinear proto thresholding, logarithmic shift-OR + van Herk dilation, and SIMD masked wiping. Preserves GPU SM compute exclusively for AI models (`11.71 ms` vs `48.45 ms` scalar at 51% 1080p mask coverage — `4.14x` speedup; `0.80 ms` avg / `15.8%` GPU load live on Orin NX).
- `cuda`: NVIDIA Orin SM `8.7` CUDA kernels (`cpp/cuda_postproc.cu`) with immediate `cudaMemsetAsync` wiping (`25.87 ms` heavy microbenchmark / `51.7%` GPU load live due to 1080p host staging transfers).
- `cpu-scalar`: Portable scalar reference implementation.

See [docs/benchmarks.md](docs/benchmarks.md) for complete Orin NX (`jtop`) and `x86_64` benchmark tables, and [docs/adr-0001-architecture.md](docs/adr-0001-architecture.md) for architectural decisions.

## Quick Start & Nix Flake Usage

### Local Development (`x86_64-linux`)

```bash
# Run quality suite (alejandra, deadnix, statix, shellcheck, gitleaks, ruff, DeviceAllow check)
nix build .#checks.x86_64-linux.pre-commit-check --no-link

# Build & run unit tests + cargo clippy -D warnings
nix build .#edge-anonymizer --no-link

# Run CPU scalar vs AVX2 SIMD 1080p microbenchmark
nix develop --command cargo test --release bench_1080p_high_mask_coverage -- --ignored --nocapture

# Launch live side-by-side WebRTC + MQTT dashboard against an Orin NX host
# (binds to 0.0.0.0 for localhost + LAN access by default; use --bind 127.0.0.1 to restrict to localhost)
nix run .#dashboard -- --host <orin-tailscale-ip>

# Or connect directly over the home LAN (also auto-selected when Tailscale is unreachable)
nix run .#dashboard -- --host 192.168.178.72
```

### Native Jetson Orin NX Build (`aarch64-linux`)

```bash
# Build TensorRT + CUDA SM 8.7 + NEON binary natively on orin-nx and verify clean-env L4T runtime
./scripts/build-orin.sh edge-anonymizer
```

### NixOS Module (`nixosModules.default`)

```nix
{
  inputs.edge-anonymizer.url = "github:gasthuberj-arch/edge-anonymizer";

  outputs = { edge-anonymizer, ... }: {
    # Inside your Jetson NixOS configuration:
    imports = [ edge-anonymizer.nixosModules.default ];
    services.edge-anonymizer = {
      enable = true;
      source = "usb";
      device = "/dev/v4l/by-id/...";
      backend = "tensorrt";
      postproc = "cpu-simd"; # or "cuda"
      decoder = "nvdec";
      encoder = "nvenc";
    };
  };
}
```
