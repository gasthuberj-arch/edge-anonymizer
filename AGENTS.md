# Repository Guidelines

## Repository Overview

Standalone repository for `edge-anonymizer`: a zero-persistence real-time video anonymizer and kinematic telemetry pipeline built in Rust, GStreamer, TensorRT 10.7 / ONNX Runtime, and CUDA SM 8.7.

## Layout

- `Cargo.toml`, `Cargo.lock`, `build.rs`: Rust crate and C++/CUDA build script (`cpp/trt_shim.cpp`, `cpp/cuda_postproc.cu`).
- `src/`: Rust pipeline (`anonymize.rs`, `postproc_simd.rs`, `postproc_cuda.rs`, `capture.rs`, `inference.rs`, `rtsp.rs`, `telemetry.rs`, `main.rs`).
- `cpp/`: TensorRT FFI runner (`trt_shim.cpp`) and CUDA SM 8.7 postprocessing kernels (`cuda_postproc.cu`).
- `nix/`: Package derivation (`package.nix`), pinned ONNX weights (`models.nix`), dashboard package (`dashboard.nix`), and standalone NixOS module (`module.nix`).
- `dashboard/`: Side-by-side MediaMTX WebRTC + MQTT SSE telemetry demo dashboard.
- `scripts/`: Native Orin NX remote builder (`build-orin.sh`) and ONNX export helper (`export-yolo-onnx.sh`).

## Commands

- `nix develop`: Enter dev shell with pre-commit hooks installed.
- `nix build .#checks.x86_64-linux.pre-commit-check --no-link`: Run `alejandra`, `deadnix`, `statix`, `shellcheck`, `gitleaks`, `ruff`, and `no-device-allow-globs`.
- `nix flake check --no-build --all-systems`: Evaluate all packages, NixOS modules, devShells, and checks across `x86_64-linux` and `aarch64-linux`.
- `nix build .#edge-anonymizer --no-link`: Build, run `cargo test`, and run `cargo clippy --all-targets -- -D warnings`.
- `./scripts/build-orin.sh edge-anonymizer`: Evaluate locally and natively build + `--check-env` verify on NVIDIA Jetson Orin NX.

## Safety & Compliance Invariants

- Never add persistent writes of raw camera frames, intermediate tensors, or compiled TensorRT engines to NVMe/disk.
- Keep `ZeroizeOnDrop` on raw buffers and input tensors, wipe `GstSample` buffers in place before drop, and `cudaMemsetAsync(..., 0, ...)` GPU inputs immediately after use.
- Enforce strict fail-closed dropping on inference errors, postprocessing errors, or latency budget overruns (`--max-inference-ms`).
- Emit only ephemeral per-frame `subject_index: 0..N` in MQTT telemetry (no cross-frame tracking or re-ID embeddings).
