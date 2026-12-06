# ADR-0001: Zero-Persistence Edge Video Anonymizer Architecture & Dual Postprocessing

- **Status:** Accepted
- **Date:** 2026-12-06
- **Decision Makers:** Johannes Gasthuber

## Context and Problem Statement

Real-time human kinematic telemetry for robotics and ergonomics monitoring requires processing live 1080p@30fps camera video while strictly adhering to European DSGVO (Art. 4 / Recital 26) and German BetrVG § 87 Abs. 1 Nr. 6 constraints:

1. Raw camera frames, intermediate `f32` inference tensors, and compiled TensorRT plans must never touch persistent storage (NVMe/swap/coredumps) and must be wiped deterministically from RAM and unified GPU/nvmap memory.
2. Inference failures, postprocessing failures, or budget overruns (`> 33 ms`) must fail closed (drop the frame rather than forwarding unmasked video).
3. Telemetry may emit only ephemeral per-frame `subject_index: 0..N` keypoints—never persistent IDs or re-identification vectors.
4. High-coverage close-up frames (`> 50%` of 1080p frame pixels) previously spent ~33 ms on scalar CPU bilinear mask upsampling, dilation, and wiping—consuming the entire 33 ms frame budget alongside TensorRT's ~12 ms GPU pass.

## Decision

1. **Direct TensorRT 10.7 + ONNX Runtime Abstraction:** Keep TensorRT 10.7 FFI (`cpp/trt_shim.cpp`) isolated to `aarch64-linux` via a scoped `nixpkgs` evaluation with `jetpack-nixos`, paired with `ort-cpu` for portable `x86_64-linux` builds and CI.
2. **Dual Postprocessing Backends (`--postproc <auto|cpu-simd|cuda|cpu-scalar>`):**
   - **Implementation 1 — CPU SIMD (`cpu-simd`, default for `--postproc auto` and NixOS module):** Uses ARM64 NEON (`std::arch::aarch64`) on Orin NX and x86_64 AVX2/SSSE3 (`std::arch::x86_64`) on desktop/CI with exact run-based bilinear proto thresholding, van Herk / logarithmic shift-OR dilation, and SIMD masked wipe—reserving SM compute capacity for AI models on shared edge hardware.
   - **Implementation 2 — CUDA SM 8.7 (`cuda`):** Offloads letterbox preprocessing, proto evaluation, bilinear mask synthesis, pose fallback, separable dilation, and RGB masking + popcount directly to Orin Ampere SM 8.7 kernels (`cpp/cuda_postproc.cu`), zeroing device frame buffers via `cudaMemsetAsync` immediately after execution.
3. **Zero-Copy VIC Hardware Color Conversion:** Replace single-threaded CPU `videoconvert` on Orin NX NVDEC capture and NVENC RTSP paths with hardware VIC `nvvidconv` `RGBA` <-> `NV12(NVMM)` conversions paired with SIMD `RGBA <-> RGB24` packing in `src/postproc_simd.rs` and `maxperf-enable=true` ultra-fast NVENC presets with downstream leaky `appsrc` (`max_buffers = 1`).
4. **Confinement & Network Boundary:** Bundle `nix/module.nix` cleanly exposing `services.edge-anonymizer` with `/mnt/ramdisk` tmpfs, `swapDevices = lib.mkForce []`, `PrivateTmp = "disconnected"`, explicit non-glob `DeviceAllow=`, `volatile = true` Mosquitto broker, and `volatileJournal` audit support.
