# edge-anonymizer Postprocessing & Pipeline Benchmarks

All measurements below were recorded on:

- **Edge Hardware:** NVIDIA Jetson Orin NX 16GB (`nvpmodel` `0: MAXN`, `jetson_clocks` active, JetPack `6.2.3` / L4T `36.5.2`, TensorRT `10.7.0.23` FP16, CUDA `12.6` SM `8.7`, Logitech C925e `1920x1080@30fps` MJPEG -> `nvv4l2decoder` + `nvvidconv RGBA` + `nvv4l2h264enc maxperf`)
- **Development Workstation (`x86_64-linux`):** NixOS `26.05`, AVX2 runtime dispatch

> Note on parity: Both `cpu-simd` and `cuda` pass cross-checks against the scalar reference implementation (`simd_matches_scalar_reference_exact` with bit-identical `640x480`/`645x480`/`1920x1080` RGB output and `masked_pixels`, and `cuda_matches_scalar_reference` on SM `8.7`).

---

## 1. Release Microbenchmark (`1920x1080` High-Coverage Subject, ~51% Frame / `1,054,080` Masked Pixels)

Command:

```bash
cargo test --release bench_1080p_high_mask_coverage -- --ignored --nocapture
```

Each timed sample includes full `process_frame_with` end-to-end execution around a zero-latency synthetic backend: letterbox preprocessing (`1920x1080` -> `1x3x640x640` NCHW), head decode + NMS, proto evaluation + bilinear mask upsampling, pose bbox fallback, `8px` morphological dilation, volatile RAM wipe `(128,128,128)`, output buffer clone, and COCO-17 skeleton overlay (1 warmup + 20 timed iterations).

### NVIDIA Jetson Orin NX 16GB (`aarch64-linux`, MAXN)

| Postprocessor | Avg Total (`ms`) | Min (`ms`) | Max (`ms`) | Speedup vs Scalar | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `cpu-scalar` | 48.45 | 48.15 | 48.81 | 1.00x | Exceeds 33 ms budget even at 0 ms inference |
| `cpu-simd` (ARM64 NEON) | **11.71** | **11.46** | **13.02** | **4.14x** | Fastest; leaves 100% of GPU SMs for AI models |
| `cuda` (SM 8.7 kernels) | 25.87 | 22.48 | 30.42 | 1.87x | Dominated by pageable host<->device staging copies |

### `x86_64-linux` (`AVX2` + `SSSE3`)

| Postprocessor | Avg Total (`ms`) | Min (`ms`) | Max (`ms`) | Speedup vs Scalar |
| --- | ---: | ---: | ---: | ---: |
| `cpu-scalar` | 39.42 | 36.71 | 44.53 | 1.00x |
| `cpu-simd` (`avx2`) | **9.88** | **8.29** | **12.39** | **3.99x** |

---

## 2. Live Orin NX Pipeline + `jtop` Telemetry (`1920x1080@30fps` + Active NVENC RTSP Stream)

All live runs streamed H.264 `1920x1080@30fps` via `nvv4l2h264enc maxperf-enable=true` over RTSP (`ffmpeg` client attached) while recording 6 seconds (~180 messages) of MQTT JSON (`robotics/telemetry/kinematics`) and 5 `jtop` daemon samples.

### A. Live USB Camera + TensorRT FP16 (`yolov8n-seg` + `yolov8n-pose`, `nvdec` + `nvenc` RGBA path)

During active subject detection, frames masked ~`532k–553k` pixels (~25–26% of 1080p); empty room intervals dropped `postproc_ms` to `0 ms`. Overall 6s means (`~23–26%` subject presence) and active-frame peaks:

| Postprocessor | Stream Rate | Infer Avg (`ms`) | Postproc Avg / Active (`ms`) | Total Avg / Active (`ms`) | `jtop` GPU Avg / Max | `jtop` CPU Avg | `VDD_IN` Avg Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu-simd` (NEON) | 30.0 Hz | 12.03 | **0.80** / **3–4** | **18.79** / **21–22** | **15.8%** / **32.4%** | 26.3% | 10,680 mW |
| `cuda` (SM 8.7) | 30.0 Hz | 12.01 | 2.96 / 6–7 | 20.18 / 24 | 51.7% / 78.7% | 26.2% | 10,623 mW |

### B. Controlled Active Masking Every Frame (`--source synthetic --backend mock --encoder nvenc`, avg `283,849` masked px/frame)

| Postprocessor | Stream Rate | Postproc Avg / Max (`ms`) | Total Avg / Max (`ms`) | `jtop` GPU Avg / Max | `jtop` CPU Avg | `VDD_IN` Avg Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu-scalar` | 30.0 Hz | 19.66 / 25 | 25.21 / 35 | 0.0% / 0.0% | 26.1% | 9,832 mW |
| `cpu-simd` (NEON) | 30.0 Hz | **4.03** / **6** | **9.16** / **16** | **0.0%** / **0.0%** | **25.7%** | **8,894 mW** |
| `cuda` (SM 8.7) | 30.0 Hz | 7.21 / 10 | 12.73 / 20 | 23.0% / 27.4% | 25.7% | 10,962 mW |

---

## 3. Architectural Takeaway

1. **Why `cpu-simd` (NEON) is the default (`--postproc auto` and `services.edge-anonymizer.postproc = "cpu-simd"`):**
   - **~2x–2.2x lower postprocessing latency than host-staged CUDA** (`4.03 ms` vs `7.21 ms` active; `11.71 ms` vs `25.87 ms` at 51% mask coverage) and **4.14x–4.88x faster than scalar**.
   - **Zero extra GPU contention for AI models:** Keeps Orin NX's GPU at **15.8% avg** (all TensorRT FP16 inference) vs **51.7% avg / 78.7% peak** under CUDA postprocessing, preserving ample GPU SM capacity for larger or multi-stage vision/VLM models.
   - **Lower power under continuous masking:** `8.89 W` vs `10.96 W` (`~2.07 W` saved at 1080p@30fps).
2. **When `--postproc cuda` makes sense:**
   - Dedicated SM `8.7` CUDA kernels offload all math and byte writes from Cortex-A78AE cores. In the current architecture, device-to-host / host-to-device `cudaMemcpyAsync` staging for 1080p RGB (`~18.7 MB` per active frame across `d_rgb` + `d_tensor`) consumes more time than the microsecond CUDA kernels themselves.
   - Only if the pipeline is later refactored to keep raw `NVMM` DMA-buf surfaces on GPU end-to-end (direct CUDA-EGL interop from `nvv4l2decoder` into TensorRT and directly out to `nvv4l2h264enc`) would GPU postprocessing overtake NEON by eliminating PCIe/LPDDR staging copies while maintaining strict wipe/zero-persistence invariants.
