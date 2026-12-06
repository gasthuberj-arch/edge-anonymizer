#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr uint32_t kModelSize = 640U;
constexpr uint32_t kProtoSize = 160U;
constexpr uint32_t kNumMaskProtos = 32U;
constexpr size_t kProtoPlaneElems = kProtoSize * kProtoSize;
constexpr size_t kTensorElems = 3ULL * kModelSize * kModelSize;
constexpr float kPadVal = 114.0F / 255.0F;
constexpr uint8_t kAnonByte = 128U;

void write_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
}

bool cuda_ok(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float model_to_src_x(float mx, uint32_t pad_x, float scale, uint32_t src_w) {
    return clampf((mx - static_cast<float>(pad_x)) / scale, 0.0F, static_cast<float>(src_w));
}

__device__ __forceinline__ float model_to_src_y(float my, uint32_t pad_y, float scale, uint32_t src_h) {
    return clampf((my - static_cast<float>(pad_y)) / scale, 0.0F, static_cast<float>(src_h));
}

__global__ void k_letterbox_preprocess(
    const uint8_t* __restrict__ src_rgb,
    float* __restrict__ dst_nchw,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t new_w,
    uint32_t new_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale
) {
    const uint32_t dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= kModelSize || dst_y >= kModelSize) {
        return;
    }

    const size_t plane = static_cast<size_t>(kModelSize) * static_cast<size_t>(kModelSize);
    const size_t out_idx = static_cast<size_t>(dst_y) * kModelSize + dst_x;

    float r = kPadVal;
    float g = kPadVal;
    float b = kPadVal;

    if (src_w > 0 && src_h > 0 &&
        dst_x >= pad_x && dst_x < (pad_x + new_w) &&
        dst_y >= pad_y && dst_y < (pad_y + new_h)) {
        const uint32_t dx = dst_x - pad_x;
        const uint32_t dy = dst_y - pad_y;
        const float sx_f = clampf(roundf((static_cast<float>(dx) + 0.5F) / scale - 0.5F), 0.0F, static_cast<float>(src_w - 1));
        const float sy_f = clampf(roundf((static_cast<float>(dy) + 0.5F) / scale - 0.5F), 0.0F, static_cast<float>(src_h - 1));
        const size_t s_base = (static_cast<size_t>(sy_f) * src_w + static_cast<size_t>(sx_f)) * 3ULL;
        constexpr float inv255 = 1.0F / 255.0F;
        r = static_cast<float>(src_rgb[s_base]) * inv255;
        g = static_cast<float>(src_rgb[s_base + 1]) * inv255;
        b = static_cast<float>(src_rgb[s_base + 2]) * inv255;
    }

    dst_nchw[out_idx] = r;
    dst_nchw[plane + out_idx] = g;
    dst_nchw[2 * plane + out_idx] = b;
}

extern "C" {
struct CudaSegCand {
    float x1;
    float y1;
    float x2;
    float y2;
    float coeffs[32];
};

struct CudaPoseBox {
    float x1;
    float y1;
    float x2;
    float y2;
};
} // extern "C"

__global__ void k_eval_protos(
    const CudaSegCand* __restrict__ cands,
    uint32_t num_cands,
    const float* __restrict__ seg_protos,
    float* __restrict__ proto_roi
) {
    const uint32_t cand_idx = blockIdx.y;
    const uint32_t p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cand_idx >= num_cands || p_idx >= kProtoPlaneElems) {
        return;
    }

    const uint32_t px = p_idx % kProtoSize;
    const uint32_t py = p_idx / kProtoSize;
    const CudaSegCand cand = cands[cand_idx];
    const float proto_scale = static_cast<float>(kProtoSize) / static_cast<float>(kModelSize);

    const int32_t px1 = max(0, min(static_cast<int32_t>(kProtoSize) - 1, static_cast<int32_t>(floorf(cand.x1 * proto_scale)) - 1));
    const int32_t py1 = max(0, min(static_cast<int32_t>(kProtoSize) - 1, static_cast<int32_t>(floorf(cand.y1 * proto_scale)) - 1));
    const int32_t px2 = max(0, min(static_cast<int32_t>(kProtoSize), static_cast<int32_t>(ceilf(cand.x2 * proto_scale)) + 1));
    const int32_t py2 = max(0, min(static_cast<int32_t>(kProtoSize), static_cast<int32_t>(ceilf(cand.y2 * proto_scale)) + 1));

    const int32_t ipx = static_cast<int32_t>(px);
    const int32_t ipy = static_cast<int32_t>(py);
    float prob = 0.0F;
    if (ipx >= px1 && ipx < px2 && ipy >= py1 && ipy < py2) {
        float sum = 0.0F;
        for (uint32_t c = 0; c < kNumMaskProtos; ++c) {
            sum += cand.coeffs[c] * seg_protos[static_cast<size_t>(c) * kProtoPlaneElems + p_idx];
        }
        prob = 1.0F / (1.0F + expf(-sum));
    }
    proto_roi[static_cast<size_t>(cand_idx) * kProtoPlaneElems + p_idx] = prob;
}

__global__ void k_upsample_mask(
    const CudaSegCand* __restrict__ cands,
    uint32_t num_cands,
    const float* __restrict__ proto_roi,
    uint8_t* __restrict__ mask,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale,
    float mask_threshold
) {
    const uint32_t sx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t sy = blockIdx.y * blockDim.y + threadIdx.y;
    if (sx >= src_w || sy >= src_h) {
        return;
    }

    const float proto_scale = static_cast<float>(kProtoSize) / static_cast<float>(kModelSize);
    const float px_f = ((static_cast<float>(sx) + 0.5F) * scale + static_cast<float>(pad_x)) * proto_scale - 0.5F;
    const float py_f = ((static_cast<float>(sy) + 0.5F) * scale + static_cast<float>(pad_y)) * proto_scale - 0.5F;

    const float px_clamped = clampf(floorf(px_f), 0.0F, static_cast<float>(kProtoSize - 1));
    const float py_clamped = clampf(floorf(py_f), 0.0F, static_cast<float>(kProtoSize - 1));
    const uint32_t px0 = static_cast<uint32_t>(px_clamped);
    const uint32_t py0 = static_cast<uint32_t>(py_clamped);
    const uint32_t px1 = min(px0 + 1U, kProtoSize - 1U);
    const uint32_t py1 = min(py0 + 1U, kProtoSize - 1U);
    const float wx = clampf(px_f - static_cast<float>(px0), 0.0F, 1.0F);
    const float wy = clampf(py_f - static_cast<float>(py0), 0.0F, 1.0F);

    for (uint32_t c = 0; c < num_cands; ++c) {
        const CudaSegCand cand = cands[c];
        const uint32_t bx1 = min(src_w, static_cast<uint32_t>(floorf(model_to_src_x(cand.x1, pad_x, scale, src_w))));
        const uint32_t by1 = min(src_h, static_cast<uint32_t>(floorf(model_to_src_y(cand.y1, pad_y, scale, src_h))));
        const uint32_t bx2 = min(src_w, static_cast<uint32_t>(ceilf(model_to_src_x(cand.x2, pad_x, scale, src_w))));
        const uint32_t by2 = min(src_h, static_cast<uint32_t>(ceilf(model_to_src_y(cand.y2, pad_y, scale, src_h))));
        if (sx < bx1 || sx >= bx2 || sy < by1 || sy >= by2) {
            continue;
        }

        const float* p = proto_roi + static_cast<size_t>(c) * kProtoPlaneElems;
        const float v00 = p[py0 * kProtoSize + px0];
        const float v10 = p[py0 * kProtoSize + px1];
        const float v01 = p[py1 * kProtoSize + px0];
        const float v11 = p[py1 * kProtoSize + px1];
        const float top = v00 + wx * (v10 - v00);
        const float bot = v01 + wx * (v11 - v01);
        const float prob = top + wy * (bot - top);
        if (prob >= mask_threshold) {
            mask[static_cast<size_t>(sy) * src_w + sx] = 1U;
            return;
        }
    }
}

__global__ void k_pose_bbox_count(
    const uint8_t* __restrict__ mask,
    const CudaPoseBox* __restrict__ poses,
    uint32_t num_poses,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale,
    uint32_t* __restrict__ out_covered
) {
    const uint32_t p = blockIdx.y;
    const uint32_t sx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_poses) {
        return;
    }

    const CudaPoseBox pose = poses[p];
    const uint32_t bx1 = min(src_w, static_cast<uint32_t>(floorf(model_to_src_x(pose.x1, pad_x, scale, src_w))));
    const uint32_t by1 = min(src_h, static_cast<uint32_t>(floorf(model_to_src_y(pose.y1, pad_y, scale, src_h))));
    const uint32_t bx2 = min(src_w, static_cast<uint32_t>(ceilf(model_to_src_x(pose.x2, pad_x, scale, src_w))));
    const uint32_t by2 = min(src_h, static_cast<uint32_t>(ceilf(model_to_src_y(pose.y2, pad_y, scale, src_h))));

    uint32_t local = 0;
    if (bx1 < bx2 && by1 < by2 && sx >= bx1 && sx < bx2) {
        for (uint32_t sy = by1; sy < by2; ++sy) {
            if (mask[static_cast<size_t>(sy) * src_w + sx] != 0) {
                local += 1;
            }
        }
    }

    __shared__ uint32_t sdata[256];
    const uint32_t tid = threadIdx.x;
    sdata[tid] = local;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && sdata[0] > 0) {
        atomicAdd(&out_covered[p], sdata[0]);
    }
}

__global__ void k_pose_bbox_fill(
    uint8_t* __restrict__ mask,
    const CudaPoseBox* __restrict__ poses,
    const uint32_t* __restrict__ covered,
    uint32_t num_poses,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale
) {
    const uint32_t sx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t sy = blockIdx.y * blockDim.y + threadIdx.y;
    if (sx >= src_w || sy >= src_h) {
        return;
    }

    for (uint32_t p = 0; p < num_poses; ++p) {
        const CudaPoseBox pose = poses[p];
        const uint32_t bx1 = min(src_w, static_cast<uint32_t>(floorf(model_to_src_x(pose.x1, pad_x, scale, src_w))));
        const uint32_t by1 = min(src_h, static_cast<uint32_t>(floorf(model_to_src_y(pose.y1, pad_y, scale, src_h))));
        const uint32_t bx2 = min(src_w, static_cast<uint32_t>(ceilf(model_to_src_x(pose.x2, pad_x, scale, src_w))));
        const uint32_t by2 = min(src_h, static_cast<uint32_t>(ceilf(model_to_src_y(pose.y2, pad_y, scale, src_h))));
        if (bx1 >= bx2 || by1 >= by2) {
            continue;
        }
        const uint64_t area = static_cast<uint64_t>(bx2 - bx1) * static_cast<uint64_t>(by2 - by1);
        if (static_cast<uint64_t>(covered[p]) * 10ULL < area) {
            if (sx >= bx1 && sx < bx2 && sy >= by1 && sy < by2) {
                mask[static_cast<size_t>(sy) * src_w + sx] = 1U;
                return;
            }
        }
    }
}

__global__ void k_dilate_h(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint32_t w,
    uint32_t h,
    uint32_t radius
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }

    const int32_t r = static_cast<int32_t>(radius);
    const int32_t ix = static_cast<int32_t>(x);
    const int32_t x0 = max(0, ix - r);
    const int32_t x1 = min(static_cast<int32_t>(w) - 1, ix + r);
    const uint8_t* row = src + static_cast<size_t>(y) * w;

    uint8_t val = 0;
    for (int32_t xx = x0; xx <= x1; ++xx) {
        if (row[xx] != 0) {
            val = 1;
            break;
        }
    }
    dst[static_cast<size_t>(y) * w + x] = val;
}

__global__ void k_dilate_v(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint32_t w,
    uint32_t h,
    uint32_t radius
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }

    const int32_t r = static_cast<int32_t>(radius);
    const int32_t iy = static_cast<int32_t>(y);
    const int32_t y0 = max(0, iy - r);
    const int32_t y1 = min(static_cast<int32_t>(h) - 1, iy + r);

    uint8_t val = 0;
    for (int32_t yy = y0; yy <= y1; ++yy) {
        if (src[static_cast<size_t>(yy) * w + x] != 0) {
            val = 1;
            break;
        }
    }
    dst[static_cast<size_t>(y) * w + x] = val;
}

__global__ void k_wipe_rgb_and_count(
    uint8_t* __restrict__ rgb,
    const uint8_t* __restrict__ mask,
    uint32_t pixels,
    uint32_t* __restrict__ out_count
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t hit = 0;
    if (idx < pixels && mask[idx] != 0) {
        const size_t base = static_cast<size_t>(idx) * 3ULL;
        rgb[base] = kAnonByte;
        rgb[base + 1] = kAnonByte;
        rgb[base + 2] = kAnonByte;
        hit = 1;
    }

    __shared__ uint32_t sdata[256];
    const uint32_t tid = threadIdx.x;
    sdata[tid] = hit;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && sdata[0] > 0) {
        atomicAdd(out_count, sdata[0]);
    }
}

} // namespace

struct CudaPostproc {
    cudaStream_t stream = nullptr;
    uint32_t max_w = 0;
    uint32_t max_h = 0;
    size_t max_pixels = 0;

    uint8_t* d_rgb = nullptr;
    float* d_tensor = nullptr;
    float* d_protos = nullptr;
    float* d_proto_roi = nullptr;
    uint8_t* d_mask_a = nullptr;
    uint8_t* d_mask_b = nullptr;
    uint32_t* d_count = nullptr;
    CudaSegCand* d_cands = nullptr;
    CudaPoseBox* d_poses = nullptr;
    uint32_t* d_pose_covered = nullptr;

    uint32_t cap_cands = 0;
    uint32_t cap_poses = 0;

    ~CudaPostproc() {
        if (d_rgb != nullptr && max_pixels > 0) {
            cudaMemset(d_rgb, 0, max_pixels * 3ULL);
            cudaFree(d_rgb);
            d_rgb = nullptr;
        }
        if (d_tensor != nullptr) {
            cudaMemset(d_tensor, 0, kTensorElems * sizeof(float));
            cudaFree(d_tensor);
            d_tensor = nullptr;
        }
        if (d_protos != nullptr) {
            cudaFree(d_protos);
            d_protos = nullptr;
        }
        if (d_proto_roi != nullptr) {
            cudaFree(d_proto_roi);
            d_proto_roi = nullptr;
        }
        if (d_mask_a != nullptr) {
            cudaFree(d_mask_a);
            d_mask_a = nullptr;
        }
        if (d_mask_b != nullptr) {
            cudaFree(d_mask_b);
            d_mask_b = nullptr;
        }
        if (d_count != nullptr) {
            cudaFree(d_count);
            d_count = nullptr;
        }
        if (d_cands != nullptr) {
            cudaFree(d_cands);
            d_cands = nullptr;
        }
        if (d_poses != nullptr) {
            cudaFree(d_poses);
            d_poses = nullptr;
        }
        if (d_pose_covered != nullptr) {
            cudaFree(d_pose_covered);
            d_pose_covered = nullptr;
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

namespace {

bool ensure_frame_capacity(CudaPostproc* ctx, uint32_t w, uint32_t h, std::string& err) {
    const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (pixels <= ctx->max_pixels) {
        return true;
    }

    if (ctx->d_rgb) {
        cudaMemset(ctx->d_rgb, 0, ctx->max_pixels * 3ULL);
        cudaFree(ctx->d_rgb);
        ctx->d_rgb = nullptr;
    }
    if (ctx->d_mask_a) {
        cudaFree(ctx->d_mask_a);
        ctx->d_mask_a = nullptr;
    }
    if (ctx->d_mask_b) {
        cudaFree(ctx->d_mask_b);
        ctx->d_mask_b = nullptr;
    }

    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_rgb), pixels * 3ULL), "cudaMalloc(d_rgb)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_mask_a), pixels), "cudaMalloc(d_mask_a)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_mask_b), pixels), "cudaMalloc(d_mask_b)", err)) {
        ctx->max_pixels = 0;
        return false;
    }
    ctx->max_w = std::max(ctx->max_w, w);
    ctx->max_h = std::max(ctx->max_h, h);
    ctx->max_pixels = pixels;
    return true;
}

bool ensure_cand_capacity(CudaPostproc* ctx, uint32_t num_cands, std::string& err) {
    if (num_cands <= ctx->cap_cands) {
        return true;
    }
    const uint32_t next_cap = std::max(num_cands, 16U);
    if (ctx->d_cands) {
        cudaFree(ctx->d_cands);
        ctx->d_cands = nullptr;
    }
    if (ctx->d_proto_roi) {
        cudaFree(ctx->d_proto_roi);
        ctx->d_proto_roi = nullptr;
    }
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_cands), next_cap * sizeof(CudaSegCand)), "cudaMalloc(d_cands)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_proto_roi), static_cast<size_t>(next_cap) * kProtoPlaneElems * sizeof(float)), "cudaMalloc(d_proto_roi)", err)) {
        ctx->cap_cands = 0;
        return false;
    }
    ctx->cap_cands = next_cap;
    return true;
}

bool ensure_pose_capacity(CudaPostproc* ctx, uint32_t num_poses, std::string& err) {
    if (num_poses <= ctx->cap_poses) {
        return true;
    }
    const uint32_t next_cap = std::max(num_poses, 16U);
    if (ctx->d_poses) {
        cudaFree(ctx->d_poses);
        ctx->d_poses = nullptr;
    }
    if (ctx->d_pose_covered) {
        cudaFree(ctx->d_pose_covered);
        ctx->d_pose_covered = nullptr;
    }
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_poses), next_cap * sizeof(CudaPoseBox)), "cudaMalloc(d_poses)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_pose_covered), next_cap * sizeof(uint32_t)), "cudaMalloc(d_pose_covered)", err)) {
        ctx->cap_poses = 0;
        return false;
    }
    ctx->cap_poses = next_cap;
    return true;
}

} // namespace

extern "C" {

CudaPostproc* cuda_postproc_create(
    uint32_t max_w,
    uint32_t max_h,
    char* err_buf,
    size_t err_buf_len
) {
    auto* ctx = new (std::nothrow) CudaPostproc();
    if (!ctx) {
        write_err(err_buf, err_buf_len, "Out of memory allocating CudaPostproc");
        return nullptr;
    }

    std::string err;
    const uint32_t init_w = std::max(max_w, 640U);
    const uint32_t init_h = std::max(max_h, 480U);
    if (!cuda_ok(cudaStreamCreate(&ctx->stream), "cudaStreamCreate", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_tensor), kTensorElems * sizeof(float)), "cudaMalloc(d_tensor)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_protos), kNumMaskProtos * kProtoPlaneElems * sizeof(float)), "cudaMalloc(d_protos)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ctx->d_count), sizeof(uint32_t)), "cudaMalloc(d_count)", err) ||
        !ensure_frame_capacity(ctx, init_w, init_h, err) ||
        !ensure_cand_capacity(ctx, 16U, err) ||
        !ensure_pose_capacity(ctx, 16U, err)) {
        write_err(err_buf, err_buf_len, err);
        delete ctx;
        return nullptr;
    }

    return ctx;
}

int cuda_postproc_letterbox(
    CudaPostproc* ctx,
    const uint8_t* src_rgb,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t new_w,
    uint32_t new_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale,
    float* tensor_out,
    char* err_buf,
    size_t err_buf_len
) {
    if (!ctx || !src_rgb || !tensor_out) {
        write_err(err_buf, err_buf_len, "Null argument in cuda_postproc_letterbox");
        return -1;
    }

    std::string err;
    if (!ensure_frame_capacity(ctx, src_w, src_h, err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    const size_t rgb_bytes = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL;
    if (rgb_bytes > 0) {
        if (!cuda_ok(cudaMemcpyAsync(ctx->d_rgb, src_rgb, rgb_bytes, cudaMemcpyHostToDevice, ctx->stream), "cudaMemcpyAsync(letterbox H2D)", err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }
    }

    const dim3 block(16, 16);
    const dim3 grid((kModelSize + block.x - 1) / block.x, (kModelSize + block.y - 1) / block.y);
    k_letterbox_preprocess<<<grid, block, 0, ctx->stream>>>(
        ctx->d_rgb,
        ctx->d_tensor,
        src_w,
        src_h,
        new_w,
        new_h,
        pad_x,
        pad_y,
        scale
    );

    if (!cuda_ok(cudaGetLastError(), "k_letterbox_preprocess", err) ||
        !cuda_ok(cudaMemcpyAsync(tensor_out, ctx->d_tensor, kTensorElems * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream), "cudaMemcpyAsync(tensor D2H)", err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    // Zero volatile raw RGB + tensor buffers on GPU immediately after copy-out.
    if (rgb_bytes > 0) {
        cudaMemsetAsync(ctx->d_rgb, 0, rgb_bytes, ctx->stream);
    }
    cudaMemsetAsync(ctx->d_tensor, 0, kTensorElems * sizeof(float), ctx->stream);

    if (!cuda_ok(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(letterbox)", err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    return 0;
}

int cuda_postproc_anonymize(
    CudaPostproc* ctx,
    uint8_t* rgb_inout,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t pad_x,
    uint32_t pad_y,
    float scale,
    float mask_threshold,
    uint32_t dilation_px,
    const float* seg_protos,
    const CudaSegCand* cands,
    uint32_t num_cands,
    const CudaPoseBox* poses,
    uint32_t num_poses,
    uint32_t* out_masked_pixels,
    char* err_buf,
    size_t err_buf_len
) {
    if (!ctx || !rgb_inout || !out_masked_pixels ||
        (num_cands > 0 && (!cands || !seg_protos)) ||
        (num_poses > 0 && !poses)) {
        write_err(err_buf, err_buf_len, "Null argument in cuda_postproc_anonymize");
        return -1;
    }

    const size_t pixels = static_cast<size_t>(src_w) * static_cast<size_t>(src_h);
    if (pixels == 0 || (num_cands == 0 && num_poses == 0)) {
        *out_masked_pixels = 0;
        return 0;
    }

    std::string err;
    if (!ensure_frame_capacity(ctx, src_w, src_h, err) ||
        !ensure_cand_capacity(ctx, num_cands, err) ||
        !ensure_pose_capacity(ctx, num_poses, err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    const size_t rgb_bytes = pixels * 3ULL;
    if (!cuda_ok(cudaMemcpyAsync(ctx->d_rgb, rgb_inout, rgb_bytes, cudaMemcpyHostToDevice, ctx->stream), "cudaMemcpyAsync(rgb H2D)", err) ||
        !cuda_ok(cudaMemsetAsync(ctx->d_mask_a, 0, pixels, ctx->stream), "cudaMemsetAsync(mask_a)", err) ||
        !cuda_ok(cudaMemsetAsync(ctx->d_count, 0, sizeof(uint32_t), ctx->stream), "cudaMemsetAsync(count)", err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    if (num_cands > 0) {
        if (!cuda_ok(cudaMemcpyAsync(ctx->d_protos, seg_protos, kNumMaskProtos * kProtoPlaneElems * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "cudaMemcpyAsync(protos H2D)", err) ||
            !cuda_ok(cudaMemcpyAsync(ctx->d_cands, cands, static_cast<size_t>(num_cands) * sizeof(CudaSegCand), cudaMemcpyHostToDevice, ctx->stream), "cudaMemcpyAsync(cands H2D)", err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }

        const uint32_t proto_threads = 256U;
        const dim3 proto_grid((static_cast<uint32_t>(kProtoPlaneElems) + proto_threads - 1U) / proto_threads, num_cands);
        k_eval_protos<<<proto_grid, proto_threads, 0, ctx->stream>>>(
            ctx->d_cands,
            num_cands,
            ctx->d_protos,
            ctx->d_proto_roi
        );

        const dim3 block(16, 16);
        const dim3 grid((src_w + block.x - 1) / block.x, (src_h + block.y - 1) / block.y);
        k_upsample_mask<<<grid, block, 0, ctx->stream>>>(
            ctx->d_cands,
            num_cands,
            ctx->d_proto_roi,
            ctx->d_mask_a,
            src_w,
            src_h,
            pad_x,
            pad_y,
            scale,
            mask_threshold
        );
    }

    if (num_poses > 0) {
        if (!cuda_ok(cudaMemcpyAsync(ctx->d_poses, poses, static_cast<size_t>(num_poses) * sizeof(CudaPoseBox), cudaMemcpyHostToDevice, ctx->stream), "cudaMemcpyAsync(poses H2D)", err) ||
            !cuda_ok(cudaMemsetAsync(ctx->d_pose_covered, 0, static_cast<size_t>(num_poses) * sizeof(uint32_t), ctx->stream), "cudaMemsetAsync(pose_covered)", err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }

        const dim3 count_grid((src_w + 255U) / 256U, num_poses);
        k_pose_bbox_count<<<count_grid, 256U, 0, ctx->stream>>>(
            ctx->d_mask_a,
            ctx->d_poses,
            num_poses,
            src_w,
            src_h,
            pad_x,
            pad_y,
            scale,
            ctx->d_pose_covered
        );

        const dim3 block(16, 16);
        const dim3 grid((src_w + block.x - 1) / block.x, (src_h + block.y - 1) / block.y);
        k_pose_bbox_fill<<<grid, block, 0, ctx->stream>>>(
            ctx->d_mask_a,
            ctx->d_poses,
            ctx->d_pose_covered,
            num_poses,
            src_w,
            src_h,
            pad_x,
            pad_y,
            scale
        );
    }

    if (dilation_px > 0) {
        const dim3 block(32, 8);
        const dim3 grid((src_w + block.x - 1) / block.x, (src_h + block.y - 1) / block.y);
        k_dilate_h<<<grid, block, 0, ctx->stream>>>(ctx->d_mask_a, ctx->d_mask_b, src_w, src_h, dilation_px);
        k_dilate_v<<<grid, block, 0, ctx->stream>>>(ctx->d_mask_b, ctx->d_mask_a, src_w, src_h, dilation_px);
    }

    const uint32_t wipe_threads = 256U;
    const uint32_t wipe_blocks = static_cast<uint32_t>((pixels + wipe_threads - 1ULL) / wipe_threads);
    k_wipe_rgb_and_count<<<wipe_blocks, wipe_threads, 0, ctx->stream>>>(
        ctx->d_rgb,
        ctx->d_mask_a,
        static_cast<uint32_t>(pixels),
        ctx->d_count
    );

    if (!cuda_ok(cudaGetLastError(), "cuda postproc kernels", err) ||
        !cuda_ok(cudaMemcpyAsync(rgb_inout, ctx->d_rgb, rgb_bytes, cudaMemcpyDeviceToHost, ctx->stream), "cudaMemcpyAsync(rgb D2H)", err) ||
        !cuda_ok(cudaMemcpyAsync(out_masked_pixels, ctx->d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "cudaMemcpyAsync(count D2H)", err)) {
        cudaMemsetAsync(ctx->d_rgb, 0, rgb_bytes, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    // Zero raw/wiped RGB buffer in GPU memory immediately after download.
    cudaMemsetAsync(ctx->d_rgb, 0, rgb_bytes, ctx->stream);
    if (!cuda_ok(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(anonymize)", err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    return 0;
}

void cuda_postproc_destroy(CudaPostproc* ctx) {
    delete ctx;
}

} // extern "C"
