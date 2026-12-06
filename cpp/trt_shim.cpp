#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr size_t kInputElems = 1ULL * 3ULL * 640ULL * 640ULL;
constexpr size_t kInputBytes = kInputElems * sizeof(float);
constexpr size_t kSegBoxesElems = 1ULL * 116ULL * 8400ULL;
constexpr size_t kSegProtosElems = 1ULL * 32ULL * 160ULL * 160ULL;
constexpr size_t kPoseBoxesElems = 1ULL * 56ULL * 8400ULL;

void write_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
}

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING && msg != nullptr) {
            std::fprintf(stderr, "[tensorrt] %s\n", msg);
        }
    }
};

size_t dims_volume(const nvinfer1::Dims& dims) {
    if (dims.nbDims <= 0) {
        return 0;
    }
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        vol *= static_cast<size_t>(dims.d[i]);
    }
    return vol;
}

bool read_file_bytes(const fs::path& path, std::vector<char>& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "Failed to open cached TensorRT engine: " + path.string();
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        err = "Empty TensorRT engine cache file: " + path.string();
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(out.data(), sz)) {
        err = "Failed to read cached TensorRT engine: " + path.string();
        return false;
    }
    return true;
}

bool load_or_build_engine(
    TrtLogger& logger,
    nvinfer1::IRuntime& runtime,
    const fs::path& onnx_path,
    const fs::path& engine_path,
    bool use_fp16,
    std::unique_ptr<nvinfer1::ICudaEngine>& out_engine,
    std::string& err
) {
    std::vector<char> plan_bytes;
    if (fs::exists(engine_path)) {
        const auto load_start = std::chrono::steady_clock::now();
        if (!read_file_bytes(engine_path, plan_bytes, err)) {
            return false;
        }
        out_engine.reset(runtime.deserializeCudaEngine(plan_bytes.data(), plan_bytes.size()));
        if (out_engine) {
            const double load_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count();
            std::fprintf(
                stderr,
                "[tensorrt] Loaded cached engine %s (%.1f MiB) in %.2fs\n",
                engine_path.c_str(),
                static_cast<double>(plan_bytes.size()) / (1024.0 * 1024.0),
                load_s
            );
            std::fflush(stderr);
            return true;
        }
        std::fprintf(stderr, "[tensorrt] Cached engine %s invalid, rebuilding...\n", engine_path.c_str());
        std::fflush(stderr);
        plan_bytes.clear();
    }

    if (!fs::exists(onnx_path)) {
        err = "ONNX model not found: " + onnx_path.string();
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) {
        err = "nvinfer1::createInferBuilder returned null";
        return false;
    }

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) {
        err = "createNetworkV2 returned null";
        return false;
    }

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) {
        err = "nvonnxparser::createParser returned null";
        return false;
    }

    if (!parser->parseFromFile(
            onnx_path.c_str(),
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)
        )) {
        std::ostringstream oss;
        oss << "Failed to parse ONNX model " << onnx_path.string();
        if (parser->getNbErrors() > 0) {
            oss << ": " << parser->getError(0)->desc();
        }
        err = oss.str();
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) {
        err = "createBuilderConfig returned null";
        return false;
    }
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    config->setBuilderOptimizationLevel(2);
    config->setAvgTimingIterations(2);
    if (use_fp16 && builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    std::fprintf(
        stderr,
        "[tensorrt] Building %s engine from %s -> %s (opt=2, timing=2)...\n",
        use_fp16 ? "FP16" : "FP32",
        onnx_path.c_str(),
        engine_path.c_str()
    );
    std::fflush(stderr);

    const auto build_start = std::chrono::steady_clock::now();
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config)
    );
    if (!serialized || serialized->size() == 0) {
        err = "buildSerializedNetwork failed for " + onnx_path.string();
        return false;
    }
    const double build_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - build_start).count();
    std::fprintf(
        stderr,
        "[tensorrt] Built %s (%.1f MiB) in %.2fs\n",
        engine_path.c_str(),
        static_cast<double>(serialized->size()) / (1024.0 * 1024.0),
        build_s
    );
    std::fflush(stderr);

    std::error_code ec;
    fs::create_directories(engine_path.parent_path(), ec);
    if (ec) {
        err = "Failed to create TRT cache directory " + engine_path.parent_path().string() + ": " + ec.message();
        return false;
    }

    const fs::path tmp_path = engine_path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "Failed to open temporary engine cache file: " + tmp_path.string();
            return false;
        }
        ofs.write(static_cast<const char*>(serialized->data()), static_cast<std::streamsize>(serialized->size()));
        ofs.flush();
        if (!ofs) {
            err = "Failed to write temporary engine cache file: " + tmp_path.string();
            return false;
        }
    }
    fs::rename(tmp_path, engine_path, ec);
    if (ec) {
        err = "Failed to finalize cached engine " + engine_path.string() + ": " + ec.message();
        return false;
    }

    out_engine.reset(runtime.deserializeCudaEngine(serialized->data(), serialized->size()));
    if (!out_engine) {
        err = "deserializeCudaEngine failed after building " + onnx_path.string();
        return false;
    }
    return true;
}

bool cuda_ok(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}

} // namespace

struct TrtRunner {
    // Destruction order is reverse of declaration: contexts -> engines -> runtime.
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> seg_engine;
    std::unique_ptr<nvinfer1::ICudaEngine> pose_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> seg_ctx;
    std::unique_ptr<nvinfer1::IExecutionContext> pose_ctx;

    cudaStream_t stream = nullptr;
    float* d_input = nullptr;
    float* d_seg_boxes = nullptr;
    float* d_seg_protos = nullptr;
    float* d_pose_boxes = nullptr;

    ~TrtRunner() {
        if (d_input != nullptr) {
            cudaMemset(d_input, 0, kInputBytes);
            cudaFree(d_input);
            d_input = nullptr;
        }
        if (d_seg_boxes != nullptr) {
            cudaFree(d_seg_boxes);
            d_seg_boxes = nullptr;
        }
        if (d_seg_protos != nullptr) {
            cudaFree(d_seg_protos);
            d_seg_protos = nullptr;
        }
        if (d_pose_boxes != nullptr) {
            cudaFree(d_pose_boxes);
            d_pose_boxes = nullptr;
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

extern "C" {

TrtRunner* trt_runner_create(
    const char* seg_onnx,
    const char* pose_onnx,
    const char* cache_dir,
    int use_fp16,
    char* err_buf,
    size_t err_buf_len
) {
    if (!seg_onnx || !pose_onnx || !cache_dir) {
        write_err(err_buf, err_buf_len, "Null path argument passed to trt_runner_create");
        return nullptr;
    }

    auto runner = std::make_unique<TrtRunner>();
    runner->runtime.reset(nvinfer1::createInferRuntime(runner->logger));
    if (!runner->runtime) {
        write_err(err_buf, err_buf_len, "nvinfer1::createInferRuntime returned null");
        return nullptr;
    }

    const bool fp16 = (use_fp16 != 0);
    const std::string prec = fp16 ? "fp16" : "fp32";
    const fs::path cache_root(cache_dir);
    const fs::path seg_engine_path = cache_root / ("yolov8n-seg-" + prec + ".engine");
    const fs::path pose_engine_path = cache_root / ("yolov8n-pose-" + prec + ".engine");

    std::string err;
    if (!load_or_build_engine(
            runner->logger,
            *runner->runtime,
            fs::path(seg_onnx),
            seg_engine_path,
            fp16,
            runner->seg_engine,
            err
        )) {
        write_err(err_buf, err_buf_len, err);
        return nullptr;
    }

    if (!load_or_build_engine(
            runner->logger,
            *runner->runtime,
            fs::path(pose_onnx),
            pose_engine_path,
            fp16,
            runner->pose_engine,
            err
        )) {
        write_err(err_buf, err_buf_len, err);
        return nullptr;
    }

    runner->seg_ctx.reset(runner->seg_engine->createExecutionContext());
    runner->pose_ctx.reset(runner->pose_engine->createExecutionContext());
    if (!runner->seg_ctx || !runner->pose_ctx) {
        write_err(err_buf, err_buf_len, "Failed to create TensorRT execution contexts");
        return nullptr;
    }

    if (!cuda_ok(cudaStreamCreate(&runner->stream), "cudaStreamCreate", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&runner->d_input), kInputBytes), "cudaMalloc(d_input)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&runner->d_seg_boxes), kSegBoxesElems * sizeof(float)), "cudaMalloc(d_seg_boxes)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&runner->d_seg_protos), kSegProtosElems * sizeof(float)), "cudaMalloc(d_seg_protos)", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&runner->d_pose_boxes), kPoseBoxesElems * sizeof(float)), "cudaMalloc(d_pose_boxes)", err)) {
        write_err(err_buf, err_buf_len, err);
        return nullptr;
    }

    // Bind yolov8n-seg IO tensors by shape.
    bool seg_in_ok = false, seg_boxes_ok = false, seg_protos_ok = false;
    const int32_t seg_nb = runner->seg_engine->getNbIOTensors();
    for (int32_t i = 0; i < seg_nb; ++i) {
        const char* name = runner->seg_engine->getIOTensorName(i);
        const auto mode = runner->seg_engine->getTensorIOMode(name);
        const size_t vol = dims_volume(runner->seg_engine->getTensorShape(name));
        if (mode == nvinfer1::TensorIOMode::kINPUT && vol == kInputElems) {
            seg_in_ok = runner->seg_ctx->setTensorAddress(name, runner->d_input);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && vol == kSegBoxesElems) {
            seg_boxes_ok = runner->seg_ctx->setTensorAddress(name, runner->d_seg_boxes);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && vol == kSegProtosElems) {
            seg_protos_ok = runner->seg_ctx->setTensorAddress(name, runner->d_seg_protos);
        }
    }
    if (!seg_in_ok || !seg_boxes_ok || !seg_protos_ok) {
        write_err(err_buf, err_buf_len, "Unexpected IO tensor shapes in yolov8n-seg engine");
        return nullptr;
    }

    // Bind yolov8n-pose IO tensors by shape.
    bool pose_in_ok = false, pose_boxes_ok = false;
    const int32_t pose_nb = runner->pose_engine->getNbIOTensors();
    for (int32_t i = 0; i < pose_nb; ++i) {
        const char* name = runner->pose_engine->getIOTensorName(i);
        const auto mode = runner->pose_engine->getTensorIOMode(name);
        const size_t vol = dims_volume(runner->pose_engine->getTensorShape(name));
        if (mode == nvinfer1::TensorIOMode::kINPUT && vol == kInputElems) {
            pose_in_ok = runner->pose_ctx->setTensorAddress(name, runner->d_input);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && vol == kPoseBoxesElems) {
            pose_boxes_ok = runner->pose_ctx->setTensorAddress(name, runner->d_pose_boxes);
        }
    }
    if (!pose_in_ok || !pose_boxes_ok) {
        write_err(err_buf, err_buf_len, "Unexpected IO tensor shapes in yolov8n-pose engine");
        return nullptr;
    }

    return runner.release();
}

int trt_runner_infer(
    TrtRunner* runner,
    const float* input_nchw,
    float* seg_boxes_out,
    float* seg_protos_out,
    float* pose_boxes_out,
    char* err_buf,
    size_t err_buf_len
) {
    if (!runner || !input_nchw || !seg_boxes_out || !seg_protos_out || !pose_boxes_out) {
        write_err(err_buf, err_buf_len, "Null argument passed to trt_runner_infer");
        return -1;
    }

    std::string err;
    if (!cuda_ok(
            cudaMemcpyAsync(
                runner->d_input,
                input_nchw,
                kInputBytes,
                cudaMemcpyHostToDevice,
                runner->stream
            ),
            "cudaMemcpyAsync(H2D)",
            err
        )) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    if (!runner->seg_ctx->enqueueV3(runner->stream)) {
        write_err(err_buf, err_buf_len, "TensorRT seg enqueueV3 failed");
        cudaMemsetAsync(runner->d_input, 0, kInputBytes, runner->stream);
        cudaStreamSynchronize(runner->stream);
        return -1;
    }

    if (!runner->pose_ctx->enqueueV3(runner->stream)) {
        write_err(err_buf, err_buf_len, "TensorRT pose enqueueV3 failed");
        cudaMemsetAsync(runner->d_input, 0, kInputBytes, runner->stream);
        cudaStreamSynchronize(runner->stream);
        return -1;
    }

    // Zero the GPU / unified nvmap input buffer immediately after inference consumes it.
    if (!cuda_ok(
            cudaMemsetAsync(runner->d_input, 0, kInputBytes, runner->stream),
            "cudaMemsetAsync(d_input=0)",
            err
        )) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    if (!cuda_ok(
            cudaMemcpyAsync(
                seg_boxes_out,
                runner->d_seg_boxes,
                kSegBoxesElems * sizeof(float),
                cudaMemcpyDeviceToHost,
                runner->stream
            ),
            "cudaMemcpyAsync(seg_boxes)",
            err
        ) ||
        !cuda_ok(
            cudaMemcpyAsync(
                seg_protos_out,
                runner->d_seg_protos,
                kSegProtosElems * sizeof(float),
                cudaMemcpyDeviceToHost,
                runner->stream
            ),
            "cudaMemcpyAsync(seg_protos)",
            err
        ) ||
        !cuda_ok(
            cudaMemcpyAsync(
                pose_boxes_out,
                runner->d_pose_boxes,
                kPoseBoxesElems * sizeof(float),
                cudaMemcpyDeviceToHost,
                runner->stream
            ),
            "cudaMemcpyAsync(pose_boxes)",
            err
        ) ||
        !cuda_ok(cudaStreamSynchronize(runner->stream), "cudaStreamSynchronize", err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }

    return 0;
}

void trt_runner_destroy(TrtRunner* runner) {
    delete runner;
}

} // extern "C"
