use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cpp/trt_shim.cpp");
    println!("cargo:rerun-if-changed=cpp/cuda_postproc.cu");

    if env::var_os("CARGO_FEATURE_TENSORRT").is_none() {
        return;
    }

    let trt_inc = PathBuf::from(
        env::var("TENSORRT_INCLUDE_DIR")
            .expect("TENSORRT_INCLUDE_DIR must be set when building with --features tensorrt"),
    );
    let trt_lib = PathBuf::from(
        env::var("TENSORRT_LIB_DIR")
            .expect("TENSORRT_LIB_DIR must be set when building with --features tensorrt"),
    );
    let cuda_inc = PathBuf::from(
        env::var("CUDA_INCLUDE_DIR")
            .expect("CUDA_INCLUDE_DIR must be set when building with --features tensorrt"),
    );
    let cuda_lib = PathBuf::from(
        env::var("CUDA_LIB_DIR")
            .expect("CUDA_LIB_DIR must be set when building with --features tensorrt"),
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-O2")
        .include(&trt_inc)
        .include(&cuda_inc);

    if let Some(crt_inc) = env::var_os("CUDA_CRT_INCLUDE_DIR") {
        build.include(PathBuf::from(crt_inc));
    }

    build.file("cpp/trt_shim.cpp").compile("trt_shim");

    // Compile SM 8.7 CUDA postprocessing kernels via nvcc.
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let cuda_obj = out_dir.join("cuda_postproc.o");
    let cuda_archive = out_dir.join("libcuda_postproc.a");
    let nvcc_bin = env::var("CUDA_NVCC").unwrap_or_else(|_| "nvcc".to_string());

    let mut nvcc = Command::new(&nvcc_bin);
    nvcc.args(["-O3", "-std=c++17", "-gencode", "arch=compute_87,code=sm_87"])
        .args(["-Xcompiler", "-fPIC"])
        .arg("-I")
        .arg(&cuda_inc);

    if let Some(crt_inc) = env::var_os("CUDA_CRT_INCLUDE_DIR") {
        nvcc.arg("-I").arg(PathBuf::from(crt_inc));
    }
    if let Some(cccl_inc) = env::var_os("CUDA_CCCL_INCLUDE_DIR") {
        nvcc.arg("-I").arg(PathBuf::from(cccl_inc));
    }
    if let Some(host_cc) = env::var_os("CUDA_HOST_CC") {
        nvcc.arg("-ccbin").arg(host_cc);
    }

    let status = nvcc
        .args(["-c", "cpp/cuda_postproc.cu", "-o"])
        .arg(&cuda_obj)
        .status()
        .expect("Failed to execute nvcc for cpp/cuda_postproc.cu");
    assert!(status.success(), "nvcc failed compiling cpp/cuda_postproc.cu");

    let ar_bin = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(ar_bin)
        .arg("rcs")
        .arg(&cuda_archive)
        .arg(&cuda_obj)
        .status()
        .expect("Failed to archive libcuda_postproc.a");
    assert!(ar_status.success(), "ar failed archiving libcuda_postproc.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cuda_postproc");
    println!("cargo:rustc-link-search=native={}", trt_lib.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=nvinfer");
    println!("cargo:rustc-link-lib=nvonnxparser");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
