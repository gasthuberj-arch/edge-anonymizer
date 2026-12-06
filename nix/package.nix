{
  lib,
  rustPlatform,
  pkg-config,
  makeWrapper,
  glib,
  gst_all_1,
  kmod,
  gnugrep,
  clippy,
  onnxruntime ? null,
  cudaPackages ? null,
  nvidiaJetpack ? null,
  backend ? "ort-cpu",
  doClippy ? (backend == "ort-cpu"),
}:
assert lib.assertOneOf "backend" backend ["ort-cpu" "tensorrt"];
assert (backend == "ort-cpu") -> (onnxruntime != null);
assert (backend == "tensorrt") -> (cudaPackages != null && nvidiaJetpack != null); let
  gstPackages =
    (with gst_all_1; [
      gstreamer
      gst-plugins-base
      gst-plugins-good
      gst-plugins-bad
      gst-plugins-ugly
      gst-rtsp-server
    ])
    ++ lib.optionals (backend == "tensorrt") [
      nvidiaJetpack.l4t-gstreamer
    ];

  gstPluginPath = lib.concatMapStringsSep ":" (p: "${lib.getLib p}/lib/gstreamer-1.0") gstPackages;

  trtRuntimeLibs = lib.optionals (backend == "tensorrt") [
    nvidiaJetpack.l4t-cuda
    nvidiaJetpack.l4t-core
    nvidiaJetpack.l4t-multimedia
    nvidiaJetpack.l4t-nvsci
    nvidiaJetpack.l4t-dla-compiler
    (lib.getLib cudaPackages.tensorrt)
    (lib.getLib cudaPackages.cuda_cudart)
  ];
  trtLibPath = lib.makeLibraryPath trtRuntimeLibs;
in
  rustPlatform.buildRustPackage (
    {
      pname = "edge-anonymizer";
      version = "0.1.0";

      src = lib.fileset.toSource {
        root = ../.;
        fileset = lib.fileset.unions [
          ../Cargo.toml
          ../Cargo.lock
          ../build.rs
          ../cpp
          ../src
        ];
      };

      cargoLock = {
        lockFile = ../Cargo.lock;
      };

      buildNoDefaultFeatures = true;
      buildFeatures = [backend];

      nativeCheckInputs = lib.optionals doClippy [clippy];

      postCheck = lib.optionalString doClippy ''
        cargo clippy --offline --no-default-features --features "${backend}" --all-targets -- -D warnings
      '';

      nativeBuildInputs =
        [
          pkg-config
          makeWrapper
        ]
        ++ lib.optionals (backend == "tensorrt") [
          cudaPackages.cuda_nvcc
          cudaPackages.backendStdenv.cc
        ];

      buildInputs =
        [glib]
        ++ gstPackages
        ++ lib.optionals (backend == "ort-cpu") [onnxruntime]
        ++ lib.optionals (backend == "tensorrt") [
          cudaPackages.cuda_cccl
        ]
        ++ trtRuntimeLibs;

      postInstall = ''
        wrapProgram "$out/bin/edge-anonymizer" \
          --prefix GST_PLUGIN_SYSTEM_PATH_1_0 : "${gstPluginPath}" \
          ${lib.optionalString (backend == "ort-cpu") ''--set-default ORT_DYLIB_PATH "${onnxruntime}/lib/libonnxruntime.so"''} \
          ${lib.optionalString (backend == "tensorrt") ''--prefix LD_LIBRARY_PATH : "${trtLibPath}" --prefix PATH : "${lib.makeBinPath [kmod gnugrep]}"''}
      '';

      meta = {
        description = "Zero-persistence real-time video anonymizer and kinematic telemetry pipeline";
        mainProgram = "edge-anonymizer";
        platforms = lib.platforms.linux;
      };
    }
    // lib.optionalAttrs (backend == "tensorrt") {
      TENSORRT_INCLUDE_DIR = "${lib.getInclude cudaPackages.tensorrt}/include";
      TENSORRT_LIB_DIR = "${lib.getLib cudaPackages.tensorrt}/lib";
      CUDA_INCLUDE_DIR = "${lib.getInclude cudaPackages.cuda_cudart}/include";
      CUDA_CRT_INCLUDE_DIR = "${lib.getInclude cudaPackages.cuda_nvcc}/include";
      CUDA_CCCL_INCLUDE_DIR = "${lib.getInclude cudaPackages.cuda_cccl}/include";
      CUDA_LIB_DIR = "${lib.getLib cudaPackages.cuda_cudart}/lib";
      CUDA_NVCC = "${cudaPackages.cuda_nvcc}/bin/nvcc";
      CUDA_HOST_CC = "${cudaPackages.backendStdenv.cc}/bin/g++";
    }
  )
