{
  fetchurl,
  runCommand,
}: let
  version = "v1";
  baseUrl = "https://github.com/gasthuberj-arch/nixos-config/releases/download/edge-anonymizer-models-${version}";
  seg = fetchurl {
    url = "${baseUrl}/yolov8n-seg.onnx";
    hash = "sha256-HsCyvmeb32dZnvVfpSJweKJoh7O+I8K56XSPeE2AiyU=";
  };
  pose = fetchurl {
    url = "${baseUrl}/yolov8n-pose.onnx";
    hash = "sha256-ZlNfyeXvPskpjuND7lCZC2ECDQQ1D0JHziv4J/FcUaA=";
  };
  hand = fetchurl {
    url = "https://huggingface.co/anira-project/mediapipe-gesture-recognizer/resolve/ecbd51a847d678cd06bbd20d149ef5295a7d5971/onnx/hand_landmarks_detector.onnx";
    hash = "sha256-tKxuitgkVWJkvS52FBiBkEvuq4C2PJ3lZEne263yNHE=";
  };
in
  runCommand "edge-anonymizer-models-${version}" {} ''
    mkdir -p "$out"
    ln -s ${seg} "$out/yolov8n-seg.onnx"
    ln -s ${pose} "$out/yolov8n-pose.onnx"
    ln -s ${hand} "$out/hand_landmarks_detector.onnx"
  ''
