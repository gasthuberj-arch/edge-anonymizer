{
  config,
  lib,
  pkgs,
  ...
}: let
  cfg = config.services.edge-anonymizer;

  execArgs =
    [
      (lib.getExe cfg.package)
      "--source"
      cfg.source
      "--device"
      cfg.device
      "--width"
      (toString cfg.width)
      "--height"
      (toString cfg.height)
      "--fps"
      (toString cfg.fps)
      "--backend"
      cfg.backend
      "--postproc"
      cfg.postproc
      "--models-dir"
      "${cfg.modelsDir}"
      "--trt-cache-dir"
      "${cfg.ramdiskPath}/trt-cache"
      "--decoder"
      cfg.decoder
      "--encoder"
      cfg.encoder
      "--mask-dilation-px"
      (toString cfg.maskDilationPx)
      "--mask-mode"
      cfg.maskMode
      "--max-inference-ms"
      (toString cfg.maxInferenceMs)
      "--conf-threshold"
      (toString cfg.confThreshold)
      "--iou-threshold"
      (toString cfg.iouThreshold)
      "--rtsp-bind"
      cfg.rtspBind
      "--rtsp-port"
      (toString cfg.rtspPort)
      "--rtsp-path"
      cfg.rtspPath
    ]
    ++ lib.optional (!cfg.enableHands) "--no-hands"
    ++ (
      if cfg.mqttEnable
      then [
        "--mqtt-host"
        "127.0.0.1"
        "--mqtt-port"
        (toString cfg.mqttPort)
        "--mqtt-topic"
        cfg.mqttTopic
      ]
      else [
        "--no-mqtt"
      ]
    )
    ++ cfg.extraArgs;

  hardeningConfig = lib.optionalAttrs cfg.hardening.enable {
    ProtectSystem = lib.mkDefault "strict";
    ProtectHome = lib.mkDefault true;
    NoNewPrivileges = lib.mkDefault true;
    PrivateDevices = lib.mkDefault (!cfg.hardening.allowGpu);
    ProtectKernelTunables = lib.mkDefault true;
    ProtectKernelModules = lib.mkDefault true;
    ProtectKernelLogs = lib.mkDefault true;
    ProtectControlGroups = lib.mkDefault true;
    ProtectClock = lib.mkDefault true;
    ProtectHostname = lib.mkDefault true;
    RestrictSUIDSGID = lib.mkDefault true;
    RestrictRealtime = lib.mkDefault true;
    RestrictNamespaces = lib.mkDefault true;
    LockPersonality = lib.mkDefault true;
    MemoryDenyWriteExecute = lib.mkDefault (!cfg.hardening.allowJit);
    SystemCallArchitectures = lib.mkDefault "native";
  };

  baseServiceConfig = {
    User = "edge-anonymizer";
    Group = "edge-anonymizer";
    SupplementaryGroups = ["video" "render"];
    Restart = "on-failure";
    RestartSec = "3s";
    LimitCORE = 0;
    ReadOnlyPaths = ["${cfg.modelsDir}"];
    ReadWritePaths = [cfg.ramdiskPath];
    # Host /tmp lives on ext4 NVMe; "disconnected" isolates into volatile tmpfs.
    PrivateTmp = "disconnected";
    DevicePolicy = "closed";
    DeviceAllow = [
      "char-17000000.gpu rw"
      "char-host1x-fence rw"
      "char-nvhost rw"
      "char-nvidia-frontend rw"
      "char-nvidia-caps rw"
      "char-drm rw"
      "char-video4linux rw"
      "/dev/nvmap rw"
      "/dev/v4l2-nvenc rw"
      "/dev/v4l2-nvdec rw"
    ];
    RestrictAddressFamilies = ["AF_INET" "AF_INET6" "AF_UNIX" "AF_NETLINK"];
    CapabilityBoundingSet = "";
    AmbientCapabilities = "";
    UMask = "0027";
    ExecStartPre = "+${pkgs.coreutils}/bin/install -d -m 0750 -o edge-anonymizer -g edge-anonymizer ${cfg.ramdiskPath}/trt-cache ${cfg.ramdiskPath}/cuda-cache ${cfg.ramdiskPath}/cache ${cfg.ramdiskPath}/tmp";
    ExecStart = lib.escapeShellArgs execArgs;
  };
in {
  options.services.edge-anonymizer = {
    enable = lib.mkEnableOption "zero-persistence edge video anonymizer and kinematic telemetry service";

    package = lib.mkOption {
      type = lib.types.package;
      description = "The edge-anonymizer package to run (TensorRT on Orin NX, ort-cpu on x86_64).";
    };

    modelsDir = lib.mkOption {
      type = lib.types.path;
      default = pkgs.callPackage ./models.nix {};
      defaultText = lib.literalExpression "pkgs.callPackage ./models.nix {}";
      description = "Directory containing yolov8n-seg.onnx and yolov8n-pose.onnx.";
    };

    ramdiskPath = lib.mkOption {
      type = lib.types.str;
      default = "/mnt/ramdisk";
      description = "Volatile tmpfs mount path for TensorRT/CUDA caches and temporary runtime files.";
    };

    ramdiskSizeMb = lib.mkOption {
      type = lib.types.ints.positive;
      default = 2048;
      description = "Size of the volatile tmpfs ramdisk in MiB.";
    };

    source = lib.mkOption {
      type = lib.types.enum ["usb" "synthetic"];
      default = "usb";
      description = "Video capture source.";
    };

    device = lib.mkOption {
      type = lib.types.str;
      default = "/dev/video0";
      description = "V4L2 video capture device path when source is \"usb\".";
    };

    width = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1920;
      description = "Capture and output frame width in pixels.";
    };

    height = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1080;
      description = "Capture and output frame height in pixels.";
    };

    fps = lib.mkOption {
      type = lib.types.ints.positive;
      default = 30;
      description = "Target capture and RTSP framerate.";
    };

    backend = lib.mkOption {
      type = lib.types.enum ["tensorrt" "cpu" "mock"];
      default = "tensorrt";
      description = "Inference backend.";
    };

    postproc = lib.mkOption {
      type = lib.types.enum ["auto" "cpu-simd" "cuda" "cpu-scalar"];
      default = "cpu-simd";
      description = "Preprocessing, mask synthesis/dilation, and wipe backend (cpu-simd keeps GPU free for models).";
    };

    decoder = lib.mkOption {
      type = lib.types.enum ["auto" "nvdec" "cpu"];
      default = "auto";
      description = "MJPEG capture decoder backend for USB cameras.";
    };

    encoder = lib.mkOption {
      type = lib.types.enum ["auto" "nvenc" "x264"];
      default = "auto";
      description = "RTSP H.264 encoder backend.";
    };

    maskDilationPx = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 8;
      description = "Morphological mask dilation radius in pixels around detected human silhouettes.";
    };

    maskMode = lib.mkOption {
      type = lib.types.enum ["all" "body" "face"];
      default = "all";
      description = "Initial anonymization mask mode (`all`, `body` for face+body with arms/hands free, or `face` only).";
    };

    enableHands = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable optional 21-point hand landmark detection when hand_landmarks_detector.onnx is present.";
    };

    maxInferenceMs = lib.mkOption {
      type = lib.types.ints.positive;
      default = 33;
      description = "Strict fail-closed per-frame inference budget in milliseconds.";
    };

    confThreshold = lib.mkOption {
      type = lib.types.float;
      default = 0.35;
      description = "Detection confidence threshold.";
    };

    iouThreshold = lib.mkOption {
      type = lib.types.float;
      default = 0.45;
      description = "Greedy NMS IoU threshold.";
    };

    rtspBind = lib.mkOption {
      type = lib.types.str;
      default = "0.0.0.0";
      description = "RTSP server bind address (protect with host firewall, e.g. expose on lo/tailscale0 only).";
    };

    rtspPort = lib.mkOption {
      type = lib.types.port;
      default = 8554;
      description = "RTSP server TCP port.";
    };

    rtspPath = lib.mkOption {
      type = lib.types.str;
      default = "/anonymized";
      description = "RTSP mount path.";
    };

    mqttEnable = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable local volatile Mosquitto broker and MQTT telemetry publishing.";
    };

    mqttPort = lib.mkOption {
      type = lib.types.port;
      default = 1883;
      description = "Mosquitto MQTT broker port.";
    };

    mqttTopic = lib.mkOption {
      type = lib.types.str;
      default = "robotics/telemetry/kinematics";
      description = "MQTT topic for normalized keypoint and hand telemetry payloads.";
    };

    allowLiveControl = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Allow anonymous MQTT writes on `<mqttTopic>/control` for live mask mode switching (enable only on trusted demo/lab LANs).";
    };

    volatileJournal = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Set systemd-journald storage to volatile in RAM for whole-disk zero-write audit runs.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [];
      description = "Additional CLI arguments appended to the edge-anonymizer invocation.";
    };

    hardening = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Enable systemd confinement for edge-anonymizer.";
      };

      allowJit = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Allow writable/executable memory mappings (CUDA/TensorRT JIT) for edge-anonymizer.";
      };

      allowGpu = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Allow GPU hardware acceleration device access for edge-anonymizer.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = lib.hasPrefix "/" cfg.ramdiskPath && cfg.ramdiskPath != "/";
        message = "services.edge-anonymizer.ramdiskPath must be a non-root absolute path.";
      }
      {
        assertion = config.swapDevices == [];
        message = "Zero-persistence edge-anonymizer requires swapDevices to remain empty.";
      }
    ];

    # Zero disk persistence: disable swap and core dumps at kernel & systemd level.
    swapDevices = lib.mkForce [];
    boot.kernel.sysctl = {
      "kernel.core_pattern" = "|/bin/false";
      "fs.suid_dumpable" = 0;
      "vm.swappiness" = 0;
    };

    services.journald.storage = lib.mkIf cfg.volatileJournal "volatile";

    fileSystems.${cfg.ramdiskPath} = {
      device = "tmpfs";
      fsType = "tmpfs";
      options = [
        "noatime"
        "nosuid"
        "nodev"
        "noexec"
        "mode=0755"
        "size=${toString cfg.ramdiskSizeMb}M"
      ];
    };

    users.users.edge-anonymizer = {
      isSystemUser = true;
      group = "edge-anonymizer";
      extraGroups = ["video" "render"];
      home = "/var/empty";
      createHome = false;
    };
    users.groups.edge-anonymizer = {};

    services.mosquitto = lib.mkIf cfg.mqttEnable {
      enable = true;
      persistence = false;
      listeners = [
        {
          address = "0.0.0.0";
          port = cfg.mqttPort;
          omitPasswordAuth = true;
          acl =
            [
              "topic readwrite ${cfg.mqttTopic}"
            ]
            ++ lib.optional cfg.allowLiveControl "topic readwrite ${cfg.mqttTopic}/control";
          settings.allow_anonymous = true;
        }
      ];
    };

    systemd = {
      coredump.enable = false;

      tmpfiles.rules = [
        "z ${cfg.ramdiskPath} 0755 edge-anonymizer edge-anonymizer -"
        "d ${cfg.ramdiskPath}/trt-cache 0750 edge-anonymizer edge-anonymizer -"
        "d ${cfg.ramdiskPath}/cuda-cache 0750 edge-anonymizer edge-anonymizer -"
        "d ${cfg.ramdiskPath}/cache 0750 edge-anonymizer edge-anonymizer -"
        "d ${cfg.ramdiskPath}/tmp 0750 edge-anonymizer edge-anonymizer -"
      ];

      services.edge-anonymizer = {
        description = "Zero-Persistence Edge Video Anonymizer and Kinematic Telemetry Pipeline";
        wantedBy = ["multi-user.target"];
        after = ["network.target"] ++ lib.optional cfg.mqttEnable "mosquitto.service";
        wants = lib.optional cfg.mqttEnable "mosquitto.service";
        path = [pkgs.kmod pkgs.gnugrep];
        unitConfig.RequiresMountsFor = [cfg.ramdiskPath];

        environment = {
          RUST_LOG = "info";
          HOME = "${cfg.ramdiskPath}/cache";
          XDG_CACHE_HOME = "${cfg.ramdiskPath}/cache";
          TMPDIR = "${cfg.ramdiskPath}/tmp";
          CUDA_CACHE_PATH = "${cfg.ramdiskPath}/cuda-cache";
          GST_REGISTRY = "${cfg.ramdiskPath}/cache/gst-registry.bin";
        };

        serviceConfig = hardeningConfig // baseServiceConfig;
      };
    };
  };
}
