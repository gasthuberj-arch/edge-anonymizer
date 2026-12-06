{
  description = "Zero-persistence real-time video anonymizer and kinematic telemetry pipeline";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-26.05";

    jetpack-nixos = {
      url = "github:anduril/jetpack-nixos";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    self,
    nixpkgs,
    jetpack-nixos,
    git-hooks,
  }: let
    system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.${system};

    # Scoped aarch64 package set with NVIDIA JetPack L4T + TensorRT + CUDA (global cudaSupport stays false).
    pkgs-aarch64-trt = import nixpkgs {
      system = "aarch64-linux";
      config = {
        allowUnfree = true;
        cudaSupport = false;
        cudaCapabilities = ["8.7"];
        permittedInsecurePackages = [
          "cuda12.6-tensorrt-10.7.0.23"
        ];
      };
      overlays = [
        jetpack-nixos.overlays.default
      ];
    };

    edge-anonymizer-x86 = pkgs.callPackage ./nix/package.nix {};
  in {
    formatter = {
      ${system} = pkgs.alejandra;
      aarch64-linux = nixpkgs.legacyPackages.aarch64-linux.alejandra;
    };

    packages.${system} = {
      default = edge-anonymizer-x86;
      edge-anonymizer = edge-anonymizer-x86;
      models = pkgs.callPackage ./nix/models.nix {};
      dashboard = pkgs.callPackage ./nix/dashboard.nix {};
    };

    packages.aarch64-linux = {
      default = self.packages.aarch64-linux.edge-anonymizer;
      edge-anonymizer = pkgs-aarch64-trt.callPackage ./nix/package.nix {
        backend = "tensorrt";
        cudaPackages = pkgs-aarch64-trt.nvidia-jetpack6.cudaPackages;
        nvidiaJetpack = pkgs-aarch64-trt.nvidia-jetpack6;
      };
      models = pkgs-aarch64-trt.callPackage ./nix/models.nix {};
      dashboard = nixpkgs.legacyPackages.aarch64-linux.callPackage ./nix/dashboard.nix {};
    };

    nixosModules = {
      default = self.nixosModules.edge-anonymizer;
      edge-anonymizer = {
        config,
        lib,
        pkgs,
        ...
      }: {
        imports = [./nix/module.nix];
        config = lib.mkIf config.services.edge-anonymizer.enable {
          services.edge-anonymizer = {
            package = lib.mkDefault self.packages.${pkgs.stdenv.hostPlatform.system}.edge-anonymizer;
            modelsDir = lib.mkDefault self.packages.${pkgs.stdenv.hostPlatform.system}.models;
          };
        };
      };
    };

    checks.${system} = {
      pre-commit-check = git-hooks.lib.${system}.run {
        src = ./.;
        hooks = {
          alejandra.enable = true;
          deadnix.enable = true;
          statix.enable = true;
          shellcheck = {
            enable = true;
            args = ["--severity=warning"];
          };
          gitleaks = {
            enable = true;
          };
          ruff = {
            enable = true;
            name = "ruff";
            description = "Lint Python scripts with ruff";
            files = "\\.py$";
            entry = "${pkgs.ruff}/bin/ruff check";
          };
          no-device-allow-globs = {
            enable = true;
            name = "no-device-allow-globs";
            description = "Disallow /dev/* globs in systemd DeviceAllow entries";
            files = "\\.nix$";
            entry = "${pkgs.writeShellScript "no-device-allow-globs" ''
              set -euo pipefail
              exec ${pkgs.gawk}/bin/awk '
                /DeviceAllow[[:space:]]*=/ { in_da = 1 }
                in_da && /\/dev\/[^"[:space:]]*\*/ {
                  print FILENAME ":" FNR ": invalid glob in DeviceAllow= (use char-* classes or exact paths): " $0 > "/dev/stderr"
                  bad = 1
                }
                in_da && /;/ { in_da = 0 }
                END { exit bad }
              ' "$@"
            ''}";
          };
        };
      };
      edge-anonymizer = self.packages.${system}.edge-anonymizer;
    };

    devShells.${system}.default = pkgs.mkShell {
      inputsFrom = [edge-anonymizer-x86];
      packages = with pkgs; [
        cargo
        rustc
        rustfmt
        clippy
        gst_all_1.gstreamer.dev
        onnxruntime
        mediamtx
        mosquitto
        ffmpeg-headless
        python3
        ruff
        alejandra
        statix
        deadnix
        shellcheck
      ];

      shellHook = ''
        export ORT_DYLIB_PATH="${pkgs.onnxruntime}/lib/libonnxruntime.so"
        ${self.checks.${system}.pre-commit-check.shellHook}
      '';
    };
  };
}
