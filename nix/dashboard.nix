{
  lib,
  stdenvNoCC,
  makeWrapper,
  bash,
  coreutils,
  mediamtx,
  mosquitto,
  python3,
}:
stdenvNoCC.mkDerivation {
  pname = "edge-anonymizer-dashboard";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ../dashboard;
    fileset = ../dashboard;
  };

  nativeBuildInputs = [makeWrapper];

  dontBuild = true;

  installPhase = ''
    runHook preInstall

    libexec="$out/libexec/edge-anonymizer-dashboard"
    install -d -m 0755 "$libexec" "$out/bin"
    install -m 0755 preview-dashboard.sh "$libexec/preview-dashboard.sh"
    install -m 0755 dashboard_server.py "$libexec/dashboard_server.py"
    install -m 0644 dashboard.html "$libexec/dashboard.html"

    makeWrapper "$libexec/preview-dashboard.sh" "$out/bin/edge-anonymizer-dashboard" \
      --prefix PATH : "${lib.makeBinPath [bash coreutils mediamtx mosquitto python3]}"

    runHook postInstall
  '';

  meta = {
    description = "Live side-by-side WebRTC + MQTT telemetry dashboard for edge-anonymizer";
    mainProgram = "edge-anonymizer-dashboard";
    platforms = lib.platforms.linux;
  };
}
