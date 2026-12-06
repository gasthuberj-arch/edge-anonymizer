#!/usr/bin/env bash
set -euo pipefail

ORIN_TAILSCALE_IP="100.105.136.38"
ORIN_SSH=""
RTSP_URL=""
MQTT_HOST=""
MQTT_PORT="1883"
MQTT_TOPIC="robotics/telemetry/kinematics"
RTSP_TUNNEL_PORT="8554"
HTTP_PORT="8080"
WEBRTC_PORT="8899"
HLS_PORT="8898"
WEBRTC_UDP_PORT="8199"
OPEN_BROWSER=true

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

Launch the live side-by-side edge-anonymizer demo dashboard (WebRTC video + 30 Hz MQTT telemetry).

Options:
  --host HOST             Target host for RTSP and MQTT (default: 100.105.136.38)
  --orin [USER@HOST]      Tunnel RTSP (:8554) and MQTT (:1883) over SSH (default: johannes@192.168.178.72)
  --rtsp-url URL          Override source RTSP URL (default: rtsp://<host>:8554/anonymized)
  --mqtt-host HOST        Override MQTT broker host (default: <host>)
  --mqtt-port PORT        MQTT broker port (default: 1883)
  --mqtt-topic TOPIC      MQTT telemetry topic (default: robotics/telemetry/kinematics)
  --port PORT             Local dashboard HTTP port (default: 8080)
  --webrtc-port PORT      Local MediaMTX WebRTC port (default: 8899)
  --hls-port PORT         Local MediaMTX HLS port (default: 8898)
  --webrtc-udp-port PORT  Local MediaMTX WebRTC UDP ICE port (default: 8199)
  --no-open               Do not automatically open Firefox
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      ORIN_TAILSCALE_IP="$2"
      shift 2
      ;;
    --orin)
      if [[ $# -gt 1 && "$2" != -* ]]; then
        ORIN_SSH="$2"
        shift 2
      else
        ORIN_SSH="johannes@192.168.178.72"
        shift
      fi
      ;;
    --rtsp-url)
      RTSP_URL="$2"
      shift 2
      ;;
    --mqtt-host)
      MQTT_HOST="$2"
      shift 2
      ;;
    --mqtt-port)
      MQTT_PORT="$2"
      shift 2
      ;;
    --mqtt-topic)
      MQTT_TOPIC="$2"
      shift 2
      ;;
    --port)
      HTTP_PORT="$2"
      shift 2
      ;;
    --webrtc-port)
      WEBRTC_PORT="$2"
      shift 2
      ;;
    --hls-port)
      HLS_PORT="$2"
      shift 2
      ;;
    --webrtc-udp-port)
      WEBRTC_UDP_PORT="$2"
      shift 2
      ;;
    --no-open)
      OPEN_BROWSER=false
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

resolve_bin() {
  local bin_name="$1"
  local nix_attr="$2"
  if command -v "$bin_name" >/dev/null 2>&1; then
    command -v "$bin_name"
  else
    local pkg_path
    pkg_path="$(nix build --no-link --print-out-paths "nixpkgs#${nix_attr}")"
    echo "${pkg_path}/bin/${bin_name}"
  fi
}

MEDIAMTX_BIN="$(resolve_bin mediamtx mediamtx)"
MOSQUITTO_SUB_BIN="$(resolve_bin mosquitto_sub mosquitto)"
PYTHON_BIN="$(resolve_bin python3 python3)"

TMP_DIR="$(mktemp -d -t edge-anon-dashboard.XXXXXX)"
SSH_PID=""
MTX_PID=""
SRV_PID=""

cleanup() {
  for pid in "$SRV_PID" "$MTX_PID" "$SSH_PID"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

if [[ -n "$ORIN_SSH" ]]; then
  echo "Opening SSH tunnel 127.0.0.1:${RTSP_TUNNEL_PORT},:${MQTT_PORT} -> ${ORIN_SSH}..."
  ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N \
    -L "127.0.0.1:${RTSP_TUNNEL_PORT}:127.0.0.1:8554" \
    -L "127.0.0.1:${MQTT_PORT}:127.0.0.1:${MQTT_PORT}" \
    "$ORIN_SSH" &
  SSH_PID=$!

  for _ in $(seq 50); do
    if ! kill -0 "$SSH_PID" 2>/dev/null; then
      echo "SSH tunnel exited unexpectedly." >&2
      exit 1
    fi
    if bash -c "exec 3<>/dev/tcp/127.0.0.1/${RTSP_TUNNEL_PORT}" 2>/dev/null; then
      break
    fi
    sleep 0.1
  done

  if [[ -z "$RTSP_URL" ]]; then
    RTSP_URL="rtsp://127.0.0.1:${RTSP_TUNNEL_PORT}/anonymized"
  fi
  if [[ -z "$MQTT_HOST" ]]; then
    MQTT_HOST="127.0.0.1"
  fi
else
  if [[ -z "$RTSP_URL" ]]; then
    RTSP_URL="rtsp://${ORIN_TAILSCALE_IP}:8554/anonymized"
  fi
  if [[ -z "$MQTT_HOST" ]]; then
    MQTT_HOST="${ORIN_TAILSCALE_IP}"
  fi
fi

check_port_free() {
  local port="$1"
  local label="$2"
  if bash -c "exec 3<>/dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
    echo "Error: port 127.0.0.1:${port} (${label}) is already in use." >&2
    exit 1
  fi
}

check_port_free "$HTTP_PORT" "dashboard HTTP"
check_port_free "$WEBRTC_PORT" "MediaMTX WebRTC"
check_port_free "$HLS_PORT" "MediaMTX HLS"

cat >"$TMP_DIR/mediamtx.yml" <<EOF
rtsp: no
rtmp: no
srt: no
hls: yes
hlsAddress: 127.0.0.1:${HLS_PORT}
hlsAllowOrigins: ['*']
webrtc: yes
webrtcAddress: 127.0.0.1:${WEBRTC_PORT}
webrtcLocalUDPAddress: :${WEBRTC_UDP_PORT}
webrtcAdditionalHosts: [127.0.0.1]
webrtcAllowOrigins: ['*']
paths:
  anonymized:
    source: ${RTSP_URL}
    sourceOnDemand: yes
    rtspTransport: tcp
EOF

"$MEDIAMTX_BIN" "$TMP_DIR/mediamtx.yml" >"$TMP_DIR/mediamtx.log" 2>&1 &
MTX_PID=$!

for _ in $(seq 80); do
  if ! kill -0 "$MTX_PID" 2>/dev/null; then
    echo "MediaMTX failed to start:" >&2
    cat "$TMP_DIR/mediamtx.log" >&2
    exit 1
  fi
  if bash -c "exec 3<>/dev/tcp/127.0.0.1/${WEBRTC_PORT}" 2>/dev/null; then
    break
  fi
  sleep 0.15
done

sleep 0.2
if ! kill -0 "$MTX_PID" 2>/dev/null; then
  echo "MediaMTX exited after startup:" >&2
  cat "$TMP_DIR/mediamtx.log" >&2
  exit 1
fi

"$PYTHON_BIN" "${SCRIPT_DIR}/dashboard_server.py" \
  --port "$HTTP_PORT" \
  --mqtt-host "$MQTT_HOST" \
  --mqtt-port "$MQTT_PORT" \
  --mqtt-topic "$MQTT_TOPIC" \
  --webrtc-port "$WEBRTC_PORT" \
  --hls-port "$HLS_PORT" \
  --html-file "${SCRIPT_DIR}/dashboard.html" \
  --mosquitto-sub "$MOSQUITTO_SUB_BIN" >"$TMP_DIR/dashboard.log" 2>&1 &
SRV_PID=$!

for _ in $(seq 60); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "Dashboard server failed to start:" >&2
    cat "$TMP_DIR/dashboard.log" >&2
    exit 1
  fi
  if bash -c "exec 3<>/dev/tcp/127.0.0.1/${HTTP_PORT}" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

DASHBOARD_URL="http://127.0.0.1:${HTTP_PORT}/"
echo "Live Demo Dashboard: ${DASHBOARD_URL}"
echo "MediaMTX WebRTC:     http://127.0.0.1:${WEBRTC_PORT}/anonymized"
echo "MediaMTX HLS:        http://127.0.0.1:${HLS_PORT}/anonymized"

if [[ "$OPEN_BROWSER" == "true" ]]; then
  if command -v firefox >/dev/null 2>&1; then
    nohup firefox "$DASHBOARD_URL" >/dev/null 2>&1 &
  elif command -v xdg-open >/dev/null 2>&1; then
    nohup xdg-open "$DASHBOARD_URL" >/dev/null 2>&1 &
  else
    echo "Open ${DASHBOARD_URL} manually in your browser."
  fi
fi

echo "Dashboard running (press Ctrl-C to stop)..."
wait "$SRV_PID"
