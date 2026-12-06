#!/usr/bin/env bash
set -euo pipefail

ATTR=""
ORIN_HOST="johannes@192.168.178.72"
STAGE_DIR="/tmp/edge-anonymizer-stage"
OUT_LINK=""

usage() {
  cat <<EOF
Usage: $0 [ATTR] [OPTIONS]

Evaluate an aarch64-linux package locally first, then stage and build it natively on orin-nx.

Arguments:
  ATTR                 Flake package attribute under packages.aarch64-linux (default: edge-anonymizer)

Options:
  --host USER@HOST     SSH target (default: johannes@192.168.178.72)
  --stage-dir DIR      Remote staging directory (default: /tmp/edge-anonymizer-stage)
  --out-link PATH      Remote symlink path (default: /dev/shm/<attr>-result)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      ORIN_HOST="$2"
      shift 2
      ;;
    --stage-dir)
      STAGE_DIR="$2"
      shift 2
      ;;
    --out-link)
      OUT_LINK="$2"
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$ATTR" ]]; then
        echo "Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      ATTR="$1"
      shift
      ;;
  esac
done

ATTR="${ATTR:-edge-anonymizer}"
OUT_LINK="${OUT_LINK:-/dev/shm/${ATTR}-result}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/3] Evaluating .#packages.aarch64-linux.${ATTR}.drvPath locally..."
DRV_PATH="$(nix eval --raw ".#packages.aarch64-linux.${ATTR}.drvPath")"
echo "      -> ${DRV_PATH}"

echo "[2/3] Syncing repository stage to ${ORIN_HOST}:${STAGE_DIR}..."
rsync -az --delete \
  --exclude '.git/' \
  --exclude 'target/' \
  --exclude 'models/' \
  --exclude 'result*' \
  --exclude '.pre-commit-config.yaml' \
  ./ "${ORIN_HOST}:${STAGE_DIR}/"

echo "[3/3] Building natively on ${ORIN_HOST} -> ${OUT_LINK}..."
ssh -o BatchMode=yes "${ORIN_HOST}" \
  "nix build --accept-flake-config 'path:${STAGE_DIR}#${ATTR}' --out-link '${OUT_LINK}'"

if [[ "${ATTR}" == "edge-anonymizer" ]]; then
  echo "[4/4] Verifying ${ATTR} --check-env in clean environment on ${ORIN_HOST}..."
  ssh -o BatchMode=yes "${ORIN_HOST}" \
    "env -i '${OUT_LINK}/bin/edge-anonymizer' --check-env"
fi
