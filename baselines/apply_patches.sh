#!/usr/bin/env bash
set -euo pipefail

# Clone the four pinned upstream graph-generation baselines and apply
# the exact patches and GC_FULL dataset adapters used in the ELDA paper.
#
# Usage:
#   bash baselines/apply_patches.sh /path/to/baselines_workspace

TARGET_DIR="${1:-./baselines_workspace}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${TARGET_DIR}"

setup_repo() {
  local name="$1"
  local url="$2"
  local commit="$3"
  local dir_name="$4"
  local dest="${TARGET_DIR}/${dir_name}"

  if [ ! -d "${dest}/.git" ]; then
    git clone "${url}" "${dest}"
  fi
  git -C "${dest}" fetch --all --tags
  git -C "${dest}" checkout "${commit}"
  if [ -s "${SCRIPT_DIR}/patches/${name}.patch" ]; then
    git -C "${dest}" apply --check "${SCRIPT_DIR}/patches/${name}.patch"
    git -C "${dest}" apply "${SCRIPT_DIR}/patches/${name}.patch"
  fi
  if [ -d "${SCRIPT_DIR}/overlays/${name}" ]; then
    cp -a "${SCRIPT_DIR}/overlays/${name}/." "${dest}/"
  fi
  echo "[OK] Prepared ${name} at ${dest} (base commit ${commit})"
}

setup_repo "autograph_native" "https://github.com/BorgwardtLab/AutoGraph.git" "3dd81701f533781e390919f0858a57dd5e4089ab" "autograph_native"
setup_repo "g2pt" "https://github.com/tufts-ml/G2PT.git" "e8957613d82ca5fdb916f6d63f76110d9431f5e9" "g2pt"
setup_repo "digress" "https://github.com/cvignac/DiGress.git" "780242b8d3e7d78316bb5cf90c639fb0cd4c6079" "DiGress"
setup_repo "graphgpt" "https://github.com/alibaba/graph-gpt.git" "69e007169b7a177d32bb43f7a2af68567fc58539" "graphgpt"
