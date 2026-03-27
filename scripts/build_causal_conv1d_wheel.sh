#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/orwel/dev_genius/venv/bin/python}"
PIP_BIN="${PIP_BIN:-${PYTHON_BIN%python}pip}"
PACKAGE_VERSION="${PACKAGE_VERSION:-1.6.1}"
WHEEL_DIR="${WHEEL_DIR:-/home/orwel/dev_genius/wheels}"
TARGET_DIR="${TARGET_DIR:-$ROOT_DIR/.fastdeps}"
BUILD_ROOT="${BUILD_ROOT:-$ROOT_DIR/.build/causal-conv1d}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
MAX_JOBS="${MAX_JOBS:-24}"
INSTALL_WHEEL="${INSTALL_WHEEL:-1}"

detect_archs() {
    "$PYTHON_BIN" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required to detect a causal-conv1d build target.")

major, minor = torch.cuda.get_device_capability(0)
print(f"{major}.{minor}")
PY
}

CAUSAL_CONV1D_ARCHS="${CAUSAL_CONV1D_ARCHS:-$(detect_archs)}"

mkdir -p "$WHEEL_DIR" "$TARGET_DIR" "$BUILD_ROOT"
rm -rf "$BUILD_ROOT/src" "$BUILD_ROOT/downloads"
mkdir -p "$BUILD_ROOT/src" "$BUILD_ROOT/downloads"

"$PIP_BIN" download --no-build-isolation --no-binary=:all: --no-deps "causal-conv1d==$PACKAGE_VERSION" -d "$BUILD_ROOT/downloads"

SDIST_PATH="$(find "$BUILD_ROOT/downloads" -maxdepth 1 -type f -name "causal_conv1d-$PACKAGE_VERSION.tar.gz" | head -n 1)"
if [[ -z "$SDIST_PATH" ]]; then
    echo "Could not find downloaded causal-conv1d sdist." >&2
    exit 1
fi

tar -xzf "$SDIST_PATH" -C "$BUILD_ROOT/src"
SOURCE_DIR="$(find "$BUILD_ROOT/src" -maxdepth 1 -mindepth 1 -type d \( -name "causal-conv1d*" -o -name "causal_conv1d*" \) | head -n 1)"
if [[ -z "$SOURCE_DIR" ]]; then
    echo "Could not unpack causal-conv1d source tree." >&2
    exit 1
fi

"$PYTHON_BIN" - "$SOURCE_DIR/setup.py" <<'PY'
from pathlib import Path
import sys

setup_path = Path(sys.argv[1])
text = setup_path.read_text()
old = """        if bare_metal_version <= Version(\"12.9\"):\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_62,code=sm_62\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_70,code=sm_70\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_72,code=sm_72\")\n        cc_flag.append(\"-gencode\")\n        cc_flag.append(\"arch=compute_75,code=sm_75\")\n        cc_flag.append(\"-gencode\")\n        cc_flag.append(\"arch=compute_80,code=sm_80\")\n        cc_flag.append(\"-gencode\")\n        cc_flag.append(\"arch=compute_87,code=sm_87\")\n        if bare_metal_version >= Version(\"11.8\"):\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_90,code=sm_90\")\n        if bare_metal_version >= Version(\"12.8\"):\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_100,code=sm_100\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_120,code=sm_120\")\n        if bare_metal_version >= Version(\"13.0\"):\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_103,code=sm_103\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_110,code=sm_110\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_121,code=sm_121\")\n"""
new = """        requested_cuda_archs = os.getenv(\"CAUSAL_CONV1D_ARCHS\")\n        if requested_cuda_archs:\n            for arch in requested_cuda_archs.split(\",\"):\n                arch = arch.strip().lower().replace(\"sm_\", \"\")\n                if not arch:\n                    continue\n                if \".\" in arch:\n                    major, minor = arch.split(\".\", 1)\n                    arch = f\"{major}{minor}\"\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(f\"arch=compute_{arch},code=sm_{arch}\")\n        else:\n            if bare_metal_version <= Version(\"12.9\"):\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_62,code=sm_62\")\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_70,code=sm_70\")\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_72,code=sm_72\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_75,code=sm_75\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_80,code=sm_80\")\n            cc_flag.append(\"-gencode\")\n            cc_flag.append(\"arch=compute_87,code=sm_87\")\n            if bare_metal_version >= Version(\"11.8\"):\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_90,code=sm_90\")\n            if bare_metal_version >= Version(\"12.8\"):\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_100,code=sm_100\")\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_120,code=sm_120\")\n            if bare_metal_version >= Version(\"13.0\"):\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_103,code=sm_103\")\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_110,code=sm_110\")\n                cc_flag.append(\"-gencode\")\n                cc_flag.append(\"arch=compute_121,code=sm_121\")\n"""
if old not in text:
    raise SystemExit("Expected architecture block was not found in causal-conv1d setup.py.")
setup_path.write_text(text.replace(old, new))
PY

(
    cd "$SOURCE_DIR"
    CUDA_HOME="$CUDA_HOME" \
    MAX_JOBS="$MAX_JOBS" \
    CAUSAL_CONV1D_ARCHS="$CAUSAL_CONV1D_ARCHS" \
    CAUSAL_CONV1D_FORCE_BUILD=TRUE \
    "$PIP_BIN" wheel . --no-build-isolation --no-deps -w "$WHEEL_DIR"
)

WHEEL_PATH="$(find "$WHEEL_DIR" -maxdepth 1 -type f -name "causal_conv1d-$PACKAGE_VERSION-*.whl" | sort | tail -n 1)"
if [[ -z "$WHEEL_PATH" ]]; then
    echo "Build completed but no wheel was found in $WHEEL_DIR." >&2
    exit 1
fi

if [[ "$INSTALL_WHEEL" == "1" ]]; then
    "$PIP_BIN" install --no-deps --target "$TARGET_DIR" "$WHEEL_PATH"
fi

echo "Built wheel: $WHEEL_PATH"
echo "Target overlay: $TARGET_DIR"
echo "CUDA archs: $CAUSAL_CONV1D_ARCHS"
