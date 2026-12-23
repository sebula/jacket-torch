#!/bin/bash
# Build Triton for Apple silicon Macs with an NVIDIA card: its own source at its tag, changed by triton/mac.py. Its
# kernels run through Jacket; NVIDIA's driver compiles them there (Triton hands it PTX). The part Triton compiles on
# the user's machine at first use on Linux (driver.c) is built here and put into the wheel, against the Jacket SDK's
# stubs. Nothing of NVIDIA's is in the wheel (triton/pack.py checks).
#
#   JACKET_SDK=~/src/sdk ./triton.sh 3.9.0
#
# Settings: JACKET_SDK, WORK, MAX_JOBS, PYTHON, CUDA_TAG. Out: $WORK/out/triton-<version>+<tag>-cp3xx-*.whl
set -euo pipefail
V=${1:?usage: triton.sh <triton version>}
HERE=$(cd "$(dirname "$0")" && pwd); SDK=${JACKET_SDK:?set JACKET_SDK to a checkout of github.com/sebula/jacket-sdk}
W=${WORK:-$HERE/work}; PY=${PYTHON:-python3}; TAG=${CUDA_TAG:-cu135}; mkdir -p "$W"
export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0} _PYTHON_HOST_PLATFORM=macosx-14.0-arm64 ARCHFLAGS="-arch arm64"

# 1. NVIDIA's headers for the helper: from its Linux arm64 wheels on PyPI, used by the compiler only
if [ ! -f "$W/toolkit/.done" ]; then
  rm -rf "$W/toolkit" "$W/toolkit-dl"; mkdir -p "$W/toolkit-dl"
  PLATFORMS="--platform manylinux2014_aarch64"; for g in $(seq 17 28); do PLATFORMS="$PLATFORMS --platform manylinux_2_${g}_aarch64"; done
  grep '^nvidia-cuda-runtime==' "$HERE/toolkit.txt" > "$W/headers.txt"
  "$PY" -m pip download -q --no-deps --only-binary=:all: $PLATFORMS --python-version 3.12 -r "$W/headers.txt" -d "$W/toolkit-dl"
  for f in "$W"/toolkit-dl/*.whl; do unzip -qo "$f" 'nvidia/*' -d "$W/toolkit"; done
  touch "$W/toolkit/.done"
fi
INC=$(dirname "$(find "$W/toolkit" -name cuda.h | head -1)")

# 2. Triton's source, with the Mac's changes
SRC=$W/triton-$V
if [ ! -f "$SRC/.jacket" ]; then
  rm -rf "$SRC"; git clone -q --depth 1 --branch "v$V" https://github.com/triton-lang/triton "$SRC"
  "$PY" "$HERE/triton/mac.py" "$SRC"
  mv "$SRC/.git" "$SRC/.git-tag"   # the version without a commit in it, as the tag's own
  touch "$SRC/.jacket"
fi

# 3. the wheel: Triton's own build (it downloads its LLVM for Apple silicon)
[ -x "$W/venv/bin/python" ] || "$PY" -m venv "$W/venv"
"$W/venv/bin/python" -m pip install -q "setuptools<81" wheel "cmake>=3.20,<4.0" "ninja>=1.11.1" nanobind==2.10.2 packaging
export PATH="$W/venv/bin:$PATH" TRITON_HOME="$W/home" TRITON_BUILD_PROTON=OFF TRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF
export TRITON_WHEEL_VERSION_SUFFIX="+$TAG" CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS:-$(sysctl -n hw.ncpu)}; export MAX_JOBS=$CMAKE_BUILD_PARALLEL_LEVEL
rm -rf "$W/dist"; (cd "$SRC" && python -m pip wheel --no-build-isolation --no-deps -v . -w "$W/dist") > "$W/build.log" 2>&1 ||
  { grep -E "error:|Error" "$W/build.log" | head -20; exit 1; }

# 4. the driver helper: Triton's driver.c against the SDK's stubs
H=$W/helper; rm -rf "$H"; mkdir -p "$H"
X=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"); I=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
cc -O3 -fPIC -fno-caret-diagnostics -I"$INC" -I"$I" -c "$SRC/third_party/nvidia/backend/driver.c" -o "$H/driver.o" 2> "$H/log" || { grep "error:" "$H/log" | head; exit 1; }
env -u MACOSX_DEPLOYMENT_TARGET FWDLIB="$W/fwd" bash "$SDK/forward/link.sh" "$H/driver-f.o" '^_*cu[A-Z]' libcuda.so.1 "$H/driver.o"
cc -bundle -undefined dynamic_lookup "$H/driver.o" "$H/driver-f.o" -o "$H/cuda_utils$X" -L"$W/fwd" -ljacket-forward \
  -Wl,-rpath,@loader_path -Wl,-rpath,"/Library/Application Support/Jacket/runtime"
codesign -s - -f "$H/cuda_utils$X" 2>/dev/null
rm -rf "$W/out"; python "$HERE/triton/pack.py" "$W"/dist/triton-*.whl "$H/cuda_utils$X" "$W/out"
