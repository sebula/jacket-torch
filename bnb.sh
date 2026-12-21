#!/bin/bash
# Build bitsandbytes for Apple silicon Macs with an NVIDIA card: its CUDA library (libbitsandbytes_cuda<nn>.dylib,
# the one it loads when torch has CUDA), from its own source at its tag with the Jacket SDK's nvcc, put into
# bitsandbytes' own Mac wheel from PyPI (which has only the CPU library). Two changes to its CMakeLists.txt: the
# line that refuses CUDA on macOS, and separable compilation off (no -rdc in the SDK's nvcc yet). Needs no torch to build; one wheel for every Python.
#
#   JACKET_SDK=~/src/sdk ./bnb.sh 0.50.2
#
# Settings as build.sh's (JACKET_SDK, ARCHS as 80;86;89;90;100;120, CUDA_TAG, WORK, MAX_JOBS, PYTHON).
# Out: $WORK/dist/bitsandbytes-<version>+<tag>-py3-none-macosx_*_arm64.whl
set -euo pipefail

V=${1:?usage: bnb.sh <bitsandbytes version>}
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=${JACKET_SDK:?set JACKET_SDK to a checkout of github.com/sebula/jacket-sdk}
W=${WORK:-$HERE/work}
PY=${PYTHON:-python3}
TAG=${CUDA_TAG:-cu135}
ARCHS=${ARCHS:-80;86;89;90;100;120}   # all the SDK supports, as torch
mkdir -p "$W"

# 1. NVIDIA's toolkit: Linux arm64 wheels from PyPI, unpacked (as build.sh)
if [ ! -f "$W/toolkit/.done" ]; then
  rm -rf "$W/toolkit" "$W/toolkit-dl"; mkdir -p "$W/toolkit-dl"
  PLATFORMS="--platform manylinux2014_aarch64"; for g in $(seq 17 28); do PLATFORMS="$PLATFORMS --platform manylinux_2_${g}_aarch64"; done
  "$PY" -m pip download -q --no-deps --only-binary=:all: $PLATFORMS \
    --python-version 3.12 -r "$HERE/toolkit.txt" -d "$W/toolkit-dl"
  for f in "$W"/toolkit-dl/*.whl; do unzip -qo "$f" 'nvidia/*' -d "$W/toolkit"; done
  for d in "$W"/toolkit/nvidia/*/; do
    [ "$d" = "$W/toolkit/nvidia/cu13/" ] && continue
    cp -R "$d/include/." "$W/toolkit/nvidia/cu13/include/"; cp -R "$d/lib/." "$W/toolkit/nvidia/cu13/lib/"
  done
  sed -n 's/^nvidia-cuda-nvcc==\([0-9]*\.[0-9]*\.[0-9]*\).*/\1/p' "$HERE/toolkit.txt" > "$W/toolkit/nvidia/cu13/.jacket-cuda-version"
  touch "$W/toolkit/.done"
fi
export CUDA_PATH=$W/toolkit/nvidia/cu13

# 2. bitsandbytes' own Mac wheel from PyPI
mkdir -p "$W/pypi"
ls "$W"/pypi/bitsandbytes-"$V"-*.whl >/dev/null 2>&1 ||
  "$PY" -m pip download -q --no-deps --only-binary=:all: --platform macosx_14_0_arm64 "bitsandbytes==$V" -d "$W/pypi"
THEIRS=$(ls "$W"/pypi/bitsandbytes-"$V"-*.whl)

# 3. its source at its tag, with CUDA allowed on macOS
SRC=$W/bnb-$V
if [ ! -d "$SRC" ]; then
  git clone -q --depth 1 --branch "$V" https://github.com/bitsandbytes-foundation/bitsandbytes "$SRC"
  "$PY" -I - "$SRC/CMakeLists.txt" <<'PYEOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
a = re.compile(r'if\(\$\{COMPUTE_BACKEND\} STREQUAL "cuda"\)\n    if\(APPLE\)\n        message\(FATAL_ERROR "CUDA is not supported on macOS" \)\n    endif\(\)\n')
assert len(a.findall(s)) == 1, "CMakeLists.txt changed: look at how it refuses CUDA on macOS"
s = a.sub('if(${COMPUTE_BACKEND} STREQUAL "cuda")\n', s)
# device code linked across files (-rdc): the SDK's nvcc has none yet; each file's kernels are its own here
b = "CUDA_SEPARABLE_COMPILATION ON"
assert s.count(b) == 1, "CMakeLists.txt changed: look at CUDA_SEPARABLE_COMPILATION"
open(p, "w").write(s.replace(b, "CUDA_SEPARABLE_COMPILATION OFF"))
PYEOF
fi

# 4. its own CMake, GPU code and the link through the SDK's nvcc
B=$W/bnb-build-$V
rm -rf "$B" "$SRC"/bitsandbytes/libbitsandbytes_cuda*
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCOMPUTE_BACKEND=cuda \
  -DCMAKE_CUDA_COMPILER="$SDK/bin/nvcc" -DCMAKE_CUDA_RUNTIME_LIBRARY=None -DCMAKE_CXX_LINKER_LAUNCHER="$SDK/bin/jacket-cc" -DCOMPUTE_CAPABILITY="$ARCHS" \
  -DCMAKE_CUDA_FLAGS="-include $HERE/patches/host_minmax.h" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path
JACKET_CC_SDK_RPATH=0 cmake --build "$B" -j "${MAX_JOBS:-$(sysctl -n hw.ncpu)}"
LIB=$(ls "$SRC"/bitsandbytes/libbitsandbytes_cuda*.dylib)
echo "built $(basename "$LIB")"

# 5. the wheel: PyPI's, with the CUDA library added and the version named as PyTorch names its CUDA builds
"$PY" -m pip install -q wheel
rm -rf "$W/bnb-whl"; mkdir -p "$W/bnb-whl" "$W/dist"
"$PY" -m wheel unpack -d "$W/bnb-whl" "$THEIRS" >/dev/null
D=$W/bnb-whl/bitsandbytes-$V
cp -p "$LIB" "$D/bitsandbytes/"
sed -i '' "s/^Version: $V\$/Version: $V+$TAG/" "$D/bitsandbytes-$V.dist-info/METADATA"
grep -q "^Version: $V+$TAG\$" "$D/bitsandbytes-$V.dist-info/METADATA"
mv "$D/bitsandbytes-$V.dist-info" "$D/bitsandbytes-$V+$TAG.dist-info"
mv "$D" "$W/bnb-whl/bitsandbytes-$V+$TAG"
rm -f "$W"/dist/bitsandbytes-*.whl
"$PY" -m wheel pack -d "$W/dist" "$W/bnb-whl/bitsandbytes-$V+$TAG" >/dev/null
for f in "$W"/dist/bitsandbytes-*.whl; do sh "$HERE/clean_paths.sh" "$f" "$PY"; done
ls -la "$W/dist"
