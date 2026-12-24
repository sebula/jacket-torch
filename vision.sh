#!/bin/bash
# Build torchvision for Apple silicon Macs with an NVIDIA card: its own operations (NMS, RoI align, ...) for CUDA
# next to the Mac's (MPS, CPU), against our torch of the same line, with the Jacket SDK's nvcc. torchvision's own
# source at its tag; one change to its setup.py, one to nms_kernel.cu (below). Its image library is built here too,
# for JPEGs on the card (nvJPEG), on the JPEG, PNG and WebP libraries that torchvision's own Mac wheel on PyPI
# bundles, taken as they are.
#
#   JACKET_SDK=~/src/sdk ./vision.sh 0.29.2 2.14.1 [exact]
#
# The second argument is our torch release to build against (v<torch>-py<python> of sebula/jacket-torch); "exact"
# when that torchvision works with that torch only (before 0.29; from 0.29 it uses torch's stable ABI and works
# with later ones too). Settings as build.sh's (JACKET_SDK, ARCHS, CUDA_TAG, WORK, MAX_JOBS, PYTHON).
# Out: $WORK/dist/torchvision-<version>+<tag>-*.whl
set -euo pipefail

VV=${1:?usage: vision.sh <torchvision version> <torch version> [exact]}
TV=${2:?usage: vision.sh <torchvision version> <torch version> [exact]}
PIN=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=${JACKET_SDK:?set JACKET_SDK to a checkout of github.com/sebula/jacket-sdk}
W=${WORK:-$HERE/work}
PY=${PYTHON:-python3}
TAG=${CUDA_TAG:-cu135}
REPO=${TORCH_REPO:-sebula/jacket-torch}
mkdir -p "$W"
PYV=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')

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
# nvJPEG, which torchvision alone uses (toolkit.txt is torch's: a change there builds every torch again)
if [ ! -f "$CUDA_PATH/include/nvjpeg.h" ]; then
  mkdir -p "$W/nvjpeg-dl"
  "$PY" -m pip download -q --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 3.12 nvidia-nvjpeg==13.3.3.94 -d "$W/nvjpeg-dl"
  unzip -qo "$W"/nvjpeg-dl/nvidia_nvjpeg-*.whl 'nvidia/*' -d "$W/toolkit"
  [ -f "$CUDA_PATH/include/nvjpeg.h" ] || { echo "nvJPEG is not where the toolkit is"; exit 1; }
fi

# 2. torchvision's own Mac wheel from PyPI: its image library as built, and the macOS version it is built for
mkdir -p "$W/pypi"
ls "$W"/pypi/torchvision-"$VV"-*.whl >/dev/null 2>&1 ||
  "$PY" -m pip download -q --no-deps --only-binary=:all: "torchvision==$VV" -d "$W/pypi"
THEIRS=$(ls "$W"/pypi/torchvision-"$VV"-*.whl)
export MACOSX_DEPLOYMENT_TARGET=$(basename "$THEIRS" | sed -n 's/.*macosx_\([0-9]*\)_\([0-9]*\)_arm64.*/\1.\2/p')
: "${MACOSX_DEPLOYMENT_TARGET:?no macOS version in $THEIRS}"

# 3. our torch, from its release, in an environment of its own; the forwarder beside its libraries, so it loads
VENV=$W/vision-venv-$PYV
if [ ! -d "$VENV" ]; then
  "$PY" -m venv "$VENV"
  mkdir -p "$W/torch-whl"
  gh release download "v$TV-py$PYV" -R "$REPO" -p 'torch-*.whl' -D "$W/torch-whl"   # needs GH_TOKEN: the repo is private
  "$VENV/bin/pip" install -q "$W"/torch-whl/torch-*.whl setuptools wheel packaging numpy ninja
fi
TL=$("$VENV/bin/python" -I -c "import os, importlib.util as u; print(os.path.join(os.path.dirname(u.find_spec('torch').origin), 'lib'))")
if [ ! -f "$SDK/lib/libjacket-forward.dylib" ]; then   # the SDK builds it at its first link
  echo "int jacket_vision_none;" > "$W/none.c"; cc -c "$W/none.c" -o "$W/none.o"
  bash "$SDK/forward/link.sh" "$W/none-fwd.o" '^cu' libcuda.so.1 "$W/none.o" >/dev/null 2>&1 || true
fi
ln -sfn "$SDK/lib/libjacket-forward.dylib" "$TL/libjacket-forward.dylib"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"

# 4. torchvision's source at its tag. Its setup.py leaves the Mac's GPU operations (ops/mps) out when it builds the
#    CUDA ones; here both go in, as each registers for its own device.
SRC=$W/vision-$VV
if [ ! -d "$SRC" ]; then
  git clone -q --depth 1 --branch "v$VV" https://github.com/pytorch/vision "$SRC"
  "$PY" -I - "$SRC/setup.py" <<'PYEOF'
import sys
p = sys.argv[1]; s = open(p).read()
a = "        sources += cuda_sources\n"
assert s.count(a) == 1 and "mps_sources" in s, "setup.py changed: look at how it picks ops/mps and ops/cuda"
open(p, "w").write(s.replace(a, a + "        sources += mps_sources  # Jacket: the Mac's GPU too\n"))
# before 0.29: a plain min() in the Mac side's code of nms_kernel.cu, which nvcc has and clang doesn't (0.27.1,
# vision.yml run 37); torchvision wrote std::min there itself in 0.29
import pathlib
n = pathlib.Path(p).parent / "torchvision/csrc/ops/cuda/nms_kernel.cu"; s = n.read_text()
a = "\n      min(col_blocks, threadsPerBlock),\n"
if a in s:
    assert s.count(a) == 1
    n.write_text("#include <algorithm>\n" + s.replace(a, a.replace("min(", "std::min(")))
PYEOF
fi

# 5. build: GPU code through the SDK's nvcc, the rest and the link through its launcher (stubs for NVIDIA's
#    libraries, as in the torch build)
echo "__global__ void k(){}" > "$W/view.cu"
VIEW=$("$SDK/bin/nvcc" -v -c "$W/view.cu" -o /dev/null 2>&1 | sed -n 's/^#\$ TOP=//p' || true)
[ -n "$VIEW" ] || { echo "the SDK's nvcc found no toolkit"; exit 1; }
# the system's clang shims (xcrun -f gives the toolchain's own, which doesn't add the macOS SDK: no <cassert>)
CLANG=/usr/bin/clang; CLANGXX=/usr/bin/clang++
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
export CUDA_HOME=$VIEW
# one word each: torch's extension builder quotes CC/CXX whole ("jacket-cc clang++: No such file")
mkdir -p "$W/cc"
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$SDK/bin/jacket-cc" "$CLANG" > "$W/cc/cc"
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$SDK/bin/jacket-cc" "$CLANGXX" > "$W/cc/c++"
chmod +x "$W/cc/cc" "$W/cc/c++"
export CC="$W/cc/cc" CXX="$W/cc/c++"
export LDSHARED="$W/cc/c++ -bundle -undefined dynamic_lookup"
export LDCXXSHARED=$LDSHARED
export TORCH_CUDA_ARCH_LIST=${ARCHS:-8.6;8.9;12.0}
export FORCE_CUDA=1 FORCE_MPS=1 TORCHVISION_USE_PNG=1 TORCHVISION_USE_JPEG=1 TORCHVISION_USE_WEBP=1 \
  TORCHVISION_USE_NVJPEG=1 TORCHVISION_USE_FFMPEG=0 TORCHVISION_USE_VIDEO_CODEC=0
export BUILD_VERSION=$VV+$TAG
[ "$PIN" = exact ] && export PYTORCH_VERSION=$TV
export MAX_JOBS=${MAX_JOBS:-$(sysctl -n hw.ncpu)}
# GPU code without assert: macOS's assert calls __assert_rtn, a function of the Mac only, which GPU code can't call
# ("reference to __host__ function '__assert_rtn' in __host__ __device__ function"); torchvision reads NVCC_FLAGS
export NVCC_FLAGS="${NVCC_FLAGS:+$NVCC_FLAGS }-DNDEBUG"
export JACKET_CC_SDK_RPATH=0   # what ships looks only where Jacket installs the forwarder
# the image libraries: linked with the ones in torchvision's own wheel (they ship); headers of the same interfaces
# from Homebrew (jpeg-turbo with libjpeg 8's, libpng 1.6, WebP), used for compiling only
rm -rf "$W/theirs" "$W/img"; mkdir -p "$W/theirs" "$W/img/include" "$W/img/lib" "$W/img/bin"
"$VENV/bin/python" -m wheel unpack -d "$W/theirs" "$THEIRS" >/dev/null
T=$(ls -d "$W"/theirs/torchvision-*/torchvision)
for l in jpeg png webp; do
  f=$(find "$T/.dylibs" -name "lib$l.[0-9]*.dylib" -o -name "lib${l}16.*dylib" | head -1)
  [ -n "$f" ] || { echo "no lib$l in $THEIRS"; exit 1; }
  ln -s "$f" "$W/img/lib/lib$l.dylib"
done
for p in jpeg-turbo libpng webp; do
  d=$(brew --prefix "$p")/include; [ -d "$d" ] || { echo "no headers of $p: brew install $p"; exit 1; }
  for h in "$d"/*; do ln -sf "$h" "$W/img/include/"; done
done
printf '#!/bin/sh\ncase "$1" in --version) echo 1.6.0 ;; --I_opts) echo "-I%s" ;; --libdir) echo "%s" ;; esac\n' "$W/img/include" "$W/img/lib" > "$W/img/bin/libpng-config"
chmod +x "$W/img/bin/libpng-config"
export PATH=$W/img/bin:$PATH BUILD_PREFIX=$W/img
rm -rf "$W/vision-out"; mkdir -p "$W/vision-out"
(cd "$SRC" && rm -rf build && "$VENV/bin/pip" wheel --no-build-isolation --no-deps -v . -w "$W/vision-out")

# 6. what the image library was linked with goes in beside it (clean_paths.sh makes the links relative)
rm -rf "$W/ours"; mkdir -p "$W/ours" "$W/dist"
"$VENV/bin/python" -m wheel unpack -d "$W/ours" "$W"/vision-out/torchvision-*.whl >/dev/null
O=$(ls -d "$W"/ours/torchvision-*/torchvision)
rm -rf "$O/.dylibs"; cp -Rp "$T/.dylibs" "$O/.dylibs"
ls "$O"/*.so
for l in libjpeg libpng libwebp; do
  otool -L "$O"/image*.so | grep -q "$l" || { echo "the image library was built without $l"; exit 1; }
done
nm "$O"/image*.so | grep -q nvjpegCreateEx || { echo "the image library was built without nvJPEG"; exit 1; }
rm -f "$W"/dist/torchvision-*.whl
"$VENV/bin/python" -m wheel pack -d "$W/dist" "$(dirname "$O")" >/dev/null
for f in "$W"/dist/torchvision-*.whl; do sh "$HERE/clean_paths.sh" "$f" "$VENV/bin/python"; done
ls -la "$W/dist"
