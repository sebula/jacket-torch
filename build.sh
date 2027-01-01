#!/bin/bash
# Build torch for Apple silicon Macs with an NVIDIA card, with the Jacket SDK's nvcc (github.com/sebula/jacket-sdk).
#
#   JACKET_SDK=~/src/sdk ./build.sh 2.15.0
#
# Settings (environment):
#   JACKET_SDK     checkout of the SDK (required)
#   PYTHON         Python to build for (default python3; one wheel per Python version)
#   CUDA_TAG       local version tag, as PyTorch names its CUDA builds (default cu135: CUDA 13.5)
#   ARCHS          GPU generations (default: 8.6;8.9;12.0, the RTX and RTX PRO cards; e.g. "12.0" for RTX 50 only)
#   WORK           work folder (default ./work)
#   MAX_JOBS       parallel compile jobs (default: number of cores)
#   JACKET_LXRUN, JACKET_ROOT
#                  with Jacket installed, machine code is made for each generation at build time; without it
#                  the wheel carries PTX only and the card's driver compiles it on first use
#   JACKET_CHECK   1: a quick check instead of the build: the patches, CMake's configure and the files in
#                  check.txt only (the ones that have broken before); no wheel
#   JACKET_PTX_ONLY
#                  1: only the CUDA files (with JACKET_PTX_EXPORT: their GPU code, for build.yml's PTX jobs), none of
#                  the plain C++ (about a quarter of the build, which only the last job needs); no wheel
set -euo pipefail

V=${1:?usage: build.sh <pytorch version, e.g. 2.15.0>}
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=${JACKET_SDK:?set JACKET_SDK to a checkout of github.com/sebula/jacket-sdk}
W=${WORK:-$HERE/work}
PY=${PYTHON:-python3}
TAG=${CUDA_TAG:-cu135}
# patches/<version>: the set for that version and later ones up to the next set; versions older than every set take
# the oldest (2.14.1's applies to 2.12.1 and 2.13.0, 2.15.0's is for 2.15, 2.16.0's for 2.16 and later)
PATCHES=$HERE/patches/$( (ls "$HERE/patches"; echo "$V") | sort -V | awk -v v="$V" '$0 == v { print p; exit } { p = $0 }')
[ "$PATCHES" != "$HERE/patches/" ] && [ -d "$PATCHES" ] || PATCHES=$HERE/patches/$(ls "$HERE/patches" | sort -V | head -1)
[ -d "$HERE/patches/$V" ] && PATCHES=$HERE/patches/$V
echo "patches: $PATCHES"
mkdir -p "$W"

# 1. NVIDIA's toolkit: Linux arm64 wheels from PyPI, unpacked (each holds nvidia/cu13/{include,lib})
if [ ! -f "$W/toolkit/.done" ]; then
  rm -rf "$W/toolkit" "$W/toolkit-dl"; mkdir -p "$W/toolkit-dl"
  # every glibc NVIDIA tags its arm64 wheels with (2_17 to 2_28): pip takes a platform only as written
  PLATFORMS="--platform manylinux2014_aarch64"; for g in $(seq 17 28); do PLATFORMS="$PLATFORMS --platform manylinux_2_${g}_aarch64"; done
  "$PY" -m pip download -q --no-deps --only-binary=:all: $PLATFORMS \
    --python-version 3.12 -r "$HERE/toolkit.txt" -d "$W/toolkit-dl"
  for f in "$W"/toolkit-dl/*.whl; do unzip -qo "$f" 'nvidia/*' -d "$W/toolkit"; done
  for d in "$W"/toolkit/nvidia/*/; do   # cuDNN and cuSPARSELt come in folders of their own: one toolkit
    [ "$d" = "$W/toolkit/nvidia/cu13/" ] && continue
    cp -R "$d/include/." "$W/toolkit/nvidia/cu13/include/"; cp -R "$d/lib/." "$W/toolkit/nvidia/cu13/lib/"
  done
  # the SDK's nvcc reads the toolkit's version from here: nvidia-cuda-nvcc's version in toolkit.txt (13.5.79)
  sed -n 's/^nvidia-cuda-nvcc==\([0-9]*\.[0-9]*\.[0-9]*\).*/\1/p' "$HERE/toolkit.txt" > "$W/toolkit/nvidia/cu13/.jacket-cuda-version"
  touch "$W/toolkit/.done"
fi
export CUDA_PATH=$W/toolkit/nvidia/cu13

# 2. build environment: PyTorch's own build requirements
SRC=$W/pytorch-$V
if [ ! -d "$SRC" ]; then
  # three tries: a runner's network fails now and then (2.16.0's last job, 11 minutes in: a submodule's server)
  for try in 1 2 3; do
    rm -rf "$SRC"
    git clone -q --depth 1 --branch "v$V" --recurse-submodules --shallow-submodules \
      https://github.com/pytorch/pytorch "$SRC" && break
    [ $try = 3 ] && exit 1; echo "clone failed, again in a minute"; sleep 60
  done
  git -C "$SRC" apply "$PATCHES/pytorch.patch"
  [ -f "$PATCHES/cutlass.patch" ] && git -C "$SRC/third_party/cutlass" apply "$PATCHES/cutlass.patch"
  "$PY" -I "$HERE/patches/both_gpus.py" "$SRC"   # CUDA and MPS in one build (every version)
  "$PY" -I "$HERE/patches/both_autograd.py" "$SRC" # the same: gradients on MPS, and which GPU programs pick
  "$PY" -I "$HERE/patches/template_kw.py" "$SRC" # lines clang rejects and nvcc does not
  "$PY" -I "$HERE/patches/shared_align.py" "$SRC" # shared memory used for bigger types than it is declared for
  "$PY" -I "$HERE/patches/nvml_absent.py" "$SRC" # no NVML on a Mac
  "$PY" -I "$HERE/patches/distributed.py" "$SRC" # torch.distributed with CUDA: PyTorch has it on Linux only
  "$PY" -I "$HERE/patches/tensorpipe_cuda.py" "$SRC" # its RPC finds the driver
fi
VENV=$W/venv-$("$PY" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')
[ -d "$VENV" ] || { "$PY" -m venv "$VENV"; "$VENV/bin/pip" install -q -r "$SRC/requirements-build.txt"; }

# 3. the SDK's view of the toolkit (Mac-findable libraries for PyTorch's CMake)
echo "__global__ void k(){}" > "$W/view.cu"
VIEW=$("$SDK/bin/nvcc" -v -c "$W/view.cu" -o /dev/null 2>&1 | sed -n 's/^#\$ TOP=//p' || true)
[ -n "$VIEW" ] || { echo "the SDK's nvcc found no toolkit:"; "$SDK/bin/nvcc" -c "$W/view.cu" -o /dev/null 2>&1 | grep -E "jacket-cc|nvcc" | head -5; exit 1; }

# 4. build: everything through the SDK's nvcc; features not supported yet are off
export CUDACXX=$VIEW/bin/nvcc CMAKE_CUDA_COMPILER=$VIEW/bin/nvcc CUDA_HOME=$VIEW
export CMAKE_ARGS="-DCUDA_TOOLKIT_ROOT_DIR=$VIEW \
  -DCMAKE_C_COMPILER_LAUNCHER=$SDK/bin/jacket-cc -DCMAKE_CXX_COMPILER_LAUNCHER=$SDK/bin/jacket-cc \
  -DCMAKE_C_LINKER_LAUNCHER=$SDK/bin/jacket-cc -DCMAKE_CXX_LINKER_LAUNCHER=$SDK/bin/jacket-cc \
  -DCUDNN_INCLUDE_PATH=$VIEW/include -DCUDNN_LIBRARY_PATH=$VIEW/lib/libcudnn.dylib \
  -DCUSPARSELT_INCLUDE_PATH=$VIEW/include -DCUSPARSELT_LIBRARY_PATH=$VIEW/lib/libcusparseLt.dylib"
# PyTorch before 2.14 (setup.py's own CMake call) does not read CMAKE_ARGS: the same through what it does read,
# the environment (CMAKE_* variables are forwarded; FindCUDA, FindCUDNN and FindCUSPARSELT read these themselves)
export CUDA_TOOLKIT_ROOT=$VIEW CUDA_BIN_PATH=$VIEW CUDNN_ROOT=$VIEW CUDNN_INCLUDE_DIR=$VIEW/include \
  CUDNN_LIBRARY=$VIEW/lib/libcudnn.dylib CUSPARSELT_ROOT_DIR=$VIEW CUSPARSELT_INCLUDE_DIR=$VIEW/include \
  CMAKE_C_COMPILER_LAUNCHER=$SDK/bin/jacket-cc CMAKE_CXX_COMPILER_LAUNCHER=$SDK/bin/jacket-cc \
  CMAKE_C_LINKER_LAUNCHER=$SDK/bin/jacket-cc CMAKE_CXX_LINKER_LAUNCHER=$SDK/bin/jacket-cc
# the desktop and workstation cards: 8.6 RTX 30 and RTX A6000, 8.9 RTX 40 and RTX 6000 Ada, 12.0 RTX 50 and RTX PRO 6000
# Blackwell. The SDK can do 8.0, 9.0 and 10.0 too (A100, H100, B200): data-center cards, later (half the build time)
export TORCH_CUDA_ARCH_LIST=${ARCHS:-8.6;8.9;12.0}
# as PyTorch's own CUDA 13 wheels, less what needs several cards or Linux servers (NCCL, NVSHMEM, cuFile) and
# cuDSS (not in PyTorch's CUDA 13 wheels either). torch.distributed as in PyTorch's own Mac wheels (gloo, and
# TensorPipe for its RPC), here with the card too: programs import it without asking (transformers with torchao
# failed). MPS stays on, so the Apple GPU works next to the card.
# MSLK off (USE_FBGEMM_GENAI=0, here before, is read by no version built here): 57 files of 4-bit and MX matrix
# products that PyTorch runs on generation 10.x only, NVIDIA's data-center cards. PyTorch turns it on by itself when
# 10.0 is in the list; clang rejects its code (54 files, after 3 hours: 2.16.0, run 50994636632).
export USE_CUDA=1 USE_FLASH_ATTENTION=1 USE_MEM_EFF_ATTENTION=1 USE_CUDNN=1 USE_CUSPARSELT=1 USE_KINETO=1 \
  USE_CUDSS=0 USE_NCCL=0 USE_DISTRIBUTED=1 USE_GLOO=1 USE_TENSORPIPE=1 USE_MPI=0 USE_CUFILE=0 \
  USE_MSLK=0 USE_MPS=1 USE_XPU=0 USE_ROCM=0 BUILD_TEST=0
export MAX_JOBS=${MAX_JOBS:-$(sysctl -n hw.ncpu)}
export JACKET_CC_SDK_RPATH=0   # what ships looks only where Jacket installs the forwarder
export PYTORCH_BUILD_VERSION=$V+$TAG PYTORCH_BUILD_NUMBER=1
cd "$SRC"
if [ -n "${JACKET_CHECK:-}${JACKET_PTX_ONLY:-}" ]; then
  # PyTorch's own build until CMake has configured it and ninja starts (build/.ninja_log), then only the check
  # files, with what they need generated first (ninja's order). setup.py (to 2.13) and scikit-build-core (2.14 on)
  # both build in build/.
  rm -rf build
  set -m   # the build in a process group of its own, stopped whole
  "$VENV/bin/pip" wheel --no-build-isolation --no-deps -v . -w "$W/dist" > "$W/configure.log" 2>&1 &
  pid=$!; set +m
  while kill -0 $pid 2>/dev/null && [ ! -f build/.ninja_log ]; do sleep 5; done
  kill -TERM -- -$pid 2>/dev/null || true; wait $pid || true
  [ -f build/build.ninja ] || { echo "CMake's configure failed:"; grep -A20 -E "CMake Error|error:" "$W/configure.log" | head -60; exit 1; }
  echo "configured"
  trap 'echo "check: stopped at line $LINENO: $BASH_COMMAND"' ERR   # no silent stop
  NINJA=$VENV/bin/ninja; [ -x "$NINJA" ] || NINJA=ninja   # the one PyTorch's build used
  "$NINJA" -C build -t targets all > "$W/targets.all"
  if grep -q 'mslk\.dir/.*\.cu\.o: ' "$W/targets.all"; then echo "MSLK is in this build, USE_MSLK=0 above did nothing"; exit 1; fi
  if [ -n "${JACKET_CHECK:-}" ] && [ -n "${JACKET_GPU_ARCHS:-}" ]; then
    # a split build: every generation on the command lines is one of the GPU code jobs' (all of them, in the check)
    asked=$(grep -oE 'code=sm_[0-9]+' build/build.ninja | sed 's/.*_//' | sort -un | tr '\n' ' ')
    echo "generations asked for: ${asked:-none found}; made by the jobs: $JACKET_GPU_ARCHS"
    [ -n "$asked" ] || exit 1
    for g in $asked; do case " $JACKET_GPU_ARCHS " in *" $g "*) ;; *) echo "no job makes GPU code for $g"; exit 1 ;; esac; done
  fi
  if [ -n "${JACKET_PTX_ONLY:-}" ]; then
    # every CUDA object (CMake's rule for them is CUDA_COMPILER__<target>_<config>), with what they need first
    sed -n 's/^\(.*\.o\): CUDA_COMPILER.*/\1/p' "$W/targets.all" > "$W/cuda-objs"
    echo "GPU code only: $(wc -l < "$W/cuda-objs") CUDA files"
    [ -s "$W/cuda-objs" ] || { echo "no CUDA file in this build"; exit 1; }
    start=$(date +%s)
    xargs "$NINJA" -C build -j "$MAX_JOBS" -k 0 < "$W/cuda-objs"   # -k 0: every file that fails, in one go
    echo "GPU code: $(wc -l < "$W/cuda-objs") CUDA files in $(( ($(date +%s) - start) / 60 )) minutes"
    exit 0
  fi
  sed -n 's/^\(.*\.o\): .*/\1/p' "$W/targets.all" > "$W/targets"
  : > "$W/check-files"
  sed 's/#.*//' "$HERE/check.txt" | awk 'NF' | while read -r l; do
    case "$l" in
      includes:*) { grep -rlF --include='*.cu' "#include <${l#includes:}>" aten/src || true; } | sort | sed -n 1p ;;
      *) { ls -d $l 2>/dev/null || true; } | sed -n 1p ;;   # a line with no match in this version: nothing
    esac
  done >> "$W/check-files"
  [ ! -f "$PATCHES/pytorch.patch" ] || sed -nE 's#^[+]{3} b/(.*[.](cu|cpp))$#\1#p' "$PATCHES/pytorch.patch" >> "$W/check-files"
  objs=()
  for f in $(awk 'NF && !seen[$0]++' "$W/check-files"); do
    o=$(grep -F "/$f.o" "$W/targets" | grep -E "(/__/|/)$f\.o\$" | head -1 || true)
    # c10's files: c10/cuda/CMakeFiles/c10_cuda.dir/<file>
    [ -n "$o" ] || o=$(grep -E "^$(dirname "$f")/CMakeFiles/[^/]+\.dir/$(basename "$f")\.o\$" "$W/targets" | head -1 || true)
    # a library's, in a folder below its CMakeLists.txt: <library>/CMakeFiles/<target>.dir/<folders>/<file>
    d=$(dirname "$f")
    while [ -z "$o" ] && [ "$d" != . ]; do
      o=$(grep -E "^$d/CMakeFiles/[^/]+\.dir/${f#"$d/"}\.o\$" "$W/targets" | head -1 || true); d=$(dirname "$d")
    done
    if [ -n "$o" ]; then echo "check: $f"; objs+=("$o"); else echo "check: $f not in this build, skipped"; fi
  done
  [ ${#objs[@]} -gt 0 ] || { echo "no check file is in this build"; exit 1; }
  start=$(date +%s)
  "$NINJA" -C build -j "$MAX_JOBS" -k 0 "${objs[@]}"
  echo "check: ${#objs[@]} files compiled in $(( ($(date +%s) - start) / 60 )) minutes"
  exit 0
fi
"$VENV/bin/pip" wheel --no-build-isolation --no-deps -v . -w "$W/dist"
"$VENV/bin/pip" install -q wheel
for f in "$W"/dist/torch-*.whl; do sh "$HERE/clean_paths.sh" "$f" "$VENV/bin/python"; done
ls -la "$W/dist"
