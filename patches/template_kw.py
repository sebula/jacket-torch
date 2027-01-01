#!/usr/bin/env python3
# Lines nvcc lets pass and clang doesn't, in PyTorch and the libraries it brings. Each fix does nothing where the
# line is already right.
# PyTorch 2.12 (PyTorch fixed each in 2.13 the same way):
# - kernel_backward.h: a member template of a dependent type called without "template".
# - kernel_forward.h: a dependent type name without "typename" (MM1::LayoutB, twice).
# - PhiloxUtils.cuh: uses std::tuple (UnpackRaw.cuh) without including <tuple> (2.12.1 run 50734482686).
# flash-attention, 2.12's (fixed there in 2.13's):
# - flash_bwd_kernel.h: a dependent type name without "typename" (2.12.1, run 50885066792).
# CUTLASS, every version so far, in code compiled for generation 10.0 only:
# - sm100_gemm_array_tma_warpspecialized.hpp: member templates called without "template", twice; the same calls
#   elsewhere in the file have it (2.16.0's GroupMM.cu, run 50885066792).
# TensorPipe's CUDA half, which every version brings with the same header (libnop's variant.h: "template" before a name
# without arguments): PyTorch turns clang's error off for its plain half only; for the CUDA half since 2.14, and here
# the same way for 2.12 and 2.13 (2.12.1, run 52801541734).
import sys, pathlib
root = pathlib.Path(sys.argv[1])
mea = root / "aten/src/ATen/native/transformers/cuda/mem_eff_attention"

def fix(p, old, new, count, done=None):
    s = p.read_text()
    if old in s and (done or new) not in s:
        assert s.count(old) == count, (p.name, s.count(old))
        p.write_text(s.replace(old, new))
        print("template_kw: fixed", p.name)

fix(mea / "kernel_backward.h", "MatmulQK::Mma::prologue<", "MatmulQK::Mma::template prologue<", 1)
fix(mea / "kernel_forward.h", "Params{MM1::LayoutB(", "Params{typename MM1::LayoutB(", 2)
fix(root / "aten/src/ATen/cuda/PhiloxUtils.cuh", "#include <ATen/cuda/PhiloxCudaState.h>\n",
    "#include <ATen/cuda/PhiloxCudaState.h>\n#include <tuple>\n", 1, done="#include <tuple>")
fix(root / "third_party/flash-attention/csrc/flash_attn/src/flash_bwd_kernel.h",
    "convert_layout_acc_Aregs<Kernel_traits::TiledMmaSdP>", "convert_layout_acc_Aregs<typename Kernel_traits::TiledMmaSdP>", 1)
sm100 = root / "third_party/cutlass/include/cutlass/gemm/kernel/sm100_gemm_array_tma_warpspecialized.hpp"
for f in ("load_init", "tensormaps_init"):
    fix(sm100, f"= collective_mainloop.{f}<", f"= collective_mainloop.template {f}<", 1)
off = "target_compile_options_if_supported(%s -Wno-missing-template-arg-list-after-template-kw)\n"
plain, cuda = "    " + off % "tensorpipe", off % "tensorpipe_cuda"
fix(root / "cmake/Dependencies.cmake", plain, f"{plain}    if(USE_CUDA)\n      {cuda}    endif()\n", 1, done=cuda)
