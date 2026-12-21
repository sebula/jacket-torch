#!/usr/bin/env python3
# PyTorch 2.12 lines nvcc lets pass and clang doesn't; PyTorch fixed each in 2.13 the same way. Each fix does
# nothing where the line is already right.
# - kernel_backward.h: a member template of a dependent type called without "template".
# - kernel_forward.h: a dependent type name without "typename" (MM1::LayoutB, twice).
# - PhiloxUtils.cuh: uses std::tuple (UnpackRaw.cuh) without including <tuple> (2.12.1 run 50734482686).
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
