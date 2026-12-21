#!/usr/bin/env python3
# PyTorch 2.12 calls a member template of a dependent type without "template" (kernel_backward.h); nvcc lets it
# pass, clang doesn't. PyTorch fixed it in 2.13. Does nothing where the line is already right.
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h"
s = p.read_text()
old = "MatmulQK::Mma::prologue<"
if old in s:
    assert s.count(old) == 1, s.count(old)
    p.write_text(s.replace(old, "MatmulQK::Mma::template prologue<"))
    print("template_kw: fixed", p.name)
