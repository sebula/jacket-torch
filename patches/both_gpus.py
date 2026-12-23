#!/usr/bin/env python3
"""PyTorch takes a build to have one kind of GPU. Ours has two (CUDA and MPS), so, for every version:
  - aten/src/ATen/DeviceAccelerator.cpp: "the accelerator" (autocast, pinned memory, backward, torch.accelerator)
    stops with "Cannot have both MPS and cuda". Here it is CUDA when a card is there, else MPS.
  - aten/src/ATen/native/Copy.cpp: a copy between the two went to MPS's copy, which knows MPS and CPU only
    (wrong values one way, an assert the other). Here it goes through the CPU.
  - torch/_inductor/utils.py: torch.compile stops with "Expected at most 1 available GPU type" (a bare assert before
    2.14). Here it is CUDA when a card is there. 2.15 on asks for "the accelerator" itself, which is that already.
usage: both_gpus.py <pytorch source>"""
import sys

src = sys.argv[1]


def edit(path, old, new):
    p = f"{src}/{path}"; s = open(p).read()
    assert s.count(old) == 1, f"{path} changed: look at it again"
    open(p, "w").write(s.replace(old, new))


edit("aten/src/ATen/DeviceAccelerator.cpp", "  DETECT_AND_ASSIGN_ACCELERATOR_COMP(MPS)\n", """\
  // Jacket: CUDA and MPS in one build; CUDA when a card is there, else the Mac's GPU
  if (at::detail::getMPSHooks().isBuilt()) {
    if (!device_type.has_value() || (device_type.value() == kCUDA && !at::hasCUDA())) {
      device_type = kMPS;
    } else {
      TORCH_CHECK(device_type.value() == kCUDA, "Cannot have both MPS and ", device_type.value(), ".");
    }
  }
""")
edit("aten/src/ATen/native/Copy.cpp", """\
#ifdef USE_MPS
  if (self.device().type() == at::kMPS || src.device().type() == at::kMPS) {
""", """\
#ifdef USE_MPS
  // Jacket: between MPS and CUDA, through the CPU (MPS's copy knows MPS and CPU only)
  if ((self.device().type() == at::kMPS && src.device().type() == at::kCUDA) ||
      (self.device().type() == at::kCUDA && src.device().type() == at::kMPS)) {
    return self.copy_(src.cpu(), false);
  }
  if (self.device().type() == at::kMPS || src.device().type() == at::kMPS) {
""")
types = "    avail_gpus = [x for x in GPU_TYPES if getattr(torch, x).is_available()]\n"
inductor = open(f"{src}/torch/_inductor/utils.py").read()
if "acc.type in avail_gpus" not in inductor:   # 2.15 on: right already
    edit("torch/_inductor/utils.py", types, types + """\
    if "cuda" in avail_gpus:  # Jacket: CUDA and MPS in one build
        return "cuda"
""")
print("both GPUs: patched")
