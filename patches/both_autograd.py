#!/usr/bin/env python3
"""The rest of having CUDA and MPS in one build (both_gpus.py), for every version. With a card there:
  - torch/csrc/autograd/engine.cpp, input_buffer.cpp: backward() on the Mac's GPU stopped with "INTERNAL ASSERT FAILED"
    (opt_ready_stream && opt_parent_stream). A node has a stream only on "the accelerator", the card then, while these
    ask for one on every kind of accelerator. Here they ask for the accelerator's only; MPS has one stream anyway.
  - torch/backends/mps/__init__.py: is_available() is False, so programs that ask for MPS before CUDA (transformers'
    Trainer) take the card. The "mps" device itself works as before; JACKET_MPS=1 brings the plain answer back.
usage: both_autograd.py <pytorch source>"""
import pathlib, sys

src = pathlib.Path(sys.argv[1])
old, new = "at::accelerator::isAccelerator(device.type())", "(device.type() == at::getAccelerator())"
for name, counts in (("engine.cpp", (1,)), ("input_buffer.cpp", (1, 2))):   # two in input_buffer.cpp from 2.15 on
    p = src / "torch/csrc/autograd" / name; s = p.read_text()
    if new in s and old not in s: continue   # done already
    assert s.count(old) in counts, f"{name} changed: look at it again"
    p.write_text(s.replace(old, new)); print("both_autograd: fixed", name)
p = src / "torch/backends/mps/__init__.py"; s = p.read_text()
old = "    return torch._C._mps_is_available()\n"
new = '''    # Jacket: CUDA and MPS in one build; the card first
    if os.environ.get("JACKET_MPS") != "1" and torch.cuda.is_available():
        return False
''' + old
if new not in s:
    first = "from functools import lru_cache as _lru_cache\n"
    assert s.count(old) == 1 and s.count(first) == 1, "backends/mps changed: look at it again"
    p.write_text(s.replace(old, new).replace(first, "import os\n" + first)); print("both_autograd: fixed backends/mps")
