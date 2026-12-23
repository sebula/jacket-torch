#!/usr/bin/env python3
"""Shared memory that PyTorch declares for 4-byte counters and uses for 8-byte values too, so it needs their
alignment, in every version:
  - Sorting.cu (gatherKthValue, gatherMedian) and TensorTopK.cu: radixSelect keeps the value it found in the counters'
    array (SortingRadixSelect.cuh: findPattern's scalar_t* smem). With 32-bit counters the array is aligned to 4 bytes,
    and machine code made ahead of time may put another variable before it: kthvalue of float64 and int64 stopped
    with "misaligned address" on an RTX 5060 (2.14.1). topk showed no fault there; the same array, so the same fix.
usage: shared_align.py <pytorch source>"""
import pathlib, re, sys

cuda = pathlib.Path(sys.argv[1]) / "aten/src/ATen/native/cuda"
for name, count in (("Sorting.cu", 4), ("TensorTopK.cu", 2)):   # CUDA's and ROCm's line in each of Sorting.cu's kernels
    p = cuda / name; s = p.read_text()
    new, n = re.subn(r"^  __shared__ (index_t|IndexType) smem\[", r"  alignas(8) __shared__ \1 smem[", s, flags=re.M)
    if not n and s.count("  alignas(8) __shared__ ") == count: continue   # done already
    assert n == count, f"{name} changed ({n} arrays, not {count}): look at it again"
    p.write_text(new); print("shared_align: fixed", name)
