#!/usr/bin/env python3
"""torch.distributed with CUDA on a Mac: PyTorch builds it with CUDA on Linux only. Each fix does nothing where the
line is already right; the same lines in every version from 2.12.1 to 2.16.0.
- symm_mem's %globaltimer: a register's % is written %% in an asm with operands (2.15 has it), clang insists.
- max of two host ints without std::, which nvcc's headers bring and clang's do not.
- 4l and an int64_t: the same type on Linux, two on a Mac.
- HOST_NAME_MAX: Linux's name for a limit macOS gives as MAXHOSTNAMELEN (256, the final 0 counted).
- TensorPipe's dl.h: link.h is Linux's; the file of an open library, for its log only, is not looked up.
usage: distributed.py <pytorch source>"""
import pathlib, re, sys

root = pathlib.Path(sys.argv[1]); sm = root / "torch/csrc/distributed/c10d/symm_mem"

def fix(p, pattern, new, count):
    s = p.read_text(); s2, n = re.subn(pattern, new, s)
    if n:
        assert n == count, f"{p.name}: {n} places, not {count}: look at it again"
        p.write_text(s2); print("distributed: fixed", p.name)
    return n

fix(sm / "CUDASymmetricMemory-inl.cuh", r"(?<!%)%globaltimer;", "%%globaltimer;", 1)
assert fix(sm / "CUDASymmetricMemory.cu", r"(?<![:\w.])max\(at::cuda::warp_size\(\), world_size_\)",
           "std::max<int>(at::cuda::warp_size(), world_size_)", 1) or "std::max<int>(at::cuda" in (sm / "CUDASymmetricMemory.cu").read_text()
fix(sm / "CUDASymmetricMemoryOps.cu", r"(?<![:\w.])max\(num_threads, world_size\)", "std::max<int>(num_threads, world_size)", 1)
fix(sm / "CUDASymmetricMemoryOps.cu", r"std::max\(4l, input\.element_size\(\)\)", "std::max<int64_t>(4, input.element_size())", 1)
for f in ("CUDASymmetricMemory.cu", "intra_node_comm.cpp"):
    p = sm / f; s = p.read_text()
    if "Jacket:" not in s:
        assert "HOST_NAME_MAX" in s, f"{f} changed: look at it again"
        p.write_text("#ifndef HOST_NAME_MAX\n#define HOST_NAME_MAX 255 // Jacket: macOS has no such name\n#endif\n" + s)
        print("distributed: fixed", f)
p = root / "third_party/tensorpipe/tensorpipe/common/dl.h"; s = p.read_text()
if "#include <link.h>\n" in s:
    a = s.index("    struct link_map* linkMap;"); b = s.index("    return std::make_tuple(Error::kSuccess, std::string(path.data()));")
    s = s[:a] + '    return std::make_tuple(Error::kSuccess, std::string("a library"));  // Jacket: no dlinfo on a Mac\n' + s[s.index("\n", b) + 1:]
    p.write_text(s.replace("#include <link.h>\n", "")); print("distributed: fixed", p.name)
