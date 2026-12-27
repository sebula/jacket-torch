#!/usr/bin/env python3
"""TensorPipe (torch.distributed.rpc) opens libcuda.so.1 by name to call the driver. A Mac has no such file, and its
CUDA channels then count as not there: tensors on the card could not be sent. Here it calls the functions it names,
which the SDK forwards like any other (its README: link the library instead), and names the driver's library in its
CMakeLists.txt, so that whatever links TensorPipe gets them. The same file in every version so far.
Its channel between processes (cuda_ipc) asks NVML as well and stays off; cuda_basic, through memory, takes its place.
usage: tensorpipe_cuda.py <pytorch source>"""
import pathlib, re, sys

tp = pathlib.Path(sys.argv[1]) / "third_party/tensorpipe/tensorpipe"
p = tp / "CMakeLists.txt"; s = p.read_text()
old = "  list(APPEND TP_CUDA_LINK_LIBRARIES ${CUDA_LIBRARIES})\n"
new = old + "  list(APPEND TP_CUDA_LINK_LIBRARIES ${CUDA_TOOLKIT_ROOT_DIR}/lib/libcuda.dylib)  # Jacket\n"
if new not in s:
    assert s.count(old) == 1, "TensorPipe's CMakeLists.txt changed: look at it again"
    p.write_text(s.replace(old, new)); print("tensorpipe_cuda: fixed", p.name)
p = tp / "common/cuda_lib.h"; s = p.read_text()
if "Jacket:" not in s:
    # opening the library, up to the wrapper made from it
    a = s.index("    // To keep things \"neat\" and contained, we open in \"local\" mode"); b = s.index("    CudaLib lib(std::move(dlhandle));")
    assert '"libcuda.so.1", RTLD_LOCAL | RTLD_LAZY' in s[a:b], "cuda_lib.h changed: look at it again"
    s = s[:a] + "    // Jacket: no library to open on a Mac, the functions are linked\n" + s[b:]
    s, n = re.subn(r"    void\* ptr; +\\\n    std::tie\(error, ptr\) = lib\.dlhandle_\.loadSymbol\(#function_name\); \\\n",
                   "    void* ptr = reinterpret_cast<void*>(&::function_name);           \\\\\n", s)
    assert n == 1, "cuda_lib.h changed: look at it again"
    p.write_text(s); print("tensorpipe_cuda: fixed", p.name)
