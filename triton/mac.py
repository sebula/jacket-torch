"""mac.py SRC: Triton (MIT) built for the Mac, its NVIDIA part through Jacket's stubs. Changes the source tree in
place; stops when a place is not found. Nothing of NVIDIA's is fetched or put in the wheel."""
import os, sys
R = sys.argv[1]
def sub(p, *pairs):
    f = f"{R}/{p}"; s = open(f).read()
    for a, b in pairs:
        assert s.count(a) == 1, (p, s.count(a), a[:70]); s = s.replace(a, b)
    open(f, "w").write(s)
# no ptxas, disassembler, CUPTI or headers fetched, nor the AMD code generator (the core still needs the AMD part itself)
sub("python/build_helpers.py", ("def download_and_copy_dependencies(helper_args: BuildHelperArgs):\n", "def download_and_copy_dependencies(helper_args: BuildHelperArgs):\n    if sys.platform == 'darwin':\n        return\n"))
# names looked up in libcuda.so.1 on Linux: linked in (Jacket's stubs) on the Mac; cuda.h picks each one's version
sub("third_party/nvidia/backend/driver.c", ("#define defineGetFunctionHandle(name, symbolName)", """#ifdef __APPLE__
/* the calls linked in, and whether a card is there (driver.py asks before it uses the rest) */
__attribute__((visibility("default"))) int triton_cuda_device_count(void) {
  int n = 0;
  return cuInit(0) == CUDA_SUCCESS && cuDeviceGetCount(&n) == CUDA_SUCCESS ? n : 0;
}
#define defineGetFunctionHandle(name, symbolName)                              \\
  static symbolName##_t name() { return (symbolName##_t)&symbolName; }
#else
#define defineGetFunctionHandle(name, symbolName)"""),
    ("defineGetFunctionHandle(getCuOccupancyMaxActiveClustersHandle,", "#endif\ndefineGetFunctionHandle(getCuOccupancyMaxActiveClustersHandle,"),
    ("static PyObject *loadBinary(", """#ifdef __APPLE__
/* a kernel comes as PTX and the driver compiles it: when that fails, what its compiler said */
static CUresult loadPTX(CUmodule *mod, const void *data) {
  char log[8192] = "";
  CUjit_option opt[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *val[] = {log, (void *)(uintptr_t)sizeof log};
  CUresult r = cuModuleLoadDataEx(mod, data, 2, opt, val);
  if (r != CUDA_SUCCESS && log[0])
    fprintf(stderr, "Triton: the driver's compiler: %.8191s\\n", log);
  return r;
}
#endif
static PyObject *loadBinary("""),
    ("CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(cuModuleLoadData(&mod, data));", """#ifdef __APPLE__
  CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(loadPTX(&mod, data));
#else
  CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(cuModuleLoadData(&mod, data));
#endif"""))
sub("third_party/nvidia/backend/driver.py", ("def libcuda_dirs():\n", "def libcuda_dirs():\n    if sys.platform == \"darwin\":   # linked into cuda_utils\n        return [dirname]\n"), ("def _cuda_driver_is_active():\n", """def _mac_module():
    # built ahead of time and shipped beside this file: nothing is compiled on the user's Mac
    from triton.backends.nvidia import cuda_utils
    return cuda_utils


def _cuda_driver_is_active():
    if sys.platform == "darwin":
        try:
            return ctypes.CDLL(_mac_module().__file__).triton_cuda_device_count() > 0
        except (ImportError, OSError):
            return False
"""), ("        mod = compile_module_from_file(", "        mod = _mac_module() if sys.platform == \"darwin\" else compile_module_from_file("))
# the driver compiles the PTX; Linux's ptxas is not there. 13.0 (PTX 9.0): what Jacket's driver takes
sub("third_party/nvidia/backend/compiler.py", ("import subprocess\n", "import subprocess\nimport sys\n"),
    ("    version = subprocess.check_output([get_ptxas(arch).path", "    if sys.platform == \"darwin\":\n        return \"Cuda compilation tools, release 13.0, V13.0.0 (the driver's compiler)\"\n    version = subprocess.check_output([get_ptxas(arch).path"),
    ("        cuda_version = get_ptxas(arch).version", "        cuda_version = \"13.0\" if sys.platform == \"darwin\" else get_ptxas(arch).version"),
    ("            extern_libs['libdevice'] = knobs.nvidia.libdevice_path or str(default_libdir / 'libdevice.10.bc')", """            path = knobs.nvidia.libdevice_path or (mac_libdevice() if sys.platform == "darwin" else str(default_libdir / 'libdevice.10.bc'))
            if path:
                extern_libs['libdevice'] = path"""),
    ("def get_ptxas(", '''def mac_libdevice():
    """NVIDIA's math library for GPU code, which this wheel does not carry: from Jacket's CUDA libraries, looked
    for as Jacket's forwarder does (JACKET_ROOT, beside the runtime that runs the kernels, the user's own Jacket
    folder), or a toolkit's usual place. None when there is none."""
    here = os.path.dirname(os.path.realpath(os.path.join(os.path.dirname(__file__), "libjacket-forward.dylib")))
    jacket = "/Library/Application Support/Jacket/runtime/root"
    for root in (os.environ.get("JACKET_ROOT"), here + "/root", os.path.expanduser("~") + jacket, jacket, ""):
        if root is None:
            continue
        path = root + "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"
        if os.path.exists(path):
            return path
    return None


def get_ptxas('''),
    ("    def make_cubin(self, src, metadata, opt, capability):\n", "    def make_cubin(self, src, metadata, opt, capability):\n        if sys.platform == \"darwin\":\n            if re.search(r\"\\.extern\\s+\\.func[^;]*\\b__nv\", src):\n                raise RuntimeError(\"This kernel needs NVIDIA's math library (libdevice.10.bc): install the CUDA libraries in Jacket (Software), or name the file in TRITON_LIBDEVICE_PATH\")\n            return src.encode() + b\"\\0\"\n"))
f = f"{R}/third_party/nvidia/backend/lib/libdevice.10.bc"
if os.path.exists(f): os.remove(f)
