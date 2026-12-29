# Building the packages

Only for work on the builds themselves; to use them, `pip install` is enough ([README.md](README.md)).

Scripts: `build.sh` (PyTorch), `vision.sh` (torchvision), `bnb.sh` (bitsandbytes), `triton.sh` (Triton).

## What's in a build

PyTorch's own source at the release tag, built with the [Jacket SDK](https://github.com/sebula/jacket-sdk)'s nvcc,
plus small patches where clang or macOS differ (`patches/<version>/`):

- `pytorch.patch`: macOS loads PyTorch's NVRTC helper library (not Linux's `libcuda.so.1`); one `__shared__`
  variable written as raw storage (clang rejects a `__shared__` variable whose type has a constructor).
- `cutlass.patch`: two locals `size_t` instead of `uint64_t` (on macOS they are different types).

Built as PyTorch's own CUDA 13 wheels are (cuDNN 9.26, cuSPARSELt 0.8.1, the profiler), less what needs several
cards or Linux servers: NCCL, NVSHMEM, GPUDirect Storage. `torch.distributed` is built with gloo and RPC (TensorPipe).

What runs on the card: training, fp64/fp32/fp16/bf16/int8/fp8/NVFP4/int4 matrix
multiply, flash and memory-efficient attention forward and backward, convolution, batch norm and LSTM (cuDNN),
2:4 sparse matrix multiply (cuSPARSELt), the profiler with GPU kernel times, cuFFT, cuSOLVER, cuSPARSE, cuRAND.

## Build

```bash
JACKET_SDK=~/src/sdk PYTHON=python3.13 ./build.sh 2.15.0
```

`build.sh` downloads NVIDIA's CUDA toolkit wheels from PyPI (`toolkit.txt`) and PyTorch's source, applies the
patches and builds a wheel into `work/dist`. A full build takes hours.
