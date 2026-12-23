# torch for Macs with an NVIDIA card

Builds of PyTorch for Apple silicon Macs with an NVIDIA eGPU: CUDA runs here, through
[Jacket](https://getjacket.app). Also torchvision, for each of our torch releases (its own operations for CUDA next
to the Mac's: `vision.sh`, releases `vision-v<version>-py<python>`) and bitsandbytes with its CUDA library (`bnb.sh`,
releases `bitsandbytes-v<version>`) and Triton, which `torch.compile` and Unsloth write GPU code with (`triton.sh`,
releases `triton-v<version>-py<python>`); torchaudio later.

## Install

Add our index to your project; everything else is the usual PyTorch:

```text
--extra-index-url https://sebula.github.io/jacket-pip/simple/
torch==2.15.0
```

On a Mac pip picks our build (`2.15.0+cu135`, named the way PyTorch names its CUDA builds); on Linux and Windows
our index has nothing for you, so you get the official one from PyPI. With uv:

```toml
[tool.uv.sources]
torch = { index = "mac-nvidia", marker = "sys_platform == 'darwin'" }

[[tool.uv.index]]
name = "mac-nvidia"
url = "https://sebula.github.io/jacket-pip/simple/"
explicit = true
```

Needs Jacket with its CUDA libraries installed.

torchvision the same way (`torchvision==0.29.2` gives `0.29.2+cu135`). From 0.29 one build works with every later
torch (torch's stable ABI); before that each works with its one torch version, as PyTorch's own.

## The card and the Mac's own GPU

Both work in one build. With the card connected, `torch.backends.mps.is_available()` answers False, so programs that
ask for the Mac's GPU before CUDA use the card. The `"mps"` device itself still works. `JACKET_MPS=1` brings PyTorch's
own answer back; set it before the program starts, as PyTorch remembers the first answer.
## What's in a build

PyTorch's own source at the release tag, built with the [Jacket SDK](https://github.com/sebula/jacket-sdk)'s nvcc,
plus small patches where clang or macOS differ (`patches/<version>/`):

- `pytorch.patch`: macOS loads PyTorch's NVRTC helper library (not Linux's `libcuda.so.1`); one `__shared__`
  variable written as raw storage (clang rejects a `__shared__` variable whose type has a constructor).
- `cutlass.patch`: two locals `size_t` instead of `uint64_t` (on macOS they are different types).

Built as PyTorch's own CUDA 13 wheels are (cuDNN 9.26, cuSPARSELt 0.8.1, the profiler), less what needs several
cards or Linux servers: NCCL and distributed training, NVSHMEM, GPUDirect Storage.

Tested on an RTX 5060 (Blackwell) with Python 3.13: training, fp64/fp32/fp16/bf16/int8/fp8/NVFP4/int4 matrix
multiply, flash and memory-efficient attention forward and backward, convolution, batch norm and LSTM (cuDNN),
2:4 sparse matrix multiply (cuSPARSELt), the profiler with GPU kernel times, cuFFT, cuSOLVER, cuSPARSE, cuRAND.

## Build

```bash
JACKET_SDK=~/src/sdk PYTHON=python3.13 ./build.sh 2.15.0
```

`build.sh` downloads NVIDIA's CUDA toolkit wheels from PyPI (`toolkit.txt`) and PyTorch's source, applies the
patches and builds a wheel into `work/dist`. A full build takes about half an hour per GPU generation on an
M-series Mac.

## Licence

Our scripts and patches: MIT. PyTorch: BSD-3-Clause (its own licence, in every wheel). NVIDIA's libraries are not
part of this repository or its builds; they come from NVIDIA under NVIDIA's licence.

PyTorch is a trademark of the Linux Foundation. These builds are not made or endorsed by the PyTorch project.
