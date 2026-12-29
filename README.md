# PyTorch for Macs with an NVIDIA card

PyTorch with CUDA for Apple silicon Macs. It runs on an NVIDIA eGPU through [Jacket](https://getjacket.app).

## Install

You need Jacket, with its CUDA libraries installed, and an RTX 30, 40 or 50 card.

```bash
pip install torch==2.15.0 --extra-index-url https://sebula.github.io/jacket-pip/simple/
```

Then use it as anywhere else:

```python
import torch
print(torch.cuda.get_device_name())
```

Every version we have is on the [Releases](https://github.com/sebula/jacket-torch/releases) page, with the Python versions it is for.

**In `requirements.txt`**

```text
--extra-index-url https://sebula.github.io/jacket-pip/simple/
torch==2.15.0
```

The same file works on Linux and Windows, where pip takes the official PyTorch.

**With uv**

```toml
[tool.uv.sources]
torch = { index = "mac-nvidia", marker = "sys_platform == 'darwin'" }

[[tool.uv.index]]
name = "mac-nvidia"
url = "https://sebula.github.io/jacket-pip/simple/"
explicit = true
```

## Also here

torchvision, bitsandbytes and Triton (for `torch.compile`), installed the same way.

## The NVIDIA card and the Mac's GPU

One install has both: `"cuda"` is the NVIDIA card, `"mps"` the Mac's GPU. While the card is connected, `torch.backends.mps.is_available()` says `False`,
so that programs which look for the Mac's GPU first use the card. The `"mps"` device still works; set `JACKET_MPS=1` before the program starts to get
PyTorch's own answer.

## Distributed training

`torch.distributed` is in 2.14.1 for Python 3.13; the other versions don't have it yet. It uses the `gloo` backend: where a script says `nccl`, use `gloo`.

## Contributing

How the packages are built: [BUILDING.md](BUILDING.md).

## Licence

Our scripts and patches are MIT. PyTorch is BSD-3-Clause (its licence is in every package). NVIDIA's libraries aren't part of this repository or its
packages; they come from NVIDIA, under NVIDIA's licence.

PyTorch is a trademark of the Linux Foundation. These builds are not made or endorsed by the PyTorch project or NVIDIA.
