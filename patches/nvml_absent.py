#!/usr/bin/env python3
"""A Mac has no NVML (libnvidia-ml), and PyTorch's c10/cuda/PeerToPeerAccess.cpp calls it without looking:
PYTORCH_ALLOC_CONF=expandable_segments:True crashed at the first allocation on the card (2.14.1: map_block ->
get_fabric_access -> get_nvml_device calls a null nvmlInit_v2). Here get_nvml_device gives no device then, which both
its callers take as "no fabric access". The same function in every version so far.
usage: nvml_absent.py <pytorch source>"""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "c10/cuda/PeerToPeerAccess.cpp"; s = p.read_text()
old = "nvmlDevice_t get_nvml_device(c10::DeviceIndex dev) {\n"
new = old + "  // Jacket: no NVML on a Mac\n  if (DriverAPI::get_nvml_handle() == nullptr) {\n    return nullptr;\n  }\n"
if new not in s:
    assert s.count(old) == 1, "PeerToPeerAccess.cpp changed: look at it again"
    p.write_text(s.replace(old, new)); print("nvml_absent: fixed", p.name)
