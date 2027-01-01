#!/usr/bin/env python3
"""Find the GPUs of this system without the simulator. If there is no GPU, a test cannot examine the GPU engines."""

from __future__ import annotations

import ctypes


def has_cuda_gpu() -> bool:
    """Give `True` when `libcuda.so.1` and a minimum of one CUDA device are available."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int(0)
        return lib.cuInit(0) == 0 and lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


def has_vulkan_gpu() -> bool:
    """Give `True` when `libvulkan.so.1` and a minimum of one Vulkan device are available. A CPU that operates as a GPU does not count."""
    try:
        lib = ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return False
    # `VkInstanceCreateInfo` has 64 bytes. All values are zero, but not the type (1) at the start.
    info = (ctypes.c_uint64 * 8)(1)
    instance = ctypes.c_void_p()
    if lib.vkCreateInstance(info, None, ctypes.byref(instance)) != 0:
        return False
    count = ctypes.c_uint32(0)
    lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
    devices = (ctypes.c_void_p * max(count.value, 1))()
    lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices)
    found = False
    for device in devices[: count.value]:
        # `VkPhysicalDeviceProperties` has less than 1024 bytes. Number 5 is the type of the device, and the value 4 is a CPU.
        properties = (ctypes.c_uint32 * 512)()
        lib.vkGetPhysicalDeviceProperties(ctypes.c_void_p(device), properties)
        found |= properties[4] != 4
    lib.vkDestroyInstance(instance, None)
    return found


if __name__ == "__main__":
    print(f"vulkan: {has_vulkan_gpu()}, cuda: {has_cuda_gpu()}")
