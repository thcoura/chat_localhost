#!/usr/bin/env python3
"""VRAM cost of one cuBLAS handle on GPU 0: process memory after a bare CUDA context, after cublasCreate, and after a
32 MiB workspace (what each ggml-cuda context of a lane allocates on first use)."""
import ctypes, os, subprocess, time
cuda = ctypes.CDLL("libcuda.so.1"); rt = ctypes.CDLL("/usr/local/cuda-13.5/lib64/libcudart.so"); bl = ctypes.CDLL("/usr/local/cuda-13.5/lib64/libcublas.so")
def used():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    for l in out.splitlines():
        p, m = [x.strip() for x in l.split(",")]
        if int(p) == os.getpid(): return int(m)
    return -1
assert rt.cudaSetDevice(0) == 0
p = ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(1 << 20)) == 0
time.sleep(0.5); m0 = used()
h = ctypes.c_void_p(); assert bl.cublasCreate_v2(ctypes.byref(h)) == 0
time.sleep(0.5); m1 = used()
w = ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(w), ctypes.c_size_t(32 << 20)) == 0
assert bl.cublasSetWorkspace_v2(h, w, ctypes.c_size_t(32 << 20)) == 0
time.sleep(0.5); m2 = used()
h2 = ctypes.c_void_p(); assert bl.cublasCreate_v2(ctypes.byref(h2)) == 0
time.sleep(0.5); m3 = used()
print(f"context {m0} MiB, + first cublasCreate {m1 - m0} MiB, + 32 MiB workspace {m2 - m1} MiB, + second cublasCreate {m3 - m2} MiB")
