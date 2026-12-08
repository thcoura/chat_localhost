#!/usr/bin/env python3
"""wire_stats.py dump.bin: how compressible, without loss, is the BF16 wire of the all-reduce? For every dumped F32
tensor: round to BF16 like the wire does, then per block of 32 values (one warp) the bits a frame-of-reference code
needs (8 bits of sign and mantissa per value + the exponent offset in the smallest width that covers the block + a
12-bit header), the same with the block padded to whole bytes, and the entropy bound of a code that knows the
distribution of the exponent field and of the mantissa field (order 0, per tensor)."""
import struct, sys, math
import numpy as np
def bf16(x):
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)   # round to nearest even
    return r
def H(v, nbins):
    c = np.bincount(v, minlength=nbins).astype(np.float64); p = c[c > 0]/c.sum()
    return float(-(p*np.log2(p)).sum())
f = open(sys.argv[1], "rb"); rows = []
while True:
    h = f.read(24)
    if len(h) < 24: break
    nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
    d = np.frombuffer(f.read(n0*n1*n2*n3*4), dtype=np.float32)
    if d.size < 32*64: continue
    w = bf16(d[:d.size//32*32].copy()); e = ((w >> 7) & 0xFF).astype(np.int64).reshape(-1, 32); m = (w & 0x7F).astype(np.int64)
    span = e.max(axis=1) - e.min(axis=1)
    b = np.ceil(np.log2(span + 1)).astype(np.int64)                 # bits of the exponent offset per value
    bits = 12 + 32*(8 + b)
    bytes_pad = 2 + 32 + 4*b
    ent = 1.0 + H(m, 128) + H(e.reshape(-1), 256)                   # sign + mantissa + exponent, bits per value
    rows.append((name, d.size, float(bits.mean()/512), float(bytes_pad.mean()/64), ent/16, float(b.mean()), float((b >= 7).mean())))
print(f"{'tensor':24s} {'values':>9s} {'FOR bits':>9s} {'FOR bytes':>10s} {'entropy':>8s} {'avg b':>6s} {'blocks b>=7':>11s}   (sizes as a fraction of the raw BF16 wire)")
for r in rows:
    print(f"{r[0]:24s} {r[1]:9d} {r[2]:9.3f} {r[3]:10.3f} {r[4]:8.3f} {r[5]:6.2f} {r[6]:11.4f}")
if rows:
    a = np.array([[r[2], r[3], r[4]] for r in rows])
    print(f"mean: frame-of-reference bits {a[:,0].mean():.3f}, padded to bytes {a[:,1].mean():.3f}, entropy bound {a[:,2].mean():.3f}  -> best lossless ratio ~{1/a[:,2].mean():.2f}x, simple block code ~{1/a[:,1].mean():.2f}x")
