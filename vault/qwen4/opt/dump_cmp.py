#!/usr/bin/env python3
"""dump_cmp.py dump_0.bin dump_1.bin: per name, the records of the two dumps compared by md5, with the best index offset."""
import struct, hashlib, sys
def load(p):
    out = {}; order = []
    f = open(p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        sz = {0: 4, 1: 2, 26: 4, 24: 1, 25: 2, 27: 8, 30: 2}[ty]
        data = f.read(n0*n1*n2*n3*sz)
        if name not in out: order.append(name)
        out.setdefault(name, []).append(((n0, n1, n2, n3), hashlib.md5(data).hexdigest()[:8]))
    return out, order
a, order = load(sys.argv[1]); b, _ = load(sys.argv[2])
for n in order:
    ra = a[n]; rb = b.get(n, [])
    best = max(range(-6, 7), key=lambda o: sum(1 for i in range(len(ra)) if 0 <= i + o < len(rb) and ra[i][1] == rb[i + o][1])) if rb else 0
    flags = "".join("." if 0 <= i + best < len(rb) and ra[i][1] == rb[i + best][1] else ("D" if 0 <= i + best < len(rb) else "-") for i in range(len(ra)))
    print(f"{n:30s} n={len(ra):3d}/{len(rb):3d} off={best:+d} last={ra[-1][0]} {flags}")
