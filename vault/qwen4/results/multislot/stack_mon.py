#!/usr/bin/env python3
"""Kernel stacks of the server main thread while it is not running (needs root for /proc/PID/task/TID/stack).
100 Hz, until the server exits. usage: stack_mon.py OUT.txt"""
import os, sys, time, subprocess, collections
out = sys.argv[1]
def srv():
    r = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    return int(r[0]) if r else None
t0 = time.time(); p = None
while p is None and time.time() - t0 < 120:
    p = srv(); time.sleep(0.5)
if p is None: sys.exit(1)
c = collections.Counter(); n = 0; states = collections.Counter()
while os.path.exists(f"/proc/{p}"):
    try:
        st = open(f"/proc/{p}/task/{p}/stat").read(); st = st[st.rindex(")") + 2]
        n += 1; states[st] += 1
        if st != "R":
            fr = [l.split()[1].split("+")[0] for l in open(f"/proc/{p}/task/{p}/stack").read().strip().split("\n") if len(l.split()) > 1]
            c[st + " " + " < ".join(fr[:9])] += 1
    except Exception: pass
    time.sleep(0.01)
with open(out, "w") as f:
    f.write("samples %d states %s\n" % (n, dict(states)))
    for k, v in c.most_common(12): f.write("%6d  %s\n" % (v, k))
