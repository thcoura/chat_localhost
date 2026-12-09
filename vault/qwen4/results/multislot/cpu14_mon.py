#!/usr/bin/env python3
"""Who takes CPU time on the server main thread's CPU (14) and its sibling (15) during a run, and whether the main
thread is preempted (run-queue wait grows) or blocked (neither runs nor waits). 1 Hz, stops when the server exits.
usage: cpu14_mon.py OUT.txt"""
import os, sys, time, glob, subprocess
out = open(sys.argv[1], "a", buffering=1)
def srv():
    r = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    return int(r[0]) if r else None
t0 = time.time(); p = None
while p is None and time.time() - t0 < 120:
    p = srv(); time.sleep(0.5)
if p is None: out.write("no server\n"); sys.exit(1)
def scan():
    d = {}
    for st in glob.glob("/proc/[0-9]*/task/[0-9]*/stat"):
        try:
            s = open(st).read()
            r = s.rindex(")"); f = s[r + 2:].split()
            d[int(st.split("/")[4])] = (s[s.index("(") + 1:r], int(f[11]) + int(f[12]), int(f[36]), int(st.split("/")[2]))
        except Exception: pass
    return d
def main_stat():
    try:
        a = open(f"/proc/{p}/task/{p}/schedstat").read().split()
        v = nv = 0
        for l in open(f"/proc/{p}/task/{p}/status"):
            if l.startswith("voluntary_ctxt"): v = int(l.split()[1])
            if l.startswith("nonvoluntary_ctxt"): nv = int(l.split()[1])
        st = open(f"/proc/{p}/task/{p}/stat").read(); fl = st[st.rindex(")") + 2:].split()
        return int(a[0]), int(a[1]), v, nv, int(fl[9])
    except Exception: return None
prev = scan(); pm = main_stat(); pt = time.time()
import collections
def nap():
    """1 s of 250 Hz sampling of the main thread: where it sleeps (kernel wait channel) when it is not running."""
    c = collections.Counter(); n = 0; end = time.time() + 1.0
    while time.time() < end:
        try:
            st = open(f"/proc/{p}/task/{p}/stat").read(); st = st[st.rindex(")") + 2]
            if st != "R":
                c[st + ":" + (open(f"/proc/{p}/task/{p}/wchan").read().strip() or "0")] += 1
            n += 1
        except Exception: break
        time.sleep(0.004)
    return c, n
while os.path.exists(f"/proc/{p}"):
    wc, wn = nap()
    cur = scan(); cm = main_stat(); ct = time.time()
    if cm is None or pm is None: break
    dt = ct - pt
    line = "%s main run %.1f%% rq-wait %.1f%% vol %d nonvol %d majflt %d |" % (time.strftime("%H:%M:%S"), (cm[0] - pm[0]) / 1e7 / dt, (cm[1] - pm[1]) / 1e7 / dt, cm[2] - pm[2], cm[3] - pm[3], cm[4] - pm[4])
    oth = []
    for tid, (comm, ticks, cpu, pid) in cur.items():
        if tid == p or cpu not in (14, 15) or tid not in prev: continue
        dtk = ticks - prev[tid][1]
        if dtk > 0: oth.append((dtk, cpu, comm, pid, tid))
    oth.sort(reverse=True)
    line += " " + " ; ".join("cpu%d %s[%d/%d] %.1f%%" % (c, cm_, pid, tid, k / dt) for k, c, cm_, pid, tid in oth[:6])
    line += " || asleep %d/%d: %s" % (sum(wc.values()), wn, ", ".join("%s %d" % kv for kv in wc.most_common(4)))
    out.write(line + "\n")
    prev, pm, pt = cur, cm, ct
out.write("server gone %s\n" % time.strftime("%H:%M:%S"))
