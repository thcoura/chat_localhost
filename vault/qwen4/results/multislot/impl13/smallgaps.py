#!/usr/bin/env python3
"""Gaps between consecutive GPU activities (graphs and kernels) per device, binned, per step. usage: smallgaps.py TRACE"""
import sqlite3, sys, collections
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("select id,value from StringIds"))
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
for d in (0, 1):
    ev = [(s, e, 'G') for s, e in c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=?", (d, t0, t1))]
    ev += [(s, e, S[n][:12]) for s, e, n in c.execute("SELECT start,end,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,))]
    ev.sort()
    bins = collections.Counter(); tb = collections.Counter(); tr = collections.Counter()
    last = None; lk = None
    for s, e, k in ev:
        if last is not None and s > last:
            g = s - last
            b = '<2us' if g < 2e3 else '<5us' if g < 5e3 else '<20us' if g < 20e3 else '<200us' if g < 200e3 else '>=200us'
            bins[b] += 1; tb[b] += g
            if g < 200e3: tr[lk + '->' + k] += g
        if last is None or e > last: last = e; lk = k
    n = 159
    print('GPU%d per step: ' % d + ', '.join('%s n=%.0f %.0f us' % (b, bins[b]/n, tb[b]/n/1e3) for b in ['<2us', '<5us', '<20us', '<200us', '>=200us']))
    print('   gaps <200us by transition: ' + ', '.join('%s %.0f us' % (k, v/n/1e3) for k, v in tr.most_common(5)))
