#!/usr/bin/env python3
# usage: sub2.py MUST1,MUST2 EXCL1,EXCL2 [DEPTH]: for main-thread samples containing every MUST and no EXCL substring,
# count by the frame path (DEPTH frames from the outermost frame that matches the last MUST, toward the leaf)
import sys, pickle, collections
samples, per = pickle.load(open('$MODELS_DIR/qwen4/results/multislot/impl19/h19p_main.pkl', 'rb'))
must = [x for x in sys.argv[1].split(',') if x]
excl = [x for x in sys.argv[2].split(',') if x] if len(sys.argv) > 2 else []
depth = int(sys.argv[3]) if len(sys.argv) > 3 else 2
c = collections.Counter(); tot = 0
def short(f):
    f = f.split('(')[0]
    return f[-70:]
for st in samples:
    j = ' | '.join(st)
    if not all(m in j for m in must) or any(e in j for e in excl):
        continue
    tot += 1
    idx = max(i for i, f in enumerate(st) if must[-1] in f) if must else len(st)
    path = [short(f) for f in st[max(0, idx - depth):idx][::-1] if f != '[unknown]']
    w = 'WAIT ' if any(k in j for k in ('cuEventSynchronize', 'cuStreamSynchronize', 'cudaEventSynchronize', 'cudaStreamSynchronize')) else ''
    c[w + ' > '.join(path)] += 1
print(f'total {tot*per:.1f} us/step')
for k, v in c.most_common(30):
    print(f'{v*per:8.1f}  {k}')
