#!/usr/bin/env python3
"""gaps.py <sqlite> [dev]: idle gaps > 0.2 ms on one GPU in the prefill window, by (kernel before, kernel after)."""
import sqlite3, collections, sys
db=sqlite3.connect(sys.argv[1]); dev=int(sys.argv[2]) if len(sys.argv)>2 else 0
S=dict(db.execute("select id,value from StringIds"))
K=sorted((s,e,S.get(n,str(n))[:60]) for s,e,n in db.execute(f"select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId={dev}"))
t0=min(s for s,e,n in K if 'mul_mat_q' in n); K=[k for k in K if k[0]>=t0]
gaps=collections.Counter(); gcnt=collections.Counter(); ce=K[0][1]; prev=K[0]
for k in K[1:]:
    if k[0]>ce and k[0]-ce>200e3:
        key=(prev[2].split('<')[0][:35],k[2].split('<')[0][:35]); gaps[key]+=k[0]-ce; gcnt[key]+=1
    if k[1]>ce: ce=k[1]; prev=k
print(sys.argv[1], "GPU", dev, "gaps >0.2ms total", round(sum(gaps.values())/1e9,2), "s")
for key,v in gaps.most_common(8): print(f"{v/1e9:6.2f}s n={gcnt[key]:5d}  {key[0]} -> {key[1]}")
