import numpy as np, pickle, collections, sys
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
rows,good,starts=pickle.load(open('steps.pkl','rb'))
def census(s,e):
    c=collections.Counter(); t=collections.Counter()
    for x in r[(r[:,0]>=s)&(r[:,0]<e)]: q=S[x[4]].split('_v')[0]; c[q]+=1; t[q]+=x[1]-x[0]
    return c,t
C=collections.Counter(); T=collections.Counter()
for x in good:
    c,t=census(x[1],x[2]); C+=c; T+=t
n=len(good)
print('regular steps',n)
for q,v in C.most_common(25): print('  %-34s %6.2f/passo %8.4f ms/passo'%(q,v/n,T[q]/n/1e6))
# memcpy per step by kind
mm=collections.Counter(); mt=collections.Counter(); mb=collections.Counter()
for x in good:
    w=m[(m[:,0]>=x[1])&(m[:,0]<x[2])]
    for y in w:
        key=('GPU%d'%y[2],{1:'H2D',2:'D2H',8:'D2D',10:'P2P'}[y[5]],'grafo' if y[9] else 'avulsa'); mm[key]+=1; mt[key]+=y[1]-y[0]; mb[key]+=y[4]
print('copies per step:')
for key,v in mm.most_common(): print('  ',key,'%.1f/passo %.4f ms/passo %.1f KB/passo'%(v/n,mt[key]/n/1e6,mb[key]/n/1e3))
for i in (0,81,123):
    x=rows[i]; c,t=census(x[1],x[2])
    print('\nstep',i,'cycle %.2f ms'%((x[2]-x[1])/1e6),'eager',x[7][3] if x[7] else 0)
    print('  ',', '.join('%s %d (%.2f ms)'%(q,v,t[q]/1e6) for q,v in c.most_common(14)))
