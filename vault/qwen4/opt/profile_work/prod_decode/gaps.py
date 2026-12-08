import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
A=13422459767; MAIN=311979866308217
rows,good,starts=pickle.load(open('steps.pkl','rb'))
kd=k[k[:,0]>=A-1000]; md=m[m[:,0]>=A-1000]
ka=kd[np.argsort(kd[:,0])]
uk=union(ka[:,:2])
cm=np.concatenate([kd[:,:2],md[:,:2]]); cm=cm[np.argsort(cm[:,0])]; ukm=union(cm)
# all neither-busy gaps (kernel-only) in good steps, classify by segment
cls=collections.defaultdict(list)
def seg(x,t0,t1):
    a0,a1,v,dr=x[3],x[4],x[5],x[6]
    if t1<=a0[1]: return 'A dentro do alvo GPU0'
    if t1<=a1[0]: return 'B passagem GPU0->GPU1'
    if t1<=a1[1]: return 'C dentro do alvo GPU1'
    if t1<=v[0]: return 'D fim alvo -> MTP process'
    if t1<=v[1]: return 'E dentro de g92'
    if t1<=dr[0]: return 'F g92 -> draft'
    if t1<=dr[1]: return 'G dentro de g47'
    return 'H draft -> passo seguinte'
G=[]
for x in good:
    g=complement(uk,x[1],x[2])
    for t0,t1 in g:
        c=seg(x,t0,t1); cls[c].append(t1-t0); G.append((t0,t1,c,x[0]))
n=len(good)
print('|classe|n/passo|ms/passo|')
for c in sorted(cls): v=np.array(cls[c]); print('|%s|%.1f|%.3f|'%(c,len(v)/n,v.sum()/n/1e6))
tot=sum(sum(v) for v in cls.values())/n/1e6; print('total %.3f'%tot)
# with copies
tot2=sum(x[2]-x[1]-total(clip(ukm,x[1],x[2])) for x in good)/n/1e6; print('neither kernel nor copy %.3f ms/step'%tot2)
# size histogram of A,C gaps
for c in ('A dentro do alvo GPU0','C dentro do alvo GPU1'):
    v=np.array(cls[c])/1e3; print(c,'hist us',np.histogram(v,bins=[0,2,5,10,20,50,100,1000])) 
pickle.dump(G,open('gaps.pkl','wb'))
# GPU0 internal gaps >10us in one step: before/after kernel and graph
x=good[60]; w=ka[(ka[:,0]>=x[1])&(ka[:,0]<x[3][1]+1)&(ka[:,2]==0)]
for j in range(1,len(w)):
    gp=w[j,0]-np.max(w[:j,1])
    if gp>8000: print('GPU0 gap %.1f us g%d->g%d  %s -> %s'%(gp/1e3,w[j-1,8],w[j,8],S[w[j-1,4]][:50],S[w[j,4]][:50]))
w=ka[(ka[:,0]>=x[4][0])&(ka[:,0]<x[4][1]+1)&(ka[:,2]==1)]
for j in range(1,len(w)):
    gp=w[j,0]-np.max(w[:j,1])
    if gp>8000: print('GPU1 gap %.1f us g%d->g%d  %s -> %s'%(gp/1e3,w[j-1,8],w[j,8],S[w[j-1,4]][:50],S[w[j,4]][:50]))
