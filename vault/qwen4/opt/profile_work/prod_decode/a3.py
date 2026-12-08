import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
A=13422459767; Z=14672098511
kd=k[k[:,0]>=A]
g50=kd[kd[:,8]==50]
# first kernel per graph launch: graph launches separated: use node id min
starts=g50[np.r_[True,np.diff(g50[:,0])>2_000_000],0]
print('steps(by graph50 starts)',len(starts))
si=int(sys.argv[1]) if len(sys.argv)>1 else 60
a=int(starts[si])-1_500_000; z=int(starts[si+1])+200_000
ev=[]
for dev in (0,1):
    kk=kd[(kd[:,0]>=a)&(kd[:,0]<z)&(kd[:,2]==dev)]
    seg=None
    for x in kk:
        if seg and x[8]==seg[3] and x[0]-seg[1]<20000:
            seg[1]=max(seg[1],x[1]); seg[4]+=1; seg[5]+=x[1]-x[0]; seg[7]=S[x[4]][:40]; continue
        if seg: ev.append(('K',)+tuple(seg))
        seg=[x[0],x[1],dev,x[8],1,x[1]-x[0],S[x[4]][:40],S[x[4]][:40]]
    if seg: ev.append(('K',)+tuple(seg))
for x in m[(m[:,0]>=a)&(m[:,0]<z)]:
    if x[5]!=8 or x[9]==0: ev.append(('M',x[0],x[1],x[2],{1:'H2D',2:'D2H',8:'D2D',10:'P2P'}[x[5]],x[4],x[9]))
rr=r[(r[:,0]>=a)&(r[:,0]<z)]
agg=None
def flush():
    global agg
    if agg: ev.append(('R',agg[0],agg[1],agg[2],agg[3]))
    agg=None
for x in rr:
    n=S[x[4]].split('_v')[0]
    if agg and agg[2]==n and x[0]-agg[1]<30000: agg[1]=x[1]; agg[3]+=1; continue
    flush(); agg=[x[0],x[1],n,1]
flush()
sm=pickle.load(open('samples.pkl','rb'))
for t,tid,st in sm:
    if a<=t<z and tid==311979866308217:
        fr=[s for s,mod in st]
        ev.append(('S',t,t,' < '.join(f[:40] for f in fr[:7])))
ev.sort(key=lambda e:e[1])
for e in ev:
    o=(e[1]-a)/1e6; du=(e[2]-e[1])/1e6
    if e[0]=='K': print('%8.3f %7.3f  GPU%d g%-3d n=%-4d busy=%.3f %s .. %s'%(o,du,e[3],e[4],e[5],e[6]/1e6,e[7],e[8]))
    elif e[0]=='M': print('%8.3f %7.3f    CP%d %s %dB node=%d'%(o,du,e[3],e[4],e[5],e[6]))
    elif e[0]=='R': print('%8.3f %7.3f      host %s x%d'%(o,du,e[3],e[4]))
    else: print('%8.3f            S %s'%(o,e[3]))
