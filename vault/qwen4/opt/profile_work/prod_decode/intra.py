import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']
A=13422459767
rows,good,starts=pickle.load(open('steps.pkl','rb'))
kd=k[k[:,0]>=A-1000]; kd=kd[np.argsort(kd[:,0])]
md=m[(m[:,0]>=A-1000)&(m[:,5]==8)]; md=md[np.argsort(md[:,0])]
n=len(good)
for dev,seg,T in ((0,3,range(50,72)),(1,4,range(74,90))):
    bnd=0; inner=0; incp=0; nb=0; cpb=0
    for x in good:
        s,e=x[seg][0],x[seg][1]
        w=kd[(kd[:,0]>=s)&(kd[:,0]<=e)&(kd[:,2]==dev)]
        u=union(w[:,:2]); 
        # map each union gap to graphs on both sides
        ends=u[:-1,1]; sts=u[1:,0]
        gi=np.searchsorted(w[:,0],sts)  # kernel starting at gap end
        cm=md[(md[:,0]>=s)&(md[:,0]<=e)&(md[:,2]==dev)]; cu=union(cm[:,:2]) if len(cm) else np.zeros((0,2),dtype=np.int64)
        gaps=np.stack([ends,sts],1); ov=overlap_per_interval(gaps,cu)
        cpb+=total(cu)
        for j in range(len(gaps)):
            g=sts[j]-ends[j]; nxt=w[gi[j]]; prv=w[gi[j]-1]
            if nxt[8]!=prv[8] or (nxt[7]<prv[7]): bnd+=g; nb+=1
            else: inner+=g
            incp+=ov[j]
    print('GPU%d: gaps total %.3f ms/passo; at graph-chunk boundaries %.3f (%.1f/passo); inside graphs %.3f; D2D copy time inside span %.3f, gap time covered by D2D %.3f'%(dev,(bnd+inner)/n/1e6,bnd/n/1e6,nb/n,inner/n/1e6,cpb/n/1e6,incp/n/1e6))
