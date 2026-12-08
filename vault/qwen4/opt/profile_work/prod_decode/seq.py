import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
A=13422459767; MAIN=311979866308217
rows,good,starts=pickle.load(open('steps.pkl','rb'))
G=pickle.load(open('gaps.pkl','rb'))
rr=r[(r[:,2]==MAIN)&(r[:,0]>=A-50_000_000)]
keep=[];ce=-1
for x in rr:
    if x[0]<ce: continue
    keep.append(x); ce=x[1]
rr=np.array(keep); nm=[S[x[4]].split('_v')[0].replace('cuda','') for x in rr]
# memcpy by correlation for annotation
mc={int(x[6]):x for x in m}
sm=pickle.load(open('samples.pkl','rb'))
smt=np.array([s[0] for s in sm if s[1]==MAIN]); sms=[s[2] for s in sm if s[1]==MAIN]
def leaf(st):
    fr=[s for s,mo in st if not s.startswith('0x') and s!='[Broken backtraces]']
    return fr[0][:50] if fr else '?'
by=collections.defaultdict(list)
for g in G: by[g[2]].append(g)
step=int(sys.argv[1])
for c in ['H draft -> passo seguinte','B passagem GPU0->GPU1','D fim alvo -> MTP process','F g92 -> draft']:
    g=[x for x in by[c] if x[3]==step][0]; t0,t1=g[0],g[1]
    print('\n==',c,'step',step,'%.1f us'%((t1-t0)/1e3))
    j0=np.searchsorted(rr[:,1],t0); j1=np.searchsorted(rr[:,0],t1)
    prev=t0
    for j in range(j0,j1+1):
        if j>=len(rr): break
        a,b=rr[j,0],rr[j,1]
        if a>prev+3000: print('   %7.1f  CPU %.1f us'%((prev-t0)/1e3,(a-prev)/1e3))
        x=mc.get(int(rr[j,3])); ann=''
        if x is not None: ann=' [%s %dB]'%({1:'H2D',2:'D2H',8:'D2D',10:'P2P'}[x[5]],x[4])
        print('   %7.1f  %-24s %.1f us%s'%((a-t0)/1e3,nm[j],(b-a)/1e3,ann)); prev=max(prev,b)
    for i in range(np.searchsorted(smt,t0),np.searchsorted(smt,t1)): print('   %7.1f  SAMPLE %s'%((smt[i]-t0)/1e3,leaf(sms[i])))
