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
rr=np.array(keep)
nm=[S[x[4]].split('_v')[0] for x in rr]
def hc(n):
    if n=='cudaStreamSynchronize': return 'StreamSync'
    if n=='cudaEventSynchronize': return 'EventSync'
    if 'Memcpy' in n: return n
    if n in('cudaGraphLaunch',): return n
    if 'LaunchKernel' in n: return 'kernel launch'
    if 'Graph' in n or 'Capture' in n: return 'graph mgmt'
    return 'other api'
hcat=np.array([hc(n) for n in nm])
H={h:union(rr[hcat==h][:,:2]) for h in set(hcat)}; api=union(rr[:,:2])
sm=pickle.load(open('samples.pkl','rb'))
smt=np.array([s[0] for s in sm if s[1]==MAIN]); sms=[s[2] for s in sm if s[1]==MAIN]
def leaf(st):
    fr=[s for s,mo in st if not s.startswith('0x') and s not in('[Broken backtraces]',)]
    mods=[mo.split('/')[-1] for s,mo in st if mo not in('[Unknown]','[Broken backtraces]')]
    return (fr[0][:70] if fr else '?'), (mods[0] if mods else '?')
n=len(good)
corr={int(x[3]):i for i,x in enumerate(rr)}
kd=k[k[:,0]>=A-1000]
kbystart={}
by=collections.defaultdict(list)
for g in G: by[g[2]].append(g)
for c in ['B passagem GPU0->GPU1','D fim alvo -> MTP process','F g92 -> draft','H draft -> passo seguinte']:
    gs=by[c]; iv=np.array([(g[0],g[1]) for g in gs],dtype=np.int64)
    tot=(iv[:,1]-iv[:,0]).sum()
    o={h:overlap_per_interval(iv,H[h]).sum() for h in H}; o['CPU (fora da API)']=tot-overlap_per_interval(iv,api).sum()
    print('\n==',c,'%.3f ms/passo'%(tot/n/1e6))
    print('  ',', '.join('%s %.3f'%(h,v/n/1e6) for h,v in sorted(o.items(),key=lambda t:-t[1]) if v>0))
    # api calls inside gaps: count and time per step
    cc=collections.Counter(); ct=collections.Counter()
    for t0,t1,_,_ in gs:
        j0=np.searchsorted(rr[:,1],t0); j1=np.searchsorted(rr[:,0],t1)
        for j in range(j0,j1):
            a=max(rr[j,0],t0); b=min(rr[j,1],t1)
            if b>a: cc[nm[j]]+=1; ct[nm[j]]+=b-a
    print('   calls/passo:',', '.join('%s %.1f (%.3f ms)'%(x,cc[x]/n,ct[x]/n/1e6) for x,_ in ct.most_common(10)))
    # samples in gaps outside api
    sc=collections.Counter(); sall=collections.Counter()
    for t0,t1,_,_ in gs:
        i0=np.searchsorted(smt,t0); i1=np.searchsorted(smt,t1)
        for i in range(i0,i1): f,mo=leaf(sms[i]); sall[(f,mo)]+=1
    print('   amostras (%d):'%sum(sall.values()),'; '.join('%s[%s] %d'%(f,mo,v) for (f,mo),v in sall.most_common(14)))
    # bracketing: API call in progress/ending at gap start, and call that launched first kernel after gap
    st=collections.Counter(); en=collections.Counter()
    for t0,t1,_,_ in gs:
        j=np.searchsorted(rr[:,0],t0)-1
        # call covering t0 or the first call ending after t0
        jj=np.searchsorted(rr[:,1],t0)
        st[nm[jj]]+=1
        kk=kd[kd[:,0]==t1]
        if len(kk):
            cid=int(kk[0,6]); jx=corr.get(cid)
            en[nm[jx] if jx is not None else '?']+=1
    print('   começa (chamada em curso/1ª a terminar após o início):',st.most_common(3))
    print('   termina (chamada que lançou o 1º kernel):',en.most_common(3))
# per step API counts (good steps)
cnt=collections.Counter(); tt=collections.Counter()
s0=good[0][1]; s1=good[-1][2]
allr=r[(r[:,0]>=s0)&(r[:,0]<s1)]
for x in allr: q=S[x[4]].split('_v')[0]; cnt[q]+=1; tt[q]+=x[1]-x[0]
nst=len([x for x in rows if s0<=x[1]<s1])
print('\nAPI per step (%d steps incl irregular):'%nst)
for q,v in cnt.most_common(22): print('  %-34s %6.2f/passo %8.3f ms/passo'%(q,v/nst,tt[q]/nst/1e6))
