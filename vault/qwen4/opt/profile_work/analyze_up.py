import numpy as np, pickle, collections, sqlite3
from common import *
DB='$MODELS_DIR/qwen4/nsys/q4_gen_p300k.sqlite'
d=np.load('up.npz'); S=pickle.load(open('up.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']; sy=np.load('up_sync.npz')['sy']
c=sqlite3.connect(DB)
st2dev={s:{1:0,2:1}[cx] for s,cx in c.execute('select streamId,contextId from TARGET_INFO_CUDA_STREAM')}
corr2syncdev={int(x[4]):st2dev.get(int(x[2]),-1) for x in sy if x[3]==3}
tids,cn=np.unique(r[:,2],return_counts=True); MAIN=tids[np.argmax(cn)]
PH={'prefill':(4_730_800_000,96_317_900_000),'decode':(96_648_500_000,int(k[:,1].max()))}
catname={i:cat(S[i]) for i in np.unique(k[:,4])}
rr=r[r[:,2]==MAIN]; keep=[];ce=-1
for x in rr:
    if x[0]<ce: continue
    keep.append(x); ce=x[1]
rr=np.array(keep)
names={i:S[i] for i in np.unique(rr[:,4])}
def hcat(x):
    n=names[x[4]]
    if n.startswith('cudaStreamSynchronize'):
        dv=corr2syncdev.get(int(x[3]),-1); return 'StreamSync(GPU%d stream)'%dv if dv>=0 else 'StreamSync(?)'
    if n.startswith('cudaEventSynchronize'): return 'EventSync'
    if 'Memcpy' in n: return 'cudaMemcpy*'
    if 'Launch' in n: return 'kernel/graph launch'
    if 'Graph' in n or 'Capture' in n: return 'graph mgmt'
    if 'Malloc' in n or 'Free' in n or 'HostRegister' in n: return 'alloc/free/register'
    return 'other CUDA API'
hc=np.array([hcat(x) for x in rr]); HC=sorted(set(hc)); hiv={h:union(rr[hc==h][:,:2]) for h in HC}; api=union(rr[:,:2])
P=print
for ph,(a,z) in PH.items():
    W=z-a; P('\n## UPSTREAM',ph,'%.3f-%.3f s = %.3f s'%(a/1e9,z/1e9,W/1e9))
    U={}
    for dev in (0,1):
        kk=k[(k[:,2]==dev)&(k[:,1]>a)&(k[:,0]<z)]; U[dev]=clip(union(kk[:,:2]),a,z)
    P('|GPU|kernel busy s|%|')
    for dev in (0,1): P('|%d|%.3f|%.1f|'%(dev,total(U[dev])/1e9,100*total(U[dev])/W))
    both=total(intersect(U[0],U[1])); b0=total(U[0]); b1=total(U[1])
    P('|state|s|%|')
    for nm,v in [('both busy',both),('only GPU0',b0-both),('only GPU1',b1-both),('none',W-(b0+b1-both))]: P('|%s|%.3f|%.1f|'%(nm,v/1e9,100*v/W))
    for dev in (0,1):
        kk=k[(k[:,2]==dev)&(k[:,0]>=a)&(k[:,0]<z)]
        cc=collections.Counter(); cnn=collections.Counter()
        for x in kk: cc[catname[x[4]]]+=x[1]-x[0]; cnn[catname[x[4]]]+=1
        tot=sum(cc.values()); P('GPU%d kernel sum %.3f s, %d kernels'%(dev,tot/1e9,len(kk)))
        P('|category|s|%|count|')
        for nm,v in cc.most_common(10): P('|%s|%.3f|%.1f|%d|'%(nm,v/1e9,100*v/tot,cnn[nm]))
        G=complement(U[dev],a,z); gl=G[:,1]-G[:,0]; idle=gl.sum()
        bins=[0,5e3,20e3,100e3,1e6,5e6,20e6,1e12]; lab=['<5us','5-20us','20-100us','0.1-1ms','1-5ms','5-20ms','>20ms']
        P('GPU%d idle %.3f s'%(dev,idle/1e9)); P('|gap class|count|s|% idle|')
        for i in range(len(lab)):
            s=(gl>=bins[i])&(gl<bins[i+1]); P('|%s|%d|%.3f|%.1f|'%(lab[i],s.sum(),gl[s].sum()/1e9,100*gl[s].sum()/idle))
        ov={h:overlap_per_interval(G,hiv[h]).sum() for h in HC}; ov['CPU code (no CUDA API)']=idle-overlap_per_interval(G,api).sum()
        P('|host state during GPU%d idle|s|%%|'%dev)
        for h,v in sorted(ov.items(),key=lambda t:-t[1]):
            if v>1e6: P('|%s|%.3f|%.1f|'%(h,v/1e9,100*v/idle))
        P('other GPU busy during idle: %.1f%%'%(100*overlap_per_interval(G,U[dev^1]).sum()/idle))
    for ck in (1,2,8,10):
        for dv in (0,1):
            mm=m[(m[:,5]==ck)&(m[:,2]==dv)&(m[:,0]>=a)&(m[:,0]<z)]
            if len(mm): P('copy kind %d dev %d: n %d, %.1f MB, %.3f s'%(ck,dv,len(mm),mm[:,4].sum()/1e6,(mm[:,1]-mm[:,0]).sum()/1e9))
    P('host API totals:')
    for h in HC:
        v=total(clip(hiv[h],a,z))
        if v>1e7: P('  %s %.3f s (%.1f%%)'%(h,v/1e9,100*v/W))
# per-ubatch prefill
a,z=PH['prefill']; segs={}
for dev in (0,1):
    kk=k[(k[:,2]==dev)&(k[:,0]>=a)&(k[:,0]<z)]; u=union(kk[:,:2]); g=u[1:,0]-u[:-1,1]; br=np.nonzero(g>3_000_000)[0]
    st=np.concatenate([[u[0,0]],u[br+1,0]]); en=np.concatenate([u[br,1],[u[-1,1]]])
    segs[dev]=np.array([(s_,e_,total(clip(u,s_,e_))) for s_,e_ in zip(st,en)])
    P('dev',dev,'segments',len(st))
s0,s1=segs[0],segs[1]; rows=[]; j=0
for i in range(len(s0)-1):
    while j<len(s1) and s1[j,0]<s0[i,1]: j+=1
    if j>=len(s1): break
    rows.append((s0[i,0],s0[i,1],s0[i,2],s1[j,0],s1[j,1],s1[j,2],s0[i+1,0]))
R=np.array(rows,dtype=np.int64)
cyc=R[:,6]-R[:,0]; g0idle=R[:,6]-R[:,1]; bb=g0idle>np.median(g0idle)*2; sel=~bb
f=lambda x:x/1e6
P('\nupstream per-ubatch (steady n=%d, boundary n=%d)'%(sel.sum(),bb.sum()))
P('|metric ms|median|mean|')
for nm,x in [('cycle',cyc),('GPU0 busy',R[:,2]),('handoff GPU0 end->GPU1 start',R[:,3]-R[:,1]),('GPU1 busy',R[:,5]),('GPU0 idle',g0idle),('GPU1 start->next GPU0 start',R[:,6]-R[:,3])]:
    P('|%s|%.2f|%.2f|'%(nm,f(np.median(x[sel])),f(x[sel].mean())))
P('boundary ubatch GPU0 idle median %.2f ms'%f(np.median(g0idle[bb])))
for lo,hi in [(0,100),(500,600),(1100,1200)]:
    s=np.zeros(len(R),bool); s[lo:hi]=True; s&=sel
    if s.sum(): P('ubatch %d-%d: cycle %.2f GPU0 %.2f GPU1 %.2f'%(lo,hi,f(cyc[s].mean()),f(R[s,2].mean()),f(R[s,5].mean())))
