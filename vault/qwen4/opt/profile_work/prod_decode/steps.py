import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
A=13422459767; Z=14672098511; MAIN=311979866308217
kd=k[k[:,0]>=A-1000]
T0=set(range(50,72)); T1=set(range(74,90))
g50=kd[kd[:,8]==50]
starts=g50[np.r_[True,np.diff(g50[:,0])>2_000_000],0]
cyc=np.diff(starts)
print('steps',len(starts)-1,'cycle median %.3f mean %.3f'%(np.median(cyc)/1e6,cyc.mean()/1e6))
print('cycle outliers (>12ms):',[(i,round(c/1e6,2)) for i,c in enumerate(cyc) if c>12e6])
uall=union(kd[:,:2])
rows=[]
for i in range(len(starts)-1):
    s,e=int(starts[i]),int(starts[i+1])
    w=kd[(kd[:,0]>=s)&(kd[:,0]<e)]
    def sel(mask):
        x=w[mask]; 
        return (int(x[0,0]),int(x[:,1].max()),total(union(x[:,:2])),len(x)) if len(x) else None
    a0=sel((w[:,2]==0)&np.isin(w[:,8],list(T0)))
    a1=sel((w[:,2]==1)&np.isin(w[:,8],list(T1)))
    v=sel(w[:,8]==92); dr=sel(w[:,8]==47); eg=sel(w[:,8]==0)
    q=w[np.array(['(ggml_type)14' in S[y] for y in w[:,4]],dtype=bool)] if len(w) else w
    qv=int(sum(y[1]-y[0] for y in q if y[8]==89)); qd=int(sum(y[1]-y[0] for y in q if y[8]==47))
    rows.append((i,s,e,a0,a1,v,dr,eg,qv,qd))
good=[x for x in rows if all(x[j] is not None for j in (3,4,5,6)) and x[7] is None]
print('regular steps (no eager kernels, all 4 graphs):',len(good),'of',len(rows))
bad=[x[0] for x in rows if x not in good]; print('irregular:',bad)
def arr(f): return np.array([f(x) for x in good],dtype=np.float64)/1e6
cyc=arr(lambda x:x[2]-x[1])
items=[
('alvo GPU0 span (1º kernel g50 → último g71)',arr(lambda x:x[3][1]-x[3][0])),
('  kernel ocupado GPU0',arr(lambda x:x[3][2])),
('passagem GPU0→GPU1 (fim g71 → 1º kernel g74)',arr(lambda x:x[4][0]-x[3][1])),
('alvo GPU1 span (g74 → fim g89)',arr(lambda x:x[4][1]-x[4][0])),
('  kernel ocupado GPU1',arr(lambda x:x[4][2])),
('  dele: cabeça de saída Q6_K ncols=2',arr(lambda x:x[8])),
('fim alvo GPU1 → início MTP process (g92)',arr(lambda x:x[5][0]-x[4][1])),
('MTP process g92 span (2 tokens, sem cabeça)',arr(lambda x:x[5][1]-x[5][0])),
('  kernel ocupado g92',arr(lambda x:x[5][2])),
('fim g92 → início draft g47',arr(lambda x:x[6][0]-x[5][1])),
('draft g47 span',arr(lambda x:x[6][1]-x[6][0])),
('  kernel ocupado g47',arr(lambda x:x[6][2])),
('  dele: cabeça de saída Q6_K ncols=1',arr(lambda x:x[9])),
('fim g47 → início do passo seguinte na GPU0',arr(lambda x:x[2]-x[6][1])),
('ciclo do passo',cyc)]
print('|segmento (ms/passo)|mediana|média|p10|p90|% do ciclo|')
for nm,x in items: print('|%s|%.3f|%.3f|%.3f|%.3f|%.1f%%|'%(nm,np.median(x),x.mean(),np.percentile(x,10),np.percentile(x,90),100*x.mean()/cyc.mean()))
pickle.dump((rows,good,starts),open('steps.pkl','wb'))
# whole-step neither-busy
nb=[]; nbc=[]
mall=union(np.concatenate([kd[:,:2],m[m[:,0]>=A][:,:2]]))
for x in good:
    nb.append(x[2]-x[1]-total(clip(uall,x[1],x[2]))); nbc.append(x[2]-x[1]-total(clip(mall,x[1],x[2])))
nb=np.array(nb)/1e6; nbc=np.array(nbc)/1e6
print('neither GPU kernel: %.3f ms/step (%.1f%%); neither kernel nor copy: %.3f (%.1f%%)'%(nb.mean(),100*nb.mean()/cyc.mean(),nbc.mean(),100*nbc.mean()/cyc.mean()))
