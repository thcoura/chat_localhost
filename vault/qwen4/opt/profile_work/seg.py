import numpy as np, pickle, sys
d=np.load(sys.argv[1]); S=pickle.load(open(sys.argv[1]+'.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
a=int(float(sys.argv[2])*1e9); z=a+int(float(sys.argv[3])*1e6); tol=int(sys.argv[4]) if len(sys.argv)>4 else 30000
ev=[]
for dev in (0,1):
    kk=k[(k[:,0]>=a)&(k[:,0]<z)&(k[:,2]==dev)]
    seg=None
    for x in kk:
        if seg and x[0]-seg[1]<tol:
            seg[1]=max(seg[1],x[1]); seg[3]+=1; seg[5]=S[x[4]][:45]; seg[6]+=x[1]-x[0]; continue
        if seg: ev.append(tuple(seg))
        seg=[x[0],x[1],'GPU%d'%dev,1,S[x[4]][:45],S[x[4]][:45],x[1]-x[0]]
    if seg: ev.append(tuple(seg))
mm=m[(m[:,0]>=a)&(m[:,0]<z)]
for x in mm:
    if x[4]>=100000 or x[5] in (1,2,10): ev.append((x[0],x[1],'CP%d'%x[2],{1:'H2D',2:'D2H',8:'D2D',10:'P2P'}[x[5]],'%dB'%x[4],'',0))
rr=r[(r[:,0]>=a)&(r[:,0]<z)]
for x in rr:
    n=S[x[4]]
    if 'Synchronize' in n or 'Graph' in n and 'Launch' in n or (x[1]-x[0])>100_000: ev.append((x[0],x[1],'HOST',n,'','',0))
ev.sort()
for e in ev:
    if e[2].startswith('GPU'):
        print('%9.3f %8.3f %-5s n=%d busy=%.3f %s -> %s'%((e[0]-a)/1e6,(e[1]-e[0])/1e6,e[2],e[3],e[6]/1e6,e[4],e[5]))
    else: print('%9.3f %8.3f %-5s %s %s'%((e[0]-a)/1e6,(e[1]-e[0])/1e6,e[2],e[3],e[4]))
