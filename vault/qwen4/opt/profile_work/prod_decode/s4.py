import numpy as np, pickle, collections
sm=pickle.load(open('samples.pkl','rb'))
A=13422459767; Z=14672098511; MAIN=311979866308217
rows,good,starts=pickle.load(open('steps.pkl','rb'))
G=pickle.load(open('gaps.pkl','rb'))
w=[s for s in sm if A<=s[0]<Z and s[1]==MAIN]
per=(Z-A)/len(w)/1e6
print('sample period ms %.3f'%per)
def cat(st):
    names=[s for s,mo in st]; mods=[mo for s,mo in st]
    j=' '.join(names)
    if '_M_fill_append' in j: return 'kpool_state rep_gen.resize (fill 4 MB)'
    if 'memset' in j and not any('libcuda' in m for m in mods[:3]): return 'memset (is_rep/kpool/graph)'
    if 'set_input_kpool' in j or 'kpool_layout' in j: return 'set_input_kpool/kpool_layout'
    if any(x in j for x in ('gallocr','sched_split_graph','format_name','build_','graph_result','ggml_graph','hybrid_context','output_reserve','ggml_is_','ggml_new','ggml_view')): return 'grafo: build/split/alloc'
    if any(x in j for x in ('server_','common_','sampler')): return 'server/common/sampler'
    if any(x in j for x in ('StreamSynchronize','clock_gettime')): return 'cudaStreamSynchronize (espera)'
    if any(x in j for x in ('Memcpy','HtoD','DtoH')): return 'cudaMemcpyAsync'
    if any(x in j for x in ('GraphLaunch','graph_launch','LaunchKernel','cuLaunch')): return 'launch (grafo/kernel)'
    if any('libcuda' in m or 'libcudart' in m or 'cupti' in m or 'ToolsInj' in m for m in mods): return 'outra API CUDA/CUPTI'
    if any('kallsyms' in m for m in mods): return 'kernel do SO'
    if any('libllama' in m or 'libggml' in m for m in mods): return 'outro libllama/ggml'
    return 'não resolvido'
smt=np.array([s[0] for s in w])
by=collections.defaultdict(list)
for g in G: by[g[2]].append(g)
n=len(good)
tab={}
for c in sorted(by):
    cc=collections.Counter()
    for t0,t1,_,_ in by[c]:
        for i in range(np.searchsorted(smt,t0),np.searchsorted(smt,t1)): cc[cat(w[i][2])]+=1
    tab[c]=cc
    if sum(cc.values())<5: continue
    print('\n==',c,'amostras',sum(cc.values()),'≈ %.3f ms/passo'%(sum(cc.values())*per/n))
    for k,v in cc.most_common(): print('   %-42s %3d  %.3f ms/passo'%(k,v,v*per/n))
# whole window: all samples
cc=collections.Counter(cat(s[2]) for s in w)
print('\n== janela inteira',len(w))
for k,v in cc.most_common(): print('   %-42s %4d  %.3f ms/passo'%(k,v,v*per/len(rows)))
