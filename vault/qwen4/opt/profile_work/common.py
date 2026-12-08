import numpy as np, re, pickle, collections
TYPES={0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',20:'IQ4_NL',21:'IQ3_S',23:'IQ4_XS',30:'BF16'}
def cat(name):
    n=name
    m=re.search(r'\(ggml_type\)(\d+)',n); t=TYPES.get(int(m.group(1)),m.group(1)) if m else ''
    if n.startswith('void mul_mat_q_stream_k_fixup'): return 'MMQ stream-k fixup '+t
    if n.startswith('void mul_mat_q<'):
        mx=re.search(r'mul_mat_q<\(ggml_type\)\d+, \(int\)(\d+)',n).group(1)
        kind='MoE expert' if t in ('IQ3_S','Q4_K','IQ4_XS') and mx=='8' else 'dense/shared'
        return 'MMQ %s %s (x=%s)'%(kind,t,mx)
    if n.startswith('void mul_mat_q_few'): return 'MMQ few '+t
    if 'mul_mat_vec_q_moe' in n: return 'MMVQ MoE expert '+t
    if 'mul_mat_vec_q<' in n: return 'MMVQ dense '+t
    if 'mul_mat_vec_f' in n or 'mul_mat_f<' in n: return 'MMV/MMF float'
    if 'quantize_mmq' in n or 'quantize_q8_1' in n: return 'quantize act q8_1'
    if 'mm_ids_helper' in n or 'moe_weighted_reduction' in n or 'topk_moe' in n: return 'MoE routing/reduce'
    if 'nvjet' in n or 'cutlass' in n or 'cublas' in n or 'gemm' in n.lower(): return 'cuBLAS GEMM'
    if 'dequantize_block' in n: return 'KV q4_0->F16 dequant (FA prep)'
    if 'fwht' in n: return 'Hadamard (fwht)'
    if 'flash_attn_mask_to_sparse' in n: return 'FA sparse-index build'
    if 'flash_attn' in n: return 'FlashAttention'
    if 'gated_delta_net' in n or 'gdn' in n: return 'GDN (gated delta net)'
    if 'ssm_conv' in n or 'im2col' in n: return 'conv (ssm_conv/im2col)'
    if 'lightning_indexer' in n: return 'lightning indexer'
    if 'top_k' in n or 'topk' in n or 'argsort' in n: return 'top-k'
    if 'dsv4_hc' in n: return 'hyper-connection pre/post'
    if 'rms_norm' in n or 'norm_f32' in n: return 'norm'
    if 'rope' in n: return 'rope'
    if 'get_rows' in n: return 'get_rows'
    if 'set_rows' in n or 'cpy' in n or 'concat' in n or 'convert' in n: return 'copy/convert/concat'
    if 'bin_bcast' in n or 'unary' in n or 'scale' in n or 'clamp' in n or 'fill' in n or 'reduce_rows' in n or 'sum' in n: return 'elementwise'
    return 'other'
def union(iv):
    """iv: Nx2 sorted by start -> merged Mx2"""
    if len(iv)==0: return iv.reshape(0,2)
    st=iv[:,0]; en=np.maximum.accumulate(iv[:,1])
    brk=np.nonzero(st[1:]>en[:-1])[0]
    starts=np.concatenate([[st[0]],st[brk+1]]); ends=np.concatenate([en[brk],[en[-1]]])
    return np.stack([starts,ends],1)
def clip(u,a,z):
    u=u[(u[:,1]>a)&(u[:,0]<z)].copy()
    if len(u): u[:,0]=np.maximum(u[:,0],a); u[:,1]=np.minimum(u[:,1],z)
    return u
def complement(u,a,z):
    u=clip(u,a,z)
    if len(u)==0: return np.array([[a,z]])
    s=np.concatenate([[a],u[:,1]]); e=np.concatenate([u[:,0],[z]])
    g=np.stack([s,e],1); return g[g[:,1]>g[:,0]]
def total(u): return int((u[:,1]-u[:,0]).sum()) if len(u) else 0
def intersect(a,b):
    """both merged sorted -> intersection intervals"""
    i=j=0; out=[]
    while i<len(a) and j<len(b):
        lo=max(a[i,0],b[j,0]); hi=min(a[i,1],b[j,1])
        if lo<hi: out.append((lo,hi))
        if a[i,1]<b[j,1]: i+=1
        else: j+=1
    return np.array(out,dtype=np.int64).reshape(-1,2)
def overlap_per_interval(gaps,iv):
    """for each gap, total overlap with merged iv (sorted, non-overlapping). vectorized via cumulative"""
    if len(iv)==0: return np.zeros(len(gaps),dtype=np.int64)
    cum=np.concatenate([[0],np.cumsum(iv[:,1]-iv[:,0])])
    def cover_upto(t):
        # total covered length in (-inf,t]
        idx=np.searchsorted(iv[:,0],t,side='right')-1
        base=cum[np.maximum(idx,0)]
        part=np.where(idx>=0,np.minimum(t,iv[np.maximum(idx,0),1])-iv[np.maximum(idx,0),0],0)
        return np.where(idx>=0,base+np.maximum(part,0),0)
    return cover_upto(gaps[:,1])-cover_upto(gaps[:,0])
