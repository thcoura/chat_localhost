import sqlite3, numpy as np, sys
def load(db):
    c=sqlite3.connect(db)
    S=dict(c.execute('select id,value from StringIds'))
    k=np.array(c.execute('select start,end,deviceId,streamId,demangledName,shortName,correlationId,coalesce(graphNodeId,0),coalesce(graphId,0),coalesce(gridX*gridY*gridZ,0) from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall(),dtype=np.int64)
    m=np.array(c.execute('select start,end,deviceId,streamId,bytes,copyKind,correlationId,coalesce(srcDeviceId,-1),coalesce(dstDeviceId,-1),coalesce(graphNodeId,0) from CUPTI_ACTIVITY_KIND_MEMCPY order by start').fetchall(),dtype=np.int64)
    r=np.array(c.execute('select start,end,globalTid,correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start').fetchall(),dtype=np.int64)
    return c,S,k,m,r
if __name__=='__main__':
    db,out=sys.argv[1],sys.argv[2]
    c,S,k,m,r=load(db)
    np.savez(out,k=k,m=m,r=r)
    import pickle; pickle.dump(S,open(out+'.strings.pkl','wb'))
    print(k.shape,m.shape,r.shape)
