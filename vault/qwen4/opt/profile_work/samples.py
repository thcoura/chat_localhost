import sqlite3, pickle, collections
c=sqlite3.connect('$MODELS_DIR/qwen4/nsys/fork_gen_121k.sqlite')
S=dict(c.execute('select id,value from StringIds'))
ev={i:(t,tid) for i,t,tid in c.execute('select id,start,globalTid from COMPOSITE_EVENTS')}
st=collections.defaultdict(list)
for i,sym,mod,dep in c.execute('select id,symbol,module,stackDepth from SAMPLING_CALLCHAINS order by id,stackDepth'):
    st[i].append((S.get(sym,'?'),S.get(mod,'?')))
out=[(ev[i][0],ev[i][1],st[i]) for i in ev]
out.sort()
pickle.dump(out,open('fork_samples.pkl','wb'))
print(len(out))
