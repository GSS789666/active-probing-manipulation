from placement import *
SETS={'train':(11100000,1536),'test':(11200000,2048),'mix':(11300000,1024)}
SPLITS.update(SETS)
def config(s,i):
    g=design(s,i)
    rng=np.random.default_rng([g['seed'],187])
    lot=int(rng.integers(2)) if s=='mix' else 0
    g.update(k=int(rng.integers(2)),lot=lot,f=int(rng.random() < (.96 if lot else .5)),offset=rng.uniform(-.0045,.0045))
    return g
def sample(g,verify=False):
    m=apparatus(g)
    frames=images(m,g)
    v,d=visual(g,frames)
    h=d[:2].min(0)
    x=np.r_[v[:2].ravel(),h.mean(),h.max(),(h>7).mean(),np.ravel(g['views'][:2])]
    rec={};arrays=dict(X=x,V=v[2])
    for key,off in [('base',None),('center',0.),('offset',g['offset'])]:
        rec[key],a=branch(m,g,off)
        for k,r in a.items():arrays[key+'_'+k]=r
    p=OUT/(g['id']+'.npz');f=FR/p.name
    if verify:
        assert rec==g['outcomes']
        with np.load(p) as old:
            for k,val in arrays.items():assert np.array_equal(old[k],val),k
        assert hashlib.sha256(f.read_bytes()).hexdigest()==g['sha']
        with np.load(f) as old:
            for key,seq in zip(['rgb','z'],zip(*frames)):assert np.array_equal(old[key],np.array(seq))
        return 1
    np.savez_compressed(p,**arrays)
    return dict(**g,outcomes=rec,sha=saveframes(f,frames))
def replay(g):return sample(g,True)
def runset(s,check):
    items=records(s)
    n=SETS[s][1]
    t=time.time()
    with ProcessPoolExecutor(5) as pool:
        if check:
            assert len(items)==n
            for i,g in enumerate(items):
                assert all(g[k]==v for k,v in json.loads(json.dumps(config(s,i))).items())
            assert sum(pool.map(replay,items))==n
            print('verified',s,n,flush=True)
            return
        with (OUT/(s+'.jsonl')).open('a') as f:
            for j,g in enumerate(pool.map(sample,(config(s,i) for i in range(len(items),n))),len(items)+1):
                f.write(json.dumps(g,allow_nan=False)+'\n');f.flush()
                if j%128==0:print(s,j,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    for s in SETS:runset(s,'--check' in sys.argv)
