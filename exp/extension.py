from generate import *
R=ROOT/'results'
SPLITS.update(devnew=(12100000,256),confirmnew=(12200000,2048))
def prepare(s,i):
    g=config(s,i)
    w=1.5*(np.random.default_rng([SPLITS[s][0],i//16,918]).permutation(16)[i%16]%4)
    return dict(g,width=w,offset=g['offset']*w/4.5)
def obs(g,m):
    frames=images(m,g)
    v,d=visual(g,frames);h=d[:2].min(0)
    return np.r_[v[:2].ravel(),h.mean(),h.max(),(h>7).mean(),np.ravel(g['views'][:2]),v[2]]
def runjob(g):
    m=apparatus(g)
    row=dict(seed=g['seed'],width=g['width'],offset=g['offset']*1000,k=g['k'],f=g['f'])
    row['nominal']=obs(g,m).tolist()
    for key,off in [('base',None),('center',0.),('assigned',g['offset'])]:
        if key=='assigned' and off==0:row[key]=row['center'];continue
        row[key]=trial(m,g,off)
    if 12200000<=g['seed']<12200512:
        sgn=int(np.random.default_rng([g['seed'],923]).integers(2))
        x=g['x']
        for n in range(3):
            loc=[-x,-x] if n==0 else ([x,-x][::1-2*sgn] if n==1 else [x,x])
            row['mask'+str(n)]=obs(dict(g,slots=loc),m).tolist()
        row['sweep']=[trial(m,g,float(off)*.0005) for off in range(-9,10) if off]
    return row
def trial(m,g,off):
    o,a=branch(m,g,off);p=o['drop']
    return [o['lift'],o['place'],1-o['pick']['hit'],p['rail'],o.get('probe',{}).get('hit',0),*p['pos'],p['tilt'],*a.get('touch',[])]
def gen(s):
    file=R/(s+'.jsonl')
    count=len(file.read_text().splitlines()) if file.exists() else 0
    start=time.time()
    with ProcessPoolExecutor(6) as pool,file.open('a') as f:
        for i,row in enumerate(pool.map(runjob,(prepare(s,i) for i in range(count,SPLITS[s][1]))),count+1):
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
            if i%64==0:print(s,i,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    R.mkdir(exist_ok=True)
    for s in ['devnew','confirmnew']:gen(s)
