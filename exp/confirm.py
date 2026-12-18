from estimate import *
from stats import comparisons
def rows(s):
    d=[json.loads(line) for line in (R/(s+'.jsonl')).read_text().splitlines()]
    assert len(d)==(2048 if s=='confirmnew' else 256)
    assert len(set(g['seed'] for g in d))==len(d)
    return d
def masks(x,rank,n=6,stop=False):
    m=np.concatenate([select(rank[i:i+16],x[i:i+16],n) for i in range(0,len(x),16)])
    if stop:m &= rank>1e-10
    return m
def obs(data,mod,key):
    a=np.array([g[key] for g in data]);x=a[:,:37]
    c=mod['head'][0].predict_proba(x)[:,1]
    v=masks(c,-abs(c-.5))
    u=c.copy();u[v]=mod['head'][1].predict_proba(a[v])[:,1]
    return a,c,v,u
def schedule(mod,a,c,v,u,w):
    n=len(w);s=np.empty((n,5));early=np.empty(n)
    for k in mod['survival']:
        for view in (0,1):
            j=(w==k)&(v==view)
            if not j.any():continue
            # planned V can affect the early expected gain but the frame is hidden.
            xx=a[j] if view else a[j,:37]
            s[j]=np.stack([r.predict(xx) for r in mod['models'][k,view]],1)
            e=mod['models'][k,2*view]
            early[j]=e[0].predict(a[j,:37])-5*e[1].predict(a[j,:37])
    d,p,net,ad,ap=s.T
    rank=d-5*p
    survival=np.array([mod['survival'][k] for k in w])
    options=dict(initial=masks(c,c),late=masks(u,u),early=masks(c,early),net=masks(u,net),decision=masks(u,d),
        split=masks(u,rank),split_stop=masks(u,rank,stop=True),net_stop=masks(u,net,stop=True),
        gate=masks(u,u-2*(w>1.5)),gate_stop=masks(u,(u-5/6)*(w<=1.5),stop=True),
        update=masks(u,ad-5*ap),update_stop=masks(u,ad-5*ap,stop=True),
        late_update=masks(u,u),wait=np.zeros(n,bool))
    return options,survival
def evaluate(t,c,h,y,z,hit,ret):
    # no probe implies declining since the common training prior is below 5/6
    probe_score=c*h
    a=t&(5*(1-ret*probe_score)<probe_score)
    fail=a*(1-z);miss=(~a)*y;loss=5*fail+miss+5*t*hit
    D=a*(6*y-5);P=a*(y-z)
    assert np.array_equal(y-loss,D-5*P-5*t*hit)
    return dict(loss=loss,fail=fail,miss=miss,attempt=a*1,success=a*z,D=D,P=P,hit=t*hit,touch=t*1)
def matrix(data,key):return np.array([g[key] for g in data])
def main(s,mod):
    data=rows(s);w=np.array([g['width'] for g in data]);n=len(w)
    assert (np.sort(w.reshape(-1,16),axis=1)==np.repeat([0,1.5,3,4.5],4)).all()
    a,c,v,u=obs(data,mod,'nominal')
    options,ret=schedule(mod,a,c,v,u,w)
    a[~v,37:]=np.nan
    check,_=schedule(mod,a,c,v,u,w)
    assert all(np.array_equal(options[k],check[k]) for k in options)
    ori=matrix(data,'base');t=matrix(data,'assigned')
    h=mod['head'][2].predict_proba(t[:,9:])[:,1]
    assert len(ori)==n and np.isfinite(t).all()
    b=[]
    for k,chosen in options.items():
        assert (chosen.reshape(-1,16).sum(1)<=6).all()
        if k!='wait' and 'stop' not in k:assert int(chosen.sum())==6*n//16
        e=evaluate(chosen,u,np.where(chosen,h,0.),ori[:,1],t[:,1],t[:,4],ret if 'update' in k else 1.)
        b.append(pd.DataFrame(e).assign(method=k,job=np.arange(n),queue=np.arange(n)//16,width=w,view=v*1))
    p=pd.concat(b,ignore_index=True)
    p.to_csv(R/(s+'_decisions.csv.gz'),index=False)
    q=p.groupby(['queue','method']).loss.mean().unstack()
    q.to_csv(R/(s+'_queues.csv'))
    z=p.groupby('method')[['loss','fail','miss','success','attempt','D','P','hit','touch']].sum()
    z['avg']=z.loss/n;z['sd']=q.std()
    z.to_csv(R/(s+'_summary.csv'))
    print(s,z.round(4).to_string(),flush=True)
    p.groupby(['method','width'])[['touch','success','fail','miss','loss']].mean().to_csv(R/(s+'_bands.csv'))
    r=comparisons({k:q.split-q[k] for k in ('late','net','early')})
    r.to_csv(R/(s+'_tests.csv'),index=False);print(r.round(5).to_string(),flush=True)
    comparisons({k:q.split-q[k] for k in ('gate','decision','split_stop','update','update_stop','gate_stop','wait')}).to_csv(R/(s+'_secondary.csv'),index=False)
def mechanism(mod):
    data=rows('confirmnew')[:512];n=len(data)
    ori=matrix(data,'base');center=matrix(data,'center')
    grid=[];counts=[];tests={}
    for key in ['mask0','mask1','mask2','nominal']:
        a,c,v,u=obs(data,mod,key)
        early=masks(c,c);late=masks(u,u)
        scores={}
        for name,mask in [('early',early),('late',late)]:
            h=mod['head'][2].predict_proba(center[:,9:])[:,1]
            r=evaluate(mask,u,h,ori[:,1],center[:,1],center[:,4],1.)
            scores[name]=r['loss'].reshape(-1,16).mean(1)
        tests[key]=scores['late']-scores['early']
        counts.append(dict(condition=key,low_support=np.mean(a[:,[0,15]].max(1)<4),replacements=int((late&~early).sum()),
            early=scores['early'].mean(),late=scores['late'].mean(),delta=tests[key].mean()))
    tests['two_minus_zero']=tests['mask2']-tests['mask0']
    pd.DataFrame(counts).to_csv(R/'visibility.csv',index=False)
    comparisons(tests).to_csv(R/'visibility_tests.csv',index=False)
    out=[]
    for off in range(-9,10):
        target=center if off==0 else np.array([g['sweep'][off+9-int(off>0)] for g in data])
        h=mod['head'][2].predict_proba(target[:,9:])[:,1]
        for name,mask in [('early',early),('late',late)]:
            z=evaluate(mask,u,h,ori[:,1],target[:,1],target[:,4],1.)
            frame=pd.DataFrame(z).assign(lost_placement=ori[:,1]*(1-target[:,1]),lost_lift=ori[:,0]*(1-target[:,0]),
                     queue=np.arange(n)//16,feasible=ori[:,1],rail=target[:,3])
            out.append(frame.groupby('queue').sum().assign(offset=off*.5,method=name).reset_index())
    result=pd.concat(out,ignore_index=True)
    result.to_csv(R/'sweep_queues.csv',index=False)
    table=result.groupby(['method',result.offset.abs()]).sum().drop(columns=['queue','offset'])
    table.loc[(slice(None),slice(.5,None)),:]=table.loc[(slice(None),slice(.5,None)),:]/2
    table.to_csv(R/'sweep.csv')
    curves={}
    for mm,z in result.groupby(result.offset.abs()):
        q=z.groupby(['queue','method']).loss.mean().unstack()/16
        curves[str(mm)]=q.late-q.early
    comparisons(curves).to_csv(R/'sweep_tests.csv',index=False)
if __name__=='__main__':
    m=joblib.load(R/'models.joblib')
    for s in ['devnew','confirmnew']:main(s,m)
    mechanism(m)
