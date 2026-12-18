"""Prespecified family and descriptive analyses, based only on archived paired branches."""
from confirm import *
from pathlib import Path
import sys
def states(a,gap,tol):
    k=(92,94,98).index(gap)
    x=np.array([v['gaps'][k] for v in a]);rail,hit,dx,dy,dz,tilt=x.T
    lift=matrix(a,'lift').astype(bool)
    stable=lift&(hit==0)&(abs(dx)<=.003)&(abs(dz)<.001)&(tilt>.998)
    return (stable&(abs(dy)<=tol*.001)).astype(int),stable,rail,dy
def group_mean(values):return values.reshape(-1,16).mean(axis=1)
def analyze(r,m):
    a=matrix(r,'X');w=matrix(r,'width')
    c=m['head'][0].predict_proba(a[:,:37])[:,1];v=masks(c,-abs(c-.5))
    u=c.copy();u[v]=m['head'][1].predict_proba(a[v])[:,1]
    a[~v,37:]=np.nan
    o,s=schedule(m,a,c,v,u,w);pi=m['head'][3]
    b=pi*((1+5*s)*u-5)*(u>5/6)
    o['analytic']=masks(u,b);o['analytic_stop']=masks(u,b,stop=True)
    for k,tie in [('early',c),('split',u)]:
        score=np.zeros(len(w))
        for band in m['survival']:
            for view in (0,1):
                j=(w==band)&(v==view)
                model=m['models'][band,2*view if k=='early' else view]
                xx=a[j] if k=='split' and view else a[j,:37]
                score[j]=model[0].predict(xx)-5*model[1].predict(xx)
        assert np.array_equal(o[k],masks(tie,score))
        o[k+'3']=np.concatenate([select(score[j],tie[j],3,v[j])|select(score[j],tie[j],3,~v[j]) for j in [slice(i,i+16) for i in range(0,len(v),16)]])
    for step in (1,-1):
        alt=schedule(m,a,c,v,u,np.clip(w+step*1.5,0,4.5))[0]
        o['over' if step==1 else 'under']=alt['split']
    return c,v,u,w,o,s
def probe(a,m):
    return m['head'][2].predict_proba(matrix(a,'touch'))[:,1]
def ev(t,u,h,y,z,a,ret=1.):
    return evaluate(t,u,np.where(t,h,0.),y,z,matrix(a,'strike'),ret)
def write(d,name):pd.DataFrame(d).to_csv(R/(name+'.csv'),index=False)
def learn_seeds(r):
    y=states([x['base'] for x in r],94,2)[0];a=[x['mixed'] for x in r];z=states(a,94,2)[0]
    seeds=[]
    for seed in [193,37,71,113,241]:
        mod=joblib.load(R/('models.joblib' if seed==193 else f'models{seed}.joblib'))
        c,v,u,w,o,s=analyze(r,mod);h=probe(a,mod)
        seeds.append(dict(seed=seed,**{k:ev(o[k],u,h,y,z,a)['loss'].mean() for k in ['early','split','analytic','net','late','gate']}))
    write(seeds,'seed_sensitivity')
def calibration(u,h,y,a,z):
    clear=matrix(a,'free')
    cal=[];metrics=[]
    for k,x,t,idx in [('clearance',u,clear,np.ones(len(y),bool)),('handling',h,y,clear==1),('product_direct',u*h,y,clear>=0),('product_after',u*h,z,clear>=0)]:
        for i in range(10):
            j=idx&(np.minimum(9,(x*10).astype(int))==i)
            if j.any():cal.append(dict(target=k,bin=i,n=j.sum(),x=x[j].mean(),y=t[j].mean()))
        near=idx&(abs(x-5/6)<=.05)
        metrics.append(dict(target=k,n=idx.sum(),brier=((x[idx]-t[idx])**2).mean(),near_n=near.sum(),near_score=x[near].mean() if near.any() else np.nan,near_success=t[near].mean() if near.any() else np.nan))
    write(cal,'calibration');write(metrics,'brier')
def main(r,full=True):
    m=joblib.load(R/'models.joblib')
    c,v,u,w,o,s=analyze(r,m);N=len(r)
    direct=[x['base'] for x in r];mixed=[x['mixed'] for x in r]
    y=states(direct,94,2)[0];z=states(mixed,94,2)[0]
    h=probe(mixed,m);calibration(u,h,y,mixed,z)
    rows=[];stats=[];summ={};q={};attr=[];cost=[]
    for key,t in o.items():
        ret=s if 'update' in key else 1.
        a=ev(t,u,h,y,z,mixed,ret)
        assert np.all(t.reshape(-1,16).sum(1)<=6)
        if 'stop' not in key and key!='wait':assert t.sum()==6*N/16
        ct=t&(u>5/6)
        d=ev(ct,u,h,y,z,mixed,ret)
        assert all(np.array_equal(a[i],d[i]) for i in ['attempt','success','miss','fail','loss'])
        q[key]=group_mean(a['loss']);summ[key]=a
        stats.append(dict(method=key,overlap=(t&v).sum(),screened=ct.sum(),avg=a['loss'].mean(),**{k:b.sum() for k,b in a.items()}))
        rows.append(pd.DataFrame(a).assign(method=key,job=np.arange(N),queue=np.arange(N)//16,width=w,view=v*1,screened=ct*1,c0=c,u=u))
        for weight in [1,2,3,4,5,7.5,10,15]:
            cost.append(dict(method=key,weight=weight,loss=(weight*a['fail']+a['miss']).mean()))
    for key in ['early','late','net','analytic','gate']:
        added=o['split']&~o[key];removed=o[key]&~o['split']
        base,alt=summ[key],summ['split'];dif=base['loss']-alt['loss']
        assert np.all(dif[~(added|removed)]==0)
        decision=(alt['D']-base['D']).sum();physical=-5*(alt['P']-base['P']).sum()
        assert decision+physical==dif.sum()
        attr.append(dict(method=key,swaps=added.sum(),added=dif[added].sum(),removed=dif[removed].sum(),decision=decision,physical=physical,total=dif.sum()))
    df=pd.concat(rows,ignore_index=True);df.to_csv(R/'decisions.csv.gz',index=False)
    df.groupby(['method','width'])[['touch','success','fail','miss','screened','loss']].sum().to_csv(R/'bands.csv')
    write(stats,'summary');write(q,'queues');write(attr,'components');write(cost,'cost')
    timing={};mech=[];visual=[];pair=[];scans=[]
    for gap in (92,94,98):
        for tol in (1,2,4):
            y=states(direct,gap,tol)[0]
            for arm in ('center','wide','mixed'):
                a=[d[arm] for d in r];z,stable,rail,dy=states(a,gap,tol)
                h=probe(a,m);lost=(y==1)&(z==0);movement=abs(matrix(a,'residual')[:,1])*1000
                mech.append(dict(gap=gap,tol=tol,arm=arm,feasible=y.sum(),after=z.sum(),lost=lost.sum(),gained=(z>y).sum(),lost_lifts=(lost&(matrix(a,'lift')==0)).sum(),with_rail=(lost&(rail>=0)).sum(),rail_ok=((rail>=0)&(z>0)).sum(),only_y=(lost&stable).sum(),other=(lost&~stable).sum(),shift_median=np.median(movement[y==1]),contact_ms=np.median(2*rail[lost&(rail>=0)]) if (lost&(rail>=0)).any() else np.nan))
                scores={}
                for k in (['initial','late'] if arm!='mixed' else ['early','split','net','analytic','late','gate']):
                    d=ev(o[k],u,h,y,z,a)
                    scores[k]=d
                    visual.append(dict(gap=gap,tol=tol,arm=arm,method=k,avg=d['loss'].mean(),**{n:i.sum() for n,i in d.items()}))
                if arm=='mixed':continue
                l,b=scores['late'],scores['initial']
                delta=l['loss']-b['loss']
                timing[gap,tol,arm]=group_mean(delta)
                enter=o['late']&~o['initial'];leave=o['initial']&~o['late']
                pair.append(dict(gap=gap,tol=tol,arm=arm,delta=delta.mean(),replaced=enter.sum(),added=-delta[enter].sum(),removed=-delta[leave].sum(),D=(l['D']-b['D']).sum(),physical=-5*(l['P']-b['P']).sum(),saving=-delta.sum()))
    write(mech,'mechanism');write(pair,'timing');write(visual,'outcomes')
    interaction=lambda g,t:timing[g,t,'wide']-timing[g,t,'center']
    tests={'interaction94':interaction(94,2),'gap98vs94':interaction(98,2)-interaction(94,2)}
    tests.update({k:q['split']-q[k] for k in ['early','net','analytic']})
    write(tests,'primary_queues');pr=comparisons(tests);write(pr,'primary');print(pr.round(5).to_string(index=False))
    desc={f'Ix{g}_{t}':interaction(g,t) for g in (92,94,98) for t in (1,2,4)}
    desc.update({f'{arm}{g}_{t}':x for (g,t,arm),x in timing.items()})
    desc.update({'overlap':q['split3']-q['early3'],'gate':q['split']-q['gate'],'late':q['split']-q['late']})
    write(comparisons(desc)[['name','mean','low','high','neg','pos']],'descriptive')
    for gap in (92,94,98):
        y=states(direct[:256],gap,2)[0]
        for j in range(19):
            a=[d['scan'][j] for d in r[:256]]
            z,stable,rail,dy=states(a,gap,2)
            scans.append(dict(gap=gap,mm=.5*(j-9),n=y.sum(),residual_mm=np.median(matrix(a,'residual')[y==1,1])*1000,lift=(matrix(a,'lift')*y).sum(),placed=(z*y).sum(),touch=((rail>=0)*y).sum(),only_y=(((z==0)&stable)*y).sum()))
    write(scans,'scan')
    if full:learn_seeds(r)
if __name__=='__main__':
    data=[json.loads(i) for i in (R/'revision.jsonl').read_text().splitlines()]
    assert len(data)==4096 and np.array_equal(matrix(data,'seed'),np.arange(13200000,13204096))
    assert np.all(np.sort(matrix(data,'width').reshape(-1,16))==np.repeat([0,1.5,3,4.5],4))
    main(data,full='--primary-only' not in sys.argv)
