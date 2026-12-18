"""Independent job-level and trajectory checks, plus explicitly exploratory diagnostics."""
from assessment import *
from newtrial import config,apparatus,branch,ProcessPoolExecutor
def replay(args):
    i,row=args;g=config('revision',i)
    assert row['seed']==g['seed'] and g['offset']*1000==row['uniform']
    count=0
    for j,gap in enumerate((92,94,98)):
        mc=apparatus(g,gap)
        assert abs((mc.geom('rail1').pos[1]-mc.geom('rail0').pos[1]-.010)*1000-gap)<1e-8
        for arm,off in [('base',None),('center',0.),('wide',g['offset']),('mixed',g['offset']*row['width']/4.5)]:
            if arm=='mixed' and row['width']==4.5:off=g['offset']
            v=row[arm];a,t=branch(mc,g,off);p=a['drop']
            rail,hit,dx,dy,dz,tilt=v['gaps'][j]
            assert a['lift']==v['lift'] and (rail>=0)==bool(p['rail']) and hit==p['hit']
            assert a['place']==int(v['lift'] and not hit and abs(dx)<=.003 and abs(dy)<=.002 and abs(dz)<.001 and tilt>.998)
            assert np.allclose([dx,dy+.19,dz+.036,tilt],[*p['pos'],p['tilt']],rtol=0,atol=1.e-10),(i,arm,row['width'],gap,dx,dy,dz,tilt,p)
            if arm!='base':assert np.allclose(t['touch'],v['touch'],atol=1.e-10,rtol=0)
            count+=1
    return count
def main():
    data=[json.loads(i) for i in (R/'revision.jsonl').read_text().splitlines()]
    assert len(data)==4096 and len(set(v['seed'] for v in data))==4096
    m=joblib.load(R/'models.joblib');c,v,u,w,o,s=analyze(data,m)
    b=[r['base'] for r in data];a=[r['mixed'] for r in data]
    y=states(b,94,2)[0];z=states(a,94,2)[0];h=probe(a,m)
    p=pd.read_csv(R/'decisions.csv.gz');q=pd.read_csv(R/'queues.csv')
    for key,row in p.groupby('method'):
        t=row.touch.to_numpy(bool)
        sc=s if 'update' in key else 1
        attempt=t&(u*h>5/(5*sc+1))
        assert np.array_equal(attempt,row.attempt)
        assert np.all(row.hit==0)
        loss=5*attempt*(1-z)+(~attempt)*y
        assert np.array_equal(loss,row.loss) and np.array_equal(loss,y-row.D+5*row.P)
        assert np.array_equal(attempt,row.screened.astype(bool)&attempt)
        assert np.allclose(group_mean(loss),q[key])
    for key,x in [('early_analytic',c),('late_analytic',u)]:
        pick=masks(x,m['head'][3]*((1+5*s)*x-5)*(x>5/6))
        if key=='late_analytic':assert np.array_equal(pick,o['analytic'])
        stat=ev(pick,u,h,y,z,a)
        q[key]=group_mean(stat['loss'])
    t=comparisons(dict(analysis=q.late_analytic-q.early_analytic))
    t['early']=q.early_analytic.mean();t['late']=q.late_analytic.mean()
    write(t,'exploratory_timing')
    print(t.to_string(index=False),flush=True)
    broad=[r['wide'] for r in data];mid=states(broad,94,2);wide=states(broad,98,2)
    rows=[]
    for a0,b0 in [(0,0),(0,1),(1,0),(1,1)]:
        j=(y==1)&(mid[0]==a0)&(wide[0]==b0)
        rows.append(dict(pass94=a0,pass98=b0,n=j.sum(),rail94=(mid[2][j]>=0).sum(),rail98=(wide[2][j]>=0).sum(),only_y98=((wide[1][j])&(wide[0][j]==0)).sum()))
    print(rows,flush=True);write(rows,'gap_pairs')
    ids=np.random.default_rng(233).choice(np.arange(16,4096),256,replace=False)
    import os
    with ProcessPoolExecutor(int(os.environ.get('SIM_WORKERS', '10'))) as pool:
        n=sum(pool.map(replay,[(int(i),data[i]) for i in ids]))
    (R/'verification.json').write_text(json.dumps(dict(jobs=len(data),policy_rows=len(p),reintegrated=n,indices=ids.tolist())))
    print('Checks passed',n)
if __name__=='__main__':main()
