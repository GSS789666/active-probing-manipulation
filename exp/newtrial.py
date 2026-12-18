"""Paired receiving fixtures. No policy is evaluated during data generation."""
from extension import *
from pathlib import Path
import os
SPLITS['revision']=(13200000,4096)
GAPS=(92,94,98)
def transfer(m,d):
    pads={m.geom(t).id for t in ['pad0','pad1']}
    rails={m.geom(t).id for t in ['rail0','rail1']}
    pin=m.geom('fixture').id;obj=m.geom('base').id
    first=-1;strike=0
    for i,control in enumerate(MOTION):
        d.ctrl[:]=control
        mj.mj_step(m,d)
        for c in d.contact:
            a,b=c.geom
            if first<0 and ((a in rails and b==obj) or (b in rails and a==obj)):first=i
            if (a in pads and b==pin) or (b in pads and a==pin):strike=1
    x,y,z=d.qpos[:3]
    assert np.isfinite(d.qpos).all()
    return [first,strike,x,y-DEST,z-.036,1-2*(d.qpos[4]**2+d.qpos[5]**2)]
def motion(models,g,off,check):
    m=models[1]
    d=mj.MjData(m);d.qpos[-4:]=FINAL[0];d.ctrl[:4]=FINAL[0]
    mj.mj_forward(m,d);hit=0;h=[]
    if off is not None:
        cmd=pack(PROBE);cmd[:,2:4]+=off*((.088-PROBE[:,3])/.043)[:,None]
        p,t=stage(m,d,cmd);hit=p['hit'];assert not p['rail']
        h=tactile(t[:,:18],g['seed'],g['noisy'])[0].tolist()
    residual=d.qpos[:3].tolist()
    p,t=stage(m,d,pack(FINAL));assert not p['rail']
    lift=int(not p['hit'] and p['held']>=95)
    spec=mj.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mj.mj_stateSize(m,spec));mj.mj_getState(m,d,state,spec)
    dest=[]
    for mc in models:
        b=mj.MjData(mc);mj.mj_setState(mc,b,state,spec)
        e=transfer(mc,b);dest.append(e)
        if check:
            rec,raw=branch(mc,g,off)
            a=rec['drop']
            assert lift==rec['lift'] and (e[0]>=0)==bool(a['rail']) and e[1]==a['hit']
            assert np.allclose([e[2],e[3]+DEST,e[4]+.036,e[5]],[*a['pos'],a['tilt']],rtol=0,atol=1.e-10)
            if h:assert np.allclose(h,raw['touch'],atol=1e-10,rtol=0)
    return dict(lift=lift,free=1-p['hit'],strike=hit,residual=residual,touch=h,gaps=dest)
def job(i):
    g=config('revision',i);models=[apparatus(g,a) for a in GAPS]
    w=1.5*(np.random.default_rng([13200000,i//16,918]).permutation(16)[i%16]%4)
    r=dict(seed=g['seed'],width=w,uniform=g['offset']*1000,X=obs(g,models[1]).tolist())
    for name,off in [('base',None),('center',0.),('wide',g['offset'])]:
        r[name]=motion(models,g,off,i<16)
    r['mixed']=r['center'] if w==0 else r['wide'] if w==4.5 else motion(models,g,g['offset']*w/4.5,i<16)
    if i<256:r['scan']=[motion(models,g,j*.0005,False) if j else r['center'] for j in range(-9,10)]
    return r
def generate():
    R.mkdir(exist_ok=True)
    file=R/'revision.jsonl';n=SPLITS['revision'][1]
    start=len(file.read_text().splitlines()) if file.exists() else 0
    t=time.time()
    with ProcessPoolExecutor(int(os.environ.get('SIM_WORKERS','12'))) as pool,file.open('a') as f:
        for i,row in enumerate(pool.map(job,range(start,n)),start+1):
            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');f.flush()
            if i%64==0 or i in [1,16]:print(i,round(time.time()-t,1),flush=True)
if __name__=='__main__':generate()
