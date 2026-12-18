"""One articulated transport stage and a physical receiving fixture."""
from data import *
DEST=.19
def apparatus(g,gap=94):
    source=xml(g,g['k'])
    guides=''.join(f'<geom name="rail{i}" type="box" pos="0 {DEST+sgn*(gap+10)/2000} .014" size=".042 .005 .014" rgba=".3 .45 .49 1"/>' for i,sgn in enumerate((-1,1)))
    source=source.replace('<body name="carriage"',guides+'<body name="gantry"><joint name="travel" type="slide" axis="0 1 0" damping="4"/><inertial pos="0 0 0" mass=".25" diaginertia=".004 .004 .004"/><body name="carriage"')
    source=source.replace('</worldbody>','</body></worldbody>').replace('</actuator>','<position joint="travel" kp="12000" kv="170" forcerange="-80 80"/></actuator>')
    m=mj.MjModel.from_xml_string(source)
    for name in ['pad0','pad1']:
        i=m.geom(name).id
        m.geom_priority[i]=1;m.geom_friction[i,0]=g['friction'][g['f']]
    return m
def travel(t):
    y=DEST*ramp(t,0,.70)
    z=.131-.130*(ramp(t,.78,1.30)-ramp(t,1.70,2.06))
    w=.029+.059*ramp(t,1.38,1.66)
    return z,0.,-w,w,y
MOTION=np.array([travel(t*DT) for t in range(1100)])
def pack(x):return np.column_stack((x,np.zeros(len(x))))
def stage(m,d,cmd):
    trace=[];hit=False;both=held=0;rail=False
    pads={m.geom(t).id for t in ['pad0','pad1']}
    rails={m.geom(t).id for t in ['rail0','rail1']}
    pin=m.geom('fixture').id;obj=m.geom('base').id
    for i,control in enumerate(cmd):
        d.ctrl[:]=control
        mj.mj_step(m,d)
        touched=set()
        for c in d.contact:
            a,b=c.geom
            if (a in rails and b==obj) or (b in rails and a==obj):rail=True
            if a not in pads and b not in pads:continue
            if a==pin or b==pin:hit=True
            if a==obj or b==obj:touched.add(a if a in pads else b)
        if len(touched)==2:
            both+=1
            if i>=len(cmd)-100 and d.qpos[2]>.131:held+=1
        if i%5==0:
            trace.append([d.time,*d.qpos[:7],*d.qpos[8:],*d.actuator_force[:4],len(touched),int(hit),d.qpos[7],d.actuator_force[4]])
    assert np.isfinite(d.qpos).all()
    return dict(hit=int(hit),held=held,both=both,rail=int(rail),pos=d.qpos[:3].tolist(),tilt=1-2*(d.qpos[4]**2+d.qpos[5]**2)),np.array(trace)
def branch(m,g,off):
    d=mj.MjData(m);d.qpos[-4:]=FINAL[0];d.ctrl[:4]=FINAL[0]
    mj.mj_forward(m,d);out={};raw={}
    if off is not None:
        cmd=pack(PROBE);cmd[:,2:4]+=off*((.088-PROBE[:,3])/.043)[:,None]
        out['probe'],raw['probe']=stage(m,d,cmd)
        raw['touch'],raw['signal']=tactile(raw['probe'][:,:18],g['seed'],g['noisy'])
    out['pick'],raw['pick']=stage(m,d,pack(FINAL))
    p=out['pick'];out['lift']=int(not p['hit'] and p['held']>=95)
    out['drop'],raw['drop']=stage(m,d,MOTION)
    x,y,z=out['drop']['pos']
    out['place']=int(out['lift'] and not out['drop']['hit'] and abs(y-DEST)<=.002 and abs(x)<=.003 and abs(z-.036)<.001 and out['drop']['tilt']>.998)
    return out,raw
if __name__=='__main__':
    for i in range(8):
        g=dict(design('smoke',i),k=0,f=1);m=apparatus(g)
        for o in [None,0.,.0045]:
            a,b=branch(m,g,o)
            print(i,o,a['lift'],a['place'],a['drop']['rail'],np.round(np.array(a['drop']['pos'])*1000,2),round(a['drop']['tilt'],3))
