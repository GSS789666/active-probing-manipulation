from physics import *
from vision import observe,draw
SPLITS={'confirm':(9600000,512),'mix':(9700000,512),'stress':(9800000,320),'smoke':(9100000,16),'train':(9200000,256),'dev':(9300000,128),'test':(9400000,384),'shift':(9500000,320)}
SPLITS.update(aligned=(9800000,320),challenge=(9900000,512))
def design(s,i):
    if s=='aligned':
        return dict(design('stress',i),id=f'aligned{i:04d}',offset=0.)
    seed=SPLITS[s][0]+i
    ident=f'{s}{i:04d}'
    if s=='challenge':s='stress'
    r=np.random.default_rng(seed)
    side=int(r.choice([-1,1]));x=side*r.uniform(.055,.061)
    a=r.uniform(23,30,2)*[-1,1];z=r.uniform(.37,.48,2)
    views=[(v,h) for v,h in zip(a,z)]+[(v,h+.52) for v,h in zip(a,z)]
    mode=int(r.integers(3))
    if mode==0:slots=[x,x]
    elif mode==1:slots=[x,-x][::side]
    else:slots=r.uniform(-.082,.082,2).tolist()
    ood=s in ('shift','stress')
    if ood:slots=r.uniform(-.08,.08,2).tolist()
    return dict(offset=float(np.random.default_rng([seed,903]).uniform(-.0045,.0045)) if s=='stress' else 0.,seed=seed,id=ident,task='jam',x=x,dy=r.uniform(-.011,.011),
        rad=r.uniform(.006,.011),kind='box' if (ood or r.random()<.30) else 'cylinder',
        mu=.65,mass=r.uniform(.135,.30) if not ood else r.uniform(.14,.34),
        friction=[r.uniform(.035,.098),r.uniform(.17,.55)] if not ood else [r.uniform(.046,.12),r.uniform(.115,.40)],
        tops=[r.uniform(.029,.0445),r.uniform(.049,.079)] if not ood else [r.uniform(.037,.0459),r.uniform(.0461,.062)],
        views=views,slots=slots,half=r.uniform(.022,.048,2).tolist(),rho=float(r.choice([0.,.95])),noisy=ood)
def images(m,g):
    d=reset(m);d.qpos[-4:]=[.62,0,-.088,.088]
    for j in [0,1]:
        d.mocap_pos[j]=pose(*g['views'][j])[0]*.68+[.32*g['slots'][j],0,.016]
    v=int(g['views'][1][1]>g['views'][0][1])
    with mj.Renderer(m,SIZE,SIZE) as renderer:
        return [render(m,d,renderer,g['views'][a]) for a in [0,1,2+v]]
def visual(g,frames):
    v=int(g['views'][1][1]>g['views'][0][1]);h=[];ds=[]
    for t,((rgb,z),a) in enumerate(zip(frames,[0,1,2+v])):
        fr=draw(rgb,z,g['views'][a],g['seed'],t)
        st,d,_=observe(fr,g['seed'],t,g['rho'],False,0.)
        h.append(st);ds.append(d)
    return np.array(h),np.array(ds)
def records(s):
    f=OUT/(s+'.jsonl')
    return [json.loads(v) for v in f.read_text().splitlines()] if f.exists() else []
