"""One articulated gripper. The pick after the probe continues from the same MjData."""
from camera import *
DT=.002
def ramp(t,l,r):
    u=min(1.,max(0.,(t-l)/(r-l)))
    return u*u*(3-2*u)
def probe(t):
    yaw=np.pi/2*(ramp(t,0,.32)-ramp(t,2.18,2.50))
    z=.106-.105*(ramp(t,.36,.68)-ramp(t,1.81,2.13))+.008*(ramp(t,1.02,1.14)-ramp(t,1.36,1.48))
    w=.088-.043*(ramp(t,.70,.97)-ramp(t,1.51,1.78))
    return z,yaw,-w,w
def final(t):
    z,u,v=targets('jam',t)
    return z,0.,u,v
PROBE=np.array([probe(t*DT) for t in range(1320)])
FINAL=np.array([final(t*DT) for t in range(750)])
def reset(m):
    d=mj.MjData(m);d.qpos[-4:]=FINAL[0];d.ctrl[:4]=FINAL[0]
    mj.mj_forward(m,d);return d
def tactile(trace,seed,noisy=False):
    # Only the two jaw encoders and motor effort at the vertical actuator.
    # No contact ID, object pose, friction value, or motion after probe.
    rng=np.random.default_rng([seed,467])
    assert trace.shape==(264,18)
    amp=2.5 if noisy else 1.
    gap=(trace[:,11]-trace[:,10]-.012)*1000+amp*(rng.normal(0,.15,len(trace))+rng.normal(0,.08))
    effort=trace[:,12]+amp*(rng.normal(0,.16,len(trace))+rng.normal(0,.16))
    baseline=np.median(effort[87:98])
    load=effort-baseline
    data=[]
    for sl in [slice(94,101),slice(104,113),slice(116,124),slice(125,135),slice(139,147)]:
        for v in [gap[sl],load[sl]]:
            data.extend([v.mean(),v.std(),v.min(),v.max()])
    return np.array(data),np.column_stack([gap,effort])

