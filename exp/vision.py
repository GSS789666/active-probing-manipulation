from camera import *
from sensor import draw,bias,plane
from scipy.spatial import cKDTree
def observe(frame,seed,t,rho,lug,x_command):
    (eye,R),rays,depth,labels,jitter=frame
    eps=bias(seed,rho,t)+jitter
    e=eye+eps[3:6]
    p=Rotation.from_rotvec(eps[:3]).as_matrix()@R@(rays*(depth+eps[6]))+e[:,None]
    x,y,z=p
    coeff,mad=plane(x,y,z)
    h=z-(coeff[0]*x+coeff[1]*y+coeff[2])
    eh=e[2]-coeff@[e[0],e[1],1.]
    if lug:
        roi=(abs(x-x_command)<.025)&(abs(y)<.025)
        centers=[x_command]
    else:
        roi=(abs(abs(x)-.058)<.020)&(abs(y)<.025)
        centers=[-.058,.058]
    j=0 if lug else 1
    sel=roi&labels[j]&(h>.004)&(h<.121)
    clean=sel&labels[j+2]
    h0=np.sort(h[clean if clean.sum()>=5 else sel])*1000
    n=len(h0)
    vals=[0.]*5 if n<3 else [h0[-1],h0[-min(4,n)],*np.quantile(h0,[.98,.85,.5])]
    # Trace observed free segments and occupied endpoints at the finger's bottom plane.
    q=np.array([(u+a,b) for u in centers for a in np.linspace(-.011,.011,5) for b in np.linspace(-.016,.016,7)])
    good=h<.043
    f=(eh-.046)/(eh-h[good])
    xy=e[:2,None]+(p[:2,good]-e[:2,None])*f
    xy=xy[:,(abs(xy[0])<.115)&(abs(xy[1])<.067)].T
    dist=np.minimum(cKDTree(xy).query(q)[0],.05) if len(xy) else np.full(len(q),.05)
    # Supplementary visibility from the observed foreground screen itself.
    expected=np.column_stack([q,np.full(len(q),.046)])
    local=(expected-e)@(Rotation.from_rotvec(eps[:3]).as_matrix()@R)
    uv=local[:,:2]/local[:,2,None]
    points=rays[:2].T
    m=(abs(points)<.19).all(1)&(depth<.50)
    blocked=cKDTree(points[m]).query(uv)[0]<.012 if np.any(m) else np.zeros(len(q),bool)
    stats=[n,*vals,sel.sum(),clean.sum(),(h0>50).sum(),(h0>46).sum(),
           dist.mean()*1000,dist.max()*1000,(dist>.007).mean(),blocked.mean(),mad*1000]
    return np.array(stats),dist*1000,blocked
