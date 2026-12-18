"""Observed RGB-D only. Angles in degrees, depth in m, statistics in mm."""
from camera import *
from scipy.ndimage import maximum_filter,minimum_filter,binary_erosion
RHO=(0.,.5,.95)
v,u=np.indices((SIZE,SIZE))
f=SIZE/2/np.tan(np.deg2rad(FOV/2))
X=(u-(SIZE-1)/2)/f;Y=(v-(SIZE-1)/2)/f
def bias(seed,rho,t):
    e=np.random.default_rng([seed,541]).normal(size=(3,7))
    b=e[0];c=rho*b+np.sqrt(1-rho*rho)*e[1]
    d=(b+c)*rho/(1+rho)+np.sqrt((1-rho)*(1+2*rho)/(1+rho))*e[2]
    return (b,c,d)[t]*[.003,.003,.002,.003,.003,.002,.003]
def draw(rgb,depth,view,seed,t):
    # All counterfactual poses in step t share a fixed sensor draw.
    rng=np.random.default_rng([seed,612,t])
    z=depth.astype(float)
    edge=maximum_filter(z,3)-minimum_filter(z,3)>.022
    local=rng.standard_normal((16,16)).repeat(16,0).repeat(16,1)
    disp=30/z+.026*local+rng.normal(0,.052,z.shape)
    keep=(local>-.9)&(rng.random(z.shape)>np.where(edge,.76,.045))
    z=np.round(30/np.maximum(np.round(disp*32)/32,.1)+edge*rng.normal(0,.015,z.shape),3)
    ix=keep&(z>.35)&(z<2.1)
    red,green,blue=rgb.astype(float).transpose(2,0,1)
    box=(blue>1.55*green)&(blue>2*red)&(blue>48)
    beam=(red>1.48*green)&(green>1.4*blue)&(red>65)
    labels=np.array([box[ix],beam[ix],binary_erosion(box)[ix],binary_erosion(beam)[ix]])
    return calibrate(view),np.stack([X[ix],Y[ix],np.ones(ix.sum())]),z[ix],labels,rng.normal(0,.0015,7)
def plane(x,y,z):
    # Robust orthogonal-height approximation about the nominal support table.
    i=(abs(x)<.41)&(abs(y)<.27)&(abs(z)<.024)
    w=np.stack([x[i],y[i],np.ones(i.sum())],1)[::3]
    b=z[i][::3]
    if len(b)<70:return np.zeros(3),.02
    fit=np.linalg.lstsq(w,b,rcond=None)[0]
    for _ in range(3):
        delta=abs(w@fit-b)
        k=delta<max(.002,2.8*np.median(delta))
        if k.sum()<50:return np.zeros(3),.02
        fit=np.linalg.lstsq(w[k],b[k],rcond=None)[0]
    return fit,float(np.median(abs(w@fit-b)))
