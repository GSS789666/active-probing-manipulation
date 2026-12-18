"""Only observable fields cross the scheduling interface. All arrays are queue-local."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.model_selection import KFold
import json
from pathlib import Path
OPT=json.loads(Path(__file__).with_name('config.yaml').read_text())
def fit_heads(x,v,t,clear,success):
    safe=clear.astype(bool)
    def clf(X,y):return ExtraTreesClassifier(**OPT).fit(X,y)
    return clf(x,clear),clf(np.c_[x,v],clear),clf(t[safe],success[safe]),success[safe].mean()
def infer(h,x,v,t):
    return [model.predict_proba(z)[:,1] for model,z in zip(h[:3],[x,np.c_[x,v],t])]
def fit(x,v,t,clear,ok,after,f):
    scores=np.zeros((len(x),4))
    for tr,va in KFold(4,shuffle=True,random_state=51).split(x):
        h=fit_heads(x[tr],v[tr],t[tr],clear[tr],after[tr])
        c,cv,m=infer(h,x[va],v[va],t[va])
        scores[va]=np.c_[c*h[3],cv*h[3],c*m,cv*m]
    act=scores>5/6
    lost=5*act*(1-np.c_[ok,ok,after,after])+(~act)*ok[:,None]
    # gain from T with V not planned (0), planned but unavailable (1), or read (2)
    y=lost[:,:2]-lost[:,2:]
    def regr(x,y):return ExtraTreesRegressor(**{**OPT,'min_samples_leaf':24,'n_estimators':144}).fit(x,y)
    pri=np.array([after[(clear==1)&(f==k)].mean() for k in (0,1)])
    return dict(h=fit_heads(x,v,t,clear,after),pri=pri,base=regr(x,y),updated=regr(np.c_[x,v],y[:,1])),scores
def R(x):return np.maximum(6*x-5,0.)
def gain(c,pi):return pi*R(c)-R(pi*c)
def select(s,c,n,allowed=None):
    idx=np.arange(len(c))
    if allowed is not None:idx=idx[allowed]
    order=np.lexsort((idx,-c[idx],-np.round(s[idx],12)))
    mask=np.zeros(len(c),bool);mask[idx[order[:n]]]=True
    assert mask.sum()==n
    return mask
def choose_view(c,n):return select(-np.abs(c-.5),c,n)
def first(c,pi,g,v):
    pre=np.where(v,c*(pi-R(pi)),gain(c,pi))
    learned=np.where(v,g[:,1],g[:,0])
    return dict(pre=pre,learned=learned,clear0=c)
def assign(c,pi,g,v,new_c,new_g,k=6):
    # new_c and new_g contain only the observations acquired on the chosen subset.
    early=first(c,pi,g,v)
    u=c.copy();u[v]=new_c
    late=g[:,0].copy();late[v]=new_g
    post=gain(u,pi)
    arms={key:select(val,c,k) for key,val in early.items()}
    arms.update(post=select(post,u,k),clearV=select(u,u,k),learnedV=select(late,u,k))
    if k==6 and v.sum()==6:
        for name,sc,tie in [('pre3',early['pre'],c),('post3',post,u)]:
            arms[name]=select(sc,tie,3,v)|select(sc,tie,3,~v)
    return arms,u
def terminal(clear,pi,mask,measured):
    m=pi.copy();m[mask]=measured
    return (clear*m > 5/6).astype(int)
