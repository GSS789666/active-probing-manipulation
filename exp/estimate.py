"""Cross-fitted potential decisions and conditional gain estimators."""
from decision import *
import pandas as pd
import joblib
R=Path(__file__).resolve().parents[1]/'results'
def features(d,k):return d.filter(regex='^'+k+'[0-9]+$').values
def regress(x,y):
    return ExtraTreesRegressor(**{**OPT,'min_samples_leaf':24,'n_estimators':144}).fit(x,y)
def fit_all(seed=193):
    OPT['random_state']=seed
    d=pd.read_csv(R/'train_features.csv.gz',float_precision='round_trip')
    x,v,t,u=[features(d,k) for k in 'XVTU']
    ok=d.baseplace.values;after=d.centerplace.values;clear=d.centerclear.values
    assert (d.centerprobe.eq(0)&d.offsetprobe.eq(0)).all()
    curves={};summary=[]
    bands=[0.,1.5,3.,4.5]
    for w in bands:
        target=after if w==0 else d.offsetplace.values
        j=np.ones(len(d),bool) if w==0 else d.offset_mm.abs().values<=w
        assert (ok[j]>=target[j]).all()
        survival=target[j].sum()/ok[j].sum()
        summary.append(dict(width=w,train_n=int(j.sum()),feasible=int(ok[j].sum()),retained=int(target[j].sum()),survival=survival))
        curves[w]=dict(j=j,y=target,s=survival)
    folds=np.zeros((len(d),2+2+4))
    for tr,va in KFold(4,shuffle=True,random_state=51).split(x):
        h=fit_heads(x[tr],v[tr],t[tr],clear[tr],after[tr])
        c,cv,m=infer(h,x[va],v[va],t[va])
        folds[va,:4]=np.c_[c,cv,m,h[2].predict_proba(u[va])[:,1]]
        for k,w in enumerate(bands):
            j=tr[curves[w]['j'][tr]]
            folds[va,4+k]=curves[w]['y'][j].sum()/ok[j].sum()
    if seed==193:assert np.allclose(folds[:,0]*folds[:,2],d.oof2)
    models={}
    for k,w in enumerate(bands):
        j=curves[w]['j'];target=curves[w]['y']
        for view in (0,1):
            X=x if not view else np.c_[x,v]
            r=folds[:,view]*folds[:,2+int(w!=0)]
            # With a common prior < 5/6 declining is the unprobed action.
            act=(r>5/6).astype(int)
            D=act*(6*ok-5);P=act*(ok-target)
            assert np.array_equal(D-5*P,ok-(5*act*(1-target)+(1-act)*ok))
            adapted=(5*(1-folds[:,4+k]*r)<r).astype(int)
            models[w,view]=[regress(X[j],z[j]) for z in [D,P,D-5*P,adapted*(6*ok-5),adapted*(ok-target)]]
            if view:models[w,2]=[regress(x[j],z[j]) for z in [D,P]]
    pd.DataFrame(summary).to_csv(R/'training.csv',index=False)
    m=dict(head=fit_heads(x,v,t,clear,after),survival={w:curves[w]['s'] for w in bands},models=models)
    joblib.dump(m,R/('models.joblib' if seed==193 else f'models{seed}.joblib'),compress=2)
    print(summary,flush=True)
if __name__=='__main__':
    import sys
    seeds = [193] if '--primary-only' in sys.argv else [193,37,71,113,241]
    for seed in seeds:fit_all(seed)
