import numpy as np,pandas as pd
from scipy.stats import shapiro
def comparisons(dct):
    rows=[]
    for name,x in dct.items():
        a=np.array(x);n=len(a);rng=np.random.default_rng(632)
        boot=rng.choice(a,(10000,n)).mean(1)
        sign=rng.choice([-1,1],(10000,n))@a/n
        rows.append(dict(name=name,n=n,mean=a.mean(),std=a.std(ddof=1),
            low=np.quantile(boot,.025),high=np.quantile(boot,.975),
            neg=int((a<-1e-10).sum()),pos=int((a>1e-10).sum()),
            normal_p=shapiro(a).pvalue if np.ptp(a) else 0,
            p=(1+(abs(sign)>=abs(a.mean())-1e-12).sum())/10001))
    t=pd.DataFrame(rows).sort_values('p')
    t['holm']=(t.p*np.arange(len(t),0,-1)).cummax().clip(upper=1)
    return t.sort_index()
