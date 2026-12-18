"""Post hoc check. Bootstrap the vector of mean contrasts together, keeping within-queue correlations."""
import numpy as np,pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'primary_queues.csv')
x=a.to_numpy()
n=len(x)
mean=x.mean(0)
se=x.std(0,ddof=1)/np.sqrt(n)
rng=np.random.default_rng(814)
v=np.concatenate([((x[rng.integers(0,n,(500,n))].mean(1)-mean)/se) for _ in range(100)])
critical=np.quantile(abs(v).max(1),.95)
df=pd.DataFrame(dict(contrast=a.columns,critical=critical,mean=mean,lo=mean-critical*se,hi=mean+critical*se))
print(df.to_string(index=False))
df.to_csv(r/'simultaneous.csv',index=False)
