"""PawBridge • one count is one RM5 unit. All data are synthetic."""
import numpy as np, json, itertools
from scipy.stats import nbinom, poisson
rng=np.random.default_rng(417)
# Historical complete days per case. Fit by method of moments, removing Poisson noise.
history=rng.poisson(rng.gamma(1.6,1.3,4000)*7)
mean=history.mean()/7
var=max(1e-6,(history.var()-history.mean())/49)
a,b=mean**2/var,mean/var
print('Prior shape, rate', a,b)
def benefit(k,t,h,g):
    """Probability the unfunded gap would survive to expiry."""
    return nbinom.cdf(g-1,a+k,(b+t)/(b+t+h))
def choose(g,r,B):
    # Exact 0/1 knapsack. Each sponsor commitment belongs to a single case.
    dp=[(0.,()) for _ in range(B+1)]
    for i,(cost,reward) in enumerate(zip(g,r)):
        for j in range(B,int(cost)-1,-1):
            v,s=dp[j-cost]
            if v+reward>dp[j][0]:
                dp[j]=(v+reward,s+(i,))
    return dp[B][1]
def trial(scenario,N=1500):
    rows=[]; probs=[]; labels=[]; naive=[]; failures=[]
    for _ in range(N):
        rate=rng.gamma(1.6,1.3,6)
        days=rng.integers(0,8,6)
        k=rng.poisson(rate*days)
        left=rng.integers(1,5,6)
        gap=rng.integers(1,11,6)
        B=int(rng.integers(3,16))
        future=rng.poisson(rate*left*(rng.lognormal(-.32,.8,6) if scenario=='shock' else 1))
        y=future<gap
        p=benefit(k,days,left,gap)
        plug=poisson.cdf(gap-1,np.divide(k,days,out=np.full(6,mean),where=days!=0)*left)
        probs.extend(p); labels.extend(y); naive.extend(plug)
        def greedy(order):
            rem=B; selected=[]
            for i in order:
                if gap[i]<=rem:
                    selected.append(i); rem-=gap[i]
            return selected
        picks=[greedy(np.argsort(gap,kind='stable')),greedy(np.argsort(left,kind='stable')),choose(gap,plug,B),choose(gap,p,B),choose(gap,y,B)]
        if len(rows)<20:
            oracle=max(sum(p[i] for i in range(6) if m>>i&1) for m in range(64) if sum(gap[i] for i in range(6) if m>>i&1)<=B)
            assert abs(oracle-sum(p[list(picks[3])]))<1e-9
        scores=[int(y[list(q)].sum()) for q in picks]
        rows.append(scores)
        if scores[3]<scores[0] and not failures:
            failures.append(dict(budget=B,gap=gap.tolist(),risk=p.round(3).tolist(),would_miss=y.tolist(),smallest=list(map(int,picks[0])),model=list(picks[3])))
    scores=np.array(rows)
    diff=scores[:,3]-scores[:,0]
    boot=np.random.default_rng(42).choice(diff,(2000,N)).mean(axis=1)
    plug_ci=np.quantile(np.random.default_rng(42).choice(scores[:,3]-scores[:,2],(2000,N)).mean(axis=1),[.025,.975]).round(4).tolist()
    y=np.array(labels); p=np.array(probs)
    # Reliability by fixed probability bins
    bins=np.minimum((p*5).astype(int),4)
    calibration=[[int((bins==i).sum()),round(p[bins==i].mean(),4),round(y[bins==i].mean(),4)] for i in range(5)]
    return dict(vs_plugin_ci=plug_ci,scenario=scenario,boards=N,incremental=scores.mean(axis=0).round(4).tolist(),paired_ci=np.quantile(boot,[.025,.975]).round(4).tolist(),brier=[round(np.mean((q-y)**2),5) for q in [naive,p]],calibration=calibration,worse=int((diff<0).sum()),failure=failures)
scores=[trial(s) for s in ['stable','shock']]
for row in scores: print(row)
artifact=dict(shape=a,rate=b,scores=scores)
with open('model.json','w') as f: json.dump(artifact,f,indent=2)
# Calibration experiment. Hold V1 fixed. No refitting on test boards.
from scipy.optimize import minimize
from pathlib import Path
import csv
multipliers=np.array([.06,.15,.3,.55,.8,1.,1.5,2.25,4.,8.])
def simulate(seed,regime,n):
    random=np.random.default_rng(seed)
    rate=random.gamma(1.6,1.3,(n,6))
    t=random.integers(0,8,(n,6))
    k=random.poisson(rate*t)
    h=random.integers(1,5,(n,6))
    g=random.integers(1,11,(n,6))
    B=random.integers(3,16,n)
    if regime=='steady': factor=1
    elif regime=='volatile': factor=random.lognormal(-.32,.8,(n,6))
    elif regime=='slowdown': factor=.35
    elif regime=='viral': factor=3
    elif regime=='interruption': factor=random.choice([0,1.25],(n,1),p=[.2,.8])
    else: raise ValueError(regime)
    y=random.poisson(rate*h*factor)<g
    X=np.stack([benefit(k,t,h*z,g) for z in multipliers],axis=-1)
    return X,y,g,B,t
def fit():
    X,y,*_=simulate(701,'volatile',2000)
    X=X.reshape(-1,len(multipliers))
    y=y.ravel().astype(float)
    loss=lambda w: np.mean((X@w-y)**2)+1e-5*(w@w)
    result=minimize(loss,np.ones(10)/10,method='SLSQP',bounds=[(0,1)]*10,
                    constraints={'type':'eq','fun':lambda w:w.sum()-1},
                    options={'ftol':1e-12,'maxiter':500})
    assert result.success
    return result.x/result.x.sum()
weights=fit()
print('Scenario weights:',weights.round(4))
def eval_shift(regime,seed,n=2000):
    X,y,g,B,t=simulate(seed,regime,n)
    base=X[:,:,5]
    alt=X@weights
    def score(z):
        return np.array([int(truth[list(choose(gaps,probs,budget))].sum())
                         for gaps,probs,budget,truth in zip(g,z,B,y)])
    u,v=score(base),score(alt)
    d=v-u
    ci=np.quantile(np.random.default_rng(910).choice(d,(2000,n)).mean(axis=1),[.025,.975])
    def brier(p):return float(np.mean((p-y)**2))
    return dict(regime=regime,boards=n,brier_v1=brier(base),brier_variable=brier(alt),
        extra_v1=u.mean(),extra_variable=v.mean(),delta=d.mean(),lo=ci[0],hi=ci[1],
        wins=int((d>0).sum()),losses=int((d<0).sum()),
        cold_brier_v1=brier_mask(base,y,t==0),cold_brier_variable=brier_mask(alt,y,t==0))
def brier_mask(p,y,mask):
    return np.mean((p[mask]-y[mask])**2)
shift=[eval_shift(s,801+i) for i,s in enumerate(['steady','volatile','slowdown','viral','interruption'])]
shift=[{k:round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in r.items()} for r in shift]
for r in shift: print(r['regime'],r['brier_v1'],r['brier_variable'],r['delta'],r['lo'],r['hi'])
with open('stress.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(shift[0]))
    writer.writeheader()
    writer.writerows(shift)
artifact.update(multipliers=multipliers.tolist(),weights=weights.tolist(),shift=shift)
Path('model.json').write_text(json.dumps(artifact,indent=2))
