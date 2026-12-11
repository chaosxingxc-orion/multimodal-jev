import hashlib,math
from pathlib import Path
import numpy as np
from tools.reports.paired_select_coverage import population,scores
import argparse
cli=argparse.ArgumentParser(description='Cross-fit rival nominations on frozen source TRAIN scores')
cli.add_argument('scoring_root',type=Path)
cli.add_argument('class_means',type=Path)
args=cli.parse_args()
root=args.scoring_root;name='SLURP_clean_TRAIN60'
ids,targets=population(root,name);p,y=scores(root,name,ids,targets)
d=np.load(args.class_means)
idx=[list(d['labels']).index(k) for k in ids];mu=d['means'][idx].astype(float);mu/=np.linalg.norm(mu,axis=1,keepdims=True)
sim=mu@mu.T;np.fill_diagonal(sim,-np.inf)
gold=p[np.arange(len(y)),y].copy();p[np.arange(len(y)),y]=-np.inf;worst=p.max(1);ties=(p==worst[:,None]);votes=ties/ties.sum(1,keepdims=True)
fold=np.array([int.from_bytes(hashlib.sha256(v['group'].encode()).digest()[:4],'big')%5 for v in targets]);stats={};rng=np.random.default_rng(21606)
rng2=np.random.default_rng(817)
bank_stats={}
for f in range(5):
 train=fold!=f; test=np.flatnonzero(~train);mass=np.zeros_like(sim);np.add.at(mass,y[train],votes[train]);np.fill_diagonal(mass,-np.inf)
 assert set(y[train])==set(range(len(ids)))
 # Small, class-balanced pilot: at most eight references per gold class outside the audit fold.
 small=np.zeros_like(sim)
 for c in range(len(ids)):
  eligible=np.flatnonzero(train & (y==c)); chosen=rng2.choice(eligible,min(8,len(eligible)),replace=False)
  small[c]=votes[chosen].sum(0)
 np.fill_diagonal(small,-np.inf)
 for g in range(len(ids)):
  rows=test[y[test]==g]
  # Exact hit expectation, including ties, for a deterministic prefix and a uniform suffix.
  for source,counts in [('all',mass),('eight_refs',small)]:
   bank=np.lexsort((-sim[g],-counts[g]))[:10]
   is_best=ties[rows][:,bank]
   hard=worst[rows]>=gold[rows]-.3
   for fixed,draw in [(10,0),(0,3),(1,2),(2,1),(3,0)]:
    t=is_best[:,fixed:].sum(1)
    hit=np.ones(len(rows)) if fixed==10 else np.array([1-math.comb(10-fixed-int(v),draw)/math.comb(10-fixed,draw) for v in t])
    if fixed==10:hit=is_best.any(1).astype(float)
    elif fixed:hit[is_best[:,:fixed].any(1)]=1
    bank_stats.setdefault((source,fixed,draw),np.zeros(4))[:] += [hit.sum(),len(rows),hit[hard].sum(),hard.sum()]
  w=np.exp((sim[g]-sim[g].max())/0.1);w=.9*w/w.sum()+.1*(np.arange(len(ids))!=g)/(len(ids)-1)
  # Gumbel top-k implements weighted sampling without replacement.
  draw=rng.gumbel(size=(len(rows),len(ids)))+np.log(w,where=w>0,out=np.full_like(w,-np.inf))
  for method,order in [('center_sample',np.argsort(-draw,axis=1)),('center_nearest',np.broadcast_to(np.argsort(-sim[g]),(len(rows),len(ids)))),('eight_refs',np.broadcast_to(np.lexsort((-sim[g],-small[g])),(len(rows),len(ids)))),('directed',np.broadcast_to(np.lexsort((-sim[g],-mass[g])),(len(rows),len(ids))))]:
   for k in (3,9):
    hits=np.take_along_axis(ties[rows],order[:,:k],axis=1).any(1);risk=worst[rows]>=gold[rows]-.3
    acc=stats.setdefault((method,k),np.zeros(4,dtype=int));acc += [hits.sum(),len(rows),hits[risk].sum(),risk.sum()]
for k,v in stats.items():print(k,v.tolist(),(100*v[0]/v[1]).round(2),(100*v[2]/v[3]).round(2))
print('ties',np.mean(ties.sum(1)>1))

for k,v in bank_stats.items():print(k,*(round(100*v[i]/v[i+1],2) for i in (0,2)))
