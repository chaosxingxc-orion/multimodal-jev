"""Build sparse card/audio forwards while retaining exact full-menu business credit."""
import numpy as np
import torch

from multimodal_jev.paired_routing_reward import episode_objective


def macro(data,c,r,step):
    h=c['hard_per_update']; n=c['replay_per_update']
    hard=data['hard_'+str(r)][step*h:(step+1)*h]
    eq=data['equity_'+str(r)][step*h:(step+1)*h]
    replay=data['replay_'+str(r)][step*n:(step+1)*n]
    if hard.shape!=(h,5) or len(eq)!=h or len(replay)!=n:raise ValueError('incomplete training macro')
    return hard,eq,replay


def selected_cells(data,hard,eq,replay):
    y,ref=data['gold'],data['baseline']
    k=ref.shape[1]
    request={}
    # Full menus: answer, reverse-class recording, vulnerable correct request, representative replay.
    for i in [*hard[:,:3].flat,*replay]:
        request[int(i)]=set(range(k))
    for row,card in zip(hard,eq,strict=True):
        for i in row[3:]:
            label=int(y[i])
            strongest=np.argmax(np.where(np.arange(k)!=label,ref[i],-1))
            request.setdefault(int(i),set()).update((int(card),label,int(strongest)))
    return [(i,j) for i,cols in request.items() for j in sorted(cols)]


def objective(z,keys,data,hard,eq,replay,c,arm):
    rows=list(dict.fromkeys(i for i,j in keys))
    loc={v:i for i,v in enumerate(rows)}
    dev=z.device
    indices=torch.tensor([[loc[i],j] for i,j in keys],device=dev,dtype=torch.long).T
    ref=torch.as_tensor(data['baseline'][rows],device=dev,dtype=z.dtype)
    gold=torch.as_tensor(data['gold'][rows],device=dev)
    # Unscored sibling cards are never consumed by the objective.
    table=ref.logit().index_put(tuple(indices.unbind()),z)
    ih=torch.tensor([[loc[int(i)] for i in row] for row in hard],device=dev)
    ir=torch.tensor([loc[int(i)] for i in replay],device=dev)
    return episode_objective(table[ih],gold[ih],ref[ih],torch.as_tensor(eq,device=dev),
                             table[ir],gold[ir],c,arm)
