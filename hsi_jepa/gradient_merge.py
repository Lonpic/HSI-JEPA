"""Shared-parameter PCGrad and fixed-alpha CAGrad; source-private policy matches SBGR.

PCGrad projects against ORIGINAL source gradients, not previously projected vectors.
Sources: tianheyu927/PCGrad, Cranial-XIX/CAGrad nyuv2/utils.py.
Both methods retain the project's mean-gradient convention and active-source averaging
for private adapters. CAGrad alpha=0.4, rescale=1, epsilon=1e-8.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from .training import infer_shared_param_indices, merge_nonshared_param, _flatten_task_grads, _unflatten_merged_grad

@torch.no_grad()
def pcgrad_flat(g,seed,update):
    k=g.shape[1];original=g.t();projected=original.clone()
    rng=np.random.default_rng(1000003*int(seed)+int(update))
    orders=[]
    for i in range(k):
        order=np.array([j for j in range(k) if j!=i]);rng.shuffle(order);orders.append(order.tolist())
        for j in order:
            dot=torch.dot(projected[i],original[j]);norm2=torch.dot(original[j],original[j])
            if float(dot)<0 and float(norm2)>1e-24:projected[i].sub_(dot/norm2*original[j])
    return projected.mean(0),dict(projection_orders=orders)

@torch.no_grad()
def cagrad_flat(g,alpha=.4,rescale=1,eps=1e-8):
    k=g.shape[1]
    if k==1:return g[:,0],dict(weights=[1.],solver_success=True,solver_nit=0)
    gram=g.t().mm(g).cpu();a=gram.numpy();uniform=np.ones(k)/k
    c=float(alpha*(gram.mean()+eps).sqrt()+eps)
    def obj(x):return float(x@a@uniform+c*np.sqrt(max(float(x@a@x),0.)+eps))
    constraints={'type':'eq','fun':lambda x:1.-sum(x)}
    result=minimize(obj,uniform,bounds=[(0.,1.)]*k,constraints=constraints)
    retried=False
    if not result.success:
        retried=True
        result=minimize(obj,uniform,method='SLSQP',bounds=[(0.,1.)]*k,constraints=constraints,
            options={'maxiter':1000,'ftol':1e-9})
    if not result.success or not np.isfinite(result.x).all() or abs(result.x.sum()-1)>1e-5:
        raise RuntimeError('CAGrad optimization failed: '+str(result.message))
    assert (result.x>=-1e-7).all() and (result.x<=1+1e-7).all()
    w=torch.tensor(result.x,device=g.device,dtype=g.dtype);gw=(g*w[None,:]).sum(1)
    merged=g.mean(1)+c/(gw.norm()+eps)*gw
    if rescale==1:merged=merged/(1+alpha**2)
    elif rescale==2:merged=merged/(1+alpha)
    elif rescale!=0:raise ValueError(rescale)
    return merged,dict(alpha=alpha,rescale=rescale,weights=result.x.tolist(),solver_success=True,
        solver_nit=int(result.nit),solver_retry=retried,objective=float(result.fun))

@torch.no_grad()
def merge_gradients(task_grads,names,method,seed,update):
    shared=infer_shared_param_indices(task_grads,eps=1e-12,min_active=2)
    if not shared:shared=list(range(len(task_grads[0])))
    selected=[[grads[k] for k in shared] for grads in task_grads]
    flat,shapes,sizes=_flatten_task_grads(selected);g=flat.detach().float()
    merged,extra=pcgrad_flat(g,seed,update) if method=='pcgrad' else cagrad_flat(g) if method=='cagrad' else (None,None)
    if merged is None:raise ValueError(method)
    unpacked=_unflatten_merged_grad(merged.to(flat.dtype),shapes,sizes)
    result=[None]*len(task_grads[0])
    for k,value in zip(shared,unpacked):result[k]=value
    for k in set(range(len(result)))-set(shared):result[k]=merge_nonshared_param(task_grads,k,eps=1e-12)
    norms=g.norm(dim=0).clamp_min(1e-12);cos=g.t().mm(g)/(norms[:,None]*norms[None,:]);i,j=torch.triu_indices(g.shape[1],g.shape[1],1)
    pairs=cos[i,j]
    diagnostics=dict(method=method,shared_params=len(shared),mean_grad_norm=float(norms.mean()),merged_norm=float(merged.norm()),
        conflict_ratio_before=float((pairs<0).float().mean()),min_cos_before=float(pairs.min()),**extra)
    return result,diagnostics
