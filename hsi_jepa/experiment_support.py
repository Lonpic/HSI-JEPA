"""Relation kernels and source-gradient aggregation."""
import torch
from .ssm import make_torch_kernels
from .gradient_merge import merge_gradients
from .training import infer_shared_param_indices, merge_nonshared_param, sbgr_merge

def choose_kernels(condition, metadata, sources, device):
    kind=condition['kernel']
    if kind=='source_gsd':
        return make_torch_kernels([metadata['sources'][s]['effective_gsd_m'] for s in sources],device)
    if kind=='shared_pixel':
        # Numeric distance is now measured in pixels, and radii have pixel units.
        # No scene-specific spacing or mean of source GSD kernels is used.
        return make_torch_kernels([1.]*len(sources),device)
    if kind=='uniform':
        kernel=torch.ones(81,81,device=device);kernel.fill_diagonal_(0);kernel/=kernel.sum()
        return kernel[None].repeat(len(sources),1,1),kernel
    raise ValueError(kind)


@torch.no_grad()
def merge(grads,names,method,seed,update, *, sbgr_correction_multiplier=1.0):
    if method=='sbgr':
        return sbgr_merge(grads, names, correction_multiplier=sbgr_correction_multiplier)
    if method in ['pcgrad','cagrad']:return merge_gradients(grads,names,method,seed,update)
    assert method=='mean'
    shared=set(infer_shared_param_indices(grads,eps=1e-12,min_active=2))
    result=[sum(g[k] for g in grads)/len(grads) if k in shared else merge_nonshared_param(grads,k,eps=1e-12)
            for k in range(len(grads[0]))]
    return result,dict(method='mean',shared_params=len(shared),private_policy='own active source mean')


def single_mean_grads(losses,params,names):
    values=torch.autograd.grad(sum(losses)/len(losses),params,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g*len(losses) if n.startswith('encoder.post.') else g
            for p,n,g in zip(params,names,values)]

