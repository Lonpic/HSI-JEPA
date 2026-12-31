"""Recorded spatial pretraining update sequence with portable configuration."""
import argparse,hashlib,json,os,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .common import *
from .objective import combine_losses, resolve_sbgr
from .experiment_support import choose_kernels, merge, single_mean_grads
from . import pretrain_hsi_jepa as base
from .ssm import make_torch_kernels,gsd_relation_loss

def state_sha(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def train(a):
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        raise FileExistsError('Completed output directory; choose a new --output.')
    recipe=json.loads(Path(a.config).read_text(encoding='utf-8'))
    cfg=argparse.Namespace(**recipe['hyperparameters'])
    assert cfg.weight_decay==1e-4
    condition=recipe['condition']
    resolve_sbgr(condition)
    relation_weight=float(condition['lambda_relation'])
    assert 0 <= relation_weight and np.isfinite(relation_weight)
    mse_weight=float(condition['mse_weight'])
    assert a.arm=='C' and mse_weight in (0.0,1.0)
    cfg.seed=int(condition["seed"])
    seed_all(cfg.seed)

    sources=base.parse_datasets(cfg.datasets); base.validate_args(cfg,sources)
    base.validate_dataset_files(sources,require_offline_pchip=True,offline_pchip_tag=cfg.offline_pchip_tag)
    meta=json.loads(Path(a.metadata).read_text(encoding='utf-8'))
    assert all(meta['sources'][s]['kernel_index']==i for i,s in enumerate(sources))
    kernels,shared=choose_kernels(condition,meta,sources,'cuda')
    assert torch.isfinite(kernels).all() and not kernels.requires_grad
    dump(out/'kernel_audit.json',{s:dict(total=float(kernels[i].sum()),
         source_shared_L1=float((kernels[i]-shared).abs().sum())) for i,s in enumerate(sources)})
    loaders={}; scenes={}; valid={}; ds_meta={}
    for s in sources:
        scene,_=base.load_full_scene(s,use_offline_pchip=True,offline_pchip_tag=cfg.offline_pchip_tag,
            normalize=True,normalize_mode=cfg.norm_mode,p_low=cfg.p_low,p_high=cfg.p_high)
        pool=base.build_window_pool(scene,s,cfg); ds=base.CenterDataset(pool.centers)
        loaders[s]=DataLoader(ds,batch_size=min(cfg.batch_size//len(sources),len(ds)),
            sampler=base.StatefulRandomSampler(ds),drop_last=True,num_workers=0)
        scenes[s]=torch.from_numpy(pool.scene.transpose(2,0,1)).cuda()
        valid[s]=torch.as_tensor(base.load_offline_pchip_valid_mask(s,cfg.offline_pchip_tag,128),
                                device='cuda',dtype=torch.float32)
        ds_meta[s]=dict(in_chans=128,len=len(ds),eff_bs=loaders[s].batch_size,
                       centers_sha256=tensor_sha(np.asarray(pool.centers,dtype=np.int64)))
    steps=min(len(v) for v in loaders.values())
    mixed=base.MixedDatasetLoader(loaders,steps)
    icfg=base.ModelInputCfg(windowsize=27,vit_patch_size=3,embed_dim=128,num_heads=8,enc_depth=6,
        pred_depth=3,pred_embed_dim=192,in_chans=128,hid_chans=128,num_centers=128,post_out_chans=128)
    mcfg=base.MaskCfg(Gh=9,Gw=9)
    model=base.IJepaHSI(icfg,mcfg,sources,{s:128 for s in sources},ema_momentum=cfg.ema_momentum).cuda()
    model.set_mask_ratio(cfg.mask_ratio)
    params=[p for p in model.parameters() if p.requires_grad]
    parameter_names=[n for n,p in model.named_parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=cfg.restart_t0,
        T_mult=cfg.restart_t_mult,eta_min=cfg.min_lr)
    initial_hashes={k:state_sha(getattr(model,k).state_dict()) for k in ('encoder','predictor','target_encoder')}
    assert initial_hashes['encoder']==initial_hashes['target_encoder'] and len(opt.state)==0
    initial_vector=torch.cat([p.detach().flatten().cpu() for p in model.encoder.parameters() if p.requires_grad])
    total=a.probe_updates if a.probe else cfg.epochs*steps
    config=dict(arm=a.arm,initialization=f'fresh_seed{cfg.seed}_no_pretrained_weights',seed=cfg.seed,
        initial_hashes=initial_hashes,config_sha256=sha(a.config),
        gsd_metadata_sha256=sha(a.metadata),epochs=cfg.epochs,steps_per_epoch=steps,updates=total,
        lr_policy='original two epoch warmup plus CosineAnnealingWarmRestarts',
        weight_decay=cfg.weight_decay,effective_batch=sum(x['eff_bs'] for x in ds_meta.values()),
        source_order=sources,ds_meta=ds_meta,lambda_relation=0 if a.arm=='A' else relation_weight,
        radii_m=meta['radii_m'],parameters=sum(p.numel() for p in params),hyperparameters=vars(cfg),
        source_hashes={p.name:sha(p) for p in SOURCE.glob('*.py')},
        runner_sha256=sha(Path(__file__)),feature_reduction='mean',mse_weight=mse_weight,
        condition=condition,gradient_method=condition['gradient_method'],kernel=condition['kernel'],
        shared_scope='same active-gradient shared/private policy as historical SBGR')
    done=0; elapsed_before=0.; latest=out/'latest.pt'
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        assert ck['run_config']==config,'Resume config/source changed'
        for k in initial_hashes: getattr(model,k).load_state_dict(ck[k],strict=True)
        opt.load_state_dict(ck['opt']); scheduler.load_state_dict(ck['scheduler'])
        mixed.load_state_dict(ck['sampler']); restore_rng(ck['rng'])
        done=ck['successful_updates']; elapsed_before=ck['elapsed']
    else:
        save_torch(out/'initial.pt',dict(states={k:getattr(model,k).state_dict() for k in initial_hashes},
            initial_hashes=initial_hashes,optimizer=opt.state_dict(),rng=rng_state(),sampler=mixed.state_dict()))
    dump(out/'config.json',config)
    history_path=out/'steps.jsonl'
    if history_path.exists():
        kept=[json.loads(line) for line in history_path.read_text().splitlines()
              if json.loads(line)['update']<=done]
        assert [r['update'] for r in kept]==list(range(1,done+1))
        history_path.write_text(''.join(json.dumps(r)+'\n' for r in kept))
    log=history_path.open('a',buffering=1); batches=iter(mixed)
    torch.cuda.reset_peak_memory_stats(); t0=time.time(); model.train()
    while done<total:
        eidx,step=divmod(done,steps)
        if eidx<cfg.warmup_epochs:
            for g in opt.param_groups: g['lr']=cfg.lr*(eidx+1)/cfg.warmup_epochs
        used_lr=opt.param_groups[0]['lr']; tick=time.time()

        try: batch=next(batches)
        except StopIteration: batches=iter(mixed); batch=next(batches)
        rngs=dict(cpu=tensor_sha(torch.get_rng_state()),cuda=tensor_sha(torch.cuda.get_rng_state()))
        opt.zero_grad(set_to_none=True); losses=[]; stats=[]; inputs={}
        for i,s in enumerate(sources):
            centers=batch[s]
            clean=base.extract_gpu_patches(scenes[s],centers,cfg.windowsize)*valid[s].view(1,-1,1,1)
            enc,pred=model.sample_masks(clean.size(0))
            ec=min(map(len,enc)); pc=min(map(len,pred))
            ie=torch.stack([x[:ec] for x in enc]).cuda(); ip=torch.stack([x[:pc] for x in pred]).cuda()
            if done==0:
                assert ip.shape[1]>=2 and ip.min()>=0 and ip.max()<81
                assert all(torch.unique(row).numel()==row.numel() for row in ip)
            context=base.augment_hsi_patches(clean,valid[s])
            captured=[]
            hook=model.target_encoder.register_forward_hook(lambda m,ins,y:captured.append(y.detach())) if done==0 else None
            target=model.forward_target(clean,None,ip,s)
            if hook:
                hook.remove()
                assert torch.equal(target,captured[0].gather(1,ip.unsqueeze(-1).expand(-1,-1,target.size(-1))))
            _,prediction=model.forward_context(context,None,ie,ip,s)
            mse=F.mse_loss(prediction,target)
            relation=torch.zeros((),device='cuda')
            if relation_weight>0:
                k=shared if a.arm=='B' else kernels[i]
                relation=gsd_relation_loss(prediction,target,ip,k,feature_reduction='mean')
                if done==0:
                    w=k[ip[:,:,None],ip[:,None,:]]
                    assert torch.isfinite(w).all() and (w.sum((1,2))>0).all()
                    test=prediction.detach().clone().requires_grad_()
                    gradient=torch.autograd.grad(gsd_relation_loss(test,target,ip,k),test)[0]
                    assert torch.isfinite(gradient).all() and gradient.norm()>0
            loss=combine_losses(mse,relation,mse_weight,relation_weight)
            if done==0 and relation_weight>0:
                gm,gr=torch.autograd.grad(loss,(mse,relation),retain_graph=True,allow_unused=True)
                assert (gm is None if mse_weight==0 else gm.item()==torch.as_tensor(mse_weight,dtype=gm.dtype,device=gm.device).item())
                assert gr.item()==torch.as_tensor(relation_weight,dtype=gr.dtype,device=gr.device).item()
            assert torch.isfinite(loss) and not target.requires_grad
            losses.append(loss)
            stats.append(dict(source=s,mse=float(mse.detach()),relation=float(relation.detach()),objective=float(loss.detach()),
                 relative=float((relation_weight*relation/mse.clamp_min(1e-20)).detach())))
            inputs[s]=dict(centers=tensor_sha(centers),enc=tensor_sha(ie),pred=tensor_sha(ip))
            if done<3: inputs[s].update(clean=tensor_sha(clean),augmented=tensor_sha(context))

        if condition['gradient_method']=='single_mean':
            merged=single_mean_grads(losses,params,parameter_names)

            sbgr={'method':'single_mean'}
        else:
            grads=[base._compute_task_grads(v,params,retain_graph=i<len(losses)-1) for i,v in enumerate(losses)]


            merged,sbgr=merge(grads,sources,condition['gradient_method'],cfg.seed,done,
                              sbgr_correction_multiplier=condition.get('sbgr_correction_multiplier', 1.0))

        for p,g in zip(params,merged):
            assert g is None or torch.isfinite(g).all()
            p.grad=g
        assert all(p.grad is None for p in model.target_encoder.parameters())
        opt.step()
        if eidx>=cfg.warmup_epochs:
            scheduler.step((eidx-cfg.warmup_epochs)+(step+1)/steps)
        model.ema_update(); done+=1; torch.cuda.synchronize()


        rec=dict(update=done,epoch=eidx+1,step=step+1,lr_used=used_lr,lr_next=opt.param_groups[0]['lr'],
            rng=rngs,inputs=inputs,sources=stats,sbgr=sbgr,seconds=time.time()-tick)
        log.write(json.dumps(rec)+'\n')
        if done%50==0 or done%steps==0 or done==1 or done==total:
            elapsed=elapsed_before+time.time()-t0
            dump(out/'status.json',dict(state='running',epoch=eidx+1,step=step+1,steps_per_epoch=steps,
                 updates=done,target=total,elapsed=elapsed,lr=opt.param_groups[0]['lr']))
            print(a.arm,done,'epoch',eidx+1,'step',step+1,'lr',used_lr,
                  'mse',np.mean([v['mse'] for v in stats]),'sec',rec['seconds'],flush=True)
            payload=dict(pretrain_objective='jepa',epoch=done//steps,input_cfg=asdict(icfg),mask_cfg=asdict(mcfg),
                datasets=sources,ds_meta=ds_meta,data_sampling=dict(policy='persistent_v1',steps=steps),
                args=vars(cfg),wvs_center_nm=[float(cfg.wvs_center_min_nm),float(cfg.wvs_center_max_nm)],opt=opt.state_dict(),scheduler=scheduler.state_dict(),
                successful_updates=done,arm=a.arm,sampler=mixed.state_dict(),rng=rng_state(),run_config=config,
                elapsed=elapsed)
            payload.update({k:getattr(model,k).state_dict() for k in initial_hashes})
            save_torch(latest,payload)
            if not a.probe and done % steps == 0 and done // steps in base.parse_epoch_set(cfg.save_epochs):
                save_torch(out / f'epoch{done // steps:03d}.pt', payload)
    log.close()

    final_vector=torch.cat([p.detach().flatten().cpu() for p in model.encoder.parameters() if p.requires_grad])
    delta=float((final_vector-initial_vector).norm()); assert delta>0
    dump(out/('smoke_complete.json' if a.probe else 'complete.json'),dict(state='smoke_complete' if a.probe else 'complete',updates=done,epochs=done//steps,
        encoder_delta_norm=delta,elapsed=elapsed_before+time.time()-t0,
        peak_memory_MiB=torch.cuda.max_memory_allocated()/2**20,checkpoint=str(latest),
        lr=opt.param_groups[0]['lr'],initialization=f'fresh_seed{cfg.seed}_no_pretrained_weights'))

