"""Instrumentation for the unchanged 300-epoch staged training operations."""
import time
from .common import *
from .classification_metrics import classification_report_from_confusion

def hashes(module):
    return {k:tensor_sha(v) for k,v in module.state_dict().items()}

class Recorder:
    def __init__(self,out):
        self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True); self.t0=time.time()
    def start(self,v):
        a=v['args']; assert int(v['checkpoint']['epoch']) > 0 or a.stop_after > 0
        self.is_mae=v['is_mae']
        self.args=a; self.history=[]
        modules={k:v[k] for k in ('encoder','predictor','head')}
        frozen={k:tensor_sha(p) for k,p in v['encoder'].named_parameters() if not p.requires_grad}
        half=(int(v['config']['windowsize'])-1)//2
        parts={k:[] for k in ('train','val','test')}
        for i,indices in enumerate(v['all_indices']):
            n=int(v['train_per_class'][i]); m=int(v['valid_per_class'][i])
            for k,x in zip(parts,(indices[:n],indices[n:n+m],indices[n+m:])):
                parts[k].append(x-half)
        parts={k:np.concatenate(x) for k,x in parts.items()}
        np.savez_compressed(self.out/'split.npz',**parts)
        initial=dict(args=vars(a),pretrain_epoch=v["checkpoint"]["epoch"],pretrain_sha256=sha(a.ckpt),
            objective=v["objective"],decoder_used=False,predictor_bypassed=self.is_mae,head_type="MLP",
            head=hashes(v['head']),predictor=hashes(v['predictor']),frozen_encoder=frozen,
            train_images=tensor_sha(v['train_images']),val_images=tensor_sha(v['val_images']),
            train_labels=tensor_sha(v['train_labels']),split_hashes={k:tensor_sha(x) for k,x in parts.items()},
            source_sha256=sha(HERE/'finetune.py'),
            device=(torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'),torch_version=torch.__version__,
            adapter='own checkpoint source mean' if v['append_adapter'] else 'frozen seen adapter',
            selection='last epoch300 only',split_seed=getattr(a, 'benchmark_split', 0))
        self.initial=initial; path=self.out/'latest.pt'
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['pretrain_sha256']==initial['pretrain_sha256']
            assert ck['initial']['split_hashes']==initial['split_hashes']
            assert ck['initial']['train_images']==initial['train_images'], 'Training inputs changed on resume'
            assert ck['initial']['val_images']==initial['val_images'], 'Validation inputs changed on resume'
            assert {k:x for k,x in ck['initial']['args'].items() if k!='stop_after'}=={k:x for k,x in vars(a).items() if k!='stop_after'}
            for k,mod in modules.items(): mod.load_state_dict(ck[k])
            v['optimizer'].load_state_dict(ck['optimizer'])
            v['scheduler'].load_state_dict(ck['scheduler'])
            if ck['epoch']>a.stage1_epochs:
                for p in v['predictor'].parameters(): p.requires_grad=True
            self.history=ck['history']; self.initial=ck['initial']; restore_rng(ck['rng'])
            print('[resume] epoch',ck['epoch'],flush=True)
            return ck['epoch']
        dump(self.out/'initial.json',initial)
        return 0
    def epoch(self,v):
        epoch=v['epoch']; predictor=v['predictor']
        assert all(p.requires_grad==(epoch>30) for p in predictor.parameters())
        if epoch==30: assert hashes(predictor)==self.initial['predictor']
        if epoch==31 and not self.is_mae: assert hashes(predictor)!=self.initial['predictor']
        if self.is_mae: assert not list(predictor.parameters()) and hashes(predictor)=={}
        if epoch in (30,31,300):
            for k,p in v['encoder'].named_parameters():
                if k in self.initial['frozen_encoder']:
                    assert tensor_sha(p)==self.initial['frozen_encoder'][k],k
        row=dict(epoch=epoch,loss=v['loss_sum']/max(1,v['batch_count']),val_OA=v['oa'],
                 val_AA=v['aa'],val_Kappa=v['kappa'],phase=v['phase'],lr=v['learning_rates'],
                 predictor_trainable=epoch>30 and not self.is_mae,elapsed=time.time()-self.t0)
        assert np.isfinite([row['loss'],row['val_OA']]).all()
        self.history.append(row); dump(self.out/'history.json',self.history)
        if epoch%10==0 or epoch==self.args.stop_after or epoch==self.args.epochs:
            save_torch(self.out/'latest.pt',dict(epoch=epoch,
                **{k:v[k].state_dict() for k in ('encoder','predictor','head','optimizer','scheduler')},
                rng=rng_state(),history=self.history,initial=self.initial,
                input_cfg=v['config'],domain=v['domain'],pool=self.args.pool,gauss_sigma=v['sigma'],
                classes=v['classes'],model_domains=v['model_domains'],pretrain_objective=v['objective'],
                pretrain_sha256=self.initial['pretrain_sha256']))
        dump(self.out/'status.json',dict(state='training',epoch=epoch,target=300,updated=time.time()))
    def smoke_finish(self,v):
        assert len(self.history)==self.args.stop_after
        for k,p in v['encoder'].named_parameters():
            if k in self.initial['frozen_encoder']:assert tensor_sha(p)==self.initial['frozen_encoder'][k]
        dump(self.out/'smoke_complete.json',dict(state='passed',epochs=len(self.history),objective=v['objective'],
            shared_encoder_unchanged=True,predictor_bypassed=self.is_mae,original_MLP=True,
            target_adapter_trainable=v['append_adapter'],no_formal_metric=True))
    def finish(self,v):
        assert len(self.history)==300 and [x['epoch'] for x in self.history]==list(range(1,301))
        r=v['result']; truth,pred=r[4],r[5]
        report=classification_report_from_confusion(r[7],self.args.dataset)
        check=metrics(truth,pred,v['classes'])
        assert abs(check['OA']*100-report['overall_accuracy_pct'])<1e-9
        half=(int(v['config']['windowsize'])-1)//2
        centers=r[6]-half
        with np.load(self.out/'split.npz') as z: assert np.array_equal(centers,z['test'])
        np.savez_compressed(self.out/'test_predictions.npz',truth=truth,prediction=pred,centers=centers)
        dump(self.out/'metrics.json',report)
        dump(self.out/'complete.json',dict(state='complete',pretrain_epochs=self.initial['pretrain_epoch'],epochs=300,
            stage1_epochs=30,stage2_epochs=270,seed=self.args.seed,dataset=self.args.dataset,
            test=check,elapsed=time.time()-self.t0,finished=time.time(),checkpoint_sha256=sha(self.out/'latest.pt'),
            frozen_encoder_unchanged=True,predictor_updated=hashes(v['predictor'])!=self.initial['predictor']))
        dump(self.out/'status.json',dict(state='complete',epoch=300,target=300,updated=time.time()))
