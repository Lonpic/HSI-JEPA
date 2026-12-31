"""Utilities for the isolated paper-line experiments."""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
SOURCE=HERE
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def tensor_sha(x):
    a=x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return hashlib.sha256(a.tobytes()).hexdigest()
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.set_num_threads(4)
def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))
def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if torch.cuda.is_available() and s['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
def save_torch(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)
def fixed_split(gt,seed=0):
    counts=np.bincount(gt.ravel())[1:]; nt=np.full(len(counts),20,dtype=np.int64); nt[counts<=nt]=15
    nv=(counts/counts.sum()*100).astype(np.int32)
    result={k:[] for k in ('train','val','test')}
    for c in range(1,len(counts)+1):
        xy=np.stack(np.where(gt==c),axis=1).astype(np.int64); np.random.RandomState(seed).shuffle(xy)
        a,b=int(nt[c-1]),int(nt[c-1]+nv[c-1])
        for k,v in zip(result,(xy[:a],xy[a:b],xy[b:])): result[k].append(v)
    return {k:np.concatenate(v) for k,v in result.items()}
def split_file(root,ds,gt):
    p=Path(root)/'splits'/(ds+'_seed0.npz'); expected=fixed_split(gt)
    if p.exists():
        with np.load(p) as z: result={k:z[k] for k in expected}
        assert all(np.array_equal(result[k],expected[k]) for k in result),'Split mismatch'
    else:
        p.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(p,**expected); result=expected
    return result,sha(p)
def metrics(y,pred,classes):
    cm=np.zeros((classes,classes),dtype=np.int64); np.add.at(cm,(y,pred),1)
    totals=cm.sum(1); per=np.divide(cm.diagonal(),totals,out=np.zeros(classes,dtype=float),where=totals>0)
    oa=float(cm.trace()/cm.sum()); pe=float(np.dot(cm.sum(0),totals)/float(cm.sum())**2)
    return dict(OA=oa,AA=float(per[totals>0].mean()),Kappa=float((oa-pe)/(1-pe)),
        per_class_accuracy=per.tolist(),class_counts=totals.tolist(),confusion=cm.tolist())
class Patches(torch.utils.data.Dataset):
    def __init__(self,image,gt,indices,patch=15,pad='reflect',label_offset=1):
        p=patch//2; self.image=np.pad(image,((p,p),(p,p),(0,0)),mode=pad)
        self.gt,self.indices,self.patch,self.label_offset=gt,indices,patch,label_offset
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        y,x=self.indices[i]; a=self.image[y:y+self.patch,x:x+self.patch]
        return torch.from_numpy(a.transpose(2,0,1).copy()),int(self.gt[y,x])-self.label_offset
