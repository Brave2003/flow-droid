"""Checked source-only ray evidence and one-pair unbiased auxiliary rendering."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for value in iter(lambda:f.read(1048576),b''):h.update(value)
    return h.hexdigest()


def select_pairs(evidence, threshold):
    if not np.isfinite(threshold) or threshold < .01:
        raise ValueError('ray threshold must be at least the cached .01 floor')
    selected=[p for p in evidence['pairs'] if p['weight'] >= threshold]
    seen={}
    for item in selected:seen.setdefault(item['row'],set()).add(item['uid'])
    rows={row for row,uids in seen.items() if len(uids)>=2}
    return [p for p in selected if p['row'] in rows]


def load_pairs(backend, path, threshold):
    path=Path(path);metadata=json.loads((path.parent/'coverage.json').read_text())
    if metadata.get('status')!='complete' or metadata.get('pairs_sha256')!=_sha(path):
        raise ValueError('incomplete or altered source-ray evidence')
    evidence=torch.load(str(path),map_location='cpu',weights_only=False)
    parent=getattr(backend,'parent_checkpoint',None)
    if (parent is None or evidence['provenance']['source_checkpoint']!=parent['sha256']
            or evidence['uids']!=list(backend.gaussians.kf_list)):
        raise ValueError('ray evidence does not match loaded map or cameras')
    pairs=select_pairs(evidence,threshold)
    if not pairs:raise ValueError('no two-view confirmed source ray evidence at requested threshold')
    dynamic = backend.gaussians.dygs.detach().cpu().numpy()
    for item in pairs:
        uid,row=item['uid'],item['row'];pixels=item['pixels'];cam=backend.viewpoints.get(uid)
        if (cam is None or row<0 or row>=len(backend.gaussians.dygs)
                or not bool(dynamic[row]) or pixels.ndim!=1 or not len(pixels)
                or int(pixels.min())<0 or int(pixels.max())>=cam.image_height*cam.image_width):
            raise ValueError('invalid source-ray evidence pair')
    return pairs, metadata


def sample_auxiliary(backend, pair):
    from .reference.renderer import render
    gs=backend.gaussians;cam=backend.viewpoints[pair['uid']];row=pair['row']
    mask=torch.zeros(len(gs.dygs),dtype=torch.bool,device=backend.device);mask[row]=True
    colors=mask[:,None].expand(-1,3).to(dtype=gs.get_xyz.dtype).contiguous()
    offset=gs.get_delta_xyz(gs.kf_list.index(cam.uid))
    image=render(cam,gs,backend.pipeline_params,torch.zeros_like(backend.background),
                 colors=colors,opacity_gradient_mask=mask,dx=offset,ds=0,dr=0)['render'][0]
    pixels=pair['pixels'].to(device=backend.device,dtype=torch.long)
    # Uniform sampling estimates the mean over confirmed (uid,row) pairs.
    return image.reshape(-1)[pixels].mean()


def prepare_current_map(backend, threshold):
    """Automatic-final path: derive full joint visibility and evidence from live map."""
    from .opacity_ray_evidence import prepare_ray_evidence
    from .reference.renderer import render
    gs=backend.gaussians;ids=list(gs.kf_list);visible=np.zeros((len(ids),len(gs.dygs)),dtype=np.float32)
    for i,uid in enumerate(ids):
        camera=backend.viewpoints[uid]
        colors=torch.zeros_like(gs.get_xyz,requires_grad=True)
        with torch.enable_grad():
            image=render(camera,gs,backend.pipeline_params,torch.zeros_like(backend.background),
                         colors=colors,dx=gs.get_delta_xyz(i).detach(),ds=0,dr=0)['render'][0]
            gradient=torch.autograd.grad(image.sum(),colors)[0][:,0]
        if not bool(torch.isfinite(gradient).all()) or bool((gradient < -1e-5).any()):
            raise ValueError('invalid full-scene joint visibility')
        visible[i]=gradient.detach().clamp_min(0).cpu().numpy()
    evidence=prepare_ray_evidence(backend,visible);evidence['uids']=ids
    evidence['provenance']={'source_checkpoint':None,'mode':'computed from live pre-refine source map'}
    output=backend.output/'opacity_ray_evidence';output.mkdir(exist_ok=False)
    torch.save(evidence,output/'pairs.pt');metadata={**evidence['counts'],'status':'complete',
             'pairs_sha256':_sha(output/'pairs.pt'),'mode':'computed from live pre-refine source map'}
    (output/'coverage.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    pairs=select_pairs(evidence,threshold)
    if not pairs:raise ValueError('no two-view confirmed source ray evidence at requested threshold')
    return pairs,metadata


class PairCycleSampler:
    """Independently shuffled complete passes over fixed evidence pairs."""
    def __init__(self, count, *, seed):
        if type(count) is not int or count < 1:
            raise ValueError('pair count must be positive')
        self.count=count
        self.rng=np.random.default_rng(seed)
        self.order=np.empty(0,dtype=np.int64)
        self.offset=0
        self.epoch=-1
        self.last_epochs=[]

    def draw(self, count):
        if type(count) is not int or count < 1:
            raise ValueError('sample count must be positive')
        result=[]; self.last_epochs=[]
        while len(result)<count:
            if self.offset==len(self.order):
                self.order=self.rng.permutation(self.count);self.offset=0;self.epoch+=1
            amount=min(count-len(result),self.count-self.offset)
            result.extend(self.order[self.offset:self.offset+amount].tolist())
            self.last_epochs.extend([self.epoch]*amount)
            self.offset+=amount
        return result


def accumulate_pair_mean(pairs, weight, parameters, sample):
    """Accumulate each independent native backward once, equal to mean loss."""
    if not pairs:
        raise ValueError('empty ray sample batch')
    raw=[];norms=[]
    for pair in pairs:
        value=sample(pair)
        grads=torch.autograd.grad(value*(weight/len(pairs)),parameters,allow_unused=True)
        for parameter,grad in zip(parameters,grads):
            if grad is not None:
                parameter.grad=grad.detach() if parameter.grad is None else parameter.grad+grad.detach()
        raw.append(value.detach())
        norms.append(torch.stack([g.detach().norm() if g is not None else value.detach().new_zeros(()) for g in grads]))
    return raw,norms
