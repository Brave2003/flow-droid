"""Fourier opacity/SO(3), adapted from efficient-4DGS-SLAM @70940c1.

Fixed frame/nframes time, strict dynamic rows, explicit birth gate. Position
offsets remain owned by the reference GaussianModel. No GMM tensors coexist.
"""
import math

import torch
from torch import nn


def quaternion_product(a,b):
    aw,av=a[...,:1],a[...,1:]
    bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),
                      aw*bv+bw*av+torch.cross(av,bv,dim=-1)),-1)


class FourierTemporal(nn.Module):
    def __init__(self, order, nframes, device, *, opacity_bias=8.):
        super().__init__()
        if int(order)!=order or order<1 or nframes<1:
            raise ValueError('positive Fourier order and time horizon required')
        if not math.isfinite(opacity_bias):raise ValueError('finite opacity bias required')
        self.opacity_bias=float(opacity_bias)
        self.order,self.nframes=int(order),int(nframes)
        self.shapes={'opacity_cos':(order,),'opacity_sin':(order,),'opacity_bias':(),
                     'rotation_cos':(order,3),'rotation_sin':(order,3),'rotation_bias':(3,),
                     'birth':()}
        self.fields=nn.ParameterDict({k:nn.Parameter(torch.empty((0,*s),device=device),
                                                    requires_grad=k!='birth') for k,s in self.shapes.items()})

    def new_values(self, count, birth):
        values={f'fourier_{k}':torch.zeros((count,*s),device=self.fields['birth'].device)
                for k,s in self.shapes.items()}
        values['fourier_opacity_bias'].fill_(self.opacity_bias)
        values['fourier_birth'].fill_(float(birth))
        return values

    def groups(self):
        return [dict(params=[value],lr=.001,name=f'fourier_{key}') for key,value in self.fields.items()]

    def bind(self, tensors):
        for key in self.fields:
            name=f'fourier_{key}'
            if name in tensors:
                value=tensors[name]
                self.fields[key]=value if isinstance(value,nn.Parameter) else nn.Parameter(value,requires_grad=key!='birth')
                if key=='birth':
                    self.fields[key].requires_grad_(False)

    def selected(self, mask, repeat=1):
        return {f'fourier_{k}':value[mask].repeat((repeat,)+(1,)*(value.ndim-1))
                for k,value in self.fields.items()}

    def _series(self, kind, t):
        reference=self.fields['birth']
        time=(torch.as_tensor(t,device=reference.device,dtype=reference.dtype)/self.nframes).clamp(0,1)
        phase=2*math.pi*torch.arange(1,self.order+1,device=reference.device)*time
        cos,sin=self.fields[f'{kind}_cos'],self.fields[f'{kind}_sin']
        shape=(1,self.order)+(1,)*(cos.ndim-2)
        return (cos*phase.cos().reshape(shape)+sin*phase.sin().reshape(shape)).sum(1)+self.fields[f'{kind}_bias']

    def _check(self, dynamic):
        if int(dynamic.sum())!=len(self.fields['birth']):
            raise ValueError('Fourier dynamic row count differs from Gaussian mask')

    def opacity(self, base, dynamic, t):
        self._check(dynamic)
        result=base.clone()
        activation=self._series('opacity',t).sigmoid()
        time=float(t)/self.nframes
        result[dynamic]=base[dynamic]*(activation*(time>=self.fields['birth'])).unsqueeze(-1)
        return result

    def rotation(self, base, dynamic, t):
        self._check(dynamic)
        omega=self._series('rotation',t)
        angle=omega.norm(dim=-1,keepdim=True)
        # sinc gives the correct finite derivative at zero axis-angle.
        delta=torch.cat(((angle*.5).cos(),.5*torch.sinc(angle/(2*math.pi))*omega),-1)
        result=base.clone()
        result[dynamic]=quaternion_product(base[dynamic],delta)
        return result
