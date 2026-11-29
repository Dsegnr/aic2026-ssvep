"""Own residual decoders using torch primitives, no third-party classifier pipeline."""
import math
import numpy as np
import torch
from torch import nn
WEIGHTS=np.arange(1,6,dtype='float32')**-1.25+.25
class Decoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;self.family=cfg['family'];h=cfg['width'];self.register_buffer('weights',torch.tensor(WEIGHTS));self.logtemp=nn.Parameter(torch.tensor(math.log(10),dtype=torch.float32));feature=cfg.get('feature','angle');d={'cca':5,'angle':15,'mag':27+15,'complex':54+15}.get(feature,15);self.feature=feature;self.h=h
        if self.family=='mlp':
            modules=[nn.Linear(d+1,h),nn.GELU()]
            if cfg.get('depth',1)==2:modules.extend([nn.Linear(h,h),nn.GELU()])
            if cfg.get('dropout',0):modules.append(nn.Dropout(cfg['dropout']))
            self.body=nn.Sequential(*modules);head_in=h
        elif self.family=='spline':
            self.register_buffer('centers',torch.linspace(-1.5,1.5,13));self.coeff=nn.Parameter(torch.randn(h,d+1,13)*.02);self.bias=nn.Parameter(torch.zeros(h));head_in=h
        elif self.family in ('cnn','dilated'):
            layers=[];cin=5
            for i,k in enumerate((33,17,17)):
                dil=2**i if self.family=='dilated' else 1;layers.append(nn.Conv1d(cin,h,k,padding=dil*(k//2),dilation=dil));layers.append(nn.GELU());cin=h
            self.conv=nn.Sequential(*layers);head_in=h+15+1
        elif self.family=='gnn':
            self.node=nn.Linear(18,h);self.message=nn.ModuleList(nn.Linear(h,h) for _ in range(3));a=torch.tensor([[1.,1.,0.],[1.,1.,1.],[0.,1.,1.]]);self.register_buffer('adj',a/a.sum(-1,keepdim=True));head_in=h+15+1
        elif self.family=='transformer':
            self.embed=nn.Linear(6,h);self.position=nn.Parameter(torch.randn(1,9,h)*.01);layer=nn.TransformerEncoderLayer(h,nhead=4 if h>=32 else 2,dim_feedforward=4*h,dropout=.1,batch_first=True,norm_first=True,activation='gelu');self.encoder=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False);head_in=h+15+1
        else:raise ValueError(self.family)
        self.output=nn.Linear(head_in,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,b):
        c=b['cca'];a=b['angles'];l=b['length'];shape=c.shape[:-2]
        if self.family in ('mlp','spline'):
            if self.feature=='cca':z=c
            elif self.feature=='angle':z=a
            else:
                s=b['spec'];z=s.square().sum(-1).clamp_min(1e-12).sqrt().flatten(-3) if self.feature=='mag' else s.flatten(-4);z=torch.cat([z,a],-1)
            z=z-z.mean(-2,keepdim=True);z=torch.cat([z,l[...,None,None].expand(*shape,8,1)],-1)
            if self.family=='mlp':v=self.body(z)
            else:
                t=((z[...,None]-self.centers)/.25).abs();basis=torch.where(t<1,(4-6*t.square()+3*t.pow(3))/6,torch.where(t<2,(2-t).pow(3)/6,torch.zeros_like(t)));v=torch.nn.functional.gelu(torch.einsum('...db,hdb->...h',basis,self.coeff)+self.bias)
        elif self.family in ('cnn','dilated'):
            x=b['raw'];n=x.shape[-1];f=b.get('frequencies',torch.arange(8,16,device=x.device,dtype=x.dtype));phase=2*torch.pi*f[:,None]*torch.arange(n,device=x.device)[None]/250;refs=torch.stack([phase.sin(),phase.cos()],1)[None].expand(len(x),-1,-1,-1);z=torch.cat([x[:,None].expand(-1,8,-1,-1),refs],2).reshape(-1,5,n);v=self.conv(z).mean(-1).reshape(*shape,8,self.h);v=v-v.mean(-2,keepdim=True);v=torch.cat([v,a-a.mean(-2,keepdim=True),l[...,None,None].expand(*shape,8,1)],-1)
        elif self.family=='gnn':
            s=b['spec'].reshape(-1,3,18);v=torch.nn.functional.gelu(self.node(s))
            for layer in self.message:v=v+torch.nn.functional.gelu(layer(torch.einsum('ij,bjh->bih',self.adj,v)))
            v=v.mean(1).reshape(*shape,8,self.h);v=v-v.mean(-2,keepdim=True);v=torch.cat([v,a-a.mean(-2,keepdim=True),l[...,None,None].expand(*shape,8,1)],-1)
        else:
            s=b['spec'].reshape(-1,9,6);v=self.encoder(self.embed(s)+self.position).mean(1).reshape(*shape,8,self.h);v=v-v.mean(-2,keepdim=True);v=torch.cat([v,a-a.mean(-2,keepdim=True),l[...,None,None].expand(*shape,8,1)],-1)
        delta=self.output(v).squeeze(-1)
        if self.cfg.get('center_output',True):delta=delta-delta.mean(-1,keepdim=True)
        scale=(1-l).clamp_min(self.cfg.get('floor',0.0));return c@self.weights+.25*scale[...,None]*torch.tanh(delta)
