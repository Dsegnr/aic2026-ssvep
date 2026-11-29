"""Own shared-frequency query/sample complex-token decoder, basic Torch layers."""
import torch
from torch import nn
ARMS=('TEMPLATE_DROPPED','TEMPLATE_REAL')


class TemplatePairDecoder(nn.Module):
    def __init__(self,parent,arm,config):
        super().__init__();assert arm in ARMS and config==dict(tokens=27,input_features=8,embedding=16,heads=2,feedforward=32,depth=1,dropout=0.,head_input=62,width=32,residual_scale=.125)
        assert sum(p.numel()for p in parent.parameters())==7042
        self.parent=parent.requires_grad_(False).eval();self.arm=arm;self.config=dict(config);self.logtemp=nn.Parameter(parent.logtemp.detach().clone())
        self.embed=nn.Linear(8,16);self.position=nn.Parameter(torch.randn(27,16)*.02)
        self.encoder=nn.TransformerEncoderLayer(16,2,dim_feedforward=32,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.norm=nn.LayerNorm(16);self.body=nn.Sequential(nn.Linear(62,32),nn.GELU());self.output=nn.Linear(32,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        assert sum(p.numel()for p in self.parameters()if p.requires_grad)==4882

    def train(self,mode=True):super().train(mode);self.parent.eval();return self

    def pair_tokens(self,query,sample):
        assert query.dtype==sample.dtype==torch.float32 and query.shape==sample.shape and query.shape[1:]==(8,3,3,3,2)
        q=query.reshape(-1,8,27,2);s=sample.reshape(-1,8,27,2)
        if self.arm=='TEMPLATE_DROPPED':s=torch.zeros_like(s)
        qm=q.square().sum(-1,keepdim=True).clamp_min(1e-12).sqrt();sm=s.square().sum(-1,keepdim=True).clamp_min(1e-12).sqrt()
        real=q[...,0]*s[...,0]+q[...,1]*s[...,1];imag=q[...,1]*s[...,0]-q[...,0]*s[...,1]
        cross=torch.stack((real,imag),-1)/(qm*sm).clamp_min(1e-12)
        tokens=torch.cat((q,s,cross,qm,sm),-1);assert tokens.shape[-2:]==(27,8)and torch.isfinite(tokens).all()
        return tokens

    def component_scores(self,batch):
        assert batch['length'].dtype==torch.float32 and bool((batch['length']==.625).all())
        with torch.no_grad():parent=self.parent(batch)
        if 'ecca'not in batch:
            zero=batch['fb']+.5*(parent-batch['old_base']);return parent,torch.zeros_like(parent),zero,zero
        assert 'template_spec'in batch and batch['template_spec'].shape==batch['spec'].shape
        ecca=batch['ecca'];assert ecca.shape==parent.shape and ecca.dtype==torch.float32 and torch.isfinite(ecca).all()
        current=.875*ecca+.125*parent;tokens=self.pair_tokens(batch['spec'],batch['template_spec']);B,C=parent.shape
        embedded=self.embed(tokens.reshape(B*C,27,8))+self.position[None];pooled=self.norm(self.encoder(embedded)).mean(1).reshape(B,C,16)
        magnitude=batch['spec'].square().sum(-1).clamp_min(1e-12).sqrt().flatten(-3)
        z=torch.cat([magnitude,batch['angles'],parent[...,None],ecca[...,None],current[...,None],pooled],-1);assert z.shape==(B,8,61)
        z=z-z.mean(-2,keepdim=True);z=torch.cat([z,batch['length'][:,None,None].expand(-1,8,1)],-1)
        raw=self.output(self.body(z)).squeeze(-1);raw=raw-raw.mean(-1,keepdim=True);delta=.125*(1-batch['length'])[:,None]*torch.tanh(raw)
        return parent,delta,current+delta,.5*parent+.5*ecca+delta

    def forward(self,batch):return self.component_scores(batch)[2]
