"""Read-only final3 decoding and opaque-ID single-sample template construction."""
from pathlib import Path
import hashlib,json
import numpy as np
B=Path(__file__).resolve().parent


def load(path):
    with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in z.files}


def templates(all_spec,all_ids,support_ids,support_labels):
    assert all_spec.dtype==np.float32 and all_spec.shape[1:]==(8,3,3,3,2)
    ids=all_ids.tolist();lookup={v:i for i,v in enumerate(ids)};assert len(lookup)==len(ids)
    labels=support_labels.tolist();sids=support_ids.tolist()
    assert len(sids)==len(set(sids))==8 and sorted(labels)==list(range(8))and set(sids)<=set(ids)
    out=np.empty((8,3,3,3,2),dtype=np.float32)
    for sid,label in zip(sids,labels):out[label]=all_spec[lookup[sid],label]
    return out


def state_hash(models):
    h=hashlib.sha256()
    for i,m in enumerate(models):
        for k,v in m.state_dict().items():
            a=v.detach().cpu().contiguous().numpy();h.update(str(i).encode()+k.encode()+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
    return h.hexdigest()


def restore_models(binding,device):
    import torch
    from chain27_models import Decoder
    from template_pair_model_v56 import TemplatePairDecoder
    schema=json.loads(Path(binding['model_schema']).read_text());config=json.loads((B/'EXPERIMENT_CONFIG.json').read_text());models=[]
    for seed,row in enumerate(binding['models']):
        assert row['seed']==seed and row['step']==4500
        cp=torch.load(row['checkpoint'],map_location='cpu',weights_only=True)
        assert cp['seed']==seed and cp['step']==4500 and cp['method']=='CURRENT_L100'and cp['loss_lambda']==100.
        assert cp['parent_training_people']==25 and cp['source_training_people']==35 and cp['validation_keys']==[]and len(cp['training_keys'])==35
        assert not set(cp['training_keys'])&{'Benchmark/S7','Benchmark/S27'}and not any('BETA2020/S'+str(i)in cp['training_keys']for i in range(51,71))
        m=TemplatePairDecoder(Decoder(schema['model_config']),'TEMPLATE_REAL',config['model']).to(device)
        m.load_state_dict(cp['state'],strict=True);m.requires_grad_(False).eval()
        assert sum(p.numel()for p in m.parameters())==11924 and all(not p.requires_grad and p.dtype==torch.float32 for p in m.parameters())
        models.append(m)
    assert len(models)==3
    return torch,models


def components(torch,models,payload,device,sample):
    batch={k:torch.tensor(np.ascontiguousarray(payload[k]),device=device)for k in ['cca','angles','spec']}
    N=len(payload['cca']);assert all(payload[k].dtype==np.float32 and np.isfinite(payload[k]).all()for k in ['cca','angles','spec'])
    batch['length']=torch.full((N,),.625,dtype=torch.float32,device=device)
    if sample:
        batch['ecca']=torch.tensor(np.ascontiguousarray(payload['ecca']),device=device);temp=payload['template_spec']
        assert temp.dtype==np.float32 and temp.shape in [(8,3,3,3,2),(N,8,3,3,3,2)]
        t=torch.tensor(temp,device=device);batch['template_spec']=t[None].expand(N,-1,-1,-1,-1,-1)if t.ndim==5 else t
    else:
        batch['fb']=torch.tensor(np.ascontiguousarray(payload['fb']),device=device);batch['old_base']=torch.tensor(np.ascontiguousarray(payload['old_base']),device=device)
    rows={k:[]for k in ['parent','delta','score']}
    with torch.inference_mode():
        for m in models:
            assert not m.training and all(p.grad is None and not p.requires_grad for p in m.parameters())
            p,d,s,_=m.component_scores(batch)
            for k,a in dict(parent=p,delta=d,score=s).items():rows[k].append(a.cpu().numpy())
    return {k:np.stack(v)for k,v in rows.items()}


def cpu_flags(torch):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    assert not torch.cuda.is_available()
