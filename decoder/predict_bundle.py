"""Restore three frozen members and emit a single AIC-format class matrix."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import template_official_core_v62 as core

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=Path(sys.argv[1])
    device=sys.argv[2]
    manifest=json.loads((HERE/'BUNDLE_MANIFEST.json').read_bytes())
    assert all(sha(HERE/n)==digest for n,digest in manifest.items())
    info=json.loads((out/'PREPARED.json').read_bytes())
    assert info['feature_sha']==sha(out/'FEATURES.npz') and info['answer_reads']==0
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    core.B=HERE
    binding=dict(model_schema=str(HERE/'MODEL_SCHEMA.json'),models=[
        dict(seed=i,step=4500,checkpoint=str(HERE/f'seed{i}_step0004500.pt')) for i in range(3)])
    _,models=core.restore_models(binding,device)
    state=core.state_hash(models)
    assert state=='fe709e53ecf4652f9f7bc35b975cde5a64ba9052c177e652274350f8a81633af'
    with np.load(out/'FEATURES.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    a=core.components(torch,models,data,device,False)
    b=core.components(torch,models,data,device,True)
    assert np.array_equal(a['parent'],b['parent']) and core.state_hash(models)==state
    parent=a['parent'].mean(0,dtype=np.float32)
    raw=data['fb']+np.float32(.5)*(parent-data['old_base'])
    present=data['present']
    raw[present]=np.float32(.875)*data['ecca'][present]+np.float32(.125)*parent[present]+b['delta'].mean(0,dtype=np.float32)[present]
    result=(raw.astype(float)+data['adjustment']).reshape(12,48,8)
    old=raw.reshape(12,48,8)
    pred=result.argmax(-1)
    assert pred.shape==(12,48) and np.isfinite(result).all()
    assert np.array_equal(result.reshape(576,8)[~present],raw[~present])
    target=out/'PREDICTIONS.npz'
    with target.open('xb') as stream:
        np.savez_compressed(stream,old_scores=old,scores=result,predictions=pred,
                            nonoverlap=data['nonoverlap'],adjustment=data['adjustment'].reshape(12,48,8))
    csvpath=out/'predictions.csv'
    with csvpath.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['taskID',*[f'S{i}' for i in range(1,13)]])
        writer.writerows([i,*pred[:,i].tolist()] for i in range(48))
    with (out/'PREDICTED.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(predictions_sha=sha(target),csv_sha=sha(csvpath),frozen_model=state,answer_reads=0,
                       device=device,rows=576),stream,indent=2)

if __name__=='__main__':
    main()
