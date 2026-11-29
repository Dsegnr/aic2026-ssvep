"""Prepare original and partially denoised template evidence from an AIC input PKL."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt
from official_fusion_math_v45 import classical_api, extract_function, fingerprint
from residual_deploy_math_v50_r1 import old_base
from classical_math_v41 import scores
from study import correction

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    raw,out=map(Path,sys.argv[1:])
    assert out.is_dir() and not (out/'FEATURES.npz').exists()
    manifest=json.loads((HERE/'BUNDLE_MANIFEST.json').read_bytes())
    assert all(sha(HERE/n)==digest for n,digest in manifest.items())
    api=classical_api(HERE/'classical_control_source.py')
    with raw.open('rb') as stream:data=api['Restricted'](stream).load()
    queries,support=api['parse'](data)
    sf=extract_function(HERE/'spectral_source.py','spectral')
    af=extract_function(HERE/'angles_source.py','angles',dict(butter=butter,sosfiltfilt=sosfiltfilt,GRID=np.arange(8,16,dtype=float)*4))
    with np.load(HERE/'SELECTED_FILTER_PARAMETERS.npz',allow_pickle=False) as f:
        sos=[f[f'band{i}'] for i in range(5)]
    features={k:[] for k in ('cca','angles','spec','fb','old_base','ecca','template_spec','adjustment')}
    present=[]
    mask=np.ones((12,48),dtype=bool)
    error=[]
    for i,(query,ref) in enumerate(zip(queries,support)):
        q=np.ascontiguousarray(query[:,3:6,125:750])
        t=None if ref is None else np.ascontiguousarray(ref[:,3:6,125:750])
        angles=af(q)
        spectral=sf(q,'channel')
        c=scores(q.astype('f4'),None if t is None else t.astype('f4'),sos=sos)
        if t is None:
            corr=np.zeros((48,8),dtype=np.float64)
            template=np.zeros((8,3,3,3,2),dtype=np.float32)
            ecca=np.zeros((48,8),dtype=np.float32)
        else:
            source=np.concatenate([q,t]).astype('f4')
            adj,err=correction(source,np.arange(8.,16.),sos,np.arange(48,56),np.arange(48),check_base=True)
            corr=.875*adj[:,2]
            error.append(err)
            template=sf(t,'channel')[np.arange(8),np.arange(8)]
            ecca=c['ecca']
            refs=set(fingerprint(row) for row in t)
            mask[i]=[fingerprint(row) not in refs for row in q]
        values=dict(cca=angles[...,::3],angles=angles,spec=spectral,fb=c['fb1'],
                    old_base=old_base(angles[...,::3]),ecca=ecca,
                    template_spec=np.broadcast_to(template,(48,*template.shape)),adjustment=corr)
        for key,value in values.items():
            assert np.isfinite(value).all()
            features[key].append(value)
        present.extend([t is not None]*48)
    assert len(present)==576 and len(error)==6
    path=out/'FEATURES.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,**{k:np.concatenate(v) for k,v in features.items()},present=present,nonoverlap=mask)
    with (out/'PREPARED.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(input_sha=sha(raw),feature_sha=sha(path),original_ecca_recount_max=max(error),answer_reads=0),stream,indent=2)

if __name__=='__main__':
    main()
