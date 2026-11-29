"""Apply the frozen correction to the no-sample queries in an AIC-format PKL."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import sosfiltfilt
from scipy.special import erf

import classical_math_v40 as classic
from official_fusion_math_v45 import classical_api

HERE = Path(__file__).resolve().parent
FREQ = np.arange(8.,16.)
EARLY = 32
WEIGHTS = np.arange(1,6,dtype=np.float32)**-1.25+.25

def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()

def harmonic(raw,freq):
    pieces=[]
    for x in (raw,raw[...,raw.shape[-1]//2:]):
        x=x.astype(np.float64)
        x-=x.mean(-1,keepdims=True)
        x/=np.maximum(np.sqrt(np.mean(x*x,axis=-1,keepdims=True)),1e-8)
        window=np.hanning(x.shape[-1])
        lines=freq[:,None,None]*np.arange(1,4)[None,:,None]+np.array([-.8,0.,.8])
        phase=np.exp(-2j*np.pi*lines[...,None]*np.arange(x.shape[-1])/250)
        complex_value=(x*window)@phase.reshape(-1,x.shape[-1]).T/window.sum()
        coefficients=complex_value.reshape(len(x),3,8,3,3).transpose(0,2,3,4,1)
        energy=np.square(np.abs(coefficients)).mean(-1)
        contrast=np.log((energy[...,1]+1e-5)/(.5*(energy[...,0]+energy[...,2])+1e-5))
        center=coefficients[...,1,:]
        total=np.square(np.abs(center)).sum(-1)
        coherence=(np.square(np.abs(center.sum(-1)))-total)/(2*total+1e-10)
        pieces.extend((contrast,coherence))
    feature=np.concatenate(pieces,axis=-1)
    assert feature.shape==(len(raw),8,12) and np.isfinite(feature).all()
    return (feature-feature.mean(1,keepdims=True)).astype(np.float32)

def taper(points):
    w = np.ones(points)
    w[:EARLY] = 0.25 + 0.75 * (1 - np.cos(np.pi * np.arange(EARLY) / (EARLY - 1))) / 2
    return w

def weighted_center(x, w):
    return (x - (x @ w / w.sum())[..., None]) * np.sqrt(w)

def ref_basis(ref):
    return np.linalg.qr(ref.transpose(0, 2, 1), mode="reduced")[0]

def roots(classic, x, basis):
    q, _ = classic.full_rank_qr(x)
    return np.linalg.svd(np.einsum("itc,ktd->ikcd", q, basis), compute_uv=False)[..., 0]

def fb_scores(x, freq, sos, classic):
    n = x.shape[-1]
    weight = taper(n)
    original_refs = classic.references(n, 5, freq)
    base = ref_basis(original_refs)
    softened = ref_basis(weighted_center(original_refs, weight))
    short = ref_basis(classic.references(n - EARLY, 5, freq))
    band_values = []
    for filt in sos:
        original = sosfiltfilt(filt, x, axis=-1)
        hard_crop = sosfiltfilt(filt, x[..., EARLY:], axis=-1)
        mask = original[..., EARLY:]
        band_values.append(np.stack([
            roots(classic, original - original.mean(-1, keepdims=True), base),
            roots(classic, weighted_center(original, weight), softened),
            roots(classic, mask - mask.mean(-1, keepdims=True), short),
            roots(classic, hard_crop - hard_crop.mean(-1, keepdims=True), short),
        ]))
    values = np.stack(band_values, axis=-1)
    assert np.isfinite(values).all() and values.max() <= 1 + 1e-10
    return values.astype(np.float32) @ WEIGHTS

def main():
    raw, output = map(Path,sys.argv[1:])
    manifest = json.loads((HERE/"BUNDLE_MANIFEST.json").read_bytes())
    assert all(sha(HERE/key)==value for key,value in manifest.items())
    api = classical_api(HERE/"classical_control_source.py")
    with raw.open("rb") as stream:
        query, support = api["parse"](api["Restricted"](stream).load())
    available = np.array([r is not None for r in support])
    indices = np.flatnonzero(np.repeat(~available,48))
    x = np.concatenate(query)[indices,3:6,125:750].astype(np.float32)
    with np.load(HERE/"SELECTED_FILTER_PARAMETERS.npz",allow_pickle=False) as filters:
        sos = [filters[f"band{i}"] for i in range(5)]
    fb = fb_scores(x,FREQ,sos,classic)[[0,2]]
    center = fb[0]-fb[0].mean(-1,keepdims=True)
    delta = fb[1]-fb[0]
    delta -= delta.mean(-1,keepdims=True)
    margin = np.broadcast_to(np.diff(np.sort(fb[0],axis=-1)[...,-2:],axis=-1),center.shape)
    duration = np.ones_like(center)
    features = np.concatenate((np.stack((center,delta,margin,duration),axis=-1),harmonic(x,FREQ)),axis=-1).astype(np.float32)
    scale = fb[0].std(-1,keepdims=True).astype(np.float32)
    with np.load(HERE/"SELECTED_HEADS.npz",allow_pickle=False) as models:
        w,b,v = (models[key] for key in ("w","b","v"))
    z = features[None].reshape(1,-1,16)@w+b[:,None]
    hidden = .5*z*(1+erf(z/np.sqrt(np.float32(2))))
    score = (hidden@v).reshape(105,len(indices),8)
    score -= score.mean(-1,keepdims=True)
    learned = (.25*scale*np.tanh(score)).mean(0,dtype=np.float64)
    with np.load(output/"PREDICTIONS.npz",allow_pickle=False) as data:
        base, mask = data["scores"].reshape(576,8),data["nonoverlap"]
    updated = base.copy()
    updated[indices] += learned
    assert np.isfinite(updated).all()
    target = updated.argmax(-1).reshape(12,48)
    final = output/"PREDICTIONS_FINAL.npz"
    with final.open("xb") as stream:
        np.savez_compressed(stream,scores=updated,predictions=target,mask=mask)
    with (output/"predictions_final.csv").open("x",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["taskID",*[f"S{i}" for i in range(1,13)]])
        writer.writerows([i,*target[:,i].tolist()] for i in range(48))
    import platform
    import scipy
    with (output/"FINAL.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(sha=sha(final),input=sha(raw),python=platform.python_version(),
                       numpy=np.__version__,scipy=scipy.__version__,reference_rows=int(576-len(indices)),
                       answer_reads=0,weights_updated=False),stream,indent=2)

if __name__ == "__main__":
    main()

