"""Apply the frozen no-sample score to an original AIC signal file."""
import ast
import json
import os
import pickle
from pathlib import Path
import sys

import numpy as np

from wavebank import bound, sha


def main():
    bundle,raw,prediction,candidate,output=map(Path,sys.argv[1:])
    sys.addaudithook(lambda event,args: None if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike))
                     else ensure_blind(args[0]))
    sys.path.insert(0,str(bundle))
    from replay_delta import classic,fb_scores,FREQ,harmonic

    parser=ast.parse((bundle/"classical_control_source.py").read_text(encoding="utf-8"))
    names={"Restricted","epoch_raw","parse"}
    constants={"CHANNELS","SUBJECTS"}
    nodes=[n for n in parser.body if
           (isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names) or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
    assert len(nodes)==5
    api={"np":np,"pickle":pickle}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<verified_aic_parser>","exec"),api)
    with raw.open("rb") as f:
        query,support=api["parse"](api["Restricted"](f).load())
    assert len(query)==len(support)==12 and all(q.shape==(48,6,750) for q in query)
    available=np.array([s is not None for s in support])
    use=np.flatnonzero(np.repeat(~available,48))
    with np.load(prediction,allow_pickle=False) as f:
        score,pred,nonoverlap=f["scores"],f["predictions"].ravel(),f["mask"].ravel()
    np.testing.assert_array_equal(pred,score.argmax(-1))
    assert score.shape==(576,8) and np.isfinite(score).all()
    spec=json.loads(bound(candidate,"3a1b634365a5a394b68eda358410f8218ca092ffb186e3e2c87318a369efe45d").read_bytes())
    assert spec["dose"]==.5 and spec["mode"]=="CP"
    wave=np.concatenate(query)[use,3:6,125:750].astype(np.float32)
    with np.load(bundle/"SELECTED_FILTER_PARAMETERS.npz",allow_pickle=False) as f:
        sos=[f[f"band{i}"] for i in range(5)]
    measured,masked=fb_scores(wave,FREQ,sos,classic)[[0,2]].astype(float)
    features=np.concatenate((np.stack((measured,masked-measured),axis=-1),harmonic(wave,FREQ)),axis=-1)

    values=np.concatenate((measured[...,None],features[...,2:5]),axis=-1)
    left=np.r_[1,np.arange(7)]
    right=np.r_[np.arange(1,8),6]
    neighbors=values-np.maximum(values[:,left],values[:,right])
    features=np.concatenate((features,neighbors),axis=-1)
    features-=features.mean(axis=1,keepdims=True)
    assert features.shape==(len(use),8,18) and np.isfinite(features).all()

    original_v309=score.copy()
    prior=json.loads(bound(Path(__file__).resolve().parent/"INCUMBENT.json",
                           "77cb0cba98d2ba86bf5f1066f4a818a4ec58597f3524573c7b21a96d7672ecb1").read_bytes())
    old_residual=[]
    for w,b,v,r in zip(prior["w"],prior["b"],prior["v"],prior["rms"],strict=True):
        z=(np.tanh((features/np.asarray(r))@w+b)@v)[...,0]
        z-=z.mean(-1,keepdims=True)
        old_residual.append(.5*np.tanh(z))
    rawbase=original_v309[use]
    sd=rawbase.std(-1,keepdims=True)
    norm=np.divide(rawbase-rawbase.mean(-1,keepdims=True),sd,out=np.zeros_like(rawbase),where=sd>0)
    score[use]=norm+.5*np.mean(old_residual,axis=0)
    score[use[sd[:,0]==0]]=rawbase[sd[:,0]==0]
    pred=score.argmax(-1)
    cp=harmonic(np.concatenate(query)[use,:3,125:750].astype(np.float32),FREQ)
    features=np.concatenate((features,cp,np.zeros_like(cp)),axis=-1)
    residual=[]
    for w,b,v,r in zip(spec["w"],spec["b"],spec["v"],spec["rms"],strict=True):
        r=np.array(r)
        assert r.shape==(42,) and (r>0).all()
        z=(np.tanh((features/r)@w+b)@v)[...,0]
        z-=z.mean(-1,keepdims=True)
        residual.append(.5*np.tanh(z))
    residual=np.mean(residual,axis=0)
    base=original_v309[use]
    sd=base.std(-1,keepdims=True)
    norm=np.divide(base-base.mean(-1,keepdims=True),sd,out=np.zeros_like(base),where=sd>0)
    updated=norm+.5*residual
    updated[sd[:,0]==0]=base[sd[:,0]==0]
    both=score.copy()
    both[use]=updated
    switch=both.argmax(-1)[use]!=pred[use]
    with output.open("xb") as f:
        np.savez_compressed(f,scores=np.stack((score,both)),predictions=np.stack((pred,both.argmax(-1))),
                            nonoverlap=nonoverlap,available=available,ids=np.arange(576),
                            features=features,residual=residual,switch=switch,original_v309=original_v309)


def ensure_blind(path):
    assert Path(os.fsdecode(path)).name.casefold()!="competition_answer.csv"


if __name__=="__main__":
    main()
