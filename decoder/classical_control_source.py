"""Frozen competition input interface."""

CHANNELS = ['CP3','CPz','CP4','PO3','POz','PO4']


SUBJECTS = [f'S{i}' for i in range(1,13)]


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        # This CPU runtime is NumPy 1.26; the official pickle uses NumPy 2's alias.
        allowed = {('numpy._core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
                   ('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
                   ('numpy','ndarray'):np.ndarray, ('numpy','dtype'):np.dtype}
        if (module,name) not in allowed:
            raise ValueError((module,name))
        return allowed[(module,name)]


def epoch_raw(e, label=None):
    assert set(e)=={'targetID','freq','srate','channels','eeg'}
    assert e['srate']==250 and e['channels']==CHANNELS
    assert e['targetID']==(-1 if label is None else label)
    assert e['freq']==(0 if label is None else label+8)
    x=np.asarray(e['eeg'])
    assert x.shape==(6,750) and x.dtype in (np.float32,np.float64) and np.isfinite(x).all()
    return x


def parse(data):
    assert list(data)==SUBJECTS
    queries, templates = [], []
    for si,sid in enumerate(SUBJECTS):
        g=data[sid]
        assert set(g) in ({'sample','dataepoch'},{'dataepoch'})
        assert isinstance(g['dataepoch'],list) and len(g['dataepoch'])==48
        queries.append(np.stack([epoch_raw(e) for e in g['dataepoch']]))
        sample=g.get('sample')
        if sample is None or (isinstance(sample,list) and len(sample)==0):
            assert si>=6
            templates.append(None)
        else:
            assert si<6 and isinstance(sample,list) and len(sample)==8
            assert sorted(e['targetID'] for e in sample)==list(range(8))
            sample=sorted(sample,key=lambda e:e['targetID'])
            templates.append(np.stack([epoch_raw(e,k) for k,e in enumerate(sample)]))
    assert len([x for x in templates if x is not None])==6
    return queries,templates


def actual_predict(data, sos):
    q,t=parse(data)
    final,fb,ecca=[],[],[]
    for si in range(12):
        query=q[si].astype(np.float32)[:,3:6,125:750]
        template=None if t[si] is None else t[si].astype(np.float32)[:,3:6,125:750]
        out=scores(query,template,sos=sos)
        fb.append(out['fb1'])
        if template is not None:
            ecca.append(out['ecca']);final.append(out['ecca'])
        else:
            final.append(out['fb1'])
    return {'scores':np.stack(final),'fb1':np.stack(fb),'ecca':np.stack(ecca),
            'predictions':np.stack(final).argmax(-1)}
