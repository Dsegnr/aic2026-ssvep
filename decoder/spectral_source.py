"""Frozen complex-spectrum features."""

def spectral(x,norm):
    x=x.astype('float64');x-=x.mean(-1,keepdims=True);rms=np.sqrt((x*x).mean(-1,keepdims=True) if norm=='channel' else (x*x).mean((-1,-2),keepdims=True));x/=np.maximum(rms,1e-8);n=x.shape[-1];f=np.arange(8,16)[:,None,None]*np.arange(1,4)[None,:,None]+np.array([-.5,0,.5])[None,None,:];p=2*np.pi*f[...,None]*np.arange(n)/250;refs=np.stack([np.cos(p),-np.sin(p)],axis=-2);v=np.einsum('bcn,khdqn->bkchdq',x,refs,optimize=True)/n;assert v.shape==(len(x),8,3,3,3,2) and np.isfinite(v).all();return v.astype('float32')
