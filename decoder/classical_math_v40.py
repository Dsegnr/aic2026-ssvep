"""Own QR/SVD filterbank/template scores, built from numerical primitives."""
import numpy as np
from scipy.signal import butter,cheb1ord,cheby1,sosfiltfilt


def filter_sos(bank,index):
    if bank=='BUTTER_LEGACY':
        return butter(4,[(.02,.04,.06,.08,.10)[index],.36],fs=1,btype='bandpass',output='sos')
    if bank=='CHEBY_AUTHOR':
        order,critical=cheb1ord([(6,14,22,30,38)[index],90],[(4,10,16,24,32)[index],100],3,40,fs=250)
        return cheby1(order,.5,critical,btype='bandpass',fs=250,output='sos')
    raise ValueError('unregistered filterbank')


def references(points,harmonics,frequencies=None):
    frequencies=np.arange(8,16,dtype=np.float64) if frequencies is None else np.asarray(frequencies,np.float64)
    assert frequencies.shape==(8,) and len(np.unique(frequencies))==8 and harmonics in (3,5)
    assert frequencies.min()>0 and harmonics*frequencies.max()<125
    phase=2*np.pi*frequencies[:,None,None]*np.arange(1,harmonics+1)[None,:,None]*np.arange(points)[None,None,:]/250
    ref=np.stack([np.sin(phase),np.cos(phase)],-2).reshape(8,2*harmonics,points)
    ref-=ref.mean(-1,keepdims=True)
    return ref


def full_rank_qr(x):
    q,r=np.linalg.qr(x.transpose(0,2,1),mode='reduced')
    singular=np.linalg.svd(r,compute_uv=False)
    if not np.isfinite(singular).all() or not np.all(singular[:,-1]>1e-10*singular[:,0]):
        raise ValueError('rank-deficient/ill-conditioned input;no silent channel fallback')
    return q,r


def correlation(a,b):
    a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
    norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    assert (norm>0).all()
    return np.sum(a*b,axis=-1)/np.maximum(norm,1e-12)


def scores(raw,bank,harmonics,blocks=None,frequencies=None):
    raw=np.asarray(raw)
    assert raw.ndim==3 and raw.shape[0]>0 and raw.shape[1] in (3,6) and raw.shape[-1]>=100
    assert raw.dtype in (np.float32,np.float64) and np.isfinite(raw).all()
    if blocks is not None:assert len(raw)==blocks*8 and blocks in (4,6)
    ref=references(raw.shape[-1],harmonics,frequencies)
    qref=np.linalg.qr(ref.transpose(0,2,1),mode='reduced')[0]
    weights=np.arange(1,6,dtype=np.float32)**-1.25+.25
    roots=[];cal=None if blocks is None else np.zeros((blocks,len(raw),8),np.float64)
    for band in range(5):
        x=sosfiltfilt(filter_sos(bank,band),raw,axis=-1);x-=x.mean(-1,keepdims=True)
        qx,rx=full_rank_qr(x)
        cross=np.einsum('itc,ktd->ikcd',qx,qref)
        u,s,_=np.linalg.svd(cross,full_matrices=False)
        assert s.min()>=0 and s.max()<=1+1e-10
        roots.append(s[...,0])
        if blocks is None:continue
        wx=np.linalg.solve(rx[:,None],u[...,0,None])[...,0]
        projected_query=np.einsum('ikc,ict->ikt',wx,x)
        for block in range(blocks):
            indices=np.arange(block*8,(block+1)*8);template=x[indices];qt=qx[indices];rt=rx[indices]
            projected_template=np.einsum('ikc,kct->ikt',wx,template)
            r3=correlation(projected_query,projected_template)
            ut,_,_=np.linalg.svd(np.einsum('ktc,ktd->kcd',qt,qref),full_matrices=False)
            wt=np.linalg.solve(rt,ut[...,0,None])[...,0]
            p=np.einsum('kc,ict->ikt',wt,x);v=np.einsum('kc,kct->kt',wt,template)[None]
            r4=correlation(p,v)
            r2=np.linalg.svd(np.einsum('itc,ktd->ikcd',qx,qt),compute_uv=False)[...,0]
            cal[block]+=weights[band]*(s[...,0]**2+r2**2+np.sign(r3)*r3**2+np.sign(r4)*r4**2)/4
    rho=np.stack(roots,axis=-1)
    # Square in float64 before the explicit feature cast, matching legacy CCA5.
    rho1=rho.astype(np.float32);rho2=(rho*rho).astype(np.float32)
    result={'rho':rho1,'rho2':rho2,'fb1':rho1@weights,'fb2':rho2@weights}
    if blocks is not None:result['ecca']=cal.astype(np.float32)
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in result.values())
    return result
