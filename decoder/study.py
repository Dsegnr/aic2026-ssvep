import numpy as np
from scipy.signal import sosfiltfilt
from classical_math_v40 import references, full_rank_qr, correlation
from classical_math_v41 import scores as canonical

ALPHA=np.array([0.,.25,.5,.75])


W=np.arange(1,6,dtype=np.float32)**-1.25+.25


def signed_square(r):
    return np.sign(r)*r*r


def decompose(q,freq,sos):
    qref=np.linalg.qr(references(625,5,freq).transpose(0,2,1),mode='reduced')[0]
    h3=np.linalg.qr(references(625,3,freq).transpose(0,2,1),mode='reduced')[0]
    data=[]
    for bank in sos:
        x=sosfiltfilt(bank,q,axis=-1)
        x-=x.mean(-1,keepdims=True)
        qx,rx=full_rank_qr(x)
        u,roots,_=np.linalg.svd(np.einsum('itc,ktd->ikcd',qx,qref),full_matrices=False)
        direction=np.linalg.solve(rx[:,None],u[...,0,None])[...,0]
        data.append((x,qx,roots[...,0],direction))
    return h3,data


def correction(q,freq,sos,src_block,query_ids,parts=None,check_base=False):
    # A single sample per frequency. Query order can be arbitrary.
    h3,bands=decompose(q,freq,sos) if parts is None else parts
    sizes=src_block.shape==(8,) and query_ids.ndim==1
    assert sizes and not np.intersect1d(src_block,query_ids).size
    output=np.zeros((len(query_ids),4,8))
    raw=np.zeros((len(query_ids),8))
    for b,(x,qx,roots,direction) in enumerate(bands):
        template=x[src_block]
        z=template @ h3
        projected=z @ h3.transpose(0,2,1)
        assert np.max(abs((template-projected)@h3))<1e-8*max(1,np.max(abs(template)))
        assert np.linalg.norm(projected)<=np.linalg.norm(template)*(1+1e-12)
        query=x[query_ids]
        wx=direction[query_ids]
        wt=direction[src_block,np.arange(8)]
        q3=np.einsum('ikc,ict->ikt',wx,query)
        q4=np.einsum('kc,ict->ikt',wt,query)
        ref3=np.einsum('ikc,kct->ikt',wx,template)
        ref4=np.einsum('kc,kct->kt',wt,template)[None]
        shift3=np.einsum('ikc,kct->ikt',wx,projected-template)
        shift4=np.einsum('kc,kct->kt',wt,projected-template)[None]
        old=signed_square(correlation(q3,ref3))+signed_square(correlation(q4,ref4))
        for a,mix in enumerate(ALPHA[1:],start=1):
            new=signed_square(correlation(q3,ref3+mix*shift3))+signed_square(correlation(q4,ref4+mix*shift4))
            output[:,a]+=W[b]*(new-old)/4
        if check_base:
            r2=np.linalg.svd(np.einsum('itc,ktd->ikcd',qx[query_ids],qx[src_block]),compute_uv=False)[...,0]
            raw+=W[b]*(roots[query_ids]**2+r2**2+old)/4
    error=None
    if check_base:
        ref=canonical(q[query_ids],q[src_block],frequencies=freq,sos=sos)['ecca']
        error=float(abs(ref-raw).max())
        assert error<2e-6 and np.array_equal(ref.argmax(-1),raw.argmax(-1))
    assert np.isfinite(output).all()
    return output,error
