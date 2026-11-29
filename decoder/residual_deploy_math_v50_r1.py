"""Normal inference entry for an aligned fixed trained residual, with no label use."""
import numpy as np
from residual_alignment_math_v49 import compose
from uniform_fusion_math_v43 import blend

WEIGHTS = np.frombuffer(bytes.fromhex('0000a03f7ea22b3fddd6003f7a82da3ea07ac43e'),dtype='<f4').copy()


def old_base(cca):
    cca = np.asarray(cca)
    if cca.ndim < 3 or cca.shape[-2:] != (8, 5) or cca.dtype != np.float32 or not np.isfinite(cca).all():
        raise ValueError('finite float32 per-query8-candidate5-band CCA required')
    value = np.multiply(cca[...,0],WEIGHTS[0],dtype=np.float32)
    for i in range(1,5):
        term=np.multiply(cca[...,i],WEIGHTS[i],dtype=np.float32)
        value=np.add(value,term,dtype=np.float32)
    assert value.dtype == np.float32 and np.isfinite(value).all()
    return value


def zero_scores(neural_mean, current_fb, old_cca_base):
    return compose(current_fb, neural_mean, old_cca_base, .5)


def sample_scores(neural_mean, current_ecca):
    return blend(neural_mean, current_ecca, .125)
