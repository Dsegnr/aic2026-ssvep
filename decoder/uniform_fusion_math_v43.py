"""Registered uniform linear blend of already-computed classification scores."""
import numpy as np

ALPHAS = (0., .125, .25, .5, .75)


def valid_scores(value):
    value = np.asarray(value)
    if value.ndim < 2 or value.shape[-1] != 8 or value.size == 0:
        raise ValueError('score dimensions must end in eight candidates')
    if value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError('scores must be finite float32')
    return value


def blend(neural, ecca, alpha):
    neural, ecca = valid_scores(neural), valid_scores(ecca)
    if neural.shape != ecca.shape:
        raise ValueError('no implicit subject/template broadcasting')
    if alpha not in ALPHAS:
        raise ValueError('unregistered frozen source weight')
    a = np.float32(alpha)
    result = (np.float32(1) - a) * ecca + a * neural
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def choose(fbcca, neural, ecca, alpha, availability):
    if alpha not in ALPHAS:
        raise ValueError('unregistered frozen source weight')
    if availability not in ('complete', 'absent'):
        raise ValueError('unknown sample availability')
    fbcca = valid_scores(fbcca)
    if availability == 'absent':
        if neural is not None or ecca is not None:
            raise ValueError('missing sample branch accepts neither neural nor template scores')
        return fbcca.copy()
    value = blend(neural, ecca, alpha)
    if value.shape != fbcca.shape:
        raise ValueError('query rows do not align')
    return value
