"""v40 selected mathematics with an explicit, separate eight-template API."""
import numpy as np
from scipy.signal import sosfiltfilt
from classical_math_v40 import filter_sos, references, full_rank_qr, correlation


def scores(query, templates=None, frequencies=None, sos=None):
    query = np.asarray(query)
    assert query.ndim == 3 and query.shape[0] > 0 and query.shape[1:] == (3, 625)
    assert query.dtype == np.float32 and np.isfinite(query).all()
    if templates is not None:
        templates = np.asarray(templates)
        assert templates.shape == (8, 3, 625) and templates.dtype == np.float32 and np.isfinite(templates).all()
    if sos is None:
        sos = [filter_sos('CHEBY_AUTHOR', band) for band in range(5)]
    assert len(sos) == 5 and all(np.isfinite(s).all() for s in sos)
    ref = references(625, 5, frequencies)
    qref = np.linalg.qr(ref.transpose(0, 2, 1), mode='reduced')[0]
    weights = np.arange(1, 6, dtype=np.float32)**-1.25 + .25
    n = len(query)
    raw = query if templates is None else np.concatenate([query, templates])
    roots = []
    cal = None if templates is None else np.zeros((n, 8), np.float64)
    for band in range(5):
        allx = sosfiltfilt(sos[band], raw, axis=-1)
        allx -= allx.mean(-1, keepdims=True)
        allq, allr = full_rank_qr(allx)
        x, qx, rx = allx[:n], allq[:n], allr[:n]
        u, s, _ = np.linalg.svd(np.einsum('itc,ktd->ikcd', qx, qref), full_matrices=False)
        assert s.min() >= 0 and s.max() <= 1 + 1e-10
        roots.append(s[..., 0])
        if templates is None:
            continue
        template, qt, rt = allx[n:], allq[n:], allr[n:]
        wx = np.linalg.solve(rx[:, None], u[..., 0, None])[..., 0]
        projected_query = np.einsum('ikc,ict->ikt', wx, x)
        projected_template = np.einsum('ikc,kct->ikt', wx, template)
        r3 = correlation(projected_query, projected_template)
        ut, _, _ = np.linalg.svd(np.einsum('ktc,ktd->kcd', qt, qref), full_matrices=False)
        wt = np.linalg.solve(rt, ut[..., 0, None])[..., 0]
        p = np.einsum('kc,ict->ikt', wt, x)
        v = np.einsum('kc,kct->kt', wt, template)[None]
        r4 = correlation(p, v)
        r2 = np.linalg.svd(np.einsum('itc,ktd->ikcd', qx, qt), compute_uv=False)[..., 0]
        cal += weights[band] * (s[..., 0]**2 + r2**2 + np.sign(r3)*r3**2 + np.sign(r4)*r4**2) / 4
    rho = np.stack(roots, axis=-1)
    result = {'rho': rho.astype(np.float32), 'rho2': (rho*rho).astype(np.float32)}
    result['fb1'] = result['rho'] @ weights
    result['fb2'] = result['rho2'] @ weights
    if cal is not None:
        result['ecca'] = cal.astype(np.float32)
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in result.values())
    return result
