"""Separate fixed trained corrections from the former analytic score baseline."""
from fractions import Fraction
import numpy as np
from zero_fusion_math_v47 import conditions as original_conditions, REFERENCE, DENOMINATORS

ALPHAS = (0., .125, .25, .5, 1.)


def compose(current, neural, old, alpha):
    values = [np.asarray(v) for v in (current, neural, old)]
    if not all(v.shape == values[0].shape and v.ndim >= 2 and v.shape[-1] == 8 and v.dtype == np.float32 and np.isfinite(v).all() for v in values):
        raise ValueError('finite equal-shape float32 class scores required;no broadcasting')
    if alpha not in ALPHAS:
        raise ValueError('unregistered correction weight')
    result = current + np.float32(alpha) * (neural - old)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def conditions(source, classic, frozen, fold_binding):
    rows = original_conditions(source, classic, frozen, fold_binding)
    old_i = classic['feature_ids'].tolist().index('BUTTER_LEGACY_C3_H3')
    new_i = classic['feature_ids'].tolist().index('CHEBY_AUTHOR_C3_H5')
    for c, ti in zip(rows, [0, 1, 0]):
        prefix = 'beta' if c['name'] == 'beta' else 'bench'
        def value(i, power):
            return classic[f'bench_fb{power}'][i, ti] if prefix == 'bench' else classic[f'beta_fb{power}'][i]
        c['old'] = value(old_i, 2)
        assert np.array_equal(c['fb'], value(new_i, 1))
        c['residual'] = c['nn'] - c['old']
        c['seed_residuals'] = c['parents'] - c['old'][None]
        assert c['old'].shape == c['nn'].shape and c['old'].dtype == np.float32
        c['max_abs_residual'] = float(np.max(np.abs(c['seed_residuals'])))
        assert c['max_abs_residual'] <= .09375 + 2e-6, 'old analytic baseline incompatible with structural residual bound'
        c['analytic_controls'] = {'BUTTER_C3_H3_RHO2': c['old'], 'BUTTER_C3_H3_RHO1': value(old_i, 1),
                                  'CHEBY_C3_H5_RHO2': value(new_i, 2), 'CHEBY_C3_H5_RHO1': c['fb']}
    return rows


def paired(old, new, truth):
    a, b = old.argmax(-1) == truth, new.argmax(-1) == truth
    return {'old_correct': int(a.sum()), 'new_correct': int(b.sum()), 'repair': int((~a & b).sum()),
            'harm': int((a & ~b).sum()), 'decisions': int(truth.size)}


def evaluate(inputs, plan):
    assert plan['reference'] == REFERENCE and plan['denominators'] == DENOMINATORS and tuple(plan['alphas']) == ALPHAS
    outputs = {'alphas': np.asarray(ALPHAS, np.float32)}
    mechanism = []
    for c in inputs:
        name = c['name']
        outputs[name + '_zero'] = np.stack([compose(c['fb'], c['nn'], c['old'], a) for a in ALPHAS])
        outputs[name + '_cal'] = c['cal']
        outputs[name + '_residual'] = c['residual']
        outputs[name + '_old_base'] = c['old']
        outputs[name + '_subjects'] = np.asarray(c['people'])
        outputs[name + '_folds'] = c['folds']
        assert np.array_equal(outputs[name + '_zero'][0], c['fb'])
        controls = {k: paired(c['fb'], v, c['labels']) for k, v in c['analytic_controls'].items()}
        mechanism.append({'condition': name, 'analytic_controls': controls,
                          'old_base_vs_old_NN': paired(c['old'], c['nn'], c['labels']),
                          'all3seed_max_abs_residual': c['max_abs_residual'], 'fixed_bound': .09375, 'fixed_float32_tolerance': 2e-6})
    rows = []
    for ai, alpha in enumerate(ALPHAS):
        correct, details = [], {}
        for c in inputs:
            old, new, y = c['fb'], outputs[c['name'] + '_zero'][ai], c['labels']
            count = paired(old, new, y)
            correct.extend([count['new_correct'], c['cal_count']])
            persons = [{'subject': sid, 'fold': int(c['folds'][i]), **paired(old[i], new[i], y[i])} for i, sid in enumerate(c['people'])]
            folds = []
            for f in range(5):
                member = c['folds'] == f
                folds.append({'fold': f, 'members': np.asarray(c['people'])[member].tolist(), **paired(old[member], new[member], y[member])})
            seeds = [{'seed': seed, **paired(old, compose(old, c['parents'][seed], c['old'], alpha), y)} for seed in range(3)]
            # Deterministic label-free trial shift, diagnostic only; not an eligible model.
            shifted = old + np.float32(alpha) * np.roll(c['residual'], 1, axis=1)
            details[c['name']] = {**count, 'persons': persons, 'folds': folds, 'auxiliary_parent_seeds': seeds,
                                 'fixed_shifted_residual_diagnostic_only': paired(old, shifted, y),
                                 'regressed': [p['subject'] for p in persons if p['new_correct'] < p['old_correct']]}
        delta = [a - b for a, b in zip(correct, REFERENCE)]
        assert all(delta[i] == 0 for i in (1, 3, 5))
        eligible = all(delta[i] >= 0 for i in (0, 2, 4)) and any(delta[i] > 0 for i in (0, 2, 4))
        rank = sum((Fraction(correct[i], DENOMINATORS[i]) for i in (0, 2, 4)), Fraction())
        rows.append({'alpha': alpha, 'correct': correct, 'delta': delta, 'eligible': eligible,
                     'rank_fraction': [rank.numerator, rank.denominator], 'details': details})
    assert rows[0]['correct'] == REFERENCE
    eligible = [r for r in rows if r['eligible']]
    selected = min(eligible, key=lambda r: (-Fraction(*r['rank_fraction']), r['alpha']))['alpha'] if eligible else None
    return rows, outputs, selected, mechanism
