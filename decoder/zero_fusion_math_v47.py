"""Five fixed global no-sample blends; sample policy stays exactly at v45."""
from fractions import Fraction
import numpy as np
from uniform_fusion_math_v43 import ALPHAS, blend

REFERENCE = [1089, 5600, 1065, 5508, 301, 918]
DENOMINATORS = [1200, 6000, 1200, 6000, 320, 960]


def conditions(source, classic, frozen, folds):
    feature = classic['feature_ids'].tolist().index('CHEBY_AUTHOR_C3_H5')
    mapping = {}
    for fold in folds['folds']:
        for domain, prefix in [('Benchmark', 'benchmark'), ('BETA2020', 'beta')]:
            assert not set(fold[prefix + '_training']) & set(fold[prefix + '_validation'])
            for sid in fold[prefix + '_validation']:
                key = domain + '/' + sid
                assert key not in mapping
                mapping[key] = fold['fold']
    assert len(mapping) == 35
    ai = int(np.flatnonzero(frozen['alphas'] == np.float32(.125)).item())
    rows = []
    for name, prefix, ti, wi in [('late', 'bench', 0, 11), ('onset', 'bench', 1, 5), ('beta', 'beta', 0, 5)]:
        people = source[prefix + '_subjects'].tolist()
        expected = [f'S{i}' for i in range(1, 27) if i != 7] if prefix == 'bench' else [f'S{i}' for i in range(21, 31)]
        assert people == expected == classic[prefix + '_subjects'].tolist() == frozen[name + '_subjects'].tolist()
        parents = source['parent_' + prefix + '_seed_scores'][:, wi]
        nn = parents.mean(0, dtype=np.float32)
        fb = classic['bench_fb1'][feature, ti] if prefix == 'bench' else classic['beta_fb1'][feature]
        ecca = classic['bench_ecca'][feature, ti] if prefix == 'bench' else classic['beta_ecca'][feature]
        assert parents.shape == (3,) + fb.shape and nn.shape == fb.shape
        P, T, K = nn.shape
        blocks = T // 8
        assert K == 8 and P == len(people) and T in (32, 48)
        assert ecca.shape == (P, blocks, T, 8)
        cal_nn = np.broadcast_to(nn[:, None], ecca.shape)
        cal = blend(cal_nn, ecca, .125)
        assert np.array_equal(cal, frozen[name + '_cal'][ai])
        assert np.array_equal(fb, frozen[name + '_zero'])
        labels = np.broadcast_to(np.arange(T) % 8, (P, T))
        mask = np.broadcast_to(np.arange(T)[None] // 8 != np.arange(blocks)[:, None], (P, blocks, T))
        cal_count = int(((cal.argmax(-1) == labels[:, None]) & mask).sum())
        domain = 'Benchmark' if prefix == 'bench' else 'BETA2020'
        rows.append({'name': name, 'fb': fb, 'nn': nn, 'parents': parents, 'cal': cal,
                     'labels': labels, 'cal_count': cal_count, 'people': people,
                     'folds': np.asarray([mapping[domain + '/' + sid] for sid in people])})
    assert [v for row in rows for v in [int((row['fb'].argmax(-1) == row['labels']).sum()), row['cal_count']]] == REFERENCE
    return rows


def pairing(old, new, labels):
    a, b = old.argmax(-1) == labels, new.argmax(-1) == labels
    return {'old_correct': int(a.sum()), 'new_correct': int(b.sum()), 'repair': int((~a & b).sum()),
            'harm': int((a & ~b).sum()), 'decisions': int(labels.size)}


def evaluate(inputs, plan):
    assert plan['reference'] == REFERENCE and plan['denominators'] == DENOMINATORS
    assert tuple(plan['alphas']) == ALPHAS
    outputs = {'alphas': np.asarray(ALPHAS, np.float32)}
    for c in inputs:
        n = c['name']
        outputs[n + '_zero'] = np.stack([blend(c['nn'], c['fb'], a) for a in ALPHAS])
        outputs[n + '_cal'] = c['cal']
        outputs[n + '_subjects'] = np.asarray(c['people'])
        outputs[n + '_folds'] = c['folds']
        assert np.array_equal(outputs[n + '_zero'][0], c['fb'])
    rows = []
    for ai, alpha in enumerate(ALPHAS):
        correct, details = [], {}
        for c in inputs:
            old, new, labels = c['fb'], outputs[c['name'] + '_zero'][ai], c['labels']
            correct.extend([int((new.argmax(-1) == labels).sum()), c['cal_count']])
            persons = []
            for pi, sid in enumerate(c['people']):
                persons.append({'subject': sid, 'fold': int(c['folds'][pi]), **pairing(old[pi], new[pi], labels[pi])})
            folds = []
            for fold in range(5):
                members = c['folds'] == fold
                assert members.any()
                folds.append({'fold': fold, 'members': np.asarray(c['people'])[members].tolist(),
                              **pairing(old[members], new[members], labels[members])})
            seeds = []
            for seed in range(3):
                seeds.append({'seed': seed, **pairing(old, blend(c['parents'][seed], old, alpha), labels)})
            details[c['name']] = {**pairing(old, new, labels), 'persons': persons, 'folds': folds,
                                 'auxiliary_parent_seeds': seeds,
                                 'regressed': [p['subject'] for p in persons if p['new_correct'] < p['old_correct']]}
        delta = [a - b for a, b in zip(correct, REFERENCE)]
        assert all(delta[i] == 0 for i in (1, 3, 5))
        eligible = all(delta[i] >= 0 for i in (0, 2, 4)) and any(delta[i] > 0 for i in (0, 2, 4))
        rank = sum((Fraction(correct[i], DENOMINATORS[i]) for i in (0, 2, 4)), Fraction())
        rows.append({'alpha': alpha, 'correct': correct, 'delta': delta, 'eligible': eligible,
                     'rank_fraction': [rank.numerator, rank.denominator], 'details': details})
    assert rows[0]['correct'] == REFERENCE
    eligible = [r for r in rows if r['eligible']]
    best = min(eligible, key=lambda r: (-Fraction(*r['rank_fraction']), r['alpha'])) if eligible else None
    return rows, outputs, None if best is None else best['alpha']
