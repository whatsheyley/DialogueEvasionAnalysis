import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_experiment import metric, QE, QN

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_one(folder, name, labels, expected, gold):
    p = pd.read_csv(folder / f'predictions_{name}.csv')
    assert p.id.is_unique and p.id.tolist() == gold.id.tolist(), name
    assert p.gold.tolist() == gold.label.tolist(), name
    probs = p[['p_' + s.replace(' ', '_') for s in labels]].to_numpy()
    assert (probs >= 0).all() and np.allclose(probs.sum(1), 1), name
    pred = np.asarray(labels)[probs.argmax(1)]
    assert np.array_equal(p.prediction, pred), name
    m = metric(p.gold, pred, labels)
    assert m['confusion'] == expected['confusion'], name
    for k in ('accuracy','macro_f1','macro_p','macro_r'):
        assert abs(m[k] - expected[k]) < 1e-12, (name,k)
    for label in labels:
        for k,v in m['per_class'][label].items():
            assert abs(v - expected['per_class'][label][k]) < 1e-12, (name,label,k)
    return p


def verify(results, trials):
    if not __debug__:
        raise RuntimeError('请勿使用 -O 或 -OO')
    report = read(ROOT/'scores.json')
    qe = pd.read_csv(results/'eval_qe.csv')
    val = pd.read_csv(results/'eval_qnli.csv')
    assert len(qe) == 308 and len(val) == 5463
    for name, expected in report['main'].items():
        target = name in ('direct','target_baseline','target_adapted')
        check_one(results, name, QN if target else QE, expected, val if target else qe)
    runs = report['efficiency']['runs']
    assert len(runs) == 22
    for t in runs:
        name = 'n{ngram}_{percent}_{seed}'.format(**t)
        p = check_one(trials,name,QN,t,val)
        if t['percent'] == 100:
            tag = 'target_baseline' if t['ngram'] == 1 else 'target_adapted'
            main = pd.read_csv(results/f'predictions_{tag}.csv')
            assert np.allclose(main.p_entailment,p.p_entailment,rtol=0,atol=1e-10)
    for s in report['efficiency']['summary']:
        group = [t for t in runs if (t['percent'],t['ngram']) == (s['percent'],s['ngram'])]
        assert len(group) == s['trials']
        for k in ['accuracy','macro_f1']:
            assert np.isclose(np.mean([t[k] for t in group]),s[k])
        if len(group)>1:
            assert np.isclose(np.std([t['macro_f1'] for t in group],ddof=1),s['sd'])
    print('OK: 10 baseline/transfer settings, 22 training runs, 6 summaries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--trials', type=Path, default=Path('efficiency'))
    args = parser.parse_args()
    verify(args.results,args.trials)
