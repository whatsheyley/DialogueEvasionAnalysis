import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_experiment as lab


def paired_test(base, other):
    labels = lab.QE
    g = pd.Categorical(base['group']).codes
    def matrices(frame):
        i = pd.Categorical(frame.gold, categories=labels).codes
        j = pd.Categorical(frame.prediction, categories=labels).codes
        counts = np.zeros((g.max() + 1, 3, 3), dtype=np.int64)
        np.add.at(counts, (g, i, j), 1)
        return counts
    assert base[['id', 'gold', 'group']].equals(other[['id', 'gold', 'group']])
    a, b = matrices(base), matrices(other)
    idx = np.random.default_rng(lab.SEED).integers(len(a), size=(10000, len(a)))
    def scores(x):
        c = x[idx].sum(axis=1)
        den = c.sum(axis=1) + c.sum(axis=2)
        num = 2 * c.diagonal(axis1=1, axis2=2)
        return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0).mean(axis=1)
    delta = scores(b) - scores(a)
    ok1, ok2 = base.gold == base.prediction, other.gold == other.prediction
    return {'groups':len(a), 'ci95':np.quantile(delta, [.025, .975]).tolist(),
            'corrected':int((~ok1 & ok2).sum()), 'lost':int((ok1 & ~ok2).sum()),
            'same_correct':int((ok1 & ok2).sum()), 'same_wrong':int((~ok1 & ~ok2).sum())}


def compare(root, results, out):
    random.seed(lab.SEED)
    np.random.seed(lab.SEED)
    out.mkdir(parents=True, exist_ok=True)
    train, _ = lab.read_data(root / 'assets', 'qe_train')
    test, _ = lab.read_data(root / 'assets', 'qe_test')
    counts = train.groupby(['text_a','text_b']).label.nunique()
    mapping = train.groupby('evasion_label').label.unique()
    assert len(mapping) == 9 and all(len(v) == 1 for v in mapping)
    parent = {k: v[0] for k,v in mapping.items()}
    base = pd.read_csv(results / 'predictions_tf12.csv')
    hybrid = pd.read_csv(results / 'predictions_hybrid.csv')
    tick = time.perf_counter()
    vec, clf, x = lab.lexical_fit(train, 2, True)
    xt = vec.transform(lab.pair_text(test))
    assert np.array_equal(clf.predict(xt), base.prediction)
    fine = lab.train_lr(x, train.evasion_label, True)
    prob = fine.predict_proba(xt)
    y = pd.DataFrame({'id':test.id,'group':test.group,'gold':test.label})
    y['strategy'] = fine.classes_[prob.argmax(axis=1)]
    y['prediction'] = y.strategy.map(parent)
    for j, label in enumerate(fine.classes_):
        y['p_' + label] = prob[:,j]
    for label in lab.QE:
        y['p_' + label] = prob[:,[parent[l] == label for l in fine.classes_]].sum(axis=1)
    assert np.allclose(prob.sum(axis=1), 1.0)
    y.to_csv(out / 'two_step.csv', index=False)
    duration = time.perf_counter() - tick
    enc = lab.MiniLM(root / 'assets')
    limit = lab.MAX_TOKENS
    try:
        lab.MAX_TOKENS = 1000000
        lengths = test.text_b.apply(lambda t: len(enc.tokenize(t)))
    finally:
        lab.MAX_TOKENS = limit
    pairs = test[['id','label','len_b']].copy()
    pairs['wordpieces_with_specials'] = lengths
    pairs['truncated'] = lengths > limit
    pairs['tf12'] = base.prediction.to_numpy()
    pairs['hybrid'] = hybrid.prediction.to_numpy()
    pairs['two_step'] = y.prediction
    pairs.to_csv(out / 'paired.csv', index=False)
    data = {'train_unique_pairs':int(len(counts)),'conflicting_pairs':int((counts>1).sum()),
            'truncated_test_answers':int((lengths>limit).sum()),'mapping':parent,
            'hybrid_vs_tf12':paired_test(base,hybrid),
            'two_step_vs_tf12':paired_test(base,y),
            'two_step':lab.metric(y.gold,y.prediction,lab.QE),
            'iterations':{'tf12':int(clf.n_iter_[0]),'two_step':int(fine.n_iter_[0])},
            'seconds_both_models':duration}
    print(json.dumps(data, ensure_ascii=False, indent=2))
    (out / 'comparison.json').write_text(json.dumps(data,ensure_ascii=False,indent=2), encoding='utf-8')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path,default=root / 'results')
    p.add_argument('--out', type=Path, default=root / 'comparison')
    args = p.parse_args()
    with threadpool_limits(limits=lab.THREADS):
        compare(root,args.results,args.out)

