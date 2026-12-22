import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_experiment as lab

SEEDS = (42, 43, 44, 45, 46)


def subsets(train, seed):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(train.label.to_numpy() == c)) for c in lab.QN]
    previous = set()
    for rate in (10, 30):
        ids = np.sort(np.concatenate([g[:round(len(g) * rate / 100)] for g in groups]))
        assert previous.issubset(ids) and len(np.unique(ids)) == len(ids)
        previous = set(ids)
        yield rate, train.iloc[ids]


def evaluate(train, val, pct, seed, ngram, out):
    vec, model, x = lab.lexical_fit(train, ngram, True)
    prob = lab.predict(model, vec.transform(lab.pair_text(val)), lab.QN)
    name = f'n{ngram}_{pct}_{seed}'
    m = lab.save_predictions(out, name, val, lab.QN, prob)
    return dict(ngram=ngram, percent=pct, seed=seed, rows=len(train),
                positives=int((train.label == lab.QN[0]).sum()), features=x.shape[1],
                iterations=int(model.n_iter_[0]), **m)


def run(assets, out):
    out.mkdir(exist_ok=True, parents=True)
    train, _ = lab.read_data(assets, 'qnli_train')
    val, _ = lab.read_data(assets, 'qnli_validation')
    overlap = lab.overlap(train, val)
    assert overlap['same_pairs'] == 0
    stats = []
    for seed in SEEDS:
        for pct, frame in subsets(train, seed):
            for n in (1, 2):
                stats.append(evaluate(frame, val, pct, seed, n, out))
    for n in (1, 2):
        stats.append(evaluate(train, val, 100, lab.SEED, n, out))
    summary = []
    for (n, pct), group in pd.DataFrame(stats).groupby(['ngram','percent']):
        f = group.macro_f1
        summary.append(dict(ngram=int(n), percent=int(pct), rows=int(group.rows.iloc[0]),
                            trials=len(group), accuracy=float(group.accuracy.mean()),
                            macro_f1=float(f.mean()), sd=float(f.std()) if len(f)>1 else None,
                            low=float(f.min()), high=float(f.max())))
    (out/'efficiency.json').write_text(json.dumps(dict(overlap=overlap,runs=stats,summary=summary),
                                      ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, default=Path('assets'))
    p.add_argument('--out', type=Path, default=Path('efficiency'))
    args = p.parse_args()
    with threadpool_limits(limits=lab.THREADS):
        run(args.assets, args.out)
