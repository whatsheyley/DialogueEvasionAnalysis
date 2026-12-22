from pathlib import Path
import json
import pandas as pd
from run_experiment import metric, QN


def diagnose(results, trials):
    source = pd.read_csv(results/'eval_qe.csv')
    target = pd.read_csv(results/'eval_qnli.csv')
    cols = ['url', 'interview_question', 'text_b']
    mixed = source.groupby(cols).label.transform('nunique') > 1
    counts = {}
    for model in ('tf12','minilm','hybrid'):
        p = pd.read_csv(results/f'predictions_{model}.csv').set_index('id')
        source[model] = source.id.map(p.prediction)
        assert source[model].notna().all()
        g = source[mixed].groupby(cols)[model]
        counts[model] = int((g.nunique() == 1).sum())
    output = dict(turns=int(source.groupby(cols).ngroups),
                  mixed=int(source[mixed].groupby(cols).ngroups), uniform=counts)
    scores = []
    for name in ('direct','target_baseline','target_adapted'):
        y = pd.read_csv(results/f'predictions_{name}.csv').set_index('id')
        target[name] = target.id.map(y.prediction)
        assert target[name].notna().all()
        scores.append({'model':name,'predicted_positive':int(target[name].eq(QN[0]).sum()),
                       'true_positive':int((target[name].eq(QN[0]) & target.label.eq(QN[0])).sum())})
    output['target'] = scores
    pair_counts = []
    for pct in (10,30):
        diffs = []
        for seed in range(42,47):
            scores = []
            for n in (1,2):
                pred = pd.read_csv(trials/f'predictions_n{n}_{pct}_{seed}.csv')
                assert pred.id.tolist() == target.id.tolist()
                scores.append(metric(target.label, pred.prediction, QN)['macro_f1'])
            diffs.append(scores[0]-scores[1])
        pair_counts.append(dict(percent=pct, wins=sum(d>0 for d in diffs), differences=diffs))
    output['paired'] = pair_counts
    return output


if __name__ == '__main__':
    print(json.dumps(diagnose(Path('results'),Path('efficiency')), indent=2))
