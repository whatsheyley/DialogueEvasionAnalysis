import argparse
import importlib.metadata
import json
import os
import platform
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

SEED = 42
QE = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
QN = ['entailment', 'not_entailment']
MAX_TOKENS = 128
BATCH = 32
THREADS = min(4, os.cpu_count() or 1)


def read_data(assets, name):
    path = assets / f'{name}.parquet'
    data = pd.read_parquet(path)
    is_qe = name.startswith('qe_')
    columns = {'question': 'text_a', ('interview_answer' if is_qe else 'sentence'): 'text_b',
               ('clarity_label' if is_qe else 'label'): 'label', ('index' if is_qe else 'idx'): 'id'}
    out = data.rename(columns=columns).copy()
    if not is_qe:
        out['label'] = out['label'].map(dict(enumerate(QN)))
    out['group'] = out['url'] if is_qe else out['text_a']
    for name in ('text_a', 'text_b'):
        if out[name].isna().any() or out[name].str.strip().eq('').any():
            raise ValueError(f'{path.name} 包含未处理的缺失或空文本')
    if not set(out['label']).issubset(QE if is_qe else QN):
        raise ValueError(f'{path.name} 包含未知标签')
    schema = {key: str(dtype) for key, dtype in data.dtypes.items()}
    missing = {key: int(data[key].isna().sum() + (data[key].dropna().astype(str).str.strip() == '').sum())
               for key in data.columns}
    out['len_a'] = out['text_a'].str.split().str.len()
    out['len_b'] = out['text_b'].str.split().str.len()
    print(f'{path.stem}: n={len(out)}, label={out.label.value_counts().to_dict()}, empty_label={missing.get("clarity_label", missing.get("label"))}', flush=True)
    statistics = {
        'n': len(out), 'missing': missing, 'schema': schema,
        'required_missing_rows': 0, 'duplicate_pairs': int(out.duplicated(['text_a', 'text_b']).sum()),
        'groups': int(out.group.nunique()), 'counts': out.label.value_counts().to_dict(),
        'lengths': out[['len_a', 'len_b']].describe(percentiles=[.25, .5, .75, .95, .99]).to_dict(),
        'by_label': {label: subset[['len_a', 'len_b']].describe().to_dict()
                     for label, subset in out.groupby('label')}
    }
    if is_qe:
        statistics['strategies'] = out.evasion_label.value_counts().to_dict()
        statistics['presidents'] = out.president.value_counts().to_dict()
        statistics['strategy_mapping'] = out.groupby('label').evasion_label.unique().map(list).to_dict()
    return out, statistics


def pair_text(df):
    return df.text_a.str.replace(r'\s+', ' ', regex=True) + ' PAIRSEP ' + df.text_b.str.replace(r'\s+', ' ', regex=True)


def train_lr(x, y, weighted=False):
    model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=600, tol=1e-4,
                               class_weight='balanced' if weighted else None, random_state=SEED)
    return model.fit(x, y)


def lexical_fit(frame, ngram, weighted):
    vec = TfidfVectorizer(ngram_range=(1, ngram), min_df=2, max_features=60000, sublinear_tf=True,
                          token_pattern=r'(?u)\b\w+\b', dtype=np.float64)
    features = vec.fit_transform(pair_text(frame))
    return vec, train_lr(features, frame.label, weighted), features


class MiniLM:
    def __init__(self, assets):
        vocab = (assets / 'vocab.txt').read_text(encoding='utf-8').splitlines()
        self.vocab = {piece: i for i, piece in enumerate(vocab)}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(assets / 'minilm.onnx'), opts, providers=['CPUExecutionProvider'])
        self.input_names = {node.name for node in self.session.get_inputs()}

    def tokenize(self, text):
        basic = unicodedata.normalize('NFD', text.lower())
        basic = ''.join(char for char in basic if unicodedata.category(char) not in {'Mn', 'Cc', 'Cf'} or char.isspace())
        basic = ''.join(f' {char} ' if unicodedata.category(char).startswith('P') or char in '$+<=>^`|~' else char for char in basic)
        tokens = [self.vocab['[CLS]']]
        for word in basic.split():
            pieces = []
            start = 0
            while start < len(word) and len(word) <= 100:
                end = len(word)
                while end > start:
                    piece = ('' if start == 0 else '##') + word[start:end]
                    if piece in self.vocab:
                        pieces.append(self.vocab[piece])
                        break
                    end -= 1
                if end == start:
                    break
                start = end
            tokens.extend(pieces if start == len(word) else [self.vocab['[UNK]']])
            if len(tokens) >= MAX_TOKENS - 1:
                break
        return tokens[:MAX_TOKENS - 1] + [self.vocab['[SEP]']]

    def encode(self, texts):
        texts = list(texts)
        batches = []
        for start in range(0, len(texts), BATCH):
            pieces = [self.tokenize(text) for text in texts[start:start + BATCH]]
            size = max(map(len, pieces))
            ids = np.full((len(pieces), size), self.vocab['[PAD]'], dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, seq in enumerate(pieces):
                ids[row, :len(seq)] = seq
                mask[row, :len(seq)] = 1
            inputs = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
            vectors = self.session.run(None, {key: value for key, value in inputs.items() if key in self.input_names})[0]
            pooled = (vectors * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            batches.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
            if start % (BATCH * 30) == 0:
                print(f'MiniLM encoded {start + len(pieces)}/{len(texts)}', flush=True)
        return np.vstack(batches).astype(np.float32)


def dense_features(model, train, test):
    joined = pd.concat([train, test], ignore_index=True)
    unique = pd.unique(pd.concat([joined.text_a, joined.text_b], ignore_index=True))
    pos = {text: idx for idx, text in enumerate(unique)}
    embeddings = model.encode(unique)
    q = embeddings[joined.text_a.map(pos).to_numpy()]
    a = embeddings[joined.text_b.map(pos).to_numpy()]
    features = np.hstack((q, a, np.abs(q - a), q * a))
    return features[:len(train)], features[len(train):]


def metric(gold, prediction, labels):
    precision, recall, f1, count = precision_recall_fscore_support(gold, prediction, labels=labels, zero_division=0)
    return {
        'accuracy': float(accuracy_score(gold, prediction)), 'macro_p': float(precision.mean()),
        'macro_r': float(recall.mean()), 'macro_f1': float(f1.mean()),
        'per_class': {str(label): {'precision': float(p), 'recall': float(r), 'f1': float(f), 'n': int(n)}
                      for label, p, r, f, n in zip(labels, precision, recall, f1, count)},
        'confusion': confusion_matrix(gold, prediction, labels=labels).tolist(),
    }


def save_predictions(out, name, frame, labels, probabilities):
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise ValueError(f'Invalid probabilities: {name}')
    predictions = np.asarray(labels)[probabilities.argmax(axis=1)]
    data = frame[['id', 'group', 'label', 'len_a', 'len_b']].rename(columns={'label': 'gold'}).copy()
    data['prediction'] = predictions
    data['model'] = name
    for idx, label in enumerate(labels):
        data['p_' + label.replace(' ', '_')] = probabilities[:, idx]
    data.to_csv(out / f'predictions_{name}.csv', index=False)
    result = metric(data.gold, data.prediction, labels)
    print(f'{name}: n={len(data)}, accuracy={result["accuracy"]:.6f}, macro_f1={result["macro_f1"]:.6f}', flush=True)
    return result


def predict(model, features, labels):
    return model.predict_proba(features)[:, [list(model.classes_).index(label) for label in labels]]


def overlap(train, test):
    a = set(zip(train.text_a, train.text_b))
    b = set(zip(test.text_a, test.text_b))
    common = set(train.group) & set(test.group)
    return {'same_pairs': len(a & b), 'shared_groups': len(common), 'test_rows_in_shared_groups': int(test.group.isin(common).sum())}


def load_inputs(assets):
    names = ['qe_train', 'qe_test', 'qnli_train', 'qnli_validation']
    pairs = {name: read_data(assets, name) for name in names}
    frames = {name: item[0] for name, item in pairs.items()}
    stats = {name: item[1] for name, item in pairs.items()}
    stats['qe_overlap'] = overlap(frames['qe_train'], frames['qe_test'])
    stats['qnli_overlap'] = overlap(frames['qnli_train'], frames['qnli_validation'])
    return frames, stats


def run(args):
    random.seed(SEED)
    np.random.seed(SEED)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    frames, stats = load_inputs(args.assets)
    qe_train, qe_test, target_train, target_test = frames.values()
    results, sizes, seconds = {}, {}, {}
    majority = np.zeros((len(qe_test), len(QE)))
    majority[:, QE.index(qe_train.label.mode().iloc[0])] = 1
    results['majority'] = save_predictions(out, 'majority', qe_test, QE, majority)

    for name, ngram, weighted in [('tf1', 1, True), ('tf12_unweighted', 2, False), ('tf12', 2, True)]:
        tick = time.perf_counter()
        vec, model, source_features = lexical_fit(qe_train, ngram, weighted)
        source_test_features = vec.transform(pair_text(qe_test))
        results[name] = save_predictions(out, name, qe_test, QE, predict(model, source_test_features, QE))
        sizes[name] = int(len(vec.vocabulary_))
        seconds[name] = time.perf_counter() - tick
    weights = pd.DataFrame(model.coef_, index=model.classes_, columns=vec.get_feature_names_out())
    stats['lexical_top'] = {label: weights.loc[label].nlargest(12).index.tolist() for label in QE}
    source_target_prob = predict(model, vec.transform(pair_text(target_test)), QE)
    direct = np.column_stack((source_target_prob[:, 0], source_target_prob[:, 1:].sum(axis=1)))
    results['direct'] = save_predictions(out, 'direct', target_test, QN, direct)

    group_clean = qe_train[~qe_train.group.isin(qe_test.group)]
    group_vec, group_model, _ = lexical_fit(group_clean, 2, True)
    group_prob = predict(group_model, group_vec.transform(pair_text(qe_test)), QE)
    results['tf12_group_clean'] = save_predictions(out, 'tf12_group_clean', qe_test, QE, group_prob)
    stats['qe_overlap']['clean_train_n'] = len(group_clean)
    stats['qe_overlap']['clean_train_counts'] = group_clean.label.value_counts().to_dict()

    tick = time.perf_counter()
    dense_train, dense_test = dense_features(MiniLM(args.assets), qe_train, qe_test)
    dense_model = train_lr(dense_train, qe_train.label, True)
    results['minilm'] = save_predictions(out, 'minilm', qe_test, QE, predict(dense_model, dense_test, QE))
    sizes['minilm'] = dense_train.shape[1]
    seconds['minilm'] = time.perf_counter() - tick
    tick = time.perf_counter()
    combined = hstack([source_features, csr_matrix(dense_train)], format='csr')
    combined_test = hstack([source_test_features, csr_matrix(dense_test)], format='csr')
    hybrid = train_lr(combined, qe_train.label, True)
    results['hybrid'] = save_predictions(out, 'hybrid', qe_test, QE, predict(hybrid, combined_test, QE))
    sizes['hybrid'] = combined.shape[1]
    seconds['hybrid_extra'] = time.perf_counter() - tick

    seen = qe_test.group.isin(qe_train.group)
    q50, q75 = qe_train.len_b.quantile([.5, .75])
    slices = {'seen_url': seen, 'unseen_url': ~seen, 'short': qe_test.len_b <= q50,
              'medium': (qe_test.len_b > q50) & (qe_test.len_b <= q75), 'long': qe_test.len_b > q75}
    stats['qe_length_cutoffs'] = [float(q50), float(q75)]
    stats['qe_slices'] = {}
    for name in ('tf12', 'minilm', 'hybrid'):
        data = pd.read_csv(out / f'predictions_{name}.csv')
        stats['qe_slices'][name] = {label: metric(data.loc[mask, 'gold'], data.loc[mask, 'prediction'], QE)
                                    for label, mask in slices.items() if mask.any()}

    for name, ngram in [('target_baseline', 1), ('target_adapted', 2)]:
        tick = time.perf_counter()
        target_vec, target_model, target_x = lexical_fit(target_train, ngram, True)
        probabilities = predict(target_model, target_vec.transform(pair_text(target_test)), QN)
        results[name] = save_predictions(out, name, target_test, QN, probabilities)
        sizes[name] = target_x.shape[1]
        seconds[name] = time.perf_counter() - tick

    for dataset, frame in [('qe', qe_test), ('qnli', target_test)]:
        frame.to_csv(out / f'eval_{dataset}.csv', index=False)
    for name, frame in frames.items():
        frame[['id', 'group', 'label', 'len_a', 'len_b']].to_csv(out / f'eda_{name}.csv', index=False)
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ('numpy', 'pandas', 'scipy', 'pyarrow', 'scikit-learn', 'onnxruntime')}
    output = {'config': {'seed': SEED, 'threads': THREADS, 'mini_batch': BATCH, 'mini_max_tokens': MAX_TOKENS,
                         'python': platform.python_version(), 'os': platform.platform(), 'packages': versions},
              'data': stats, 'metrics': results, 'dimensions': sizes, 'seconds': seconds,
              'elapsed_seconds': time.perf_counter() - started}
    (out / 'metrics.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    predictions = [pd.read_csv(path) for path in sorted(out.glob('predictions_*.csv')) if path.stem[12:] in results]
    pd.concat(predictions, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    print(f'Complete: {out.resolve()} ({output["elapsed_seconds"]:.2f}s)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=Path(__file__).parent / 'assets')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results')
    with threadpool_limits(limits=THREADS):
        run(parser.parse_args())
