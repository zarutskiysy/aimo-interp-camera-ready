"""CPU-only nested evaluation of the released ZAVG and text-only methods.

Example: OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python nested_cv.py \
    --release aimo_probe_release --activations acts/out/pool --out nested_results --jobs 3
Inputs are the submitted archive and the historical all-layer prompt cache. The single
outer partition is problem-grouped, seed 0. All target-bearing first-stage fits,
vectorizers, layer/pooling choices, and second-stage fits exclude each outer test ID.
"""
import argparse
import hashlib
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(0, 5, 11)
PASSRATE_SHA256 = 'ed66a26a0b54711575d608fbec1cf91f43f7bf4d29b289ddcebd7a481d428fd7'


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def load_inputs(release):
    pipeline = release / 'pipeline'
    passrate = pipeline / 'analysis/out/passrates.parquet'
    if hashlib.sha256(passrate.read_bytes()).hexdigest() != PASSRATE_SHA256:
        raise ValueError('Pass rates differ from the submitted round-1 file')
    rates = pd.read_parquet(passrate).query("set in ['pool300', 'pool_extra']")
    frame = pd.read_parquet(pipeline / 'ablation/out/oof.parquet').query("arm == 'WB'")
    # We use only the keys and labels from the release. All model predictions are refitted.
    cells = frame[['cfg', 'id', 'y']].copy()
    assert not cells.duplicated(['cfg', 'id']).any() and len(cells) == 1040
    keys = pd.MultiIndex.from_arrays([rates.model, rates.id])
    assert pd.MultiIndex.from_frame(cells[['cfg', 'id']]).isin(keys).all()
    ids = np.unique(cells.id)
    folds = pd.Series(np.random.RandomState(0).permutation(len(ids)) % 5, index=ids)
    cells['outer'] = cells.id.map(folds)
    return rates, cells


def read_features(cache, shipped_file, ids):
    with np.load(shipped_file, allow_pickle=True) as shipped, np.load(cache, allow_pickle=True) as arrays:
        index = pd.Index(arrays['ids'].astype(str))
        row = index.get_indexer(ids)
        assert index.is_unique and row.min() >= 0
        selected = (str(shipped['old_kind']), int(shipped['old_layer']))
        released_ids = pd.Index(shipped['ids'].astype(str))
        released_rows = released_ids.get_indexer(ids)
        assert released_rows.min() >= 0 and len(released_rows) == len(released_ids)
        features = {}
        for kind in ('last', 'mean'):
            # Materialize one archive member, retain only the 300/600 training rows.
            all_layers = arrays[kind]
            candidates = sorted(set(range(2, all_layers.shape[1], 4)) | {all_layers.shape[1] - 1})
            for layer in candidates:
                features[kind, layer] = all_layers[row, layer].astype(np.float32)
            del all_layers
        np.testing.assert_array_equal(features[selected], shipped['X'][released_rows])
    return features


def fit_text(train, test, texts, extra, target):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000).fit(texts[train])
    def design(ix):
        return np.column_stack([vec.transform(texts[ix]).toarray(), extra[ix]])
    return ridge().fit(design(train), target[train]).predict(design(test))


def run_cfg(args):
    cfg, release, cache, out = args
    pipeline = release / 'pipeline'
    rates, cells = load_inputs(release)
    rates = rates[rates.model == cfg].drop_duplicates('id').reset_index(drop=True)
    subset = cells[cells.cfg == cfg].set_index('id')
    ids = pd.Index(rates.id)
    y = np.log((rates.k + 0.5) / (rates.n - rates.k + 0.5)).to_numpy()
    assert len(ids) in (300, 600) and ids.is_unique
    features = read_features(cache / (cfg + '.npz'), pipeline / 'analysis/features_r1' / (cfg + '.npz'), ids)
    all_folds = cells[['id','outer']].drop_duplicates().set_index('id').outer
    outer = all_folds.reindex(ids).fillna(-1).to_numpy()
    pool = pd.read_parquet(pipeline / 'pool/data/pool.parquet').set_index('pid')
    texts = pool.loc[ids].problem.to_numpy()
    spec = importlib.util.spec_from_file_location('released_text_model', release / 'bundles/main_076_fast/text_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extra = np.array([list(module.text_feats(s).values()) for s in texts])
    rows, choices = [], []
    for fold in range(5):
        train = np.flatnonzero(outer != fold)
        test = np.flatnonzero(outer == fold)
        assert set(ids[train]).isdisjoint(set(all_folds.index[all_folds == fold]))
        inner = [(train[a], train[b]) for a,b in KFold(5, shuffle=True, random_state=1).split(train)]
        best_rho = -np.inf
        for coord, X in features.items():
            score = np.full(len(ids), np.nan)
            for a,b in inner:
                score[b] = ridge().fit(X[a], y[a]).predict(X[b])
            rho = spearmanr(y[train], score[train]).statistic
            if rho > best_rho:
                best_coord, best_rho, wb = coord, rho, score
        X = features[best_coord]
        wb[test] = ridge().fit(X[train], y[train]).predict(X[test])
        text_score = np.full(len(ids), np.nan)
        for a,b in inner:
            text_score[b] = fit_text(a,b,texts,extra,y)
        text_score[test] = fit_text(train,test,texts,extra,y)
        choices.append(dict(cfg=cfg, fold=fold, kind=best_coord[0], layer=best_coord[1],
                            inner_spearman=float(best_rho)))
        ix = ids.get_indexer(subset.index)
        assert ix.min() >= 0
        scored = subset.reset_index().copy()
        scored['WB'], scored['TEXT'], scored['fitted_fold'] = wb[ix], text_score[ix], fold
        rows.append(scored)
        print(cfg, fold, best_coord, round(best_rho, 3), flush=True)
    return pd.concat(rows, ignore_index=True), choices


def label_metadata(labels):
    families = ['distract','domain','rename','rephrase','typos']
    return labels[['cfg','id','conj','base_acc']].assign(complete=labels[families].notna().all(axis=1))


def save_fold_scores(rows, labels, out):
    keys = ['cfg','id','fitted_fold']
    assert len(rows) == 5200 and not rows.duplicated(keys).any()
    metadata = labels[['cfg','id','base_acc','complete']]
    joined = rows.merge(metadata, on=['cfg','id'], how='left', validate='many_to_one')
    columns = ['cfg','id','fitted_fold','outer','y','WB','TEXT','base_acc','complete']
    assert joined[columns].notna().all().all()
    joined[columns].to_parquet(out/'nested_fold_scores.parquet',index=False)


def summarize(data, labels, out):
    all_predictions = []
    for fold in range(5):
        fold_data = data[data.fitted_fold == fold]
        train, test = fold_data[fold_data.outer != fold], fold_data[fold_data.outer == fold].copy()
        assert set(train.id).isdisjoint(set(test.id))
        for arm, cols in {'stack': ['WB','TEXT'], 'text': ['TEXT'], 'wb': ['WB']}.items():
            scale = StandardScaler().fit(train[cols])
            ztrain = scale.transform(train[cols]).mean(1,keepdims=True)
            ztest = scale.transform(test[cols]).mean(1,keepdims=True)
            model = LogisticRegression(C=1.0).fit(ztrain, train.y)
            test[arm] = model.decision_function(ztest)
        all_predictions.append(test)
    predictions = pd.concat(all_predictions, ignore_index=True)
    assert len(predictions)==1040 and not predictions.duplicated(['cfg','id']).any()
    predictions = predictions.merge(labels, validate='one_to_one',on=['cfg','id'])
    assert predictions.y.eq(predictions.conj).all()
    metrics = {}
    rng = np.random.RandomState(21)
    populations = {'main': predictions, 'small': predictions[~predictions.cfg.str.startswith('gpt-oss-')],
                   'base1': predictions[predictions.base_acc == 1], 'complete': predictions[predictions.complete]}
    for name, df in populations.items():
        d = df.reset_index(drop=True)
        y = d.y.to_numpy()
        arm_metrics = {}
        for arm in ['stack','text','wb']:
            arm_metrics[arm] = dict(accuracy=float(np.mean((d[arm]>=0)==y)), auroc=roc_auc_score(y,d[arm]))
        delta = ((d['stack'] >= 0) == y).to_numpy().astype(int) - ((d.text >= 0) == y).to_numpy().astype(int)
        cluster_rows = list(d.groupby('id').indices.values())
        # Resample whole problems, conditional on the fitted outer-fold scores.
        deltas = []
        for _ in range(2000):
            chosen = rng.randint(0,len(cluster_rows),len(cluster_rows))
            ix = np.concatenate([cluster_rows[i] for i in chosen])
            deltas.append(delta[ix].mean())
        metrics[name] = dict(cells=len(d), problems=len(cluster_rows), arms=arm_metrics,
                             stack_minus_text_accuracy=float(delta.mean()),
                             accuracy_delta_percentile_95=np.percentile(deltas,[2.5,97.5]).tolist())
    predictions[['cfg','id','y','outer','WB','TEXT','stack','text','wb','base_acc','complete']].to_csv(out/'nested_predictions.csv',index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--activations', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    rates,cells = load_inputs(opts.release)
    settings = [(cfg, opts.release, opts.activations, opts.out) for cfg in sorted(cells.cfg.unique())]
    with ProcessPoolExecutor(max_workers=opts.jobs) as workers:
        results = list(workers.map(run_cfg, settings))
    rows = pd.concat([item[0] for item in results],ignore_index=True)
    choices = [choice for _, cfg_choices in results for choice in cfg_choices]
    labels = label_metadata(pd.read_parquet(opts.release / 'pipeline/analysis/out/labels_conj.parquet'))
    save_fold_scores(rows,labels,opts.out)
    result = dict(outer_seed=0, inner_seed=1, shared_outer_problem_folds=5, selected_layers=choices,
                  evaluation=summarize(rows,labels,opts.out))
    (opts.out/'nested_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['evaluation'],indent=2))

if __name__ == '__main__':
    main()
