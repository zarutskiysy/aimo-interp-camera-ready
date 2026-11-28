"""Rebuild the full-fit TF-IDF vocabularies from the submitted release."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler


def check(release):
    pipeline = release / "pipeline"
    rates = pd.read_parquet(pipeline / "analysis/out/passrates.parquet")
    prompts = pd.read_parquet(pipeline / "pool/data/pool.parquet").set_index("pid").problem
    train = rates[rates["set"].isin(["pool300", "pool_extra"])]
    stack_assets = pipeline / "ablation/out/text_artifacts"
    text_module = release / "bundles/aimo_main_stack_zavg/text_model.py"
    text_features = runpy.run_path(str(text_module))["text_feats"]
    results = []
    for cfg, rows in train.groupby("model", sort=True):
        rows = rows.drop_duplicates("id")
        ids = rows.id
        name = cfg.replace("gpt-oss-120b-", "gpt-oss-120b__")
        candidates = list(stack_assets.glob(f"*__{name}.npz"))
        assert len(candidates) == 1, (cfg, candidates)
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000).fit(prompts.loc[ids])
        terms = vec.get_feature_names_out()
        with np.load(candidates[0], allow_pickle=False) as shipped:
            original = shipped["vocab"]
            common, i, j = np.intersect1d(terms, original, return_indices=True)
            vocabulary = {word: i for i, word in enumerate(original.tolist())}
            fixed = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocabulary)
            texts = prompts.loc[ids]
            tfidf = fixed.fit_transform(texts).toarray()
            regex = np.asarray([list(text_features(t).values()) for t in texts])
            features = np.column_stack((tfidf, regex))
            target = np.log((rows.k + 0.5) / (rows.n - rows.k + 0.5))
            scaled = StandardScaler().fit_transform(features)
            ridge = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(scaled, target)
            shipped_logits = ((features - shipped["mu"]) / shipped["sd"]) @ shipped["w"] + shipped["b"]
            results.append(dict(configuration=cfg, training_prompts=len(ids),
                                refit_terms=len(terms), shipped_terms=len(original), shared_terms=len(common),
                                fixed_vocab_idf_error=float(np.abs(fixed.idf_ - shipped["idf"]).max()),
                                fixed_vocab_logit_error=float(np.abs(ridge.predict(scaled) - shipped_logits).max()),
                                fixed_vocab_weight_error=float(np.abs(ridge.coef_ - shipped["w"]).max()),
                                selected_alpha=float(ridge.alpha_), shipped_alpha=float(shipped["alpha"]),
                                exact_order=bool(np.array_equal(terms, original)),
                                max_shared_idf_error=float(np.abs(vec.idf_[i] - shipped["idf"][j]).max())))
    return dict(sklearn=sklearn.__version__, numpy=np.__version__, configurations=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Path to the unpacked aimo_probe_release directory")
    print(json.dumps(check(parser.parse_args().release), indent=2))
