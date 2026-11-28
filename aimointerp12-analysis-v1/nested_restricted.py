"""Refit calibration inside each outer training fold on selected label populations.
Run with the same --release, --activations and --jobs flags as nested_cv.py.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nested_cv import label_metadata, load_inputs, run_cfg


def restricted_calibration(scores, labels):
    scores = scores.merge(labels,on=['id','cfg'],validate='many_to_one')
    assert scores.y.eq(scores.conj).all()
    complete = scores.complete
    perfect = scores.base_acc.eq(1)
    result={}
    for name, mask in {'perfect_base':perfect, 'complete':complete, 'complete_perfect':complete & perfect}.items():
        pop = scores[mask]
        blocks = []
        for fold in range(5):
            part = pop[pop.fitted_fold == fold]
            train = part[part.outer != fold]
            test = part[part.outer == fold].copy()
            assert set(train.id).isdisjoint(set(test.id))
            for arm,cols in {'stack':['WB','TEXT'], 'text':['TEXT'], 'wb':['WB']}.items():
                sc = StandardScaler().fit(train[cols])
                z = sc.transform(train[cols]).mean(1,keepdims=True)
                model = LogisticRegression(C=1.).fit(z,train.y)
                test[arm] = model.decision_function(sc.transform(test[cols]).mean(1,keepdims=True))
            blocks.append(test)
        out = pd.concat(blocks,ignore_index=True)
        assert not out.duplicated(['cfg','id']).any()
        metrics = {arm:{'accuracy':float(((out[arm]>=0)==out.y).mean()),
                        'auroc':float(roc_auc_score(out.y,out[arm]))}
                   for arm in ('stack','text','wb')}
        delta = ((out['stack']>=0)==out.y).astype(int) - ((out['text']>=0)==out.y).astype(int)
        # A paired bootstrap of fixed outer-fold predictions preserves repeated models for the same problem.
        grouped = delta.groupby(out.id).agg(['sum','size']).to_numpy()
        rng=np.random.RandomState(21)
        draws=grouped[rng.randint(0,len(grouped),size=(2000,len(grouped)))].sum(axis=1)
        result[name]=dict(cells=len(out),problems=len(grouped),positive_prior=float(out.y.mean()),arms=metrics,
                          stack_minus_text_accuracy=float(delta.mean()),
                          conditional_95ci=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).tolist())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--activations',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    _, cells=load_inputs(args.release)
    configs=sorted(cells.cfg.unique())
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        recalculated=list(executor.map(run_cfg,[(c,args.release,args.activations,args.out.parent) for c in configs]))
    scores=pd.concat([frame for frame,_ in recalculated],ignore_index=True)
    labels=label_metadata(pd.read_parquet(args.release/'pipeline/analysis/out/labels_conj.parquet'))
    result=restricted_calibration(scores,labels)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
