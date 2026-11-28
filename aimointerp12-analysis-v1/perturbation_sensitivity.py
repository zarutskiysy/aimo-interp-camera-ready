"""Paired sensitivity of the released Qwen pass-rate probe, with zero generated answers.

Select every keep=True/domain row whose original occurs in the released problem pool
and every supplied judge-kept round-2 or saved pilot no-solution row with a pool original. Run the shipped forward
pass and apply the shipped Qwen ridge. Intervals resample source problem IDs using a
fixed seed. The signed differences use variant minus original raw pass-rate logit.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(pool_path, domains, pilot, r2, r2_base):
    base = pd.read_parquet(pool_path).set_index('pid').problem
    groups = []
    for path, source_family, label in (
        (domains, 'domain', 'domain'), (r2, 'no_solution', 'no_solution_round2')
    ):
        if path is None:
            continue
        source = pd.read_parquet(path)
        keep = source['keep'] & source.type.eq(source_family) & source.id.isin(base.index)
        group = source.loc[keep, ['id','idx','text']].rename(columns={'text':'variant'})
        group['family'] = label
        if label == 'no_solution_round2':
            delivered_base = pd.read_parquet(r2_base).set_index('id').problem
            assert base.loc[group.id].tolist() == delivered_base.loc[group.id].tolist()
        groups.append(group)
    if pilot is not None:
        group = pd.read_parquet(pilot).rename(columns={'problem':'variant'})
        split = group.id.str.rsplit('|',n=2,expand=True)
        group['id'], group['family'], group['idx'] = split[0], split[1], split[2].astype(int)
        assert group.family.eq('no_solution').all() and group.id.isin(base.index).all()
        group['family'] = 'no_solution_pilot'
        groups.append(group)
    rows = pd.concat(groups,ignore_index=True).sort_values(['family','id','idx']).reset_index(drop=True)
    rows['original'] = rows.id.map(base)
    assert rows.original.notna().all() and rows.variant.notna().all() and not rows.duplicated(['family','id','idx']).any()
    return rows


def summarize(group):
    orig = group.original_score.to_numpy()
    var = group.variant_score.to_numpy()
    by_id = list(group.groupby('id').indices.values())
    rng = np.random.RandomState(1)
    boot = []
    for _ in range(2000):
        ix = np.concatenate([by_id[i] for i in rng.randint(0,len(by_id),len(by_id))])
        boot.append([spearmanr(orig[ix],var[ix]).statistic, (var[ix]-orig[ix]).mean()])
    assert np.isfinite(boot).all()
    ci = np.percentile(boot,[2.5,97.5],axis=0)
    return {'pairs': len(group), 'source_problems':len(by_id),
            'spearman':float(spearmanr(orig,var).statistic), 'spearman_ci':ci[:,0].tolist(),
            'mean_change':float((var-orig).mean()), 'mean_change_ci':ci[:,1].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--domains',type=Path)
    parser.add_argument('--pilot',type=Path)
    parser.add_argument('--r2',type=Path)
    parser.add_argument('--r2-base',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    pool=opts.release/'pipeline/pool/data/pool.parquet'
    bundle=opts.release/'bundles/aimo_main_stack_zavg'
    weights=bundle/'artifacts/Qwen__Qwen3.5-4B.npz'
    rows=inputs(pool,opts.domains,opts.pilot,opts.r2,opts.r2_base)
    sys.path.insert(0,str(bundle.resolve()))
    import core
    import torch
    from huggingface_hub import try_to_load_from_cache
    model='Qwen/Qwen3.5-4B'
    checkpoint=Path(try_to_load_from_cache(model,'config.json')).parent.name
    probe=np.load(weights)
    assert int(probe['layer'])==22 and str(probe['kind'])=='last'
    originals=rows[['id','original']].drop_duplicates().set_index('id').original
    assert originals.index.is_unique
    started=time.monotonic()
    texts=list(dict.fromkeys([*originals.tolist(), *rows.variant.tolist()]))
    print('probe on',len(texts),'unique strings;',rows.groupby('family').size().to_dict(),flush=True)
    v=core._features_fast(model,'default',texts,22,'last',batch=8)
    score=((v-probe['mu'])/probe['sd']) @ probe['w'] + float(probe['b'])
    assert np.isfinite(score).all()
    lookup=dict(zip(texts,map(float,score)))
    rows['original_score']=rows.original.map(lookup)
    rows['variant_score']=rows.variant.map(lookup)
    rows.to_parquet(opts.out/'paired_inputs_scores.parquet',index=False)
    elapsed=time.monotonic()-started
    stats={name:summarize(df.reset_index(drop=True)) for name,df in rows.groupby('family')}
    info={'model':model,'checkpoint':checkpoint,'layer':22,'pooling':'last','forward_path':'shipped truncated decoder, bf16',
          'extraction_seconds':elapsed,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
          'gpu':torch.cuda.get_device_name(0),'bootstrap_seed':1,'cluster_resamples':2000,
          'eligible_pool':len(originals),'statistics':stats,
          'input_sha256':{p.name:sha(p) for p in (pool,opts.domains,opts.pilot,opts.r2,opts.r2_base,weights,bundle/'core.py') if p is not None}}
    print(json.dumps(info,indent=2))
    (opts.out/'perturbation_sensitivity.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    main()
