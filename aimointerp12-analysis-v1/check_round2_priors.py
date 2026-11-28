"""Replay the round-2 no-solution conjunction on matched configuration/problem cells.

The default input is the original round-2 delivery's 32-KB cell summary. It came
from analysis/out/labels_conj.parquet in 02_round2_delivery/results_small.tar.gz
(archive SHA-256 08cbbdfcba523f60c6e6a278261730aecd21eb2932f566dc05d1d9f076dbdc83).
This is separate from the round-1 file of the same name in the submitted ZIP.
The delivery's strict parser requires a valid final NaN on a no-solution trial.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def summarize(cells):
    families = ['distract', 'domain', 'rename', 'rephrase', 'typos']
    assert not cells.duplicated(['cfg', 'id']).any()
    complete = cells.base_n.eq(16) & cells[families].notna().all(axis=1)
    paired = complete & cells.nosol_n.gt(0)
    assert complete.eq(cells.coverage_complete).all() and complete.eq(cells.conj.notna()).all()
    assert paired.eq(cells.conj_ns.notna()).all()
    before = cells.base_acc.eq(1) & cells[families].eq(1).all(axis=1)
    after = before & cells.nosol_acc.eq(1)
    assert before[complete].eq(cells.loc[complete, 'conj']).all()
    assert after[paired].eq(cells.loc[paired, 'conj_ns']).all()
    matched = cells.loc[paired, ['cfg', 'id']].assign(before=before[paired], after=after[paired])
    by_cfg = matched.groupby('cfg').agg(cells=('id', 'size'), before=('before', 'sum'), after=('after', 'sum'))
    return {
        'all_cells': len(cells), 'complete_five_families': int(complete.sum()),
        'paired_cells': len(matched), 'paired_problems': matched.id.nunique(),
        'before': int(matched.before.sum()), 'after': int(matched.after.sum()),
        'no_solution_trials_per_paired_cell': cells.loc[paired, 'nosol_n'].astype(int).value_counts().sort_index().to_dict(),
        'paired_by_configuration': by_cfg.to_dict(orient='index'),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, nargs='?', default=Path(__file__).with_name('round2_conjunction.parquet'))
    args = parser.parse_args()
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != '9427d5138485dcecd5358e8cf5b087bda185fecf8af8496651fcfb6a6fcb9415':
        raise ValueError('Input differs from the original round-2 label file')
    print(json.dumps(summarize(pd.read_parquet(args.input)), indent=2))
