"""Replay both nested-calibration analyses and check the published metrics on a CPU.

Run `python replay_nested.py` with the companion files in this directory. In each
fitted_fold, WB and TEXT are out-of-sample scores for the outer test problems and
inner cross-fitted scores for the outer training problems. Both calibrations and
the paired problem bootstrap are recomputed from these scores.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nested_cv import summarize
from nested_restricted import restricted_calibration


def check_metrics(observed, expected):
    if isinstance(expected, dict):
        assert observed.keys() == expected.keys()
        for key, entry in expected.items():
            try:
                check_metrics(observed[key], entry)
            except AssertionError as error:
                raise AssertionError(f'Metric mismatch at {key}') from error
    else:
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


def replay(folder):
    frame = pd.read_parquet(folder/'nested_fold_scores.parquet')
    keys = ['cfg','id']
    assert not frame.isna().any().any() and not frame.duplicated(keys+['fitted_fold']).any()
    cells = frame[keys+['outer','y','base_acc','complete']].drop_duplicates()
    assert len(cells) == 1040 and not cells.duplicated(keys).any() and cells.id.nunique() == 438
    assert cells.groupby('id').outer.nunique().eq(1).all()
    assert frame.groupby('fitted_fold').size().to_dict() == {k:1040 for k in range(5)}
    assert sorted(cells.outer.unique()) == list(range(5))
    labels = cells.drop(columns='outer').rename(columns={'y':'conj'})
    scores = frame.drop(columns=['complete','base_acc'])
    with TemporaryDirectory() as scratch:
        primary = summarize(scores,labels,Path(scratch))
    restricted = restricted_calibration(scores,labels)
    check_metrics(primary,json.loads((folder/'nested_metrics.json').read_text())['evaluation'])
    check_metrics(restricted,json.loads((folder/'nested_restricted.json').read_text()))
    return primary, restricted


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path(__file__).parent)
    args = parser.parse_args()
    primary, restricted = replay(args.folder)
    print(f'Verified {len(primary)} primary and {len(restricted)} recalibrated populations, including paired confidence intervals.')
