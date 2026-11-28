# Camera-ready calculations for AIMOInterp submission 12

This analysis accompanies AIMOInterp submission 12. Some CPU checks also use the original [OpenReview supplement](https://openreview.net/attachment?id=ofbgRgFMYi&name=supplementary_material). Extract it and set `AIMO_RELEASE` to the path of the `aimo_probe_release` directory. Run these commands from the directory containing this README.

```sh
python replay_nested.py
python check_round2_priors.py
python verify_second_seed.py "$AIMO_RELEASE"
python verify_text_vocabulary.py "$AIMO_RELEASE"
python check_cells.py "$AIMO_RELEASE"
python verify_paired_scores.py
python check_domain_outcomes.py "$AIMO_RELEASE" .
```

`check_cells.py` rebuilds the ten-seed cached-score subgroup analysis and the paired organizer comparison. `second_seed_counts.csv` contains trial and error counts by source problem, configuration and perturbation family. The second-seed rule requires success on both sets of draws. `verify_text_vocabulary.py` compares freshly learned vocabularies and refits the text models with the ordered vocabulary stored in the original supplement. The two `text_vocabulary*.json` files report the environments and maximum differences.

`replay_nested.py` uses the five sets of first-stage scores in `nested_fold_scores.parquet` to refit the calibrators and verify the accuracy, AUROC and paired intervals on a CPU. `nested_predictions.csv` contains the problem ID and outer fold, ground truth, first-stage scores and held-out decision logits for all 1,040 cells. `nested_metrics.json` records the 35 layer and pooling choices. `check_round2_priors.py` reconstructs the paired change from 322 to 51 positives on 1,181 cells using the original round-2 label file. These two checks run directly from the companion.

To rerun layer selection from the 41 GB all-layer activation cache (`AIMO_ACTS`), use the following commands with NumPy 2.5.4 and scikit-learn 1.8.0.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python nested_cv.py --release "$AIMO_RELEASE" --activations "$AIMO_ACTS" --out results --jobs 3
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python nested_restricted.py --release "$AIMO_RELEASE" --activations "$AIMO_ACTS" --out results/restricted.json --jobs 3
```

The numerical checks use NumPy, pandas, SciPy, scikit-learn and a Parquet reader such as PyArrow. The Qwen score pairs identify each original problem and edit. `domain_pilot/perturbation_sensitivity.json` records the checkpoint, probe and input hashes, pooling, device and bootstrap seed. `check_domain_outcomes.py` links these scores to the empirical changes in domain accuracy by problem. The score files cover 1,035 domain edits, the 30-edit no-solution pilot, and all 678 eligible round-2 no-solution edits to 422 problems in our pool. The latter run is recorded in `r2_no_solution/perturbation_sensitivity.json`. The corresponding empirical domain accuracy is available on 273 original problems.

To run the historical ablation driver in the original supplement, set `R0SUB_CSV` to the absolute path of `r0sub_holdout_scores.csv` for the diagnostic comparison. The organizer train data revision used for the paper is `23791d9b120132087877b0459f953d5959fc8455`.
