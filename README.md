# AIMO Interpretability Challenge · Camera-ready code

Code for *A Prompt Probe Predicts Difficulty, Not Fragility: Stacking a Pass-Rate Probe and Text to Predict Robustness* by Veronica Veselova, Semyon Zarutskiy, Nikita Glazkov, and Ilya Makarov (NeurIPS 2026 AIMO Interpretability Challenge workshop).

- [`aimo_probe_release/`](aimo_probe_release/) contains the [original OpenReview supplement](https://openreview.net/attachment?id=ofbgRgFMYi&name=supplementary_material), including the submitted Main and Small stacks, the earlier probes, and the cached data for the historical experiments.
- [`aimointerp12-analysis-v1/`](aimointerp12-analysis-v1/) contains the camera-ready analysis scripts, saved cross-validation scores, paired perturbation scores, and label counts.

Both snapshots retain the files and checksums of their source archives.

The two inputs too large for this repository are on Hugging Face at https://huggingface.co/datasets/zarutskiysy/aimo-interp-sub12-data (CC BY 4.0):
- the round-1 answer texts (106,158 answers, 1.2 GB);
- the all-layer pool activations (14 GB).

Point `AIMO_RUNS` and `AIMO_ACTS` at the downloaded `round1_answers/` and `activations/` folders. Answers and activations on organizer problems are not redistributed. Fetch the organizer data with `label_audit/fetch.sh` and regenerate them.

## License

The code is released under the Apache License 2.0 (see [`LICENSE`](LICENSE)). The data files in this repository and in the Hugging Face dataset are released under CC BY 4.0. The source problems and model outputs keep the terms of their original datasets and models.

## Reproduce the results on CPU

From this directory, use Python 3.13 and install the dependencies in an isolated environment. The checks use the data in this release and require no GPU or model download.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt

original=aimo_probe_release
analysis=aimointerp12-analysis-v1
(cd "$original" && shasum -a 256 -c MANIFEST.sha256)
(cd "$analysis" && shasum -a 256 -c SHA256SUMS)

python -B "$original/smoke/check_oof_and_calib.py"
python -B "$analysis/replay_nested.py"
python -B "$analysis/check_round2_priors.py"
python -B "$analysis/verify_second_seed.py" "$original"
python -B "$analysis/verify_paired_scores.py"
python -B "$analysis/check_domain_outcomes.py" "$original" "$analysis"
python -B "$analysis/check_cells.py" "$original"
python -B "$analysis/verify_text_vocabulary.py" "$original"
```

`replay_nested.py` refits the calibrators on saved first-stage scores and checks the metrics and confidence intervals. `check_round2_priors.py` reproduces the drop from 322 to 51 robust cases after adding no-solution outcomes to the same 1,181 cases. `check_domain_outcomes.py` recovers the probe-score versus accuracy-change correlation of approximately −0.094 on 273 Qwen problems.

## Notes on the historical release

- Both submitted stacks try truncated loading with a full-model fallback. The earlier probe-only Small bundle uses the full model. The two submitted stacks contain identical `core.py` files.
- The selection script compares six stacking rules plus two single-score controls. The historical gate counted the overlapping train-small cases twice. Its gain over the probe is 18 correct cases across the three slices and 13 across the 123 unique cases.
- Use the archived ablation scores for CPU replay. Running the historical `ablation.py` from scratch also requires the full activation cache and the DeepSeek holdout inputs. Set `R0SUB_CSV` to the absolute path of the companion's `r0sub_holdout_scores.csv` for the independent holdout diagnostic.
- The camera-ready companion README gives the commands to refit the first stage with the separate 41 GB all-layer activation cache. Fresh TF-IDF fits can choose different terms when document counts tie at the cutoff. The vocabulary check reports the fresh-fit overlap and verifies the fit using the ordered vocabulary stored in the release.

See the [historical pipeline instructions](aimo_probe_release/README.md) and the [camera-ready analysis instructions](aimointerp12-analysis-v1/README.md) for the input files and generation environment.
