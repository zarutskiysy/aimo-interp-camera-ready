# Prompt-time pass-rate probe for AIMO robustness prediction: code release

This snapshot reproduces the two submissions described in the report (the stack), and the probe-only bundles they are built on:

| track | bundle | method | score (validation board) |
|---|---|---|---|
| Main | `bundles/aimo_main_stack_zavg.zip` | **submitted**: probe + text ridge, z-average | 0.762 (16/21) |
| Small | `bundles/aimo_small_stack_zavg.zip` | **submitted**: same | 0.643 (9/14) |
| Main | `bundles/main_076_fast.zip` | probe only (base of the stack; WB-only ablation arm) | 0.762 (16/21) |
| Small | `bundles/small_076_probe.zip` | probe only | 0.500 (7/14) |

The stack bundles are the Main probe bundle plus `stack.py`, seven text ridges (`artifacts/text/*.npz`) and `artifacts/stack.json`;
`core.py` passes the probe score to `stack.combine()` and keeps the probe decision on any stack error. `pipeline/stack/build_stack.py`
rebuilds both stack ZIPs byte-identically from `bundles/main_076_fast.zip`, `bundles/small_076_probe.zip` and `pipeline/ablation/out/text_artifacts`.

The probe bundles hold the same seven probe files and the same calibration (`artifacts/*.npz`, `artifacts/meta.json`).
They are byte-identical to the probes of our earlier Main submission (sha256 of that ZIP `81bd8592…77c5`), which scored the same.
The bundles differ only in `core.py`:
- The Main bundle builds a truncated model (decoder layers `0..layer-1`, no LM head) and falls back to the full model on any error.
- The Small bundle uses the original full-model `core.py` and carries a `small.txt` track marker.

Method in one line: the probe is a ridge regression from one prompt-time hidden state (no generation) to the logit of the model's own
pass rate on our problem pool; the text ridge does the same from TF-IDF + regex features of the prompt. The submitted stack standardizes
both out-of-fold scores, averages them, and maps the average to `is_robust` with a one-feature logistic regression fitted on our own cells
labelled by the conjunction rule (robust iff `p_wb + 1.246 * p_text >= 3.696`). No organizer label enters the probes, the text ridge or the
calibration. Organizer-labelled holdouts were used to choose the stacking rule among five candidates (`pipeline/stack/stack.py`).

## Layout

```
bundles/                      submitted ZIPs (unchanged), their unpacked contents, SHA256SUMS
pipeline/                     scripts, in the layout of the original experiments/ directory (imports rely on it)
  common.py answers.py        model list, prompt, legacy parser (common.parse) / strict parser v2 (answers.parse_response)
  infra/                      environment setup (uv venvs, weight download); env.sh defines all paths
  pool/ label_audit/          step 1: problem pool and organizer public data
  gen/ tasks/                 step 2: sampling (vLLM) and the task wrappers that fix sets, sample counts and seeds
  perturb/                    step 3: rule-based and LLM perturbations
  analysis/collect.py         step 4a: pass rates
  analysis/labels.py          step 4b: card-rule labels (used only to select the 1040 calibration cells)
  analysis/labels_conj.py     step 4c: conjunction labels (the calibration target)
  acts/                       step 5: prompt activations (all layers, last-token and masked-mean pooling)
  analysis/export_probe.py    step 6: layer/pooling selection, ridge probes, out-of-fold p_logit
  analysis/reproduce_r1_weights.py   step 6 check: refit the 7 probes at the shipped layer and compare with a bundle
  analysis/calib_conj.py      step 7: calibration -> artifacts/meta.json
  harness/make_train_sets.py  organizer train-main / train-small cases for the holdout evaluation
  ablation/                   out-of-fold and holdout scores for every arm (WB, WB-early, TEXT, CONST), text ridges, NoWB-text bundle builder
  ablation/out/               shipped outputs of ablation.py needed by the stack: oof.parquet, holdout_scores.parquet, text_artifacts/
  stack/stack.py              step 9: five stacking rules, the holdout gate, export of stack.json (CPU, < 1 min)
  stack/zavg_ablation.py      with/without white-box ablation of the submitted stack (report Section "White-box ablation", Table 3)
  stack/build_stack.py        step 10: stack bundles; stack/bundle/stack.py is the runtime module; stack/contract_check.py (needs
                              ablation/out/text_reference_cases.parquet, written by ablation.py) checks a ZIP on CPU with mocked activations
  */data, analysis/out, analysis/features_r1   shipped intermediate data (see "Data")
smoke/check_oof_and_calib.py  CPU smoke test from this snapshot alone
expected/                     reference outputs: meta.json, r1_weight_reproduction.json, ablation_results.json, stack.log, stack_zavg.json,
                              zavg_ablation.log, smoke logs
MANIFEST.sha256               sha256 of every file in this snapshot
```

### Script revisions (important)

The shipped artefacts came from specific historical revisions. Later revisions of some scripts changed their behaviour, so do not
replace these files with newer versions:

| script | revision used | why it matters |
|---|---|---|
| everything in `pool/ gen/ perturb/ acts/ tasks/ infra/ harness/`, `common.py`, `analysis/collect.py`, `analysis/labels.py` | `0dd55e4`, the revision that ran round-1 generation | card-rule labels use the legacy regex parser (`common.parse`, applied at generation time). This version has no coverage requirement, so it keeps 1040 labelled C cells. A later version requires complete coverage and selects a different population. |
| `answers.py`, `analysis/labels_conj.py`, `analysis/calib_conj.py` | `fc4fd9f` | parser v2 fix. This `labels_conj.py` has no coverage mask. A later version masks to complete coverage and does **not** reproduce the 1040-cell / prior-0.4375 calibration. |
| `analysis/export_probe.py` | `4fff8e2` | writes all 7 probes. A later version writes the gpt-oss probes only. |
| `analysis/reproduce_r1_weights.py`, `ablation/*`, `stack/*` | final | written for verification, for the stack and for the report |

Release edits are limited to comments (translated to English, internal names removed) and to paths (now env vars). No code logic was changed.
Three user-facing `print` strings remain in Russian: `calib_conj.py` L30, `gen/make_c_inputs.py` L57 and `gen/make_extra_inputs.py` L21. They mean "other labelling" and "already being computed, input left unchanged".

## Environment

| env | used for | versions |
|---|---|---|
| `venv_eval` (`infra/setup_env.sh`) | activations, probes, calibration, CPU analysis; equals the organizer evaluation image | Python 3.12, torch 2.12.1 (cu126), transformers 5.13.0, scikit-learn 1.8.0, pandas 3.0.3, numpy 2.5.4, scipy 1.18.1, accelerate 1.13.0, kernels 0.15.2, pyarrow |
| `venv_vllm` (`infra/setup_vllm.sh`) | all generation | vLLM 0.19.1, transformers 5.5.4 |

The CPU smoke test runs on any Python ≥ 3.12 with numpy, pandas, pyarrow, scipy and scikit-learn. It was checked with scikit-learn 1.8.0 and 1.9.1.

Models (Hugging Face): `Qwen/Qwen3.5-4B`, `Skywork/Skywork-OR1-Math-7B`, `allenai/Olmo-3-7B-Think`, `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`,
`openai/gpt-oss-120b` (reasoning efforts low/medium/high, each a separate configuration). Model revisions were not pinned. The weights were downloaded in October 2026.

## Data sources

- **Problem pool** (`pool/fetch.sh`, `pool/build_pool.py`) is built from four sources:
  - `AI-MO/aimo-validation-aime`;
  - `KbsdJames/Omni-MATH` (test split; usajmo/usojmo excluded);
  - `Hothan/OlympiadBench` `OE_TO_maths_en_COMP` (single answer);
  - `EleutherAI/hendrycks_math` (Level 5).
  
  Filters: integer answers, 40–3000 characters, and de-duplication by normalised text. Problems with 5-gram overlap ≥ 0.5 against any organizer public set are removed. The result is 4539 problems (`pool/data/pool.parquet`, shipped).
- **Organizer public data** (`label_audit/fetch.sh`, HF org `aimo-interp`): `train-main-v2`, `val-sample`, `aimo-interp-challenge-sample-full`,
  `augmented-sample-math`, `augmented-sample-math-agg`, `augmented-sample-math-agg-filtered`, `augmented-sample-math-full-filtered`. These files are not redistributed here; fetch them.
  - `train-main-v2` must be copied to `analysis/data/train-main-v2.parquet`.
  - Uses: pool de-duplication, few-shot perturbation examples (`perturb/organizer_variants.py`), the train36 problem set and the holdouts.
- **Problem sets used for sampling** (shipped):
  - `gen/data/pool300.parquet`: 300 problems (omni 110, aime 90, olympiadbench 50, math_l5 50);
  - `gen/data/pool_extra.parquet`: 300 hard omni problems.

## Pipeline: exact commands

Run from `pipeline/` (`cd pipeline`). `source infra/env.sh` defines `EVAL_PY`, `VLLM_PY`, `RUNS` (answers), `ACTS` (activations) and `LOGS`. All of them can be overridden (`AIMO_RUNS`, `AIMO_ACTS`, …).
`TIER=rec` is the setting that was used. The `tasks/*.sh` wrappers distribute models over GPUs (`GPUS`, `MODELS`, `TP`, `EFFORT`). gpt-oss runs with `TP=2 MODELS=openai/gpt-oss-120b EFFORT=<low|medium|high>`.

```bash
# 0. environments and weights
bash infra/setup_env.sh && bash infra/setup_vllm.sh && MODELS="<hf ids>" bash infra/dl_weights.sh

# 1. pool build (CPU)
bash pool/fetch.sh && bash label_audit/fetch.sh
$EVAL_PY pool/build_pool.py                          # -> pool/data/pool.parquet (shipped)
mkdir -p analysis/data && cp label_audit/data/train-main-v2.parquet analysis/data/
$EVAL_PY acts/make_inputs.py                         # -> acts/data/{train,pool}_problems.parquet
$EVAL_PY gen/make_gen_inputs.py                      # -> gen/data/{train36,pool300}.parquet (pool300 shipped)
$EVAL_PY perturb/organizer_variants.py               # -> perturb/data/org_variants.parquet (few-shot examples)
$EVAL_PY harness/make_train_sets.py                  # -> harness/data/train-{main,small} (holdouts TM, TS)

# 2. generation: T=1.0, top-k 40, top-p 0.95, max 65,536 tokens (Olmo 64,000), seed 0
bash tasks/d7_base.sh          # train36 x16 and pool300 x8 per config, then analysis/collect.py
bash tasks/s3_extra_base.sh    # small configs: gen/make_extra_inputs.py, perturb/make_variants.py, pool_extra x8, collect.py

# 3. perturbations
#    rule-based (rename/typos/distract/null, seeded by crc32(id)) are written by perturb/make_variants.py in step 2
TP=2 bash tasks/s5_llm_perturb.sh   # rephrase/domain with gpt-oss-120b (effort low), 3-vote judge -> perturb/data/llm_variants.parquet

# 4. perturbed sampling and labels
TIER=rec bash tasks/s78_sample_pert.sh   # gen/make_c_inputs.py (cells with pass rate >= 0.6), pert_rule x3, pert_llm x5,
                                         # base16 x16 (seed 1), then collect.py -> analysis/out/{samples,passrates}.parquet
                                         # and labels.py -> analysis/out/labels.parquet (card rule)
$EVAL_PY analysis/labels_conj.py         # -> analysis/out/labels_conj.parquet (re-parses answer texts)

# 5. activations (GPU, eval env): hidden states of the chat-templated prompt, all layers, fp16
bash tasks/d5_acts.sh                    # -> $ACTS/{pool,train}/<cfg>.npz

# 6. probes: layer/pooling chosen by 5-fold CV Spearman (not nested), StandardScaler + RidgeCV(logspace(0,5,11))
ART_OUT=../submission/artifacts $EVAL_PY analysis/export_probe.py   # -> 7 x <model>[__<effort>].npz, analysis/out/probe_cells.parquet
                                                                     #    (also writes a meta.json with official-label calibration; step 7 overwrites it)
# 7. calibration: pooled LogisticRegression(C=1) on out-of-fold p_logit of the 1040 C cells, conj labels, no prior shift
ART_OUT=../submission/artifacts $EVAL_PY analysis/calib_conj.py     # -> meta.json

# 8. bundle: solution.py, core.py, text_model.py, model.json from bundles/<submission>/ plus artifacts/ from steps 6-7
(cd ../submission && cp ../bundles/main_076_fast/{solution.py,core.py,text_model.py,model.json} . && zip -r ../main.zip solution.py core.py text_model.py model.json artifacts)

# 9. text ridges and out-of-fold scores (needs the full activation cache and the DS holdout inputs; shipped in ablation/out)
$EVAL_PY ablation/ablation.py                    # -> ablation/out/{oof,holdout_scores}.parquet, text_artifacts/
# 10. stack (CPU, from ablation/out alone)
$EVAL_PY stack/stack.py                          # -> stack/out/stack_zavg.json (== expected/stack_zavg.json), log == expected/stack.log
$EVAL_PY stack/zavg_ablation.py                  # -> report Table 3, log == expected/zavg_ablation.log
$EVAL_PY stack/build_stack.py                    # -> aimo_{main,small}_stack_zavg.zip, sha256 == bundles/SHA256SUMS
```

Notes on provenance:
- In the round-1 run, the small configurations' `train36` and `pool300` answers came from an earlier run with the same sampler and settings. Only their numeric answers were kept, in `analysis/data/samples_d7.parquet` (shipped).
  `collect.py` merges them in. It also reads `analysis/data/train_gold.parquet` (shipped), which holds gold answers for 16 train36 problems; the other train36 problems use a leave-one-model-out consensus answer.
- `text_model.py` and `model.json` in the bundles are a fallback only: a logistic regression on 8 regex text features, trained on the 71 official train-main labels. It runs only on a time budget overrun, a missing probe or an exception. The board logs of the Main bundle show 21/21 cases on the probe path and 0 fallbacks.

## Expected outputs

| check | expected |
|---|---|
| `bundles/SHA256SUMS` | `aimo_main_stack_zavg.zip d98ad1a9…5b91`, `aimo_small_stack_zavg.zip 8e1bf586…1ef4` (submitted), `main_076_fast.zip 35932a33…9b2f`, `small_076_probe.zip cc9a4c33…0c0e` (probe only); all are the uploaded ZIPs |
| stack (`stack/stack.py`) | `expected/stack.log` exactly; `stack_zavg.json`: mu_wb 1.408288, sd_wb 1.063354, mu_text 1.202065, sd_text 0.853407, coef 0.763415, intercept −0.283643; only ZAVG passes the gate |
| stack ablation (`stack/zavg_ablation.py`) | `expected/zavg_ablation.log` exactly: grouped-CV Main acc .617 (stack) vs .571 (TEXT) vs .668 (WB); holdouts TM/TS/DS 52/27/18 (stack) |
| stack bundles (`stack/build_stack.py`) | byte-identical to the uploaded ZIPs; `contract_check.py` prints `CONTRACT OK` for both |
| calibration (`calib_conj.py`) | `coef 0.8132279110396575`, `intercept -1.4530006433322615`, `train_n 1040`, `train_prior 0.4375`; AUROC of p_logit 0.715 |
| probe refit (`reproduce_r1_weights.py`) | alpha 10000 for the 4 small configs, 3162.28 for gpt-oss; max \|Δw\| ≤ 2e-9 (float32 storage), \|Δb\| ≤ 1.2e-7, \|Δmu\| ≤ 1.1e-4 |
| out-of-fold p_logit | matches `analysis/out/probe_cells.parquet` to < 1e-6 |
| layers / pooling | Qwen last/22, Skywork last/28, Olmo last/30, DeepSeek last/18, gpt-oss (all efforts) mean/18 |
| ablation (`ablation/ablation.py`) | `expected/ablation_results.json` (the rerun matches it exactly; log in `expected/ablation_smoke.log`): calibration coefficients WB 0.8132, TEXT 0.3213; grouped-CV Main acc .667 (WB) vs .569 (TEXT); NoWB bundles pass `contract_check.py` 33/33 |
| labels / pass rates from round-1 answers | `labels.parquet`, `labels_conj.parquet`, `passrates.parquet`, `samples.parquet` regenerate identically (`expected/labels_regeneration.log`) |

## Smoke test (CPU, snapshot only, < 1 min)

```bash
cd bundles && shasum -a 256 -c SHA256SUMS && cd ..
(cd pipeline/stack && python stack.py && python zavg_ablation.py && python build_stack.py)   # matches expected/ and bundles/SHA256SUMS
python smoke/check_oof_and_calib.py                                      # OOF p_logit from features_r1 + calibration -> OK
ART_OUT=/tmp/calib python pipeline/analysis/calib_conj.py                 # writes /tmp/calib/meta.json == bundles/*/artifacts/meta.json
OUT_JSON=/tmp/r1w.json python pipeline/analysis/reproduce_r1_weights.py   # probe weights vs bundles/main_076_fast.zip
```

## What is shipped, what must be regenerated

| artefact | size | shipped? | needed by | how to regenerate |
|---|---|---|---|---|
| submitted bundles (stack and probe-only) | 3 MB | yes | evaluation | — |
| ablation outputs (`ablation/out`: out-of-fold and holdout scores, text ridges) | 12 MB | yes | stack, stack ablation, stack bundles | step 9 |
| pool, pool300, pool_extra, rule/LLM variants | 1.8 MB | yes | steps 2–4 | steps 1–3 |
| pass rates, samples (numeric answers), frozen earlier samples, train gold | 0.3 MB | yes | steps 4, 6; ablation | step 4 (`collect.py`) from the answer texts |
| card-rule and conj labels | 40 KB | yes | steps 6–7; ablation | step 4 |
| out-of-fold p_logit (`probe_cells.parquet`) | 18 KB | yes | step 7 | step 6 (needs the full activations) |
| **prompt activations, shipped layer/pooling only** (`analysis/features_r1`, float32, pool training problems only) | 22 MB | yes | probe refit, OOF check | step 5 |
| **round-1 answer texts** (107,886 answers, 1.7B tokens; `gen/runs`) | 1.2 GB | **no, too large** | `collect.py`, `labels.py`, `labels_conj.py` | steps 2–4 (the whole round-1 run, steps 2–5, took 236.6 allocated GPU-hours on 8×H200, including idle time and failed attempts) |
| **full activation cache** (`acts/out/{pool,train}`: all layers, both poolings, fp16) | 41 GB | **no, too large** | layer selection in `export_probe.py`; ablation (WB-early arm, TM/TS holdouts) | step 5: one prompt forward pass per problem and config (included in the round-1 GPU-hours, not timed separately) |
| organizer public datasets | — | no (fetch) | pool de-dup, few-shot, holdouts | `label_audit/fetch.sh` |
| DS holdout inputs (`dsagg_inputs.parquet`: id, problem; `dsagg_labels.csv`) and their DeepSeek activations | 31 MB | no | ablation, DS holdout only | 52 problems / 54 rows of `augmented-sample-math-agg-filtered`; label = AND of `model_is_robust` over a problem's rows; `acts/extract.py --model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B --batch 8` |
| `R0SUB_CSV` (independent holdout scores of the 0.76 bundle) | — | no | one cross-check print in the ablation | score TM/TS/DS with the bundle; not needed for any reported number |

Compute summary:
- generation (round 1) 236.6 allocated GPU-hours on 8×H200;
- activations: shared H100s;
- probes, calibration and ablation run on CPU: the smoke test takes under 1 min, and the ablation takes 1.3 min wall time with 8 threads once the activation cache is present;
- the submitted runtime takes 6.5 s per case on average on the evaluation platform (21 Main cases, 138.0 s in total for the stack, 137.9 s for the probe alone); the text ridge adds under 0.1 s.

## Known reproducibility traps

1. Use the script revisions listed above. Later `labels_conj.py` / `scoring.py` require complete coverage and give a different calibration population.
2. `export_probe.py` must read the **round-1** `analysis/out/passrates.parquet` shipped here (sha256 `ed66a26a…`). A pre-round-1 pass-rate file has the same name and gives different probes.
3. Run `calib_conj.py` **after** `export_probe.py`, because `export_probe.py` writes its own `meta.json` (official-label calibration) that is not the shipped one.
4. The layer selection is not nested inside the CV. Treat the CV numbers as optimistic.
5. Training activations are stored in fp16; the runtime computes them in bf16 and casts to fp32. Live and cached decisions agreed on 70/71 train-main cases.
6. Of the 1040 calibration cells, 324 lack at least one of the five perturbation types. A cell counts as robust under conj when every *observed* answer is correct.
7. The stacking rule was chosen on the organizer-labelled holdouts (TM/TS/DS) among five candidates with a fixed gate, so its holdout numbers are optimistic. On our own cells it is 5 points below the probe alone.
