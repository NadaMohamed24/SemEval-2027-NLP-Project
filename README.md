# SemEval-2027 Task 2: DiCo-NLI (Track 1, English)

Team project for [Directional-Consistent Fine-Grained Natural Language Inference](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI). Given two short phrases, a system predicts one of four relations, and its answer should stay consistent when the two phrases are swapped.


## Contents

1. [Task and data](#1-task-and-data)
2. [Repository structure](#2-repository-structure)
3. [Setup](#3-setup)
4. [Check the results without a GPU](#4-check-the-results-without-a-gpu)
5. [Retrain the systems](#5-retrain-the-systems)
6. [Results](#6-results)
7. [Reproducibility notes and limits](#7-reproducibility-notes-and-limits)
8. [Resources, contributions and integrity](#8-resources-contributions-and-integrity)

## 1. Task and data

| ID | Label | Meaning | Label after swapping |
|---:|---|---|---|
| 0 | `EQUIVALENCE` | Each phrase entails the other | `EQUIVALENCE` |
| 1 | `FORWARD_ENTAILMENT` | text1 entails text2 only | `BACKWARD_ENTAILMENT` |
| 2 | `BACKWARD_ENTAILMENT` | text2 entails text1 only | `FORWARD_ENTAILMENT` |
| 3 | `NEGATIVE_OTHER` | None of the above | `NEGATIVE_OTHER` |

Official metrics: **Weighted F1**, **SoftCons** (predictions on swapped pairs are compatible) and **HardCons** (compatible and correct). No single one is the primary metric.

| Split | EQUIVALENCE | FORWARD | BACKWARD | NEGATIVE_OTHER | Total |
|---|---:|---:|---:|---:|---:|
| Train (cleaned) | 794 | 856 | 856 | 476 | 2,982 |
| Development | 174 | 190 | 190 | 106 | 660 |

**Cleaning:** 31 `pair_id`s (60 of 3,042 rows) are removed: label conflicts, pairs also present in dev, and repeated pairs. Whole `pair_id`s are dropped so mirrored rows stay together. The DeBERTa runs also hold out the pairs listed in `data/splits/val_split_pair_ids.csv` for validation (498 rows, leaving 2,484 for training).

## 2. Repository structure

```text
├── configs/              settings, one folder per system
├── data/
│   ├── raw/              official train and dev files (never edited)
│   ├── processed/        cleaned training file
│   └── splits/           fixed validation split
├── src/semeval2027/      all Python modules and scripts
│   ├── clean.py          rebuild the cleaned training file
│   ├── prepare.py        fetch the official scorer, build the input folder
│   ├── verify.py         re-score all saved predictions
│   ├── report_inputs.py  build the inputs of the report notebook
│   ├── bart_nli/         BART-large trials E1-E3
│   └── deberta_two_view/ two-view DeBERTa
├── notebooks/            executed notebooks, unchanged
├── results/              saved predictions, scores and logs
├── requirements/         dependencies per system
├── tests/                data checks
└── docs/                 reports, old notes, old-to-new file map
```

This is the common Python "src layout": importable code and scripts live in `src/`, while notebooks, configs, data and results stay outside it. Code that exists only inside a notebook stays there. Generated files go to `outputs/` and downloads to `data/external/`; both are ignored by Git.

| Folder name | Old location |
|---|---|
| `bart_nli` | `members/member_1` |
| `ynie_continuation` | `members/member_2` |
| `deberta_two_view` | `members/member_3` |
| `baselines`, `distillation` | `members/member_4` |

## 3. Setup

Requires Python 3.10+ and Git. Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Each GPU system has its own dependency file. Use a **separate virtual environment** for each, because their versions differ.

## 4. Check the results without a GPU

```bash
python -m semeval2027.clean                # cleaning rules rebuild the training file
python -m semeval2027.prepare              # official scorer (pinned commit) + input folder
python -m semeval2027.verify               # re-score every saved prediction file
python -m semeval2027.bart_nli.run check   # notebook hashes and E1-E3 confusion matrices
pytest
```

Expected: `verify` ends with `52/52 runs match the recorded scores.` The first run needs internet to clone the task repository.

`prepare` writes `outputs/handoff/handoff_for_teammate/` (data, scorer and `dico_lib.py`) and checks the four data files against the hashes logged by the recorded Kaggle run.

## 5. Retrain the systems

Retraining needs a CUDA GPU (the recorded runs used a Tesla T4) and internet access for the Hugging Face models.

### 5.1 Two-view DeBERTa

Run on Linux, WSL or Colab (the training library calls `python3`).

```bash
pip install -r requirements/deberta_two_view.txt
pip install -e . --no-deps
python -m semeval2027.prepare
python -m semeval2027.deberta_two_view.reproduce_main          # seed 42
python -m semeval2027.deberta_two_view.reproduce_main --all    # seeds 42, 43, 44
```

Settings are in `configs/deberta_two_view.yaml`. The script prints `PASS` if dev F1 is within ±0.01, and SoftCons and HardCons within ±0.02, of the logged values. The original log timestamps show about 3-8 minutes between seed runs.

### 5.2 BART-large trials (E1-E3)

Recommended: Python 3.11.

```bash
pip install -r requirements/bart_nli.txt
pip install -e . --no-deps
python -m semeval2027.bart_nli.run prepare
python -m semeval2027.bart_nli.run all --run paper
```

Stages can be run one at a time (`e1`, `e2`, `e3`, `compare`) with the same `--run` name. E2 starts from E1's checkpoint. Outputs go to `outputs/bart_nli/<run>/`. Settings are in `configs/bart_nli/`.

### 5.3 BART continuation (V1c, V2, V3)

Open `notebooks/ynie_continuation/DiCo_NLI_ynie_approach_1_V2_V3.ipynb` in Colab with a T4 GPU (`requirements/ynie_continuation.txt`).

1. Upload `data/processed/train_clean_track1.csv` to `/content/`.
2. Run the cells through the E1 report (section 7).
3. The next part expects the E1 checkpoint at a fixed path. In a new scratch cell, run:
   ```python
   import shutil
   shutil.copytree(BEST_DIR, "/content/ynie_e1/20261218_222146_868277/best")
   ```
4. Run the remaining cells.

`configs/ynie_continuation/` records the settings; the notebook uses the values written inside it.

### 5.4 Baselines (B0-B6)

1. Run `python -m semeval2027.prepare`.
2. Upload `outputs/handoff/handoff_for_teammate` to Kaggle as a dataset.
3. Open `notebooks/03_baselines/nlpbaseline.ipynb`, attach the dataset, turn on GPU and Internet, and Run All.

Dependencies: `requirements/baselines.txt`. To run locally, set `DICO_DATA_DIR` to the handoff folder; results are written to a `results/` folder in the working directory.

### 5.5 Distillation trial

Attach the same Kaggle dataset to `notebooks/distillation/distillation.ipynb`, turn on GPU and Internet, and Run All (set `SMOKE = True` first for a quick test).

**Attaching the dataset is required.** The notebook's GitHub fallback looks for the old `members/` paths.

### 5.6 Exploration and report notebooks

| Notebook | Purpose | How to run |
|---|---|---|
| `01_eda/DiCo_NLI_EDA.ipynb` | Data analysis and cleaning | Run all (downloads the task repository) |
| `02_lora_screening/Baseline_models_comparison.ipynb` | LoRA screening of four models | GPU; `requirements/lora_screening.txt` |
| `bart_nli/E1-E3` | Executed Kaggle records of 5.2 | Use the scripts in 5.2 to rerun |
| `deberta_two_view/DiCo_NLI_experiments_member.ipynb` | Tables and graphs, no training | `python -m semeval2027.report_inputs`, upload `outputs/report/NLP_Project` to My Drive, run in Colab |

## 6. Results

All scores are on the 660-row development set.

**How to compare them:** the BART systems chose their checkpoint **on dev**, which makes their scores optimistic. The DeBERTa system and its variants chose on the held-out validation split. The dev labels are public, so none of this is a leaderboard ranking.

### 6.1 Summary

| System | Seeds | Weighted F1 | SoftCons | HardCons | Selected on |
|---|---:|---:|---:|---:|---|
| Two-view DeBERTa | 3 | 0.840 ± 0.016 | 0.904 ± 0.015 | 0.853 ± 0.014 | validation |
| Baseline B6: plain DeBERTa-v3-base | 3 | 0.819 ± 0.015 | 0.885 ± 0.010 | 0.829 ± 0.013 | validation |
| BART E1: direct classifier | 1 | 0.833 | 0.892 | 0.848 | dev |
| BART E2: negative specialist | 1 | 0.842 | 0.881 | 0.841 | dev |
| BART E3: directional model | 1 | 0.769 | 0.888 | 0.783 | dev |
| BART V1c: continued training | 3 | 0.834 ± 0.004 | 0.879 ± 0.026 | 0.845 ± 0.017 | dev |
| BART V2: + reversed pairs | 3 | 0.829 ± 0.009 | 0.844 ± 0.023 | 0.814 ± 0.021 | dev |
| BART V3: + consistency loss | 3 | 0.830 ± 0.003 | 0.838 ± 0.006 | 0.815 ± 0.004 | dev |

### 6.2 Two-view DeBERTa by seed

| Seed | Validation F1 | Dev F1 | SoftCons | HardCons |
|---:|---:|---:|---:|---:|
| 42 | 0.8307 | 0.8423 | 0.9170 | 0.8592 |
| 43 | 0.8304 | 0.8547 | 0.9061 | 0.8628 |
| 44 | 0.8290 | 0.8225 | 0.8881 | 0.8375 |

### 6.3 Baselines

Saved submission runs (`results/baselines/dev_baseline_table.csv`). The B6 row here is one run, so it differs from the 3-seed mean above.

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| B0 majority class | 0.1287 | 0.0000 | 0.0000 |
| B1 random | 0.2480 | 0.1697 | 0.0433 |
| B2 TF-IDF + logistic regression | 0.4741 | 0.7653 | 0.4693 |
| B3 frozen MPNet + linear SVM | 0.5645 | 0.9567 | 0.6643 |
| B4 frozen NLI logits + gradient boosting | 0.6663 | 0.9061 | 0.7148 |
| B5 hand-crafted features + gradient boosting | 0.6100 | 0.7906 | 0.6137 |
| B6 fine-tuned DeBERTa-v3-base | 0.8241 | 0.8700 | 0.8195 |

### 6.4 BART trials: class detail

| Trial | Correct / 660 | Accuracy | Macro F1 | NEGATIVE_OTHER F1 |
|---|---:|---:|---:|---:|
| E1 | 551 | 83.48% | 0.8100 | 0.6269 |
| E2 | 554 | 83.94% | 0.8236 | 0.6783 |
| E3 | 505 | 76.52% | 0.7495 | 0.5941 |

### 6.5 LoRA screening (one-way inference / two-way inference)

| Model | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| `ynie/bart-large` NLI | 0.818 / 0.815 | 0.870 / 0.931 | 0.830 / 0.866 |
| `facebook/bart-large-mnli` | 0.798 / 0.832 | 0.884 / 0.971 | 0.827 / 0.884 |
| `facebook/bart-large` | 0.508 / 0.592 | 0.679 / 0.986 | 0.495 / 0.715 |
| `google/flan-t5-large` | 0.715 / 0.748 | 0.816 / 0.949 | 0.744 / 0.823 |

These come from the saved notebook output; no prediction files were kept, so `verify` does not cover them.

### 6.6 DeBERTa ablations and extensions

From `results/deberta_two_view/logs/`. Rows with one seed have no spread.

| Variant | Seeds | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|---:|
| ELECTRA-base, plain head | 3 | 0.762 ± 0.048 | 0.805 ± 0.053 | 0.739 ± 0.055 |
| DeBERTa, plain head (batch 32) | 3 | 0.822 ± 0.010 | 0.862 ± 0.018 | 0.810 ± 0.019 |
| Consistency loss only | 1 | 0.822 | 0.874 | 0.816 |
| Antisymmetric head only | 1 | 0.821 | 0.892 | 0.830 |
| Head + loss | 3 | 0.840 ± 0.016 | 0.904 ± 0.015 | 0.853 ± 0.014 |
| Averaging only | 3 | 0.837 ± 0.012 | 0.905 ± 0.010 | 0.846 ± 0.012 |
| All stability tricks | 3 | 0.819 ± 0.008 | 0.924 ± 0.006 | 0.857 ± 0.007 |
| Two heads | 3 | 0.830 ± 0.010 | 0.894 ± 0.010 | 0.847 ± 0.008 |
| mDeBERTa, English only | 3 | 0.824 ± 0.011 | 0.907 ± 0.021 | 0.847 ± 0.017 |
| mDeBERTa, English + Spanish + Basque | 3 | 0.841 ± 0.008 | 0.910 ± 0.018 | 0.868 ± 0.010 |

The multilingual variant has a slightly higher mean HardCons than the two-view DeBERTa. It was run in notebooks that are not in this repository.

A NEGATIVE_OTHER bias of 1.0 improved validation but lowered dev F1 from 0.842 to 0.819.

Saved multilingual scores for all tracks (`scores/track*_scores.json`):

| Track | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| 1 English | 0.8318 | 0.8917 | 0.8556 |
| 2 Spanish | 0.7860 | 0.8917 | 0.8087 |
| 3 Basque | 0.7644 | 0.8664 | 0.7834 |
| 4 Mixed | 0.6263 | 0.7166 | 0.5957 |

### 6.7 Knowledge distillation (mean of 5 new seeds)

| Metric | Two-view DeBERTa | Distilled | Seeds where distilled is better |
|---|---:|---:|---|
| Validation F1 | 0.824 | 0.845 | 5 of 5 |
| Dev weighted F1 | 0.833 | 0.832 | 2 of 5 |
| Dev SoftCons | 0.907 | 0.898 | 2 of 5 |
| Dev HardCons | 0.855 | 0.847 | 1 of 5 |

There is no reliable gain on dev, so the distilled model was not adopted.

## 7. Reproducibility notes and limits

- **Exact:** re-scoring saved predictions and rebuilding the cleaned data.
- **Retraining:** may differ with GPU type, library versions and nondeterministic operations. The distillation run matched the two-view DeBERTa's seed-42 scores exactly on a Kaggle T4.
- **Seeds:** 42, 43, 44 (distillation confirmation: 45-49).
- **Not recorded:** the Hugging Face model revisions of the original runs, the torch version of the original two-view DeBERTa run, and LoRA screening library versions.
- **Logs only, no training code in this repository:** ELECTRA ablation, mDeBERTa multilingual runs (including the track 2-4 scores), stability tricks and averaging, two-head variant, NEGATIVE_OTHER bias and second-stage trials. These cannot be retrained from this repository.
- **Not stored:** trained model weights. They must be retrained.
- **E1-E3:** the scripts follow the notebooks' procedure; identical predictions are not guaranteed.

## 8. Resources, contributions and integrity

| Resource | Use |
|---|---|
| [Official task repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI) (GPL-3.0), commit `2c3e909` | Data and scorer |
| `microsoft/deberta-v3-base`, `microsoft/mdeberta-v3-base` | Two-view DeBERTa, baselines, extension |
| `ynie/bart-large-snli_mnli_fever_anli_R1_R2_R3-nli` | BART systems |
| `facebook/bart-large`, `facebook/bart-large-mnli`, `google/flan-t5-large` | LoRA screening |
| `google/electra-base-discriminator` | Ablation |
| `cross-encoder/nli-deberta-v3-base`, `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, GloVe, `bert-base-uncased` tokenizer | Baselines |

**PhrasIS was not used**; the task forbids training on it.

| Contributor | Work |
|---|---|
| Alaa     | LoRA screening, BART trials , EDA |
| Rokaya   | BART continuation V1c-V3 |
| Shahd    | Two-view DeBERTa, ablations, extensions |
| Nada     | Baselines, distillation |

**AI tools:** Claude (Anthropic) and ChatGPT (OpenAI) were used for experiment planning, code drafting and debugging, and drafting text. Claude was also used to reorganize this repository. All training results come from code run by the team.

**Integrity:** no hidden test labels are used , and every score above comes from a file in `results/` or a saved notebook output.
