# Member 1 | BART-large experiments for English DiCo-NLI

[Project overview](../../README.md) · [Experiment record](../../member_1/experiments/final_comparison_metrics.csv) · [Training data](#3-prepare-the-data) · [Run all trials](#4-run-the-experiments)

I evaluated three ways to classify phrase pairs in SemEval-2027 Task 2, Track 1. E1 predicts the relation directly. E2 adds a detector for pairs where neither phrase entails the other. E3 checks entailment in each direction and combines the answers.

**Run all commands from the repository root**, the directory containing `members/` and `data/`. If your terminal is in `members/member_1/`, run `cd ../..` first.

## 1. Verify the archived results without training

For the original results, open the linked notebooks or run this command with Python 3.11. It needs only the standard library and the files in this member folder. No GPU, dataset, or model download is required.

```bash
python members/member_1/src/bart_nli/run.py check
```

| Saved notebook | Correct / 660 | Accuracy | Macro F1 | Weighted F1 | Negative F1 | SoftCons | HardCons |
|---|---:|---:|---:|---:|---:|---:|---:|
| [E1 · Direct classifier](/members/member_1/experiments/E1/E1_Baseline.ipynb) | 551 | 83.48% | 0.8100 | 0.8326 | 0.6269 | 0.8917 | 0.8484 |
| [E2 · Negative specialist](/members/member_1/experiments/E2/E2_Negative_Specialist.ipynb) | 554 | 83.94% | 0.8236 | 0.8419 | 0.6783 | 0.8809 | 0.8412 |
| [E3 · Directional model](/members/member_1/experiments/E3/E3_Directional_Entailment.ipynb) | 505 | 76.52% | 0.7495 | 0.7692 | 0.5941 | 0.8881 | 0.7834 |


The check verifies notebook hashes and reconstructs the confusion matrices from the error counts saved in E3. It prints the correct count, macro F1, weighted F1 and negative F1 for each trial and compares them with [scores.json](configs/bart_nli/scores.json). Accuracy is the correct count divided by 660. SoftCons and HardCons come from the saved official scorer output. Recomputing them requires paired predictions.

**What can be reproduced exactly?** The offline check reproduces the four reported quantities above from saved counts. A new training run may differ. The archive lacks the original training CSV, trained checkpoints, complete prediction files, package lockfile and exact upstream revisions. The following steps reproduce the experimental procedure. They do not guarantee identical predictions.

## 2. Set up a fresh training environment

Use Git, Python 3.11 and an internet connection for the initial downloads. A CUDA GPU is recommended. The original notebook reports a Tesla T4 and Python 3.13.16. The [pinned dependencies](src/bart_nli/requirements.txt) target a proposed Python 3.11 environment. Keep it separate from the team's shared environment.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv-bart
.\.venv-bart\Scripts\Activate.ps1
python -m pip install -r members/member_1/src/bart_nli/requirements.txt
```

If activation is blocked, replace `python` in the installation and subsequent commands with `.\.venv-bart\Scripts\python.exe`.

### Linux or macOS

```bash
python3.11 -m venv .venv-bart
source .venv-bart/bin/activate
python -m pip install -r members/member_1/src/bart_nli/requirements.txt
```

Check which device PyTorch can use. The runner falls back to CPU when CUDA is unavailable.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 3. Prepare the data

### Official development set and scorer

```bash
python members/member_1/src/bart_nli/run.py prepare
```

This clones the [official task repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI) if absent and prints its Git revision. Keep the full Git checkout, including the scorer and Git metadata. An existing checkout is reused without updating it.

### Cleaned training set

**Supply the original cleaned CSV separately.** The prepare command only obtains the official task checkout. Ask the team for the exact file used in the Kaggle run if you do not already have it. The notebook recorded the original mount as `/kaggle/input/datasets/alaawaleed88/dataset2/train_clean_track1.csv`. The cleaning procedure was outside the notebook.

| Input | Exact path relative to the project root | Provided by |
|---|---|---|
| Training | `data/processed/train_clean_track1.csv` | Team's cleaned CSV |
| Labeled development examples | `data/raw/SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_participant_labeled.csv` | `prepare` |
| Official scoring reference | `data/raw/SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv` | `prepare` |

Keep the original row order and column names. Training requires `pair_id`, `text1`, `text2` and `label`. Labeled development data also requires `instance_id`. Leave the official reference file unchanged.

| Split | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | Total |
|---|---:|---:|---:|---:|---:|
| Train | 794 | 856 | 856 | 476 | 2,982 |
| Development | 174 | 190 | 190 | 106 | 660 |

The runner checks these counts before training. Equal counts alone cannot verify that the rows match the original data. The 660 development examples include 277 original/reversed positive pairs and 106 unpaired negatives.

## 4. Run the experiments

Use the [runner](src/bart_nli/run.py) because it supplies paths, configuration values and shared functions to the trial scripts. Choose either the combined command or the staged commands.

### One command

```bash
python members/member_1/src/bart_nli/run.py all --run paper
```

If the CSV is stored elsewhere, use the following alternative. Replace the quoted path with your actual location.

```bash
python members/member_1/src/bart_nli/run.py all --run paper --csv "D:/datasets/train_clean_track1.csv"
```

### One stage at a time

```bash
python members/member_1/src/bart_nli/run.py e1 --run paper
python members/member_1/src/bart_nli/run.py e2 --run paper
python members/member_1/src/bart_nli/run.py e3 --run paper
python members/member_1/src/bart_nli/run.py compare --run paper
```

Keep the same run name and CSV path for every stage, including `compare`. E2 initializes its specialist from E1's best checkpoint. E3 starts from the original BART model and reads E1 and E2 results for reporting. Each trial runs its own evaluation. The final comparison reads all three prediction files.

Omitting `--run` selects `reference`. Repeating `all` skips completed training stages and regenerates the comparison. An interrupted stage restarts from its beginning. For a fresh repetition, use a new name such as `paper_02`.

## 5. Match the reference settings

[Shared code](src/bart_nli/shared.py) uses the [BART-large NLI checkpoint](https://huggingface.co/ynie/bart-large-snli_mnli_fever_anli_R1_R2_R3-nli). Keep [shared.json](configs/bart_nli/shared.json) unchanged for the reference procedure. The seed is 42, batch size is 8, AdamW weight decay is 0.01 and the maximum gradient norm is 1.0.

| Trial | Settings | Original selection |
|---|---|---|
| [E1](src/bart_nli/e1.py) · [config](configs/bart_nli/e1.json) | 2 epochs, backbone LR 1e-5, head LR 5e-5, 5% warm-up | Highest dev macro F1 at update 560 |
| [E2](src/bart_nli/e2.py) · [config](configs/bart_nli/e2.json) | 3 epochs, backbone LR 5e-6, head LR 5e-5, 6% warm-up, symmetric threshold 0.5 | Highest negative F1 at epoch 2 |
| [E3](src/bart_nli/e3.py) · [config](configs/bart_nli/e3.json) | 2 epochs, LR 5e-6, 5% warm-up, label smoothing 0.1 | Lowest dev loss at update 432 |

E2 added 474 reversed negative examples and used balanced sampling. E3 produced 3,456 unique directional examples. The reported E2 scores use the symmetric gate. The reported E3 scores use the minimum-loss checkpoint. All trials used the same development set for selection and reporting.

## 6. Locate and compare the outputs

With `--run paper`, all paths below start at `members/member_1/runs/bart_nli/paper/`.

| Artifact | Relative location |
|---|---|
| E1 checkpoint | `e1_full_finetune/best/` |
| E2 specialist and combined classifier | `e2_negative_specialist/specialist/best/` and `e2_negative_specialist/combined/` |
| E3 checkpoint | `e3_directional/best/` |
| Official predictions and scores | Under each trial folder in `final_evaluation/predictions.csv` and `final_evaluation/scores.json` |
| Per-example predictions | Under each trial folder in `error_analysis/all_dev_predictions.csv` |
| [Comparison](src/bart_nli/compare.py) | `final_comparison_metrics.csv`, `final_comparison_rows.csv`, `class_f1.png`, `confusion.png` |
| Run provenance | `environment.json` and `backbone_revision.txt` |

Compare the new metrics CSV with the table in Section 1. The offline `check` command always reads the archived notebooks, even after retraining.

For future replication, retain the run manifest, model revision, input files and predictions. Record the project commit with `git rev-parse HEAD` from the project root. The manifest records input hashes, task commit, Python, installed packages and settings. GPU precision and nondeterministic operations can still affect results. Keep checkpoints and restricted data outside Git.

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing training file | Check the processed CSV path or pass the same `--csv` argument to every stage. |
| Missing dev file or scorer | Run `prepare` and confirm the official checkout contains both dev files and the evaluation module. |
| Unexpected label counts | Confirm the cleaned English Track 1 split and exact label spelling. |
| Earlier stage required | Run the missing stage under the same run name. |
| Inputs or environment changed | Restore the previous environment and files, or start a new run name from E1. |
| Changed archive | Restore the original notebooks before checking. Keep edited copies separate. |

