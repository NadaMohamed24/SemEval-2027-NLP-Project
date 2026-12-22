# Member 4: baselines for English DiCo-NLI (Track 1)

| Folder | Content |
|---|---|
| `experiments/baseline/` | baseline notebook and its `results/` (frozen once reported) |
| `experiments/trial1/`, `trial2/` | main-model trials (add when you start them) |
| `configs/` | one settings file per run (`baseline.json`, later `trial1.json`, `trial2.json`) |
| `src/` | requirements and any shared code |

## Systems
B0-B1 organizers · B2 TF-IDF+LogReg · B3 best traditional · B4 frozen NLI ·
B5 hand-crafted features · B6 plain fine-tuned DeBERTa-v3-base (no reversal handling).

## Run
Kaggle: GPU on, Internet on, Run All. For a quick check first, set `"smoke_test": True` in the DeBERTa cell.
Then download `results/baseline/` and put its files in `experiments/baseline/results/`.
On Kaggle the notebook uses the settings written inside it; run from a repo clone it reads `configs/baseline.json`.

Before reporting, check: no `SKIPPED` / `MISSING` lines, `training_warnings.csv`, `deberta_curves.png`,
and that the data source and scorer lines say what you expect.

## Rules for new trials (protect the baseline)
1. Never edit `experiments/baseline/` after its numbers are reported.
2. Copy the notebook to `experiments/trial1/` and set `RUN_NAME = "trial1"`. A finished run is not overwritten.
3. The DeBERTa cell reads `configs/baseline.json`; point the trial copy at its own config file.
4. Keep the same split (`val_split_pair_ids.csv`), seeds (42, 43, 44) and official scorer.
5. Commit only `members/member_4/`, on your own branch.

## Reproducibility
Seeds and deterministic torch settings are fixed. GPU type and library versions can still change the last decimals.
`results/` records the versions; paste the printed DeBERTa commit hash into `revision` to pin the model.

## Trials
- [Trial 1: distillation](experiments/trial1/README.md): no reliable gain on dev; main system kept.
