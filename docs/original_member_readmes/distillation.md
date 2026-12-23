# Trial 1: knowledge distillation

Optimizes the team's main two-view DeBERTa system (code and data split from `member_3`).
Teachers are copies of the main system; the student learns from gold labels and teacher probabilities.

## Result: mean of 5 new seeds

| Metric | Main system | Distilled | Seeds better |
|---|---|---|---|
| Validation F1 | 0.824 | 0.845 | 5 of 5 |
| Dev F1 | 0.833 | 0.832 | 2 of 5 |
| Dev SoftCons | 0.907 | 0.898 | 2 of 5 |
| Dev HardCons | 0.855 | 0.847 | 1 of 5 |

Dev shows no reliable difference, so the main system is kept. Validation was used to choose the setting
and the best epoch, so its gain is not counted as an improvement. Why the splits disagree was not tested.

## Files
- `distillation.ipynb`: the executed Kaggle notebook (T4)
- `results/`: `report/`, `records/` and the full `variant6_outputs.zip`
- `../../configs/trial1.json`: settings record

## Run again
Kaggle, GPU and Internet on. Set `SMOKE = True` for a quick test, then `False` and Save & Run All.
