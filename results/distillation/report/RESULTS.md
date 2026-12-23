# Variant 6 (distillation): results of this run

Mode: full run | generated 2026-12-22 06:53
Seeds: sweep [42, 43, 44], confirmation [45, 46, 47, 48, 49] | early stopping {'patience': 3, 'min_delta': 0.001} | max epochs 8

## Control (main system retrained in this session)

val F1 0.8300 | dev F1 0.8398 | Soft 0.9037 | Hard 0.8532

## Sweep (mean over sweep seeds; chosen on validation)

| config         | teacher   | T    |   alpha |   n |   val_f1 |   d_val |   dev_f1 |   d_dev_f1 |   soft |   hard |   d_dev_hard |   best_epoch |
|:---------------|:----------|:-----|--------:|----:|---------:|--------:|---------:|-----------:|-------:|-------:|-------------:|-------------:|
| oof_T1_a0.5    | oof       | 1.0  |     0.5 |   3 |   0.8391 |  0.0091 |   0.8392 |    -0.0007 | 0.917  | 0.8628 |       0.0096 |       4.6667 |
| oof_T2_a0.7    | oof       | 2.0  |     0.7 |   3 |   0.8337 |  0.0037 |   0.8181 |    -0.0217 | 0.8953 | 0.8387 |      -0.0144 |       4      |
| oof_T2_a0.5    | oof       | 2.0  |     0.5 |   3 |   0.8328 |  0.0028 |   0.8137 |    -0.0261 | 0.8917 | 0.8304 |      -0.0228 |       3.3333 |
| ens_T4_a0.5    | ensemble  | 4.0  |     0.5 |   3 |   0.8299 | -0.0001 |   0.8323 |    -0.0075 | 0.9001 | 0.8472 |      -0.006  |       6.3333 |
| ens_Tauto_a0.5 | ensemble  | auto |     0.5 |   3 |   0.8293 | -0.0007 |   0.8337 |    -0.0061 | 0.9001 | 0.8472 |      -0.006  |       6      |
| ens_T2_a0.7    | ensemble  | 2.0  |     0.7 |   3 |   0.8242 | -0.0058 |   0.8326 |    -0.0072 | 0.9061 | 0.8568 |       0.0036 |       4.3333 |
| ens_T2_a0.3    | ensemble  | 2.0  |     0.3 |   3 |   0.8224 | -0.0077 |   0.8237 |    -0.0161 | 0.9098 | 0.852  |      -0.0012 |       4      |
| ens_T2_a0.5    | ensemble  | 2.0  |     0.5 |   3 |   0.8209 | -0.0091 |   0.8369 |    -0.003  | 0.9013 | 0.8556 |       0.0024 |       5.3333 |

Chosen on validation: **oof_T1_a0.5**

## Confirmation on fresh seeds (paired with a control trained on the same seeds)

|   seed |   ctrl_val_f1 |   ctrl_weighted_f1 |   ctrl_soft_cons |   ctrl_hard_cons |   stud_val_f1 |   stud_weighted_f1 |   stud_soft_cons |   stud_hard_cons |
|-------:|--------------:|-------------------:|-----------------:|-----------------:|--------------:|-------------------:|-----------------:|-----------------:|
|     45 |        0.8258 |             0.832  |           0.917  |           0.8592 |        0.8374 |             0.8401 |           0.8989 |           0.852  |
|     46 |        0.8135 |             0.8256 |           0.8773 |           0.8303 |        0.8424 |             0.8362 |           0.8989 |           0.852  |
|     47 |        0.8307 |             0.8353 |           0.9025 |           0.8628 |        0.8521 |             0.8265 |           0.9206 |           0.8592 |
|     48 |        0.8335 |             0.8397 |           0.9097 |           0.8592 |        0.8599 |             0.8368 |           0.8881 |           0.8448 |
|     49 |        0.8154 |             0.8312 |           0.9278 |           0.8628 |        0.8347 |             0.8214 |           0.8845 |           0.8267 |

- val_f1: mean diff +0.0215, SE 0.0030, better in 5/5 seeds -> **improvement beyond seed noise**
- weighted_f1: mean diff -0.0006, SE 0.0042, better in 2/5 seeds -> **no reliable difference**
- soft_cons: mean diff -0.0087, SE 0.0124, better in 2/5 seeds -> **no reliable difference**
- hard_cons: mean diff -0.0079, SE 0.0093, better in 1/5 seeds -> **no reliable difference**

## Teacher statistics

```
{
 "ens_train_acc": 0.9951388888888889,
 "ens_val_acc": 0.8333333333333334,
 "ens_conf_T1": 0.9840754270553589,
 "ens_conf_T2": 0.868194043636322,
 "ens_conf_T4": 0.6123458743095398,
 "T_auto": 2.226,
 "oof_acc": 0.7979166666666667,
 "oof_conf_T1": 0.9285916686058044,
 "oof_conf_T2": 0.8049870133399963
}
```

## Notes
- Dev labels were used only for reporting. Settings were chosen on validation F1.
- Temperature scaling of the final model does not change its predictions (argmax is unchanged), so calibration here concerns the teacher's soft labels (T_auto).
- Early stopping uses validation F1; the best epoch's weights are the ones scored.
- Per-run curves: plots/<run>.png; per-epoch numbers: history/<run>.json.
