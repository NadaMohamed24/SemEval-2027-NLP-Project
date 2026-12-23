# Member 3: Two-view DeBERTa for DiCo-NLI (SemEval-2027 Task 2, English Track 1)

Main system: one shared DeBERTa-v3-base reads each phrase pair in both orders. The two score vectors are combined so that reversing a pair always reverses the label (FORWARD and BACKWARD swap), and a symmetric consistency penalty is added to the loss. Each prediction uses only the instance's own `text1` and `text2`.

| 3 seeds, dev set | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Main model (mean ± std) | 0.840 ± 0.016 | 0.904 ± 0.015 | 0.853 ± 0.014 |

Dev labels are public, so these scores check the pipeline and compare variants; they are not a ranking.

## 1. Requirements
- A CUDA GPU (the code is written for `cuda` and fp16 autocast). Tested on: **[GPU name]**, Python 3.13, Colab.
- Internet access, to download `microsoft/deberta-v3-base` from Hugging Face.
- Time: about **[X] minutes per seed** on the GPU above.

```bash
git clone <this repository>
cd <repository>/member3
pip install -r environment.txt
```
`environment.txt` pins every package (including `protobuf` and `sentencepiece`, which the DeBERTa tokenizer needs). In a fresh Colab session, restart the runtime after installing.

## 2. Data (already included)
`experiments/data/` contains:
- `train_clean_track1.csv`: the official English training file after cleaning. We removed pair_ids with conflicting labels, pair_ids leaking into dev, and exact duplicates (31 pair_ids; 3,042 to 2,982 rows).
- `val_split_pair_ids.csv`: the fixed validation split (by pair_id, so a pair and its mirror are never separated). Used only to pick the best epoch.
- `dev_track1_participant_labeled.csv` and `dev_track1_reference.csv`: official development files, used only for reporting.

`experiments/evaluation_functions/` is the official scorer from the task repository. Official data: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI

## 3. Reproduce the main result
```bash
python src/reproduce_main.py            # seed 42 (default)
python src/reproduce_main.py --all      # seeds 42, 43, 44
```
Settings come from `configs/main.yaml`: lr 5e-5, 8 epochs, batch 16 pairs, consistency weight 1.0, max length 64, AdamW, linear warmup (10%), fp16, gradient clipping 1.0, best epoch chosen on validation F1.

The script trains, scores dev with the official scorer, appends a row to `experiments/results/optimization_log.csv`, and prints the expected next to the obtained numbers:

| Seed | Val F1 | Dev F1 | SoftCons | HardCons |
|---|---|---|---|---|
| 42 | 0.8307 | 0.8423 | 0.9170 | 0.8592 |
| 43 | 0.8304 | 0.8547 | 0.9061 | 0.8628 |
| 44 | 0.8290 | 0.8225 | 0.8881 | 0.8375 |

**Seeds.** `set_seed(seed)` and the data-loader generator are both seeded. On the GPU we used, reruns reproduced the logged numbers exactly. Different GPU types or library versions can change results slightly, so the script reports PASS if dev F1 is within ±0.01 and SoftCons and HardCons within ±0.02 of the table (the seed-to-seed spread we measured).

## 4. Ablations
`dico_lib.run_experiment(name, seed, equivariant=..., lam=...)` runs any variant:

| Variant | `equivariant` | `lam` |
|---|---|---|
| Main model | True | 1.0 |
| Antisymmetric head only | True | 0 |
| Consistency penalty only | False | 1.0 |

Logs of every trial we ran (stability tricks, NEGATIVE_OTHER bias, second-stage gate, two heads, multilingual training) are in `experiments/logs/`. `experiments/DiCo_NLI_experiment_report.ipynb` turns them into tables and graphs without retraining. The multilingual runs (mDeBERTa-v3-base, extra official Spanish and Basque training files) were run in notebooks and are documented in the logs and the report, not as scripts.

## 5. Repository map
- `src/dico_lib.py`: data loading, model, training loop, official-scorer call.
- `src/reproduce_main.py`: reproduces the main result and checks it.
- `configs/main.yaml`: hyperparameters and seeds.
- `experiments/`: data, scorer, logs, per-run predictions and scores, report notebook.

Pretrained weights of the main model (seed 42, 738 MB): **[link]**. Load with `dico_lib.load_model(path)`.

## 6. Rules and resources
- Predictions use only `text1` and `text2` of each instance: no identifiers, row order or link to the reversed row.
- External resources: `microsoft/deberta-v3-base` (He et al.); for the multilingual extension, `microsoft/mdeberta-v3-base` and the official Spanish and Basque training files. PhrasIS data is not used.
- Training uses `pair_id` only to build the validation split and to take one row per pair.

## 7. AI assistance declaration
[Confirm and edit] Claude (Anthropic) and ChatGPT (OpenAI) were used for experiment planning, code drafting and debugging, and drafting text. All results come from code run by the team.

## 8. Contact
Team: **[team name]**, **[contact email]**
