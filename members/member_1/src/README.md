# Member 1 | BART-large on English DiCo-NLI

Use the repository root as your working directory. All three trials are one member contribution. The team baseline and final system are unchanged.

## Inspect the original results without training

Open the archived notebooks on GitHub. They retain the Kaggle paths and saved cell outputs. E3 includes the original comparison. The archived introduction describes a combined notebook and incorrectly says outputs were cleared. Use the scripts below for new runs.

| Trial | Correct / 660 | Macro F1 | Weighted F1 | Negative F1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E1 direct](../../notebooks/bart_nli/E1_Baseline.ipynb) | 551 | 0.8100 | 0.8326 | 0.6269 | 0.8917 | 0.8484 |
| [E2 specialist](../../notebooks/bart_nli/E2_Negative_Specialist.ipynb) | 554 | 0.8236 | 0.8419 | 0.6783 | 0.8809 | 0.8412 |
| [E3 directional](../../notebooks/bart_nli/E3_Directional_Entailment.ipynb) | 505 | 0.7495 | 0.7692 | 0.5941 | 0.8881 | 0.7834 |

Run this offline with standard Python 3.11. No GPU, training data or additional packages are needed.

    python members/member_1/src/bart_nli/run.py check

This verifies notebook hashes, compiles the scripts and reconstructs all three confusion matrices from the stored error counts and gold class sizes. It checks correct counts, macro F1, weighted F1 and negative F1 against the recorded values. SoftCons and HardCons require paired predictions and are transcribed from the original scorer. The notebook contains excerpts of predictions, not the full prediction files or model weights.

## Optional training from scratch

Use Git and a new Python 3.11 virtual environment. A CUDA GPU is strongly recommended. Allow disk space for several BART-large checkpoints. The pinned dependencies are a proposed environment. The original package versions were not captured.

    python -m venv .venv-bart

Activate with `.venv-bart\Scripts\Activate.ps1` on PowerShell or `source .venv-bart/bin/activate` on Linux. Then run from the project root:

    python -m pip install -r members/member_1/src/bart_nli/requirements.txt
    python members/member_1/src/bart_nli/run.py prepare

The prepare command clones the official task repository into data/raw/SemEval-2027-Task-2-DiCo-NLI if absent. It leaves existing clones unchanged. The runner uses the participant labeled and reference CSVs under final_data/dev and invokes the official evaluation_functions module. Internet access is required for the initial clone and model download.

Place the original cleaned file at **data/processed/train_clean_track1.csv**. The Kaggle mount was /kaggle/input/datasets/alaawaleed88/dataset2/train_clean_track1.csv. Obtain the same file from the team or the [dataset referenced by the mount](https://www.kaggle.com/datasets/alaawaleed88/dataset2) if accessible. No cleaning recipe or original file checksum was embedded. Preserve row order, pair_id, text1, text2 and label. Expected training counts in label order EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER are 794, 856, 856, 476. Dev counts are 174, 190, 190, 106. Matching counts alone cannot prove file identity.

    python members/member_1/src/bart_nli/run.py all

Alternatively issue the following commands in order with the same run name. The evaluation step runs inside each trial.

    python members/member_1/src/bart_nli/run.py e1 --run paper
    python members/member_1/src/bart_nli/run.py e2 --run paper
    python members/member_1/src/bart_nli/run.py e3 --run paper
    python members/member_1/src/bart_nli/run.py compare --run paper

Use --csv PATH for a different training file location. The default run name is reference. Finished stages are skipped for that run. Use a fresh name after code changes or for an independent repetition. An interrupted stage restarts training for that stage. Compare regenerates the tables and plots using previously saved predictions, with the training environment and tokenizer available.

## Experimental controls

The [configuration files](../../configs/bart_nli/) supply the run settings. Seed 42, batch size 8, AdamW and dynamic padding are shared. E1 and E3 select mixed precision on CUDA according to hardware support. E2 trains in full precision.

- E1 adapts the original NLI model to four labels. Selection uses dev macro F1. The original best checkpoint was update 560.
- E2 starts from E1, adds 474 reversed negatives and balances binary sampling. Selection uses negative F1 with loss as tie-breaker. Epoch 2 won. The symmetric gate averages the two orders at threshold 0.5. The one-order ablation scored 0.8167 macro F1.
- E3 starts from the original model, deduplicates ordered examples and combines two directional probabilities. The original dev-loss choice was update 432. Its reporting code reads E1 and E2 results.

## Run artifacts

Within members/member_1/runs/bart_nli/<run>/ the checkpoint folders are e1_full_finetune/best, e2_negative_specialist/specialist/best, e2_negative_specialist/combined and e3_directional/best. Each trial writes final_evaluation/predictions.csv, final_evaluation/scores.json and error_analysis/all_dev_predictions.csv under its trial folder. Comparison writes final_comparison_metrics.csv, class_f1.png and confusion.png.

Keep environment.json and backbone_revision.txt with each run. They record new input hashes, package versions, Python, task commit, settings and model revision. Retain the corresponding task checkout and model revision for replication. Original upstream revisions were not logged. GPU nondeterminism, versions and data changes can shift results. The single development set was reused for selection. These are development scores only.

See [resource and contribution notes](../../../../docs/member_1_bart_nli.md).
