"""Re-score every saved dev prediction file with the official scorer. No GPU needed.

Each recomputed score is compared with the number recorded in results/.
"""
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from .paths import RESULTS, TASK
from .prepare import fetch_task

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]
TOL = 6e-5  # recorded tables are rounded to 4 decimals


def score(predictions, work):
    """predictions: DataFrame with instance_id,label."""
    path = Path(work) / "predictions.csv"
    predictions[["instance_id", "label"]].to_csv(path, index=False)
    subprocess.run(
        [sys.executable, "-m", "evaluation_functions",
         "--gold", str(TASK / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv"),
         "--predictions", str(path), "--output-dir", str(work)],
        cwd=TASK, check=True, stdout=subprocess.DEVNULL)
    report = json.loads((Path(work) / "scores.json").read_text(encoding="utf-8"))
    return [report[m] for m in METRICS]


def cases():
    """Yield (group, name, predictions, recorded_scores)."""
    rows = pd.read_csv(RESULTS / "bart_nli" / "final_comparison_rows.csv")
    for trial in ("E1", "E2", "E3"):
        saved = json.loads((RESULTS / "bart_nli" / f"{trial}_metrics.json").read_text())["metrics"]
        yield ("bart_nli", trial, rows.rename(columns={f"{trial}_pred": "label"}),
               [saved[m] for m in METRICS])

    ynie = RESULTS / "ynie_continuation"
    saved = json.loads((ynie / "V1_scores.json").read_text())
    yield ("ynie_continuation", "V1", pd.read_csv(ynie / "V1_predictions.csv"), [saved[m] for m in METRICS])

    deberta = RESULTS / "deberta_two_view"
    log = pd.read_csv(deberta / "logs" / "experiments_log.csv").set_index("run")
    for seed, name in [(42, "42seed_dev_predictions"), (43, "43seed_dev_prediction"),
                       (44, "44seed_dev_predictions")]:
        yield ("deberta_two_view", f"main seed {seed}", pd.read_csv(deberta / "predictions" / f"{name}.csv"),
               log.loc[f"v3_equiv_consist_equiv_seed{seed}", METRICS].tolist())

    table = pd.read_csv(RESULTS / "baselines" / "dev_baseline_table.csv")
    for _, row in table.iterrows():
        key = row["system"].split()[0]
        yield ("baselines", key,
               pd.read_csv(RESULTS / "baselines" / "submissions" / f"dev_track1_{key}_predictions.csv"),
               [row["wF1"], row["SoftCons"], row["HardCons"]])

    with zipfile.ZipFile(RESULTS / "distillation" / "variant6_outputs.zip") as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith("/dev_predictions.csv"):
                continue
            run = member.split("/")[-2]
            saved = json.loads(archive.read(member.replace("dev_predictions.csv", "scores/scores.json")))
            yield ("distillation", run, pd.read_csv(io.BytesIO(archive.read(member))),
                   [saved[m] for m in METRICS])


def main():
    fetch_task()
    failed, total = 0, 0
    print(f"{'group':18} {'run':28} weighted_f1  soft_cons  hard_cons")
    with tempfile.TemporaryDirectory() as work:
        for group, name, predictions, recorded in cases():
            got = score(predictions, work)
            ok = all(abs(a - b) <= TOL for a, b in zip(got, recorded))
            failed += not ok
            total += 1
            print(f"{group:18} {name:28} {got[0]:.4f}       {got[1]:.4f}     {got[2]:.4f}  "
                  f"{'ok' if ok else 'MISMATCH ' + str(recorded)}")
    print(f"\n{total - failed}/{total} runs match the recorded scores.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
