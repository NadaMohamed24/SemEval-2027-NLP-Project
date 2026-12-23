"""Fetch the official scorer (pinned commit) and build the working/handoff folder.

The folder is used by reproduce_main locally and, uploaded as a Kaggle dataset,
by the baseline and distillation notebooks.
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .paths import DATA, HANDOFF, RESULTS, TASK, TASK_COMMIT, TASK_URL


def git(*args):
    subprocess.run(["git", *args], check=True)


def fetch_task():
    if not TASK.exists():
        TASK.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--quiet", TASK_URL, str(TASK))
        git("-C", str(TASK), "checkout", "--quiet", TASK_COMMIT)
    return TASK


def build_handoff():
    fetch_task()
    data = HANDOFF / "data"
    data.mkdir(parents=True, exist_ok=True)
    sources = {
        "val_split_pair_ids.csv": DATA / "splits" / "val_split_pair_ids.csv",
        "dev_track1_participant_labeled.csv": DATA / "raw" / "dico_nli_dev_track1_participant_labeled.csv",
        "dev_track1_reference.csv": TASK / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv",
    }
    for name, source in sources.items():
        shutil.copyfile(source, data / name)
    # The runs used the cleaned file without the helper `labels` column.
    train = pd.read_csv(DATA / "processed" / "train_clean_track1.csv").drop(columns="labels")
    train.to_csv(data / "train_clean_track1.csv", index=False, lineterminator="\n")
    shutil.copytree(TASK / "evaluation_functions", HANDOFF / "evaluation_functions",
                    dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(Path(__file__).parent / "deberta_two_view" / "dico_lib.py", HANDOFF / "dico_lib.py")
    check_inputs(data)
    print("Ready:", HANDOFF)


def check_inputs(data):
    """Compare with the input hashes logged by the Kaggle distillation run."""
    logged = json.loads((RESULTS / "distillation" / "report" / "environment.json").read_text())["data"]
    for name, info in logged.items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest()[:16] != info["sha256_16"]:
            raise SystemExit(f"{name} differs from the file used in the recorded runs")
    print(f"{len(logged)} input files match the recorded hashes")


if __name__ == "__main__":
    build_handoff()
