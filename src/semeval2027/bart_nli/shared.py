# Notebook cell 3
import gc
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed)
from transformers.modeling_outputs import SequenceClassifierOutput

# ---- Task constants ----
MODEL_ID = CONFIG["shared"]["MODEL_ID"]
REPO = TASK_PATH
REPO_URL = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git"
TRAIN_CSV = TRAIN_PATH

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))
NEG_ID = LABEL2ID["NEGATIVE_OTHER"]
REVERSE = {0: 0, 1: 2, 2: 1, 3: 3}  # label of the pair after swapping text1 and text2

# ---- Settings shared by every trial ----
SEED = CONFIG["shared"]["SEED"]
BATCH_SIZE = CONFIG["shared"]["BATCH_SIZE"]
WEIGHT_DECAY = CONFIG["shared"]["WEIGHT_DECAY"]
MAX_GRAD_NORM = CONFIG["shared"]["MAX_GRAD_NORM"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16

# ---- Run folders (to resume after a restart, set OUT_DIR to the existing folder) ----
OUT_DIR = RUN_PATH
E1_DIR = OUT_DIR / "e1_full_finetune"
E2_DIR = OUT_DIR / "e2_negative_specialist"
E3_DIR = OUT_DIR / "e3_directional"

print("Device:", torch.cuda.get_device_name(0) if USE_AMP else "CPU")
print("Training precision (autocast):", AMP_DTYPE if USE_AMP else torch.float32)
print("Output folder:", OUT_DIR.resolve())
if not USE_AMP:
    print("CPU training can take hours. Switch to a GPU runtime.")

# Notebook cell 5
if not REPO.exists():
    subprocess.run(["git", "clone", "--quiet", REPO_URL, str(REPO)], check=True)

train = pd.read_csv(TRAIN_CSV)
dev_dir = REPO / "final_data" / "dev"
dev = pd.read_csv(dev_dir / "dico_nli_dev_track1_participant_labeled.csv")
DEV_REFERENCE = (dev_dir / "dico_nli_dev_track1_reference.csv").resolve()

for name, frame, required in [
    ("train", train, {"pair_id", "text1", "text2", "label"}),
    ("dev", dev, {"instance_id", "pair_id", "text1", "text2", "label"})
]:
    if frame.empty:
        raise ValueError(f"{name} is empty.")
    if required - set(frame.columns):
        raise ValueError(f"{name} is missing columns: {sorted(required - set(frame.columns))}")
    frame["labels"] = frame["label"].map(LABEL2ID).astype(int)

print(f"Training rows: {len(train):,} | Dev rows: {len(dev):,}")
print("Train class counts:", train["label"].value_counts().reindex(LABELS).to_dict())
print("Dev class counts  :", dev["label"].value_counts().reindex(LABELS).to_dict())


# Dev structure: complete original/flipped pairs versus unpaired rows.
dev_pair_size = dev.groupby("pair_id")["pair_id"].transform("size")

print(
    "\nDev rows in complete pairs:", int((dev_pair_size == 2).sum()),
    "| classes:", sorted(dev.loc[dev_pair_size == 2, "label"].unique())
)

print(
    "Dev unpaired rows         :", int((dev_pair_size != 2).sum()),
    "| classes:", sorted(dev.loc[dev_pair_size != 2, "label"].unique())
)

# Notebook cell 7
from huggingface_hub import model_info
revision_path = OUT_DIR / "backbone_revision.txt"
if not revision_path.exists():
    revision_path.write_text(model_info(MODEL_ID).sha)
MODEL_REVISION = revision_path.read_text().strip()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if USE_AMP else None)


def encode_pairs(text1, text2, labels):
    """Tokenise phrase pairs; labels may be four-class, binary or directional."""
    encoded = tokenizer([str(t) for t in text1], [str(t) for t in text2],
                        truncation=True, padding=False, verbose=False)
    return [{"input_ids": ids, "attention_mask": mask, "labels": int(label)}
            for ids, mask, label in zip(encoded["input_ids"], encoded["attention_mask"], labels)]


dev_rows = encode_pairs(dev["text1"], dev["text2"], dev["labels"])
dev_loader = DataLoader(dev_rows, batch_size=16, shuffle=False, collate_fn=collator, pin_memory=USE_AMP)

longest = max(len(row["input_ids"]) for row in dev_rows + encode_pairs(train["text1"], train["text2"], train["labels"]))
print(f"Longest pair (train + dev): {longest} tokens. Batches are padded dynamically.")

# Notebook cell 9
def flip_pairs(input_ids, attention_mask, sep_id=2, bos_id=0, pad_id=1):
    flipped = []
    for ids, mask in zip(input_ids, attention_mask):
        seq = ids[: int(mask.sum())].tolist()
        first_sep = seq.index(sep_id)
        a, b = seq[1:first_sep], seq[first_sep + 2:-1]
        flipped.append([bos_id] + b + [sep_id, sep_id] + a + [sep_id])
    width = max(len(s) for s in flipped)
    new_ids = torch.full((len(flipped), width), pad_id, dtype=input_ids.dtype)
    new_mask = torch.zeros((len(flipped), width), dtype=attention_mask.dtype)
    for i, s in enumerate(flipped):
        new_ids[i, : len(s)] = torch.tensor(s)
        new_mask[i, : len(s)] = 1
    return new_ids.to(input_ids.device), new_mask.to(attention_mask.device)


sample = dev.head(8)
original = tokenizer(sample["text1"].tolist(), sample["text2"].tolist(), padding=True, return_tensors="pt")
swapped = tokenizer(sample["text2"].tolist(), sample["text1"].tolist(), padding=True, return_tensors="pt")
check_ids, _ = flip_pairs(original["input_ids"], original["attention_mask"])
for i in range(len(sample)):
    n = int(swapped["attention_mask"][i].sum())
    assert check_ids[i, :n].tolist() == swapped["input_ids"][i, :n].tolist(), f"flip mismatch at row {i}"
print("Flip check passed.")

# Notebook cell 11
@torch.inference_mode()
def dev_logits(model):
    model.eval()
    logits, loss_sum = [], 0.0
    for batch in dev_loader:
        batch = {name: value.to(DEVICE, non_blocking=USE_AMP) for name, value in batch.items()}
        result = model(**batch)
        loss_sum += result.loss.item() * batch["labels"].numel()
        logits.append(result.logits.float().cpu())
    return torch.cat(logits).numpy(), loss_sum / len(dev)


def summarise_report(report):
    classification = report["classification"]
    negative = classification["per_label"]["NEGATIVE_OTHER"]
    return {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "macro_f1": classification["macro_f1"],
        "negative_f1": negative["f1"],
        "negative_precision": negative["precision"],
        "negative_recall": negative["recall"],
    }


def official_score(pred_ids, output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_file = output_dir / "predictions.csv"
    pd.DataFrame({
        "instance_id": dev["instance_id"].tolist(),
        "label": [ID2LABEL[int(p)] for p in pred_ids],
    }).to_csv(prediction_file, index=False)
    subprocess.run([
        sys.executable, "-m", "evaluation_functions",
        "--gold", str(DEV_REFERENCE),
        "--predictions", str(prediction_file),
        "--output-dir", str(output_dir),
    ], cwd=REPO.resolve(), check=True, stdout=subprocess.DEVNULL)
    report = json.loads((output_dir / "scores.json").read_text(encoding="utf-8"))
    return summarise_report(report), report


def evaluate(model, output_dir):
    logits, loss = dev_logits(model)
    metrics, report = official_score(logits.argmax(-1), output_dir)
    return {"dev_loss": loss, **metrics}, report


def show_report(report):
    per_label = pd.DataFrame.from_dict(report["classification"]["per_label"], orient="index")
    display(per_label.loc[LABELS, ["precision", "recall", "f1", "support"]].round(4))
    confusion = pd.DataFrame.from_dict(report["classification"]["confusion_matrix"], orient="index").loc[LABELS, LABELS]
    confusion.index.name, confusion.columns.name = "Gold label", "Predicted label"
    display(confusion)

# Notebook cell 13
def pair_consistency(df):
    size = df.groupby("pair_id")["pair_id"].transform("size")
    rows = []
    for _, group in df[size == 2].groupby("pair_id"):
        a, b = group.iloc[0], group.iloc[1]
        rows.append((REVERSE[int(a["gold_id"])] == int(b["gold_id"]),
                     REVERSE[int(a["pred_id"])] == int(b["pred_id"]),
                     int(a["correct"]) + int(b["correct"]),
                     int(a["pred_id"]) == int(b["pred_id"])))
    r = pd.DataFrame(rows, columns=["gold_sym", "pred_sym", "n_correct", "same_class"])
    return {
        "complete_pairs": len(r),
        "examples_in_complete_pairs": 2 * len(r),
        "unpaired_examples": int((size != 2).sum()),
        "gold_label_symmetry": int(r["gold_sym"].sum()),
        "prediction_symmetry": int(r["pred_sym"].sum()),
        "both_orientations_correct": int((r["n_correct"] == 2).sum()),
        "both_orientations_wrong": int((r["n_correct"] == 0).sum()),
        "only_one_orientation_correct": int((r["n_correct"] == 1).sum()),
        "same_class_predicted_in_both_orientations": int(r["same_class"].sum()),
    }


def inspect_trial(name, model, output_dir, top_k=25, confidence_note=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logits, _ = dev_logits(model)
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred = probs.argmax(1)
    gold = dev["labels"].to_numpy()

    df = dev[["instance_id", "pair_id", "text1", "text2"]].copy().reset_index(drop=True)
    df["gold_id"], df["pred_id"] = gold, pred
    df["gold_label"] = [ID2LABEL[i] for i in gold]
    df["predicted_label"] = [ID2LABEL[i] for i in pred]
    df["correct"] = gold == pred
    df["confidence"] = probs.max(1)
    for i, label in ID2LABEL.items():
        df[f"prob_{label}"] = probs[:, i]
    df["error_type"] = np.where(df["correct"], "CORRECT", df["gold_label"] + " -> " + df["predicted_label"])
    mistakes = df[~df["correct"]].sort_values("confidence", ascending=False)
    df.to_csv(output_dir / "all_dev_predictions.csv", index=False)
    mistakes.to_csv(output_dir / "misclassified_examples.csv", index=False)

    print(f"{name}: {len(df)} dev examples | correct {int(df['correct'].sum())} | "
          f"incorrect {len(mistakes)} | accuracy {df['correct'].mean():.2%}")

    print("\nError rate by gold class")
    by_class = df.groupby("gold_label").agg(support=("correct", "size"),
                                            errors=("correct", lambda s: int((~s).sum())))
    by_class["error_rate"] = by_class["errors"] / by_class["support"]
    display(by_class.loc[LABELS].round(4))

    print("\nError distribution (gold -> predicted)")
    display(mistakes["error_type"].value_counts().to_frame("count"))

    print("\nAccuracy by pair structure")
    size = df.groupby("pair_id")["pair_id"].transform("size").to_numpy()
    group = np.where(size == 2, "complete original/flipped pairs", "unpaired rows")
    by_group = df.assign(group=group).groupby("group").agg(examples=("correct", "size"), correct=("correct", "sum"))
    by_group["accuracy"] = by_group["correct"] / by_group["examples"]
    by_group["gold classes"] = [", ".join(sorted(df.loc[group == g, "gold_label"].unique())) for g in by_group.index]
    display(by_group)
    print("The two groups contain different gold classes, so this compares class groups, "
          "not the effect of having a reversed counterpart.")

    print("\nConfidence (maximum softmax probability)")
    if confidence_note:
        print(confidence_note)
    display(df.groupby("correct")["confidence"].agg(["count", "mean", "median"])
              .rename(index={True: "correct", False: "incorrect"}).round(4))
    print(f"Mistakes with confidence >= 0.90: {int((mistakes['confidence'] >= 0.9).sum())} of {len(mistakes)}")

    print("\nOriginal/flipped pair consistency (complete pairs only; says nothing about NEGATIVE_OTHER)")
    display(pd.Series(pair_consistency(df), name="value").to_frame())

    print(f"\nMost confident mistakes (top {top_k})")
    display(mistakes[["instance_id", "text1", "text2", "gold_label", "predicted_label", "confidence"]]
            .head(top_k).round(4))
    print("Saved:", output_dir / "all_dev_predictions.csv", "and", output_dir / "misclassified_examples.csv")
    return df


def load_trial_predictions(trial_dir):
    df = pd.read_csv(Path(trial_dir) / "error_analysis" / "all_dev_predictions.csv")
    if df["instance_id"].tolist() != dev["instance_id"].tolist():
        raise ValueError(f"Prediction file in {trial_dir} is not aligned with the dev set.")
    return df


def compare_with_baseline(df, base, name, base_name, show=12):
    cols = ["instance_id", "text1", "text2", "gold_label"]
    merged = df[cols + ["predicted_label", "correct"]].merge(
        base[["instance_id", "predicted_label", "correct"]], on="instance_id", suffixes=("", "_base"))
    assert len(merged) == len(df) == len(base)
    fixed = merged[~merged["correct_base"] & merged["correct"]]
    introduced = merged[merged["correct_base"] & ~merged["correct"]]
    summary = pd.Series({
        f"both correct": int((merged["correct_base"] & merged["correct"]).sum()),
        f"both wrong": int((~merged["correct_base"] & ~merged["correct"]).sum()),
        f"{name} fixes a {base_name} mistake": len(fixed),
        f"{name} introduces a new mistake": len(introduced),
    }, name="rows")
    display(summary.to_frame())

    by_class = pd.DataFrame({
        "support": merged.groupby("gold_label").size(),
        f"{base_name} errors": merged.groupby("gold_label")["correct_base"].apply(lambda s: int((~s).sum())),
        f"{name} errors": merged.groupby("gold_label")["correct"].apply(lambda s: int((~s).sum())),
        "fixed": fixed.groupby("gold_label").size(),
        "introduced": introduced.groupby("gold_label").size(),
    }).fillna(0).astype(int).loc[LABELS]
    by_class["error change"] = by_class[f"{name} errors"] - by_class[f"{base_name} errors"]
    display(by_class)

    rename = {"predicted_label": f"{name} prediction", "predicted_label_base": f"{base_name} prediction"}
    print(f"\n{base_name} mistakes fixed by {name} (first {show})")
    display(fixed[cols + ["predicted_label_base", "predicted_label"]].rename(columns=rename).head(show))
    print(f"\nNew mistakes introduced by {name} (first {show})")
    display(introduced[cols + ["predicted_label_base", "predicted_label"]].rename(columns=rename).head(show))


def bootstrap_compare(preds, baseline, n_boot=2000, seed=SEED):
    """preds: {model name: array of predicted class ids aligned with dev}."""
    gold = dev["labels"].to_numpy()
    groups = dev["pair_id"].to_numpy()
    members = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = np.array(list(members))
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in preds}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(keys, size=len(keys), replace=True)])
        for name, pred in preds.items():
            draws[name].append(f1_score(gold[idx], pred[idx], average="macro"))
    draws = {name: np.array(values) for name, values in draws.items()}
    rows = []
    for name, pred in preds.items():
        row = {"model": name, "macro_f1": f1_score(gold, pred, average="macro"),
               "ci_low": np.percentile(draws[name], 2.5), "ci_high": np.percentile(draws[name], 97.5)}
        if name != baseline:
            diff = draws[name] - draws[baseline]
            row.update({f"gain vs {baseline}": row["macro_f1"] - f1_score(gold, preds[baseline], average="macro"),
                        "gain ci_low": np.percentile(diff, 2.5), "gain ci_high": np.percentile(diff, 97.5),
                        f"share of resamples ahead of {baseline}": float((diff > 0).mean())})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
