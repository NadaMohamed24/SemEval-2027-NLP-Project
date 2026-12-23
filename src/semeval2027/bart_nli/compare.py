# Notebook cell 60
TRIAL_DIRS = {"E1": E1_DIR, "E2": E2_DIR, "E3": E3_DIR}
MODEL_NAMES = {"E1": "E1 full fine-tune", "E2": "E2 specialist + E1 (symmetric gate)", "E3": "E3 directional entailment"}
frames = {k: load_trial_predictions(d) for k, d in TRIAL_DIRS.items()}
reports = {k: json.loads((d / "final_evaluation" / "scores.json").read_text(encoding="utf-8")) for k, d in TRIAL_DIRS.items()}

summary = pd.DataFrame({
    k: {**summarise_report(reports[k]),
        "accuracy": frames[k]["correct"].mean(),
        "errors": int((~frames[k]["correct"]).sum()),
        **{f"F1 {label}": reports[k]["classification"]["per_label"][label]["f1"] for label in LABELS}}
    for k in TRIAL_DIRS}).T
summary.to_csv(OUT_DIR / "final_comparison_metrics.csv")
display(summary.round(4))

delta = summary.drop(columns="errors").sub(summary.drop(columns="errors").loc["E1"], axis=1).drop(index="E1")
print("\nDifference from E1")
display(delta.round(4))

cols = ["F1 EQUIVALENCE", "F1 FORWARD_ENTAILMENT", "F1 BACKWARD_ENTAILMENT", "F1 NEGATIVE_OTHER", "macro_f1"]
x, width = np.arange(len(cols)), 0.27
fig, ax = plt.subplots(figsize=(10, 4.5))
for i, k in enumerate(TRIAL_DIRS):
    ax.bar(x + (i - 1) * width, summary.loc[k, cols].astype(float), width, label=MODEL_NAMES[k])
ax.set_xticks(x)
ax.set_xticklabels(["EQUIV", "FORWARD", "BACKWARD", "NEGATIVE", "macro F1"])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("F1")
ax.set_title("Per-class and macro F1 on the official dev set")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "class_f1.png", dpi=160)
plt.close()

# Notebook cell 62
short = ["EQUIV", "FWD", "BWD", "NEG"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, k in zip(axes, TRIAL_DIRS):
    cm = confusion_matrix(frames[k]["gold_id"], frames[k]["pred_id"], labels=range(4))
    ConfusionMatrixDisplay(cm, display_labels=short).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(MODEL_NAMES[k], fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion.png", dpi=160)
plt.close()

# Mistakes grouped into families that mean different things for the task.
def error_family(gold, pred):
    if gold == pred:
        return "correct"
    if gold != NEG_ID and pred == NEG_ID:
        return "positive rejected as NEGATIVE_OTHER"
    if gold == NEG_ID:
        return "NEGATIVE_OTHER accepted as a positive relation"
    if {gold, pred} == {1, 2}:
        return "direction reversed (FORWARD <-> BACKWARD)"
    return "EQUIVALENCE <-> one-way entailment"


families = pd.DataFrame({k: pd.Series([error_family(g, p) for g, p in zip(f["gold_id"], f["pred_id"])]).value_counts()
                         for k, f in frames.items()}).fillna(0).astype(int).drop(index="correct")
print("Mistake families (counts)")
display(families)

print("Errors by gold class")
display(pd.DataFrame({k: f.groupby("gold_label")["correct"].apply(lambda s: int((~s).sum())) for k, f in frames.items()}).loc[LABELS])

error_types = pd.DataFrame({k: f.loc[~f["correct"], "error_type"].value_counts() for k, f in frames.items()}).fillna(0).astype(int)
print("Mistakes by gold -> predicted")
display(error_types.sort_values("E1", ascending=False))

# Notebook cell 64
correct = pd.DataFrame({k: f["correct"].to_numpy() for k, f in frames.items()})
pattern = correct.apply(lambda r: "correct: " + "+".join(c for c in correct.columns if r[c]) if r.any() else "all three wrong", axis=1)
pattern_counts = pattern.value_counts().to_frame("rows")
pattern_counts["share"] = pattern_counts["rows"] / len(correct)
display(pattern_counts.round(4))
print(f"At least one model correct: {correct.any(axis=1).mean():.2%} | all three correct: {correct.all(axis=1).mean():.2%}")

gold_labels = frames["E1"]["gold_label"]
by_class_agreement = pd.DataFrame({
    "support": gold_labels.value_counts(),
    "all three wrong": gold_labels[~correct.any(axis=1)].value_counts(),
    "all three correct": gold_labels[correct.all(axis=1)].value_counts(),
}).fillna(0).astype(int).loc[LABELS]
display(by_class_agreement)

# Notebook cell 66
consistency = pd.DataFrame({k: pair_consistency(f) for k, f in frames.items()})
consistency.loc["SoftCons (official)"] = [reports[k]["soft_cons"] for k in frames]
consistency.loc["HardCons (official)"] = [reports[k]["hard_cons"] for k in frames]
display(consistency.round(4))

# Notebook cell 68
all_rows = frames["E1"][["instance_id", "pair_id", "text1", "text2", "gold_label"]].copy()
for k, f in frames.items():
    all_rows[f"{k}_pred"] = f["predicted_label"]
    all_rows[f"{k}_correct"] = f["correct"]
all_rows.to_csv(OUT_DIR / "final_comparison_rows.csv", index=False)

show_cols = ["text1", "text2", "gold_label", "E1_pred", "E2_pred", "E3_pred"]
print(f"All three models wrong: {int((~correct.any(axis=1)).sum())} rows (first 25)")
display(all_rows.loc[~correct.any(axis=1), show_cols].head(25))

for k in TRIAL_DIRS:
    others = [c for c in TRIAL_DIRS if c != k]
    only = correct[k] & ~correct[others].any(axis=1)
    print(f"\nOnly {k} is correct: {int(only.sum())} rows (first 10)")
    display(all_rows.loc[only, show_cols].head(10))
