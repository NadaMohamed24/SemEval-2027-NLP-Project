# Notebook cell 28
E1_CHECKPOINT = E1_DIR / "best"          # input: best checkpoint of Trial 1
E2_SPEC_DIR = E2_DIR / "specialist"
E2_SPEC_BEST_DIR = E2_SPEC_DIR / "best"
E2_COMBINED_DIR = E2_DIR / "combined"

SPEC_EPOCHS = CONFIG["e2"]["SPEC_EPOCHS"]
SPEC_BACKBONE_LR = CONFIG["e2"]["SPEC_BACKBONE_LR"]
SPEC_HEAD_LR = CONFIG["e2"]["SPEC_HEAD_LR"]
SPEC_WARMUP_RATIO = CONFIG["e2"]["SPEC_WARMUP_RATIO"]
THRESHOLD = CONFIG["e2"]["THRESHOLD"]
SPEC_LABELS = ["POSITIVE", "NEGATIVE"]

spec_train_df = train[["pair_id", "text1", "text2", "labels"]].copy()
spec_train_df["binary_label"] = (spec_train_df["labels"] == NEG_ID).astype(int)

# Reversed negatives (the label is symmetric), skipping pairs already present in the CSV.
negatives = spec_train_df[spec_train_df["binary_label"] == 1]
existing = set(zip(train["text1"].astype(str), train["text2"].astype(str)))
reversed_negatives = negatives.assign(text1=negatives["text2"].values, text2=negatives["text1"].values)
is_new = [(a, b) not in existing for a, b in zip(reversed_negatives["text1"].astype(str),
                                                 reversed_negatives["text2"].astype(str))]
reversed_negatives = reversed_negatives[is_new]
spec_train_df = pd.concat([spec_train_df, reversed_negatives], ignore_index=True)

dev_binary = (dev["labels"] == NEG_ID).astype(int).to_numpy()  # dev, binary view

print(f"Original negatives       : {len(negatives)}")
print(f"Reversed negatives added : {len(reversed_negatives)} (skipped {len(negatives) - len(reversed_negatives)} already present)")
print("Specialist training rows :", len(spec_train_df))
print("Training class counts    :", dict(spec_train_df["binary_label"].value_counts().sort_index()))
print("Dev class counts         :", dict(Counter(dev_binary.tolist())))
assert (reversed_negatives["binary_label"] == 1).all()

spec_train_rows = encode_pairs(spec_train_df["text1"], spec_train_df["text2"], spec_train_df["binary_label"])
spec_dev_rows = encode_pairs(dev["text1"], dev["text2"], dev_binary)

spec_labels_arr = np.array([row["labels"] for row in spec_train_rows])
spec_counts = Counter(spec_labels_arr.tolist())
sample_weights = torch.DoubleTensor([1.0 / spec_counts[label] for label in spec_labels_arr])

spec_train_loader = DataLoader(
    spec_train_rows, batch_size=BATCH_SIZE, collate_fn=collator, pin_memory=USE_AMP,
    sampler=WeightedRandomSampler(sample_weights, num_samples=len(spec_train_rows), replacement=True,
                                  generator=torch.Generator().manual_seed(SEED)))
spec_dev_loader = DataLoader(spec_dev_rows, batch_size=BATCH_SIZE * 2, shuffle=False,
                             collate_fn=collator, pin_memory=USE_AMP)

first_labels = next(iter(spec_train_loader))["labels"]
print("Training batches:", len(spec_train_loader), "| Dev batches:", len(spec_dev_loader))
print(f"Example batch -> positive: {(first_labels == 0).sum().item()}, negative: {(first_labels == 1).sum().item()}")

# Notebook cell 30
set_seed(SEED)
spec_config = AutoConfig.from_pretrained(E1_CHECKPOINT)
spec_config.num_labels = 2
spec_config.id2label = dict(enumerate(SPEC_LABELS))
spec_config.label2id = {name: i for i, name in enumerate(SPEC_LABELS)}

specialist = AutoModelForSequenceClassification.from_pretrained(
    E1_CHECKPOINT, config=spec_config, ignore_mismatched_sizes=True,
).to(device=DEVICE, dtype=torch.float32)
specialist._init_weights(specialist.classification_head.dense)
specialist._init_weights(specialist.classification_head.out_proj)
specialist.requires_grad_(True)

groups = {}
for param_name, parameter in specialist.named_parameters():
    lr = SPEC_HEAD_LR if param_name.startswith("classification_head.") else SPEC_BACKBONE_LR
    decay = WEIGHT_DECAY if parameter.ndim > 1 else 0.0
    groups.setdefault((lr, decay), []).append(parameter)
spec_optimizer = torch.optim.AdamW(
    [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()])
del groups

spec_total_steps = SPEC_EPOCHS * len(spec_train_loader)
spec_scheduler = get_linear_schedule_with_warmup(
    spec_optimizer, num_warmup_steps=int(SPEC_WARMUP_RATIO * spec_total_steps),
    num_training_steps=spec_total_steps)
print("Specialist labels:", specialist.config.id2label)
print("Trainable parameters:", f"{sum(p.numel() for p in specialist.parameters() if p.requires_grad):,}")
print("Total updates:", spec_total_steps)

# Notebook cell 32
@torch.inference_mode()
def evaluate_specialist(model, loader):
    model.eval()
    loss_sum, probs, labels = 0.0, [], []
    for batch in loader:
        batch = {k: v.to(DEVICE, non_blocking=USE_AMP) for k, v in batch.items()}
        out = model(**batch)
        loss_sum += out.loss.item() * batch["labels"].numel()
        probs.append(torch.softmax(out.logits.float(), -1)[:, 1].cpu())
        labels.append(batch["labels"].cpu())
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    preds = (probs >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, labels=[1], zero_division=0)
    return {"loss": loss_sum / len(labels), "accuracy": float((preds == labels).mean()),
            "neg_precision": float(p[0]), "neg_recall": float(r[0]), "neg_f1": float(f1[0]),
            "probs": probs, "labels": labels, "preds": preds}


def train_specialist():
    history, best_rank = [], (-1.0, -float("inf"))
    for epoch in range(1, SPEC_EPOCHS + 1):
        specialist.train()
        loss_sum, n = 0.0, 0
        for batch in tqdm(spec_train_loader, desc=f"Specialist epoch {epoch}/{SPEC_EPOCHS}"):
            batch = {k: v.to(DEVICE, non_blocking=USE_AMP) for k, v in batch.items()}
            spec_optimizer.zero_grad(set_to_none=True)
            loss = specialist(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(specialist.parameters(), MAX_GRAD_NORM)
            spec_optimizer.step()
            spec_scheduler.step()
            loss_sum += loss.item() * batch["labels"].numel()
            n += batch["labels"].numel()

        m = evaluate_specialist(specialist, spec_dev_loader)
        saved = (m["neg_f1"], -m["loss"]) > best_rank
        history.append({"epoch": epoch, "train_loss": loss_sum / n,
                        **{k: m[k] for k in ("loss", "accuracy", "neg_precision", "neg_recall", "neg_f1")},
                        "saved_as_best": saved})
        if saved:
            best_rank = (m["neg_f1"], -m["loss"])
            specialist.save_pretrained(E2_SPEC_BEST_DIR)
            tokenizer.save_pretrained(E2_SPEC_BEST_DIR)
        print(f"Epoch {epoch}: train loss {history[-1]['train_loss']:.4f} | dev loss {m['loss']:.4f} | "
              f"neg P/R/F1 {m['neg_precision']:.3f}/{m['neg_recall']:.3f}/{m['neg_f1']:.3f}"
              f"{'  <- saved' if saved else ''}")
    return pd.DataFrame(history)


spec_history = train_specialist()
E2_SPEC_DIR.mkdir(parents=True, exist_ok=True)
spec_history.to_csv(E2_SPEC_DIR / "training_history.csv", index=False)
display(spec_history.round(4))

# Notebook cell 34
specialist = spec_optimizer = spec_scheduler = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()

specialist = AutoModelForSequenceClassification.from_pretrained(E2_SPEC_BEST_DIR).to(DEVICE, dtype=torch.float32)
spec_res = evaluate_specialist(specialist, spec_dev_loader)

print("Specialist (best checkpoint) on the official dev set, binary view")
print(classification_report(spec_res["labels"], spec_res["preds"], target_names=SPEC_LABELS, digits=4))
ConfusionMatrixDisplay(confusion_matrix(spec_res["labels"], spec_res["preds"], labels=[0, 1]),
                       display_labels=SPEC_LABELS).plot(cmap="Blues", values_format="d")
plt.title("Negative specialist, official dev (binary)")
plt.show()

e1_pred_neg = (pd.read_csv(E1_DIR / "final_evaluation" / "predictions.csv")["label"] == "NEGATIVE_OTHER").astype(int).to_numpy()
p, r, f1, _ = precision_recall_fscore_support(dev_binary, e1_pred_neg, labels=[1], zero_division=0)
display(pd.DataFrame({
    "NEGATIVE precision": [p[0], spec_res["neg_precision"]],
    "NEGATIVE recall": [r[0], spec_res["neg_recall"]],
    "NEGATIVE F1": [f1[0], spec_res["neg_f1"]],
    "binary accuracy": [(e1_pred_neg == dev_binary).mean(), spec_res["accuracy"]],
}, index=["E1 (collapsed to binary)", "Negative specialist"]).round(4))

spec_view = dev[["instance_id", "text1", "text2", "label"]].copy()
spec_view["p_negative"] = spec_res["probs"]
missed = spec_view[(dev_binary == 1) & (spec_res["preds"] == 0)].sort_values("p_negative")
false_alarms = spec_view[(dev_binary == 0) & (spec_res["preds"] == 1)].sort_values("p_negative", ascending=False)
print(f"\nNegatives the specialist misses: {len(missed)} (most confident misses first)")
display(missed.head(12).round(4))
print(f"Positives the specialist flags as negative: {len(false_alarms)} (most confident first)")
display(false_alarms.head(12).round(4))

# Notebook cell 36
class TwoStageNLI(torch.nn.Module):
    """E1 (three positive relations) gated by a binary negative specialist; outputs four-class logits."""

    def __init__(self, e1, specialist, threshold=0.5, symmetric=False):
        super().__init__()
        self.e1, self.specialist = e1, specialist
        self.threshold, self.symmetric = threshold, symmetric

    def negative_probability(self, input_ids, attention_mask):
        p = torch.softmax(self.specialist(input_ids=input_ids, attention_mask=attention_mask).logits.float(), -1)[:, 1]
        if self.symmetric:
            flipped_ids, flipped_mask = flip_pairs(input_ids, attention_mask)
            p_flipped = torch.softmax(
                self.specialist(input_ids=flipped_ids, attention_mask=flipped_mask).logits.float(), -1)[:, 1]
            p = (p + p_flipped) / 2
        return p.clamp(1e-6, 1 - 1e-6)

    def forward(self, input_ids, attention_mask=None, labels=None):
        positive = self.e1(input_ids=input_ids, attention_mask=attention_mask).logits[:, :3]
        p_neg = self.negative_probability(input_ids, attention_mask)
        neg_log_odds = torch.log(p_neg / (1 - p_neg))
        threshold_logit = math.log(self.threshold / (1.0 - self.threshold))
        negative = positive.max(dim=-1).values + (neg_log_odds - threshold_logit)
        logits = torch.cat([positive, negative.unsqueeze(-1)], dim=-1)
        loss = F.cross_entropy(logits.float(), labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)

    @torch.inference_mode()
    def predict(self, text1, text2, tokenizer):
        self.eval()
        enc = tokenizer(list(text1), list(text2), padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(next(self.parameters()).device) for k, v in enc.items()}
        return [ID2LABEL[i] for i in self(**enc).logits.argmax(-1).tolist()]

    def save_pretrained(self, directory):
        directory = Path(directory)
        self.e1.save_pretrained(directory / "e1_four_class")
        self.specialist.save_pretrained(directory / "negative_specialist")
        (directory / "two_stage_config.json").write_text(
            json.dumps({"threshold": self.threshold, "symmetric": self.symmetric}))

    @classmethod
    def from_pretrained(cls, directory, device=None):
        directory = Path(directory)
        e1 = AutoModelForSequenceClassification.from_pretrained(directory / "e1_four_class")
        spec = AutoModelForSequenceClassification.from_pretrained(directory / "negative_specialist")
        cfg = json.loads((directory / "two_stage_config.json").read_text())
        return cls(e1, spec, cfg["threshold"], cfg["symmetric"]).to(device=device or DEVICE, dtype=torch.float32).eval()


# E1 is reloaded from its best checkpoint, not taken from whatever model is left in memory.
e1_for_gate = AutoModelForSequenceClassification.from_pretrained(E1_CHECKPOINT).to(DEVICE, dtype=torch.float32).eval()
assert e1_for_gate.config.num_labels == 4 and specialist.config.num_labels == 2

gate_hard = TwoStageNLI(e1_for_gate, specialist, THRESHOLD, symmetric=False).to(DEVICE).eval()
gate_sym = TwoStageNLI(e1_for_gate, specialist, THRESHOLD, symmetric=True).to(DEVICE).eval()
print("Combined models built. Output labels:", LABELS)

# Notebook cell 38
e1_metrics = json.loads((E1_DIR / "final_metrics.json").read_text())
e2_hard_metrics, e2_hard_report = evaluate(gate_hard, E2_DIR / "ablation_hard_gate_evaluation")
e2_metrics, e2_report = evaluate(gate_sym, E2_DIR / "final_evaluation")      # final E2 = symmetric gate
(E2_DIR / "final_metrics.json").write_text(json.dumps(e2_metrics, indent=2), encoding="utf-8")

comparison = pd.DataFrame({"E1": e1_metrics, "E2 hard gate (ablation)": e2_hard_metrics,
                           "E2 symmetric gate (final)": e2_metrics}).drop(index="dev_loss")
comparison["final E2 vs E1"] = comparison["E2 symmetric gate (final)"] - comparison["E1"]
display(comparison.round(4))

print("\nFinal E2 (symmetric gate): per-class results and confusion matrix")
show_report(e2_report)
print("\nAblation, hard gate: per-class results and confusion matrix")
show_report(e2_hard_report)

# Notebook cell 40
@torch.inference_mode()
def collect_gate_outputs(model):
    positive, p_orig, p_flip = [], [], []
    for batch in dev_loader:
        ids, mask = batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)
        flipped_ids, flipped_mask = flip_pairs(ids, mask)
        positive.append(model.e1(input_ids=ids, attention_mask=mask).logits[:, :3].cpu())
        p_orig.append(torch.softmax(model.specialist(input_ids=ids, attention_mask=mask).logits.float(), -1)[:, 1].cpu())
        p_flip.append(torch.softmax(model.specialist(input_ids=flipped_ids, attention_mask=flipped_mask).logits.float(), -1)[:, 1].cpu())
    return torch.cat(positive).numpy(), torch.cat(p_orig).numpy(), torch.cat(p_flip).numpy()


pos_logits, p_orig, p_flip = collect_gate_outputs(gate_sym)
gold = dev["labels"].to_numpy()
pos_pred = pos_logits.argmax(1)
p_sym = (p_orig + p_flip) / 2

rows = []
for thr in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    row = {"threshold": thr}
    for label, p in [("hard", p_orig), ("symmetric", p_sym)]:
        pred = np.where(p >= thr, NEG_ID, pos_pred)
        row[f"{label} macro F1"] = f1_score(gold, pred, average="macro")
        row[f"{label} NEG F1"] = f1_score(gold, pred, labels=[NEG_ID], average="macro")
        row[f"{label} predicted NEG"] = int((pred == NEG_ID).sum())
    rows.append(row)
display(pd.DataFrame(rows).round(4))
print("Gold negatives in dev:", int((gold == NEG_ID).sum()))
print("Rows where the two orientations get different NEGATIVE decisions at 0.5:",
      int(((p_orig >= 0.5) != (p_flip >= 0.5)).sum()), "of", len(gold))

# Notebook cell 42
e2_df = inspect_trial("E2 (symmetric gate)", gate_sym, E2_DIR / "error_analysis",
                      confidence_note="Note: the gated logits are a construction, so these confidences are not calibrated probabilities.")
e1_df = load_trial_predictions(E1_DIR)

print("\n=== E2 compared with E1 ===")
compare_with_baseline(e2_df, e1_df, "E2", "E1")


# Notebook cell 44
gate_sym.save_pretrained(E2_COMBINED_DIR)
tokenizer.save_pretrained(E2_COMBINED_DIR)
reloaded = TwoStageNLI.from_pretrained(E2_COMBINED_DIR)

reference_logits, _ = dev_logits(gate_sym)
reloaded_logits, _ = dev_logits(reloaded)
same = bool((reference_logits.argmax(1) == reloaded_logits.argmax(1)).all())
print("Saved to:", E2_COMBINED_DIR.resolve())
print("Reloaded model reproduces the same dev predictions:", same)
assert same
print("Demo predictions:", reloaded.predict(["having a meal", "Two young children"], ["eat", "Two small children"], tokenizer))

reloaded = gate_hard = gate_sym = e1_for_gate = specialist = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()
