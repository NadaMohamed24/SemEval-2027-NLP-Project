# Notebook cell 48
E3_BEST_DIR = E3_DIR / "best"
E3_EPOCHS = CONFIG["e3"]["E3_EPOCHS"]
E3_PATIENCE = CONFIG["e3"]["E3_PATIENCE"]
E3_LR = CONFIG["e3"]["E3_LR"]
E3_WARMUP_RATIO = CONFIG["e3"]["E3_WARMUP_RATIO"]
LABEL_SMOOTHING = CONFIG["e3"]["LABEL_SMOOTHING"]
SELECT_BY = CONFIG["e3"]["SELECT_BY"]
assert SELECT_BY in {"dev_loss", "macro_f1"}

rows = []
for t1, t2, lab in zip(train["text1"].astype(str), train["text2"].astype(str), train["labels"]):
    rows.append((t1, t2, int(lab in (0, 1))))   # does text1 entail text2? (EQUIVALENCE, FORWARD)
    rows.append((t2, t1, int(lab in (0, 2))))   # does text2 entail text1? (EQUIVALENCE, BACKWARD)
e3_df = pd.DataFrame(rows, columns=["premise", "hypothesis", "y"])
conflict = e3_df.groupby(["premise", "hypothesis"])["y"].transform("nunique") > 1
print(f"Ordered pairs with contradictory labels removed: {int(conflict.sum())}")
e3_df = e3_df[~conflict].drop_duplicates().reset_index(drop=True)
print(f"Directional examples: {len(e3_df)} | entails=1: {int(e3_df['y'].sum())} | entails=0: {int((e3_df['y'] == 0).sum())}")

e3_train_rows = encode_pairs(e3_df["premise"], e3_df["hypothesis"], e3_df["y"])
e3_loader = DataLoader(e3_train_rows, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator,
                       generator=torch.Generator().manual_seed(SEED), pin_memory=USE_AMP)

# Notebook cell 50
set_seed(SEED)
pretrained_id2label = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION).id2label
ENT_IDX = next((i for i, label in pretrained_id2label.items() if str(label).lower().startswith("entail")), 0)
print("Pretrained label map:", pretrained_id2label, "| entailment index used:", ENT_IDX)


def entail_logit(logits, ent_idx=ENT_IDX):
    others = torch.cat([logits[:, :ent_idx], logits[:, ent_idx + 1:]], dim=1)
    return logits[:, ent_idx] - torch.logsumexp(others, dim=1)


class DirectionalNLI(torch.nn.Module):
    """One yes/no entailment model, run on (A, B) and (B, A), read out as the four labels."""

    def __init__(self, nli, ent_idx):
        super().__init__()
        self.nli, self.ent_idx = nli, ent_idx

    def forward(self, input_ids, attention_mask=None, labels=None):
        flipped_ids, flipped_mask = flip_pairs(input_ids, attention_mask)
        s_fwd = entail_logit(self.nli(input_ids=input_ids, attention_mask=attention_mask).logits.float(), self.ent_idx)
        s_bwd = entail_logit(self.nli(input_ids=flipped_ids, attention_mask=flipped_mask).logits.float(), self.ent_idx)
        yes_f, no_f = F.logsigmoid(s_fwd), F.logsigmoid(-s_fwd)
        yes_b, no_b = F.logsigmoid(s_bwd), F.logsigmoid(-s_bwd)
        logits = torch.stack([yes_f + yes_b, yes_f + no_b, no_f + yes_b, no_f + no_b], dim=1)  # LABELS order
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


e3_nli = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device=DEVICE, dtype=torch.float32)
e3_nli.requires_grad_(True)
e3_model = DirectionalNLI(e3_nli, ENT_IDX).to(DEVICE)

groups = {}
for _, parameter in e3_nli.named_parameters():
    groups.setdefault(WEIGHT_DECAY if parameter.ndim > 1 else 0.0, []).append(parameter)
e3_optimizer = torch.optim.AdamW([{"params": ps, "lr": E3_LR, "weight_decay": wd} for wd, ps in groups.items()])
del groups

E3_MAX_STEPS = E3_EPOCHS * len(e3_loader)
e3_scheduler = get_linear_schedule_with_warmup(
    e3_optimizer, num_warmup_steps=round(E3_WARMUP_RATIO * E3_MAX_STEPS), num_training_steps=E3_MAX_STEPS)
e3_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and AMP_DTYPE == torch.float16)
E3_EVAL_STEPS = {ceil(h * len(e3_loader) / 2) for h in range(1, 2 * E3_EPOCHS + 1)}
print(f"LR {E3_LR} | label smoothing {LABEL_SMOOTHING} | updates {E3_MAX_STEPS} | evaluation at {sorted(E3_EVAL_STEPS)}")

# Notebook cell 52
def rank_of(metrics):
    if SELECT_BY == "dev_loss":
        return (-metrics["dev_loss"], metrics["macro_f1"])
    return (metrics["macro_f1"], metrics["negative_f1"])


def train_e3(nli, wrapper, optimizer, scheduler, scaler):
    history, best_rank, stale, step, loss_sum, seen = [], (-float("inf"), -float("inf")), 0, 0, 0.0, 0
    nli.train()
    done = False
    with tqdm(total=E3_MAX_STEPS, unit="update", desc="E3") as bar:
        while not done:
            for batch in e3_loader:
                batch = {k: v.to(DEVICE, non_blocking=USE_AMP) for k, v in batch.items()}
                y = batch.pop("labels").float()
                y_smooth = y * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = nli(**batch).logits
                loss = F.binary_cross_entropy_with_logits(entail_logit(logits.float()), y_smooth)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(nli.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += loss.detach().item() * y.numel()
                seen += y.numel()
                step += 1
                bar.update()

                if step in E3_EVAL_STEPS:
                    metrics, _ = evaluate(wrapper, E3_DIR / "validation" / f"step_{step:04d}")
                    improved = rank_of(metrics) > best_rank
                    history.append({"step": step, "train_loss": loss_sum / seen, **metrics, "saved_as_best": improved})
                    pd.DataFrame(history).to_csv(E3_DIR / "training_history.csv", index=False)
                    if improved:
                        nli.save_pretrained(E3_BEST_DIR)
                        tokenizer.save_pretrained(E3_BEST_DIR)
                        best_rank, stale = rank_of(metrics), 0
                    else:
                        stale += 1
                    tqdm.write(f"Update {step} | train loss {loss_sum / seen:.4f} (per-direction BCE) | "
                               f"dev loss {metrics['dev_loss']:.4f} | macro F1 {metrics['macro_f1']:.4f} | "
                               f"negative F1 {metrics['negative_f1']:.4f}{'  <- saved' if improved else ''}")
                    loss_sum, seen = 0.0, 0
                    nli.train()
                    if stale >= E3_PATIENCE:
                        tqdm.write("Early stopping")
                        done = True
                        break
                if step >= E3_MAX_STEPS:
                    done = True
                    break
    return pd.DataFrame(history)


e3_history = train_e3(e3_nli, e3_model, e3_optimizer, e3_scheduler, e3_scaler)
display(e3_history[["step", "train_loss", "dev_loss", "macro_f1", "negative_f1", "soft_cons", "hard_cons", "saved_as_best"]].round(4))

# Notebook cell 54
e3_nli = e3_model = e3_optimizer = e3_scheduler = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()

e3_best = DirectionalNLI(
    AutoModelForSequenceClassification.from_pretrained(E3_BEST_DIR).to(device=DEVICE, dtype=torch.float32), ENT_IDX).eval()
e3_metrics, e3_report = evaluate(e3_best, E3_DIR / "final_evaluation")
(E3_DIR / "final_metrics.json").write_text(json.dumps(e3_metrics, indent=2), encoding="utf-8")
e3_selected_step = int(e3_history.loc[e3_history["saved_as_best"], "step"].iloc[-1])
print(f"Selected checkpoint: update {e3_selected_step} (rule: {SELECT_BY})")

e1_metrics = json.loads((E1_DIR / "final_metrics.json").read_text())
e2_metrics = json.loads((E2_DIR / "final_metrics.json").read_text())
comparison = pd.DataFrame({"E1": e1_metrics, "E2 symmetric gate": e2_metrics, "E3": e3_metrics}).drop(index="dev_loss")
comparison["E3 vs E1"] = comparison["E3"] - comparison["E1"]
display(comparison.round(4))
show_report(e3_report)

# Notebook cell 56
e3_df = inspect_trial("E3", e3_best, E3_DIR / "error_analysis")
e1_df = load_trial_predictions(E1_DIR)

print("\n=== E3 compared with E1 ===")
compare_with_baseline(e3_df, e1_df, "E3", "E1")

print("\n=== Paired bootstrap over dev pair_id groups (macro F1, 2000 resamples) ===")
display(bootstrap_compare({"E1": e1_df["pred_id"].to_numpy(), "E3": e3_df["pred_id"].to_numpy()}, baseline="E1").round(4))

e3_best = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()
