# Notebook cell 16
E1_BEST_DIR = E1_DIR / "best"
E1_EPOCHS = CONFIG["e1"]["E1_EPOCHS"]
E1_PATIENCE = CONFIG["e1"]["E1_PATIENCE"]
E1_BACKBONE_LR = CONFIG["e1"]["E1_BACKBONE_LR"]
E1_HEAD_LR = CONFIG["e1"]["E1_HEAD_LR"]
E1_WARMUP_RATIO = CONFIG["e1"]["E1_WARMUP_RATIO"]

e1_train_rows = encode_pairs(train["text1"], train["text2"], train["labels"])
e1_train_loader = DataLoader(e1_train_rows, batch_size=BATCH_SIZE, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED),
                             collate_fn=collator, pin_memory=USE_AMP)

E1_MAX_STEPS = E1_EPOCHS * len(e1_train_loader)
E1_EVAL_STEPS = {ceil(half * len(e1_train_loader) / 2) for half in range(1, 2 * E1_EPOCHS + 1)}
print(f"Update cap: {E1_MAX_STEPS} | Validation updates: {sorted(E1_EVAL_STEPS)}")

# Notebook cell 18
set_seed(SEED)
e1_config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
e1_config.num_labels = len(LABELS)
e1_config.label2id = LABEL2ID
e1_config.id2label = ID2LABEL

e1_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, config=e1_config, ignore_mismatched_sizes=True,
).to(device=DEVICE, dtype=torch.float32)
e1_model.requires_grad_(True)

groups = {}
for param_name, parameter in e1_model.named_parameters():
    lr = E1_HEAD_LR if param_name.startswith("classification_head.") else E1_BACKBONE_LR
    decay = WEIGHT_DECAY if parameter.ndim > 1 else 0.0
    groups.setdefault((lr, decay), []).append(parameter)

e1_optimizer = torch.optim.AdamW([
    {"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()
])
del groups
e1_scheduler = get_linear_schedule_with_warmup(
    e1_optimizer, num_warmup_steps=round(E1_WARMUP_RATIO * E1_MAX_STEPS), num_training_steps=E1_MAX_STEPS)
e1_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and AMP_DTYPE == torch.float16)
print(f"Trainable parameters: {sum(p.numel() for p in e1_model.parameters() if p.requires_grad):,}")

# Notebook cell 20
def train_e1(model, optimizer, scheduler, scaler):
    step, stale, loss_sum, seen = 0, 0, 0.0, 0
    best_rank = (-1.0, -1.0)
    history = []
    model.train()
    with tqdm(total=E1_MAX_STEPS, unit="update", desc="E1") as bar:
        while step < E1_MAX_STEPS:
            for batch in e1_train_loader:
                batch = {name: value.to(DEVICE, non_blocking=USE_AMP) for name, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    loss = model(**batch).loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale_before:  # fp16 overflow: the update was skipped
                    continue
                scheduler.step()

                count = batch["labels"].numel()
                seen += count
                loss_sum += loss.detach().item() * count
                step += 1
                bar.update()
                if step not in E1_EVAL_STEPS:
                    continue

                metrics, _ = evaluate(model, E1_DIR / "validation" / f"step_{step:04d}")
                rank = (metrics["macro_f1"], metrics["negative_f1"])
                improved = rank > best_rank
                row = {"step": step, "train_loss": loss_sum / seen, **metrics}
                history.append({**row, "saved_as_best": improved})
                pd.DataFrame(history).to_csv(E1_DIR / "training_history.csv", index=False)

                if improved:
                    model.save_pretrained(E1_BEST_DIR)
                    tokenizer.save_pretrained(E1_BEST_DIR)
                    (E1_BEST_DIR / "dev_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    best_rank, stale = rank, 0
                    tqdm.write(f"Saved E1 best at update {step}")
                else:
                    stale += 1
                tqdm.write(f"Update {step} | train loss {row['train_loss']:.4f} | dev loss {metrics['dev_loss']:.4f} | "
                           f"macro F1 {metrics['macro_f1']:.4f} | negative F1 {metrics['negative_f1']:.4f}")
                if stale >= E1_PATIENCE or step >= E1_MAX_STEPS:
                    if stale >= E1_PATIENCE:
                        tqdm.write(f"Early stopping at update {step}")
                    return pd.DataFrame(history)
                loss_sum, seen = 0.0, 0
                model.train()
    return pd.DataFrame(history)


e1_history = train_e1(e1_model, e1_optimizer, e1_scheduler, e1_scaler)
display(e1_history.round(4))

# Notebook cell 22
e1_best_info = json.loads((E1_BEST_DIR / "dev_metrics.json").read_text(encoding="utf-8"))
e1_model = e1_optimizer = e1_scheduler = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()

e1_best = AutoModelForSequenceClassification.from_pretrained(E1_BEST_DIR).to(device=DEVICE, dtype=torch.float32)
e1_metrics, e1_report = evaluate(e1_best, E1_DIR / "final_evaluation")
(E1_DIR / "final_metrics.json").write_text(json.dumps(e1_metrics, indent=2), encoding="utf-8")

print(f"Best E1 update: {e1_best_info['step']}")
print(f"Checkpoint: {E1_BEST_DIR.resolve()}")
display(pd.Series(e1_metrics, name="E1").to_frame().round(4))
show_report(e1_report)

# Notebook cell 24
e1_df = inspect_trial("E1", e1_best, E1_DIR / "error_analysis")
e1_best = None
gc.collect()
if USE_AMP:
    torch.cuda.empty_cache()
