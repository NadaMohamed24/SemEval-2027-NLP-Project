"""Shared code for the DiCo-NLI project (English track 1).

Main system: ONE shared DeBERTa-v3-base reads each phrase pair in both orders
(A,B) and (B,A). The two score vectors are combined so that reversing the pair
always reverses the label (antisymmetric architecture), and a consistency
penalty is added to the training loss.

Typical use:
    import dico_lib as D
    D.init(HANDOFF)                              # load data + tokenizer
    model = D.load_model(f"{HANDOFF}/model/v3_equiv_consist_seed42.pt")
    D.val_f1(model); D.score_dev(model, "my_check")
    D.run_experiment("my_idea", seed=42, notes="...", lr=2e-5)
"""
import os, gc, json, subprocess, datetime
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup, set_seed)

TRACK      = "track1"
MODEL_NAME = "microsoft/deberta-v3-base"
LABEL2ID = {"EQUIVALENCE": 0, "FORWARD_ENTAILMENT": 1, "BACKWARD_ENTAILMENT": 2, "NEGATIVE_OTHER": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
PERM = torch.tensor([0, 2, 1, 3])      # reversal: swaps FORWARD <-> BACKWARD, keeps the others
CFG  = dict(max_len=64, epochs=8, batch_items=16, lr=5e-5, lam=1.0, weight_decay=0.01)
device = "cuda"

ROOT = None
tokenizer = dev = train_part = val_part = None
train_items = val_items = dev_items = None


def init(root):
    """Load data, the fixed validation split and the tokenizer. Call once per session."""
    global ROOT, tokenizer, dev, train_part, val_part, train_items, val_items, dev_items
    assert torch.cuda.is_available(), "Turn on a GPU: Runtime -> Change runtime type"
    ROOT = root
    d = f"{root}/data"
    train_clean = pd.read_csv(f"{d}/train_clean_{TRACK}.csv")
    train_clean["labels"] = train_clean["label"].map(LABEL2ID)
    dev = pd.read_csv(f"{d}/dev_{TRACK}_participant_labeled.csv")
    dev["labels"] = dev["label"].map(LABEL2ID)
    val_ids = set(pd.read_csv(f"{d}/val_split_pair_ids.csv")["pair_id"])
    train_part = train_clean[~train_clean["pair_id"].isin(val_ids)].reset_index(drop=True)
    val_part   = train_clean[train_clean["pair_id"].isin(val_ids)].reset_index(drop=True)
    assert len(set(train_part["pair_id"]) & set(val_part["pair_id"])) == 0
    one_per_pair = train_part.sort_values("instance_id").groupby("pair_id", sort=False).head(1)
    train_items, val_items, dev_items = make_items(one_per_pair), make_items(val_part), make_items(dev)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    os.makedirs(f"{root}/results", exist_ok=True)
    print(f"train items (pairs): {len(train_items)} | val rows: {len(val_items)} | dev rows: {len(dev_items)}")


def make_items(df):
    # (text1, text2, label_id, weight). NEGATIVE_OTHER rows have no mirror row, so they count half.
    return [(r.text1, r.text2, int(r.labels), 0.5 if r.label == "NEGATIVE_OTHER" else 1.0)
            for r in df.itertuples()]


def collate(batch):
    t1, t2 = [b[0] for b in batch], [b[1] for b in batch]
    kw = dict(padding=True, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
    return {"f": tokenizer(t1, t2, **kw),            # forward view  (A, B)
            "r": tokenizer(t2, t1, **kw),            # reversed view (B, A)
            "y": torch.tensor([b[2] for b in batch]),
            "w": torch.tensor([b[3] for b in batch], dtype=torch.float)}


def to_dev(enc):
    return {k: v.to(device) for k, v in enc.items()}


def sym_kl(a, b):
    """How much two sets of logits disagree (symmetric KL divergence), one value per row."""
    la, lb = a.log_softmax(1), b.log_softmax(1)
    return 0.5 * ((la.exp() * (la - lb)).sum(1) + (lb.exp() * (lb - la)).sum(1))


def decode(lf, ar, mode):
    if mode == "single": return lf.argmax(1)                                        # one direction only
    if mode == "joint":  return (lf.log_softmax(1) + ar.log_softmax(1)).argmax(1)   # multiply the two directions' probabilities
    if mode == "equiv":  return (lf + ar).argmax(1)                                 # the architecture's own output
    raise ValueError(mode)


class PairClassifier(nn.Module):
    """One shared DeBERTa classifier applied to both orders of a pair.
    Returns (forward-view logits, reversed-view logits re-ordered to line up with the forward view)."""
    def __init__(self):
        super().__init__()
        kw = dict(num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID)
        try:
            self.base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, dtype=torch.float32, **kw)
        except TypeError:
            self.base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, **kw)

    def forward(self, f, r):
        lf = self.base(**f).logits
        lr = self.base(**r).logits
        return lf, lr[:, PERM.to(lr.device)]


def load_model(path):
    model = PairClassifier().to(device)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def get_logits(model, items, bs=64):
    model.eval()
    LF, AR = [], []
    for b in DataLoader(items, batch_size=bs, collate_fn=collate):
        with torch.autocast("cuda", dtype=torch.float16):
            lf, ar = model(to_dev(b["f"]), to_dev(b["r"]))
        LF.append(lf.float().cpu()); AR.append(ar.float().cpu())
    return torch.cat(LF), torch.cat(AR)


def val_f1(model, mode="equiv"):
    """Weighted F1 on the held-out VALIDATION rows (use this for choosing/tuning)."""
    lf, ar = get_logits(model, val_items)
    y = np.array([x[2] for x in val_items])
    return f1_score(y, decode(lf, ar, mode).numpy(), average="weighted")


def score_dev(model, name, mode="equiv"):
    """Predict dev, write predictions, run the OFFICIAL scorer, return the scores dict.
    Dev is for reporting only. Never tune on it."""
    lf, ar = get_logits(model, dev_items)
    pred = decode(lf, ar, mode).numpy()
    out = f"{ROOT}/results/{name}"
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"instance_id": dev["instance_id"],
                  "label": [ID2LABEL[i] for i in pred]}).to_csv(f"{out}/dev_predictions.csv", index=False)
    r = subprocess.run(["python3", "-m", "evaluation_functions",
                        "--gold", f"{ROOT}/data/dev_{TRACK}_reference.csv",
                        "--predictions", f"{out}/dev_predictions.csv",
                        "--output-dir", f"{out}/scores"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:]); raise RuntimeError("official scorer failed")
    with open(f"{out}/scores/scores.json") as f:
        return json.load(f)


def train_model(seed=42, equivariant=True, lam=None, lr=None, epochs=None,
                init_state=None, optimizer_fn=None, extra_loss_fn=None,
                class_weights=None, verbose=True):
    """Train one model. The best epoch is chosen on VALIDATION F1.

    equivariant   True = antisymmetric architecture (our main system); False = plain head
    lam           weight of the consistency penalty (0 = off)
    init_state    a state_dict to start from (e.g. the saved fine-tuned model) instead of pretrained DeBERTa
    optimizer_fn  optional: function (model, lr) -> torch optimizer. Use it for layer-wise learning rates, SAM, etc.
    extra_loss_fn optional: function (lf, ar, y, w) -> scalar tensor added to the loss
    class_weights optional: tensor of 4 weights (order: EQUIV, FORWARD, BACKWARD, NEGATIVE_OTHER)
    For anything deeper (two backward passes, weight averaging...), copy this function and edit it.
    Returns (model with best epoch loaded, best validation F1, history list)."""
    lam    = CFG["lam"]    if lam    is None else lam
    lr     = CFG["lr"]     if lr     is None else lr
    epochs = CFG["epochs"] if epochs is None else epochs
    set_seed(seed)
    model = PairClassifier().to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(train_items, batch_size=CFG["batch_items"], shuffle=True, collate_fn=collate, generator=g)
    opt = optimizer_fn(model, lr) if optimizer_fn else \
          torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["weight_decay"])
    total = len(dl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    cw = class_weights.to(device) if class_weights is not None else None
    mode = "equiv" if equivariant else "single"
    best_f1, best_state, history = -1.0, None, []

    for ep in range(epochs):
        model.train(); tot, n = 0.0, 0
        for b in dl:
            f, r = to_dev(b["f"]), to_dev(b["r"])
            y, w = b["y"].to(device), b["w"].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                lf, ar = model(f, r)
            lf, ar = lf.float(), ar.float()
            if equivariant:
                ce = 2 * F.cross_entropy(0.5 * (lf + ar), y, weight=cw, reduction="none")
            else:
                ce = F.cross_entropy(lf, y, weight=cw, reduction="none") + \
                     F.cross_entropy(ar, y, weight=cw, reduction="none")
            loss = (ce * w).sum() / (2 * w.sum())
            if lam > 0:
                loss = loss + lam * (sym_kl(lf, ar) * w).sum() / w.sum()
            if extra_loss_fn is not None:
                loss = loss + extra_loss_fn(lf, ar, y, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
        vf1 = val_f1(model, mode)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_f1": vf1})
        if verbose:
            print(f"epoch {ep+1}/{epochs} | train loss {tot/n:.4f} | val F1 ({mode}) {vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_f1, history


def run_experiment(name, seed=42, notes="", save=False, **train_kwargs):
    """Train -> pick best epoch on validation -> score dev with the official scorer -> log one row.
    Results go to  results/optimization_log.csv  (one row per run). Pass the same kwargs as train_model."""
    equivariant = train_kwargs.get("equivariant", True)
    mode = "equiv" if equivariant else "single"
    run = f"{name}_seed{seed}"
    model, best_val, hist = train_model(seed=seed, **train_kwargs)
    s = score_dev(model, run, mode)
    row = {"run": run, "seed": seed, "val_f1": round(float(best_val), 4),
           "weighted_f1": round(s["weighted_f1"], 4), "soft_cons": round(s["soft_cons"], 4),
           "hard_cons": round(s["hard_cons"], 4),
           "macro_f1": round(s["classification"]["macro_f1"], 4),
           "notes": notes, "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}
    path = f"{ROOT}/results/optimization_log.csv"
    new = pd.DataFrame([row])
    log = pd.concat([pd.read_csv(path), new], ignore_index=True) if os.path.exists(path) else new
    log.to_csv(path, index=False)
    if save:
        os.makedirs(f"{ROOT}/optimized_models", exist_ok=True)
        torch.save(model.state_dict(), f"{ROOT}/optimized_models/{run}.pt")
    print(f"{run}: val F1={row['val_f1']} | DEV F1={row['weighted_f1']} Soft={row['soft_cons']} Hard={row['hard_cons']}")
    del model; gc.collect(); torch.cuda.empty_cache()
    return row
