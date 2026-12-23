"""Reproduce the main model (two-view DeBERTa, antisymmetric head + consistency penalty).

Run `python -m semeval2027.prepare` first; it builds the working folder used here.
"""
import argparse, os, sys, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dico_lib as D

EXPECTED = {  # seed: (val_f1, weighted_f1, soft_cons, hard_cons)
    42: (0.8307, 0.8423, 0.9170, 0.8592),
    43: (0.8304, 0.8547, 0.9061, 0.8628),
    44: (0.8290, 0.8225, 0.8881, 0.8375),
}
TOL = (0.01, 0.01, 0.02, 0.02)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--all", action="store_true", help="run seeds 42, 43 and 44")
args = ap.parse_args()

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
HANDOFF = os.path.join(ROOT, "outputs", "handoff", "handoff_for_teammate")
if not os.path.isdir(os.path.join(HANDOFF, "evaluation_functions")):
    sys.exit("Missing working folder. Run: python -m semeval2027.prepare")
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "deberta_two_view.yaml")))
D.CFG.update(cfg["train"])
D.init(HANDOFF)

ok = True
for seed in ([42, 43, 44] if args.all else [args.seed]):
    row = D.run_experiment("repro_main", seed=seed, notes="reproduce_main.py",
                           equivariant=cfg["equivariant"], lam=cfg["train"]["lam"],
                           lr=cfg["train"]["lr"], epochs=cfg["train"]["epochs"])
    got = (row["val_f1"], row["weighted_f1"], row["soft_cons"], row["hard_cons"])
    print(f"\nseed {seed}")
    for name, e, g, t in zip(["val F1", "dev F1", "SoftCons", "HardCons"], EXPECTED[seed], got, TOL):
        flag = "ok" if abs(e - g) <= t else "OUTSIDE TOLERANCE"
        ok &= flag == "ok"
        print(f"  {name:9} expected {e:.4f} | obtained {g:.4f} | {flag}")
print("\nRESULT:", "PASS" if ok else "CHECK: some value is outside the tolerance")
sys.exit(0 if ok else 1)
