"""Run from any directory. Default action only checks archived results."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEMBER = HERE.parents[1]
ROOT = MEMBER.parents[1]
CFG = MEMBER / "configs" / "bart_nli"
ARCHIVE = MEMBER / "notebooks" / "bart_nli"
DATA = ROOT / "data"
TASK = DATA / "raw" / "SemEval-2027-Task-2-DiCo-NLI"
OUT = MEMBER / "runs" / "bart_nli"
LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]


def check():
    for src in sorted(HERE.glob("*.py")):
        compile(src.read_text(encoding="utf8"), str(src), "exec")
    for rel, digest in json.loads((CFG / "archive.json").read_text()).items():
        path = MEMBER / rel
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Changed archive: {path}")
    # Reconstruct all three matrices from the original error breakdown.
    nb = json.loads(next(ARCHIVE.glob("E3*.ipynb")).read_text(encoding="utf8"))
    table = nb["cells"][30]["outputs"][6]["data"]["text/plain"]
    for k, (name, expected) in enumerate(json.loads((CFG / "scores.json").read_text()).items()):
        m = [[0]*4 for _ in LABELS]
        for row in table.splitlines():
            if " -> " in row:
                gold, _, pred, *counts = row.split()
                m[LABELS.index(gold)][LABELS.index(pred)] = int(counts[k])
        support = [174, 190, 190, 106]
        for i, size in enumerate(support):
            m[i][i] = size - sum(m[i])
        correct = sum(m[i][i] for i in range(4))
        f = [2*m[i][i]/(support[i]+sum(r[i] for r in m)) for i in range(4)]
        got = [correct, round(sum(f)/4,4), round(sum(a*b for a,b in zip(f,support))/660,4), round(f[3],4)]
        if got != [expected[t] for t in ("correct","macro_f1","weighted_f1","negative_f1")]:
            raise ValueError((name, got))
        print(name, "correct / macro F1 / weighted F1 / negative F1:", *got)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check", choices=["check","prepare","all","e1","e2","e3","compare"])
    parser.add_argument("--csv", type=Path, default=DATA/"processed"/"train_clean_track1.csv")
    parser.add_argument("--run", default="reference")
    args = parser.parse_args()
    if args.action == "check":
        return check()
    if args.action == "prepare":
        TASK.parent.mkdir(parents=True, exist_ok=True)
        if not TASK.exists():
            subprocess.run(["git","clone","https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git",str(TASK)],check=True)
        print("Task revision:", revision())
        return
    if not args.run.isidentifier():
        parser.error("Use letters, digits and underscores starting with a letter.")
    out = OUT / args.run
    dev = TASK/"final_data"/"dev"
    files = [args.csv.resolve(), dev/"dico_nli_dev_track1_participant_labeled.csv", dev/"dico_nli_dev_track1_reference.csv"]
    for path in files:
        if not path.is_file():
            parser.error(f"Missing {path}. See reproduction instructions.")
    for path, sizes in zip(files, [[794,856,856,476],[174,190,190,106]]):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            counts = Counter(row["label"] for row in csv.DictReader(stream))
        if counts != Counter(dict(zip(LABELS,sizes))):
            parser.error(f"Unexpected label counts: {counts}")
    out.mkdir(parents=True,exist_ok=True)
    configs = {key:json.loads((CFG/f"{key}.json").read_text()) for key in ("shared","e1","e2","e3")}
    manifest = dict(inputs=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
                    task_commit=revision(), config=configs, python=sys.version,
                    packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines())
    record = out/"environment.json"
    if record.exists() and json.loads(record.read_text()) != manifest:
        parser.error("Inputs or environment changed. Choose a new --run name.")
    record.write_text(json.dumps(manifest,indent=2))
    os.environ["MPLBACKEND"]="Agg"
    for trial in (["e1","e2","e3","compare"] if args.action=="all" else [args.action]):
        deps = {"e1":[],"e2":["e1"],"e3":["e1","e2"],"compare":["e1","e2","e3"]}
        for dep in deps[trial]:
            if not (out/(dep+".done")).exists():
                parser.error(f"Run {dep} first with the same --run name.")
        marker = out/(trial+".done")
        if marker.exists() and trial!="compare":
            print("Already completed",trial)
            continue
        ns = dict(__name__="__main__", CONFIG=configs, RUN_PATH=out, TRAIN_PATH=files[0], TASK_PATH=TASK)
        for unit in ("shared",trial):
            path = HERE/(unit+".py")
            exec(compile(path.read_text(encoding="utf8"),str(path),"exec"),ns)
        marker.touch()
        if trial=="compare":
            ns["summary"].to_csv(out/"comparison.csv")
        del ns
        import gc
        gc.collect()


def revision():
    return subprocess.check_output(["git","-C",str(TASK),"rev-parse","HEAD"],text=True).strip()


if __name__ == "__main__":
    main()
