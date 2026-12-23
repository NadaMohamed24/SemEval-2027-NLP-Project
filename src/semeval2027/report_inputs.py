"""Lay out the saved results the way the DeBERTa report notebook expects them on Drive.

Upload outputs/report/NLP_Project to the top level of "My Drive", then run
notebooks/deberta_two_view/DiCo_NLI_experiments_member.ipynb in Colab.
"""
import shutil

from .paths import DATA, OUTPUTS, RESULTS
from .prepare import build_handoff, HANDOFF


def main():
    build_handoff()
    source = RESULTS / "deberta_two_view"
    root = OUTPUTS / "report" / "NLP_Project"
    lab = root / "optimization_lab"

    files = {root / "experiments_log.csv": source / "logs" / "experiments_log.csv"}
    for log in ("diagnosis_ref_v3_equiv", "stability_log", "twohead_log", "multilingual_log", "finish_log"):
        files[lab / "results" / f"{log}.csv"] = source / "logs" / f"{log}.csv"
    for name in ("train_clean_track1.csv", "dev_track1_reference.csv"):
        files[lab / "data" / name] = HANDOFF / "data" / name
    for seed, name in [(42, "42seed_dev_predictions"), (43, "43seed_dev_prediction"),
                       (44, "44seed_dev_predictions")]:
        files[root / "runs" / f"v3_equiv_consist_equiv_seed{seed}" / "dev_predictions.csv"] = (
            source / "predictions" / f"{name}.csv")
    for track in range(1, 5):
        files[lab / "submissions_4tracks" / f"local_score_track{track}" / "scores.json"] = (
            source / "scores" / f"track{track}_scores.json")
    for scores in (source / "scores").glob("*_scores.json"):
        name = scores.name.removesuffix("_scores.json")
        if name.startswith(("thr_", "B_plus")):
            files[lab / "results" / name / "scores" / "scores.json"] = scores

    for target, origin in files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
    print(f"Ready: {root} ({len(files)} files)")


if __name__ == "__main__":
    main()
