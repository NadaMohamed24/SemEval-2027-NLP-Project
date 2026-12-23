"""Rebuild data/processed/train_clean_track1.csv from the raw data.

Same rules as the cleaning cells of notebooks/01_eda/DiCo_NLI_EDA.ipynb.
Whole pair_ids are dropped so that mirrored rows stay together.
"""
import pandas as pd

from .paths import DATA

KEY = ["text1", "text2"]
LABEL2ID = {"EQUIVALENCE": 0, "FORWARD_ENTAILMENT": 1, "BACKWARD_ENTAILMENT": 2, "NEGATIVE_OTHER": 3}


def clean(train, dev):
    train, dev = train.copy(), dev.copy()
    train["labels"] = train["label"].map(LABEL2ID)
    counts = train.groupby(KEY)["label"].nunique()
    conflict_keys = counts[counts > 1].reset_index()[KEY]
    conflict = set(train.merge(conflict_keys, on=KEY)["pair_id"])
    leak = set(train.merge(dev[KEY].drop_duplicates(), on=KEY)["pair_id"])
    step = train[~train["pair_id"].isin(conflict | leak)]
    signature = step.groupby("pair_id")[["text1", "text2", "label"]].apply(
        lambda g: tuple(sorted(g.itertuples(index=False, name=None))))
    repeated = set(signature[signature.duplicated(keep="first")].index)
    return train[~train["pair_id"].isin(conflict | leak | repeated)].reset_index(drop=True)


def main():
    raw = DATA / "raw"
    out = clean(pd.read_csv(raw / "dico_nli_train_track1_participant_labeled.csv"),
                pd.read_csv(raw / "dico_nli_dev_track1_participant_labeled.csv"))
    target = DATA / "processed" / "train_clean_track1.csv"
    previous = pd.read_csv(target) if target.exists() else None
    if previous is not None:
        pd.testing.assert_frame_equal(out, previous)
        print(f"OK: cleaning rules reproduce {target.name} ({len(out)} rows)")
    else:
        out.to_csv(target, index=False)
        print(f"Wrote {target} ({len(out)} rows)")


if __name__ == "__main__":
    main()
