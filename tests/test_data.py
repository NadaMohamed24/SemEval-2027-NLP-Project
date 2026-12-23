import pandas as pd

from semeval2027.clean import clean
from semeval2027.paths import DATA

RAW = DATA / "raw"


def test_cleaning_rules_rebuild_committed_training_file():
    rebuilt = clean(pd.read_csv(RAW / "dico_nli_train_track1_participant_labeled.csv"),
                    pd.read_csv(RAW / "dico_nli_dev_track1_participant_labeled.csv"))
    pd.testing.assert_frame_equal(rebuilt, pd.read_csv(DATA / "processed" / "train_clean_track1.csv"))


def test_validation_split_is_inside_training_pairs():
    train = pd.read_csv(DATA / "processed" / "train_clean_track1.csv")
    val = pd.read_csv(DATA / "splits" / "val_split_pair_ids.csv")
    assert set(val["pair_id"]) <= set(train["pair_id"])
