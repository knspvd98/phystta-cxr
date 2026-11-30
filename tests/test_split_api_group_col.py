import pandas as pd

from phystta.data.split import patient_level_split


def _synthetic_df() -> pd.DataFrame:
    rows = []
    for src in ["s1", "s2"]:
        for pid in ["p1", "p2", "p3", "p4", "p5"]:
            gid = f"{src}:{pid}"
            for t in range(2):
                rows.append(
                    {
                        "source": src,
                        "patient_id": pid,
                        "global_patient_id": gid,
                        "image_path": f"/tmp/{src}_{pid}_{t}.png",
                        "No Finding": float((hash(gid) + t) % 2),
                    }
                )
    return pd.DataFrame(rows)


def test_patient_level_split_uses_group_col_and_is_reproducible():
    df = _synthetic_df()
    kwargs = dict(
        df=df,
        label_cols=["No Finding"],
        seed=42,
        train_frac=0.6,
        val_frac=0.2,
        test_frac=0.2,
        stratify=False,
        group_col="global_patient_id",
    )
    s1 = patient_level_split(**kwargs)
    s2 = patient_level_split(**kwargs)
    assert s1 == s2
    train = set(s1["train"])
    val = set(s1["val"])
    test = set(s1["test"])
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert all(":" in g for g in train | val | test)


def test_duplicate_and_reordered_patient_rows_preserve_group_assignment():
    frame = pd.DataFrame({"patient_id": ["0001", "0002", " 0001 ", "0003", "0004", "0005", "0006"],
                          "label": [1, 0, -1, 0, 1, 0, 1]})
    kwargs = dict(label_cols=["label"], seed=5, train_frac=.5, val_frac=0, test_frac=.5)
    split = patient_level_split(frame, **kwargs)

    assert split == patient_level_split(frame.sample(frac=1, random_state=9), **kwargs)
    assert split["val"] == []
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["train"] + split["test"]) == set(frame["patient_id"].str.strip())
