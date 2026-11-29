import pandas as pd
import pytest

from scripts.prepare_mimic_smoke_metadata import prepare_mimic_smoke_metadata


def test_official_mimic_tables_materialize_paths_and_keep_unobserved_labels(tmp_path):
    labels = pd.DataFrame({"subject_id": [10000123], "study_id": [50000123], "Pneumonia": [1]})
    metadata = pd.DataFrame({"dicom_id": ["abc-1", "abc-2"], "ViewPosition": ["PA", "AP"], "Rows": [1024, 1024]})
    images = pd.DataFrame({"subject_id": [10000123, 10000123], "study_id": [50000123, 50000124],
                           "dicom_id": ["abc-1", "abc-2"], "split": ["train", "train"]})
    paths = [f"files/p10/p10000123/s{study}/{dicom}.jpg" for study, dicom in
             zip(images.study_id, images.dicom_id)]
    for relative in paths:
        image = tmp_path / relative
        image.parent.mkdir(parents=True)
        image.touch()
    for name, table in (("labels", labels), ("meta", metadata), ("split", images)):
        table.to_csv(tmp_path / f"{name}.csv.gz", index=False)

    kwargs = dict(root=tmp_path, labels_csv=tmp_path / "labels.csv.gz", metadata_csv=tmp_path / "meta.csv.gz",
                  split_csv=tmp_path / "split.csv.gz", out_csv=tmp_path / "prepared.csv")
    prepared = pd.read_csv(prepare_mimic_smoke_metadata(**kwargs))
    assert prepared.path.tolist() == paths
    assert prepared.ViewPosition.tolist() == ["PA", "AP"]
    assert prepared.Pneumonia.iat[0] == 1
    assert pd.isna(prepared.Pneumonia.iat[1])
    with pytest.raises(FileExistsError):
        prepare_mimic_smoke_metadata(**kwargs)
