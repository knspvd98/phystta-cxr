import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nih_expert_reference import annotations


def test_all_panel_retains_uncertainty_and_requires_real_atelectasis(tmp_path):
    f = tmp_path / "labels.csv"
    data = pd.DataFrame(
        {
            "Image ID": ["00000012_001.png", "00000013_001"],
            "Patient ID": [12, 13],
            "Atelectasis": ["YES", "HEDGE"],
            "Pneumothorax": ["NO", "YES"],
            "Effusion": ["NO", "NO"],
        }
    )
    data.to_csv(f, index=False)
    parsed, findings = annotations(f, "all")
    assert "Atelectasis" in findings
    assert parsed.at["00000012_001", "Atelectasis"] == 1
    assert pd.isna(parsed.at["00000013_001", "Atelectasis"])
    data.rename(columns={"Atelectasis": "Airspace opacity"}).to_csv(f, index=False)
    with pytest.raises(ValueError, match="Missing Atelectasis"):
        annotations(f, "all")
    data.loc[1, "Patient ID"] = 12
    data.to_csv(f, index=False)
    with pytest.raises(ValueError, match="patient IDs disagree"):
        annotations(f, "all")


def test_expert_panel_selects_test_only():
    import pandas as pd
    import pytest
    from phystta.data.nih_experts import expert_test_rows

    for key in ("Set ID", "Set Id"):
        frame = pd.DataFrame({key: ["train", " Test ", "validation"]})
        assert expert_test_rows(frame).index.tolist() == [1]
    with pytest.raises(ValueError, match="Set ID"):
        expert_test_rows(pd.DataFrame({"split": ["test"]}))
