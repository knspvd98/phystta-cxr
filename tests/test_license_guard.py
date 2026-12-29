from __future__ import annotations

import pytest

from phystta.safety.license_guard import LicenseComplianceError, assert_commercial_clean


def test_nih_registry_entries():
    assert_commercial_clean(
        ["nih-chestxray14", "nih-expert-panel", "medsiglip"], commercial=True
    )


@pytest.mark.parametrize(
    "blocked",
    [
        "chexpert",
        "mimic-cxr",
        "padchest",
        "vindr-cxr",
        "eva-x",
        "chexagent",
        "unknown-model",
    ],
)
def test_commercial_clean_blocks_noncommercial_and_unknown(blocked: str):
    with pytest.raises(LicenseComplianceError):
        assert_commercial_clean(["nih-chestxray14", blocked], commercial=True)


def test_research_mode_allows_quarantined_assets():
    assert_commercial_clean(
        ["mimic-cxr", "chexpert", "eva-x", "rad-dino"], commercial=False
    )
