"""Local research asset policy. Check the source terms before reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


class LicenseComplianceError(RuntimeError):
    """Raised when a commercial build attempts to use research-only data or weights."""


@dataclass(frozen=True)
class AssetLicense:
    asset_id: str
    license_name: str
    commercial_allowed: bool
    reason: str


ASSET_REGISTRY: dict[str, AssetLicense] = {
    # CXR datasets
    "nih-chestxray14": AssetLicense(
        "nih-chestxray14",
        "CC0 / Public Domain",
        True,
        "NIH Clinical Center unrestricted release.",
    ),
    "nih-expert-panel": AssetLicense(
        "nih-expert-panel",
        "CC BY 4.0 / Public",
        True,
        "Google-adjudicated labels on NIH ChestX-ray14.",
    ),
    # CXR foundation weights
    "rad-dino": AssetLicense(
        "rad-dino", "MIT", False, "The model card specifies research use."
    ),
    "biomedclip": AssetLicense(
        "biomedclip",
        "MIT",
        True,
        "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 MIT License.",
    ),
    "siglip-so400m": AssetLicense(
        "siglip-so400m",
        "Apache-2.0",
        True,
        "google/siglip-so400m-patch14-384 Apache 2.0 License.",
    ),
    "medsiglip": AssetLicense(
        "medsiglip",
        "HAI-DEF Terms",
        True,
        "Google HAI-DEF permits commercial use under HAI-DEF terms.",
    ),
    # Research-only / non-commercial quarantine
    "chexpert": AssetLicense(
        "chexpert",
        "Stanford Non-Commercial Research License",
        False,
        "Non-commercial research only.",
    ),
    "mimic-cxr": AssetLicense(
        "mimic-cxr",
        "PhysioNet Credentialed Health Data License 1.5.0",
        False,
        "Research-only quarantine.",
    ),
    "padchest": AssetLicense(
        "padchest",
        "BIMCV Research Use Agreement",
        False,
        "Research-only unless cleared by BIMCV.",
    ),
    "vindr-cxr": AssetLicense(
        "vindr-cxr",
        "PhysioNet Credentialed Health Data License 1.5.0",
        False,
        "Scientific research and educational use only.",
    ),
    "eva-x": AssetLicense(
        "eva-x",
        "CC BY-NC-ND 4.0",
        False,
        "Non-commercial, no-derivatives license.",
    ),
    "chexagent": AssetLicense(
        "chexagent",
        "Non-Commercial Research License",
        False,
        "Stanford AIMI non-commercial weights.",
    ),
}


def normalize_asset_id(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def assert_commercial_clean(assets: Iterable[str], *, commercial: bool = True) -> None:
    """Verify every referenced dataset or model weight is cleared for commercial builds."""
    if not commercial:
        return
    violations: list[str] = []
    for raw_name in assets:
        key = normalize_asset_id(raw_name)
        entry = ASSET_REGISTRY.get(key)
        if entry is None:
            violations.append(
                f"{raw_name!r}: unknown asset (must be registered in ASSET_REGISTRY before commercial use)"
            )
        elif not entry.commercial_allowed:
            violations.append(f"{raw_name!r} ({entry.license_name}): {entry.reason}")
    if violations:
        raise LicenseComplianceError(
            "Commercial IP firewall blocked build due to non-commercial or unregistered assets:\n- "
            + "\n- ".join(violations)
        )
