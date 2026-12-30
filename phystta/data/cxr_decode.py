"""Decode one grayscale chest radiograph for the external evaluation."""

import io
from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
from PIL import Image

PHI_TAGS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientAddress",
    "OtherPatientIDs",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
]


@dataclass
class CXRStudyInput:
    image_u8: np.ndarray  # (H, W) uint8 grayscale ready for physics gate & RAD-DINO
    width: int
    height: int
    bits_stored: int
    view_position: str
    manufacturer: str
    photometric: str
    phi_stripped: bool
    source_format: str

    def metadata(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("image_u8", None)
        return d


def load_cxr_bytes(data: bytes, filename: str = "cxr.png") -> CXRStudyInput:
    """Load 16-bit DICOM CXR (with selected metadata removed) or PNG/JPG radiograph."""
    lower = filename.lower()
    if lower.endswith((".dcm", ".dicom")):
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        for tag in PHI_TAGS:
            if hasattr(ds, tag):
                delattr(ds, tag)

        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim != 2 or str(getattr(ds, "PhotometricInterpretation", "")) not in (
            "MONOCHROME1",
            "MONOCHROME2",
        ):
            raise ValueError("Expected a single grayscale radiograph")
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if wc is not None and ww is not None:
            c = float(
                wc[0] if isinstance(wc, (list, pydicom.multival.MultiValue)) else wc
            )
            w = float(
                ww[0] if isinstance(ww, (list, pydicom.multival.MultiValue)) else ww
            )
            lo, hi = c - w / 2.0, c + w / 2.0
        else:
            lo, hi = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        photometric = str(
            getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
        ).upper()
        if photometric == "MONOCHROME1":
            norm = 1.0 - norm
        u8 = np.rint(norm * 255.0).astype(np.uint8)
        return CXRStudyInput(
            image_u8=u8,
            width=int(u8.shape[1]),
            height=int(u8.shape[0]),
            bits_stored=int(getattr(ds, "BitsStored", 16)),
            view_position=str(getattr(ds, "ViewPosition", "UNKNOWN")).upper(),
            manufacturer=str(getattr(ds, "Manufacturer", "UNKNOWN")),
            photometric=photometric,
            phi_stripped=False,
            source_format="DICOM",
        )

    im = Image.open(io.BytesIO(data)).convert("L")
    u8 = np.asarray(im, dtype=np.uint8)
    return CXRStudyInput(
        image_u8=u8,
        width=int(u8.shape[1]),
        height=int(u8.shape[0]),
        bits_stored=8,
        view_position="UNKNOWN",
        manufacturer="UNKNOWN",
        photometric="MONOCHROME2",
        phi_stripped=False,
        source_format="IMAGE",
    )
