"""CSV export of scan results, one row per scan."""

import csv
import io
from collections.abc import Iterable

from neuroscan.models import Scan

CSV_COLUMNS = [
    "Scan ID",
    "Patient ID",
    "Patient Name",
    "Scan Date",
    "Modalities",
    "Status",
    "Tumour Detected",
    "Classification",
    "Confidence (%)",
    "WT Volume (cm3)",
    "TC Volume (cm3)",
    "ET Volume (cm3)",
]

# Spreadsheet applications execute cells starting with these characters as formulas.
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _values(scan: Scan) -> list[str]:
    results = scan.results or {}
    detected = results.get("detected")
    confidence = results.get("confidence")
    values: list[object] = [
        scan.id,
        scan.patientId,
        scan.patientName,
        scan.scanDate,
        " ".join(scan.modalities or []),
        scan.status,
        "" if detected is None else ("Yes" if detected else "No"),
        results.get("classification"),
        f"{confidence * 100:.1f}" if isinstance(confidence, (int, float)) else "",
        results.get("wtVolume"),
        results.get("tcVolume"),
        results.get("etVolume"),
    ]
    return ["" if value is None else str(value) for value in values]


def _csv_cell(text: str) -> str:
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def scans_to_csv(scans: Iterable[Scan]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    writer.writerows([_csv_cell(value) for value in _values(scan)] for scan in scans)
    return buffer.getvalue()
