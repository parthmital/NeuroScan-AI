"""Clinical content of the PDF report: findings, key images, and methodology."""

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, Image, Spacer, Table, TableStyle

from neuroscan.inference import volumes
from neuroscan.inference.processor import (
    CLASSES,
    ET_MIN_VOXELS,
    IMG_SIZE,
    SEG_WINDOW,
    SEGMENTATION_CHANNELS,
)
from neuroscan.models import Modality
from neuroscan.scans.exports.pdf_layout import (
    CONTENT_WIDTH,
    NO_PADDING,
    escaped,
    figure,
    grid_table,
    paragraph,
    swatch,
)
from neuroscan.scans.pipeline import DETECTION_THRESHOLD

# Overlay colours match the viewer's defaults (Frontend/src/hooks/use-overlay-colors.ts), in BGR.
_REGION_COLOURS_BGR = {1: (8, 179, 234), 2: (68, 68, 239), 3: (246, 130, 59)}

_OVERLAY_ALPHA = 0.45

_IMAGE_PIXELS = 512

# Separator for dimensions such as "240 x 240 x 155", with a real multiplication sign.
_BY = " \N{MULTIPLICATION SIGN} "

SEQUENCE_NAMES = {
    Modality.FLAIR.value: "FLAIR",
    Modality.T1.value: "T1-weighted",
    Modality.T1CE.value: "T1-weighted post-contrast (T1CE)",
    Modality.T2.value: "T2-weighted",
}

_CLASS_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumour",
}

_REGIONS = (
    ("wtVolume", "Whole tumour (WT)", "Tumour core plus peritumoural oedema", 1),
    ("tcVolume", "Tumour core (TC)", "Enhancing tumour plus necrotic / non-enhancing core", 2),
    ("etVolume", "Enhancing tumour (ET)", "Contrast-enhancing tumour tissue", 3),
)


def _percent(value: object) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) else "Not recorded"


def png_image(image_bgr: np.ndarray, width: float) -> Image:
    upscaled = cv2.resize(image_bgr, (_IMAGE_PIXELS, _IMAGE_PIXELS), interpolation=cv2.INTER_CUBIC)
    ok, buffer = cv2.imencode(".png", upscaled)
    if not ok:
        raise ValueError("Could not encode report image")
    return Image(io.BytesIO(buffer.tobytes()), width=width, height=width)


def _overlay(base_bgr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    coloured = base_bgr.copy()
    for label, colour in _REGION_COLOURS_BGR.items():
        coloured[labels == label] = colour
    blended = cv2.addWeighted(coloured, _OVERLAY_ALPHA, base_bgr, 1 - _OVERLAY_ALPHA, 0)
    result: np.ndarray = np.where((labels > 0)[..., None], blended, base_bgr)
    return result


def sequence_rows(paths: dict[str, Path]) -> list[list[str]]:
    rows = []
    for modality in Modality:
        name = SEQUENCE_NAMES[modality.value]
        path = paths.get(modality.value)
        if path is None or not path.is_file():
            rows.append([name, "Not provided", "-", "-", "-"])
            continue
        shape, spacing = volumes.geometry(path)
        rows.append(
            [
                name,
                "Received",
                _BY.join(str(d) for d in shape),
                _BY.join(f"{s:.2f}" for s in spacing),
                str(shape[2]),
            ]
        )
    return rows


def impression(results: dict[str, Any]) -> tuple[list[str], bool]:
    detected = bool(results.get("detected"))
    probability = results.get("detectionProbability")
    if not detected:
        lines = [
            "<b>No tumour detected</b> on the analysed axial slice "
            f"(model confidence {_percent(results.get('confidence'))}).",
            "No further AI characterisation was performed.",
        ]
        return lines, False
    label = _CLASS_NAMES.get(str(results.get("classification")), escaped(results["classification"]))
    detection = f" (tumour probability {_percent(probability)})" if probability is not None else ""
    lines = [
        f"<b>Findings suggestive of an intracranial tumour</b>{detection}.",
        f"Most likely tumour type: <b>{label}</b> "
        f"(classification confidence {_percent(results.get('confidence'))}).",
    ]
    wt = results.get("wtVolume")
    if isinstance(wt, (int, float)) and wt > 0:
        lines.append(
            f"Estimated volumes: whole tumour {wt:.2f} cm³, tumour core "
            f"{results.get('tcVolume', 0):.2f} cm³, enhancing tumour "
            f"{results.get('etVolume', 0):.2f} cm³."
        )
    lines.append("Correlation with clinical history and radiologist review is recommended.")
    return lines, True


def detection_findings(results: dict[str, Any], analysed: str) -> list[Flowable]:
    probability = results.get("detectionProbability")
    rows = [
        ["Result", "<b>Tumour detected</b>" if results.get("detected") else "No tumour detected"],
        [
            "Tumour probability",
            _percent(probability) if probability is not None else "Not recorded for this scan",
        ],
        ["Decision threshold", f"{DETECTION_THRESHOLD * 100:.0f}%"],
        ["Input analysed", analysed],
    ]
    return [
        paragraph("Tumour detection", "subsection"),
        Spacer(1, 1.5 * mm),
        grid_table(["Parameter", "Value"], rows, [50 * mm, CONTENT_WIDTH - 50 * mm]),
    ]


def classification_findings(results: dict[str, Any]) -> list[Flowable]:
    heading: list[Flowable] = [Spacer(1, 4 * mm), paragraph("Tumour classification", "subsection")]
    if not results.get("detected"):
        return [*heading, paragraph("Not applicable: no tumour was detected.", "small")]
    predicted = str(results.get("classification"))
    probabilities = results.get("classProbabilities")
    if not isinstance(probabilities, dict) or not probabilities:
        probabilities = {predicted: results.get("confidence")}
    ordered = [name for name in CLASSES if name in probabilities]
    rows = [
        [
            _CLASS_NAMES.get(name, escaped(name)),
            _percent(probabilities[name]),
            "<b>Predicted</b>" if name == predicted else "",
        ]
        for name in ordered
    ]
    highlight = ordered.index(predicted) if predicted in ordered else None
    widths = [70 * mm, 40 * mm, CONTENT_WIDTH - 110 * mm]
    return [
        *heading,
        Spacer(1, 1.5 * mm),
        grid_table(["Tumour type", "Probability", "Model output"], rows, widths, highlight),
    ]


def segmentation_findings(
    results: dict[str, Any], extent: tuple[int, int, int] | None
) -> list[Flowable]:
    heading: list[Flowable] = [
        Spacer(1, 4 * mm),
        paragraph("Volumetric segmentation", "subsection"),
    ]
    wt = results.get("wtVolume")
    if extent is None and not (isinstance(wt, (int, float)) and wt > 0):
        note = (
            "Not performed or no tumour voxels segmented. Segmentation requires all four "
            "sequences (FLAIR, T1, T1CE, T2) and the segmentation model."
        )
        return [*heading, paragraph(note, "small")]
    rows = []
    for key, name, definition, label in _REGIONS:
        volume = results.get(key)
        share = (
            f"{volume / wt * 100:.0f}%"
            if isinstance(volume, (int, float)) and isinstance(wt, (int, float)) and wt > 0
            else "-"
        )
        rows.append(
            [
                f"{swatch(label)} {name}",
                definition,
                f"{volume:.2f}" if isinstance(volume, (int, float)) else "-",
                share,
            ]
        )
    widths = [44 * mm, CONTENT_WIDTH - 44 * mm - 48 * mm, 24 * mm, 24 * mm]
    flowables: list[Flowable] = [
        *heading,
        Spacer(1, 1.5 * mm),
        grid_table(["Region", "Definition", "Volume (cm³)", "Share of WT"], rows, widths),
    ]
    if extent is not None:
        first, last, total = extent
        flowables += [
            Spacer(1, 1.5 * mm),
            paragraph(
                f"Axial extent of segmented tumour: slices {first + 1} to {last + 1} of {total} "
                f"({last - first + 1} slices).",
                "small",
            ),
        ]
    return flowables


def key_images(
    paths: dict[str, Path], mask: np.ndarray | None, representative: str
) -> tuple[list[Flowable], tuple[int, int, int] | None]:
    """Key image row plus the tumour's axial extent (first slice, last slice, total slices)."""
    gap = 4 * mm
    width = (CONTENT_WIDTH - 2 * gap) / 3
    name = SEQUENCE_NAMES[representative]
    middle = volumes.slice_count(paths[representative]) // 2
    image, total = volumes.render_slice(paths[representative], middle)
    figures = [
        figure(
            png_image(image, width),
            f"<b>A.</b> {name}, axial slice {middle + 1} of {total}. "
            "Slice analysed by the detection and classification models.",
            width,
        )
    ]
    extent = None
    flair = paths.get(Modality.FLAIR.value)
    if mask is not None and flair is not None:
        area = (mask > 0).sum(axis=(0, 1))
        occupied = np.flatnonzero(area)
        if occupied.size:
            peak = int(np.argmax(area))
            extent = (int(occupied[0]), int(occupied[-1]), int(mask.shape[2]))
            base, flair_total = volumes.render_slice(flair, peak)
            labels = volumes.to_radiological(mask[:, :, peak], flair)
            caption = (
                f"FLAIR, axial slice {peak + 1} of {flair_total} (largest tumour cross-section)"
            )
            figures += [
                figure(png_image(base, width), f"<b>B.</b> {caption}.", width),
                figure(
                    png_image(_overlay(base, labels), width),
                    f"<b>C.</b> Same slice with segmentation overlay: {swatch(1)} WT "
                    f"{swatch(2)} TC {swatch(3)} ET.",
                    width,
                ),
            ]
    cells: list[Any] = [*figures, *([""] * (3 - len(figures)))]
    row = Table(
        [[cells[0], "", cells[1], "", cells[2]]],
        colWidths=[width, gap, width, gap, width],
        hAlign="LEFT",
    )
    row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), *NO_PADDING]))
    return [row], extent


def methodology_rows() -> list[list[str]]:
    window = _BY.join([str(SEG_WINDOW)] * 3)
    return [
        [
            "Detection",
            "EfficientNet-B0, binary",
            "Middle axial slice of the preferred sequence (FLAIR, then T1CE, T2, T1), "
            f"cropped to the brain and resized to {_BY.join(map(str, IMG_SIZE))}",
            f"Tumour probability; positive above {DETECTION_THRESHOLD * 100:.0f}%",
        ],
        [
            "Classification",
            "EfficientNet-B0, 3 classes",
            "Same slice as detection",
            "Probability for glioma, meningioma and pituitary tumour",
        ],
        [
            "Segmentation",
            "3D SegResNet",
            f"{', '.join(m.upper() for m in SEGMENTATION_CHANNELS)} volumes at native resolution, "
            f"cropped to the brain, z-score normalised, {window} sliding window",
            f"WT, TC and ET masks (sigmoid above 0.5; ET under {ET_MIN_VOXELS} voxels removed) "
            "in FLAIR space",
        ],
    ]
