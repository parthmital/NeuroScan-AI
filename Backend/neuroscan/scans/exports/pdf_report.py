"""Assembles the PDF report: a paginated MRI brain report in the layout of a radiology record."""

import io
from datetime import UTC, date, datetime
from functools import partial
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, KeepTogether, SimpleDocTemplate, Spacer, Table, TableStyle

from neuroscan.inference import volumes
from neuroscan.models import Scan, User
from neuroscan.scans.exports.pdf_findings import (
    SEQUENCE_NAMES,
    classification_findings,
    detection_findings,
    impression,
    key_images,
    methodology_rows,
    segmentation_findings,
    sequence_rows,
)
from neuroscan.scans.exports.pdf_layout import (
    CONTENT_WIDTH,
    FOOTER_HEIGHT,
    FRAME_PADDING,
    HEADER_HEIGHT,
    MARGIN,
    NO_PADDING,
    NumberedCanvas,
    callout,
    escaped,
    field_grid,
    grid_table,
    paragraph,
    section_heading,
    signature_block,
)
from neuroscan.scans.pipeline import REPRESENTATIVE_ORDER
from neuroscan.scans.storage import ScanStorage

DISCLAIMER = (
    "This report was generated automatically by AI models and is intended to support, "
    "not replace, review by a qualified radiologist."
)


def _format_date(value: str) -> str:
    try:
        return date.fromisoformat(value).strftime("%d %b %Y")
    except ValueError:
        return value


def _format_timestamp(value: datetime) -> str:
    moment = value if value.tzinfo else value.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%d %b %Y, %H:%M UTC")


def _requested_by(user: User) -> str:
    name = escaped(user.fullName)
    return f"{name}, {escaped(user.title)}" if user.title else name


def _organisation(user: User) -> str:
    parts = [part for part in (user.department, user.institution) if part]
    return ", ".join(parts) if parts else "AI-assisted neuroimaging analysis"


def scan_to_pdf(scan: Scan, user: User, storage: ScanStorage) -> bytes:
    results: dict[str, Any] = dict(scan.results or {})
    paths = {
        modality: path
        for modality, path in storage.modality_paths(scan.filePaths or {}).items()
        if path.is_file()
    }
    mask_path = storage.mask_path(scan.id)
    mask = volumes.load_first_volume(mask_path)[0] if mask_path.is_file() else None
    representative = next((m for m in REPRESENTATIVE_ORDER if m in paths), None)
    generated = _format_timestamp(datetime.now(UTC))

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN - FRAME_PADDING,
        rightMargin=MARGIN - FRAME_PADDING,
        topMargin=MARGIN + HEADER_HEIGHT - 6 * mm,
        bottomMargin=MARGIN + FOOTER_HEIGHT - 4 * mm,
        title=f"MRI brain report {scan.id}",
        author="NeuroScan AI",
        subject="AI-assisted MRI brain tumour analysis",
    )

    sequences = ", ".join(m.upper() for m in scan.modalities or []) or "None"
    status_line = paragraph(
        '<font color="#9b1c1c">PRELIMINARY</font><br/>'
        '<font name="Helvetica" color="#5b6472">AI generated, pending radiologist review</font>',
        "status",
    )
    title_row = Table(
        [
            [
                [
                    paragraph("Magnetic Resonance Imaging: Brain", "title"),
                    paragraph(
                        "AI-assisted tumour detection, classification and segmentation", "subtitle"
                    ),
                ],
                status_line,
            ]
        ],
        colWidths=[CONTENT_WIDTH - 60 * mm, 60 * mm],
    )
    title_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), *NO_PADDING]))

    story: list[Flowable] = [
        title_row,
        Spacer(1, 5 * mm),
        field_grid(
            [
                ("Patient name", f"<b>{escaped(scan.patientName)}</b>"),
                ("Patient ID", escaped(scan.patientId)),
                ("Study date", escaped(_format_date(scan.scanDate))),
                ("Accession no.", escaped(scan.id)),
                ("Examination", "MRI brain, multi-parametric"),
                ("Sequences", escaped(sequences)),
                ("Received", _format_timestamp(scan.createdAt)),
                ("Report issued", generated),
                ("Requested by", _requested_by(user)),
                ("Institution", escaped(user.institution or "Not recorded")),
            ]
        ),
        *section_heading("Impression"),
        Spacer(1, 2 * mm),
        callout(*impression(results)),
        *section_heading("Technique"),
        Spacer(1, 2 * mm),
        paragraph(
            "Multi-parametric MRI of the brain was submitted as NIfTI volumes and analysed "
            "automatically by the NeuroScan AI pipeline. Matrix size and voxel spacing are "
            "taken from the file headers."
        ),
        Spacer(1, 2 * mm),
        grid_table(
            ["Sequence", "Status", "Matrix (voxels)", "Voxel size (mm)", "Axial slices"],
            sequence_rows(paths),
            [58 * mm, 24 * mm, 34 * mm, 34 * mm, CONTENT_WIDTH - 150 * mm],
        ),
        *section_heading("Findings"),
        Spacer(1, 2 * mm),
    ]

    extent = None
    images: list[Flowable] = []
    if representative is not None:
        images, extent = key_images(paths, mask, representative)
        middle = volumes.slice_count(paths[representative]) // 2
        analysed = f"{SEQUENCE_NAMES[representative]}, axial slice {middle + 1}"
    else:
        analysed = "Source files are no longer available"
    story += [
        KeepTogether(detection_findings(results, analysed)),
        KeepTogether(classification_findings(results)),
        KeepTogether(segmentation_findings(results, extent)),
    ]
    if images:
        story += [*section_heading("Key images"), Spacer(1, 3 * mm), *images]

    story += [
        *section_heading("Methodology"),
        Spacer(1, 2 * mm),
        grid_table(
            ["Stage", "Model", "Input", "Output"],
            methodology_rows(),
            [26 * mm, 36 * mm, 62 * mm, CONTENT_WIDTH - 124 * mm],
        ),
        Spacer(1, 2 * mm),
        paragraph(
            "Volumes are voxel counts times the FLAIR voxel volume from the file header. The "
            "segmentation model was trained on co-registered, skull-stripped 1 mm BraTS "
            "volumes, so volumes from other preparations are estimates for comparison between "
            "studies processed the same way.",
            "small",
        ),
        *section_heading("Limitations"),
        Spacer(1, 2 * mm),
        paragraph(
            "Detection and classification use a single axial slice, so lesions outside that "
            "slice can be missed. The classifier recognises only glioma, meningioma and "
            "pituitary tumours; other pathologies will be assigned to the closest of these "
            "classes. Model outputs are probabilities, not diagnoses. "
            f"{DISCLAIMER}"
        ),
        KeepTogether(
            [
                *section_heading("Verification"),
                Spacer(1, 2 * mm),
                paragraph(
                    "I have reviewed the images and the AI findings above. Amendments, if any, "
                    "are recorded below.",
                ),
                Spacer(1, 2 * mm),
                signature_block(),
                Spacer(1, 6 * mm),
                paragraph(
                    f"Electronically generated by NeuroScan AI on {generated} for "
                    f"{_requested_by(user)}.",
                    "small",
                ),
            ]
        ),
    ]

    canvas_maker = partial(
        NumberedCanvas,
        heading=(_organisation(user), scan.id),
        footer=f"Report issued {generated}",
    )
    document.build(story, canvasmaker=canvas_maker)
    return buffer.getvalue()
