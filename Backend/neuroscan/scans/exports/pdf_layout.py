"""Visual building blocks of the PDF report: palette, styles, tables, and the page letterhead.

Knows nothing about scans or models, so the report's look can change without its content.
"""

import html
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import CondPageBreak, Flowable, Image, Paragraph, Spacer, Table, TableStyle

# PDF report: a formal, paginated MRI brain report in the layout of a radiology record.
_INK = colors.HexColor("#1a1d23")

_MUTED = colors.HexColor("#5b6472")

_NAVY = colors.HexColor("#1f3a5f")

_RULE = colors.HexColor("#c5ccd6")

_TINT = colors.HexColor("#f2f4f7")

_ALERT = colors.HexColor("#9b1c1c")

_ALERT_TINT = colors.HexColor("#fbf1f1")

_CLEAR = colors.HexColor("#1e5b3a")

_CLEAR_TINT = colors.HexColor("#eef6f1")

_PAGE_WIDTH, _PAGE_HEIGHT = A4

MARGIN = 18 * mm

# SimpleDocTemplate insets its frame by 6 pt; the page margins subtract it back out.
FRAME_PADDING = 6

CONTENT_WIDTH = _PAGE_WIDTH - 2 * MARGIN

HEADER_HEIGHT = 22 * mm

FOOTER_HEIGHT = 14 * mm

_REGION_HEX = {1: "#eab308", 2: "#ef4444", 3: "#3b82f6"}


def _style(name: str, **overrides: Any) -> ParagraphStyle:
    base: dict[str, Any] = {
        "fontName": "Helvetica",
        "fontSize": 9,
        "leading": 12,
        "textColor": _INK,
    }
    return ParagraphStyle(name, **{**base, **overrides})


_STYLES = {
    "title": _style("title", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=_NAVY),
    "subtitle": _style("subtitle", fontSize=9.5, leading=13, textColor=_MUTED),
    "section": _style(
        "section", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=_NAVY
    ),
    "subsection": _style("subsection", fontName="Helvetica-Bold", fontSize=9, leading=12),
    "body": _style("body"),
    "small": _style("small", fontSize=8, leading=10.5, textColor=_MUTED),
    "label": _style("label", fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=_MUTED),
    "value": _style("value", fontSize=9, leading=12),
    "cell": _style("cell", fontSize=8.5, leading=11),
    "head": _style("head", fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=_NAVY),
    "caption": _style("caption", fontSize=7.5, leading=10, textColor=_MUTED),
    "status": _style(
        "status", fontName="Helvetica-Bold", fontSize=8, leading=10, alignment=TA_RIGHT
    ),
}


def escaped(value: object) -> str:
    """User or file derived text, escaped so it is never parsed as Paragraph markup."""
    return html.escape(str(value))


def paragraph(markup: str, style: str = "body") -> Paragraph:
    return Paragraph(markup, _STYLES[style])


def section_heading(title: str) -> list[Flowable]:
    """Section heading with a rule; asks for a new page rather than stranding the heading."""
    rule = Table([[""]], colWidths=[CONTENT_WIDTH], rowHeights=[1])
    rule.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, -1), 0.8, _NAVY)]))
    return [CondPageBreak(40 * mm), Spacer(1, 5 * mm), paragraph(title.upper(), "section"), rule]


NO_PADDING = [
    (side, (0, 0), (-1, -1), 0)
    for side in ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")
]

_CELLS = [
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
]


def grid_table(
    header: list[str], rows: list[list[str]], widths: list[float], highlight: int | None = None
) -> Table:
    """Grid table. Cells are markup built from escaped values."""
    data = [[paragraph(cell, "head") for cell in header]]
    data += [[paragraph(cell, "cell") for cell in row] for row in rows]
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.4, _RULE),
            ("BACKGROUND", (0, 0), (-1, 0), _TINT),
            *_CELLS,
        ]
    )
    if highlight is not None:
        style.add("BACKGROUND", (0, highlight + 1), (-1, highlight + 1), _ALERT_TINT)
    table.setStyle(style)
    return table


def field_grid(pairs: list[tuple[str, str]]) -> Table:
    """Two columns of label-over-value fields, as on a patient demographics panel."""
    cells = [
        [paragraph(label.upper(), "label"), paragraph(value, "value")] for label, value in pairs
    ]
    rows = []
    for index in range(0, len(cells), 2):
        left = cells[index]
        right = cells[index + 1] if index + 1 < len(cells) else ["", ""]
        rows.append([left[0], left[1], right[0], right[1]])
    width = CONTENT_WIDTH / 2
    table = Table(rows, colWidths=[30 * mm, width - 30 * mm, 30 * mm, width - 30 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, _RULE),
                ("LINEBELOW", (0, 0), (-1, -2), 0.3, _RULE),
                ("LINEAFTER", (1, 0), (1, -1), 0.3, _RULE),
                ("BACKGROUND", (0, 0), (0, -1), _TINT),
                ("BACKGROUND", (2, 0), (2, -1), _TINT),
                *_CELLS,
            ]
        )
    )
    return table


def callout(lines: list[str], alert: bool) -> Table:
    """Impression box with a coloured bar on the left edge."""
    table = Table([[paragraph(line)] for line in lines], colWidths=[CONTENT_WIDTH])
    accent, tint = (_ALERT, _ALERT_TINT) if alert else (_CLEAR, _CLEAR_TINT)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), tint),
                ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
                ("TOPPADDING", (0, 1), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -2), 2),
            ]
        )
    )
    return table


class NumberedCanvas(Canvas):  # type: ignore[misc]  # reportlab ships no type hints
    """Draws the letterhead and footer on every page once the total page count is known."""

    def __init__(self, *args: Any, heading: tuple[str, str], footer: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._heading = heading
        self._footer = footer
        self._pages: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self._decorate(total)
            super().showPage()
        super().save()

    def _decorate(self, total: int) -> None:
        organisation, accession = self._heading
        top = _PAGE_HEIGHT - MARGIN
        self.setFillColor(_NAVY)
        self.setFont("Helvetica-Bold", 11)
        self.drawString(MARGIN, top - 4 * mm, "NeuroScan AI")
        self.setFont("Helvetica", 8)
        self.setFillColor(_MUTED)
        self.drawString(MARGIN, top - 8.5 * mm, organisation)
        self.setFont("Helvetica-Bold", 8.5)
        self.setFillColor(_INK)
        self.drawRightString(_PAGE_WIDTH - MARGIN, top - 4 * mm, "MRI BRAIN REPORT")
        self.setFont("Helvetica", 8)
        self.setFillColor(_MUTED)
        self.drawRightString(_PAGE_WIDTH - MARGIN, top - 8.5 * mm, f"Accession no. {accession}")
        self.setStrokeColor(_NAVY)
        self.setLineWidth(1.2)
        self.line(MARGIN, top - 11.5 * mm, _PAGE_WIDTH - MARGIN, top - 11.5 * mm)

        bottom = MARGIN
        self.setStrokeColor(_RULE)
        self.setLineWidth(0.5)
        self.line(MARGIN, bottom + 6 * mm, _PAGE_WIDTH - MARGIN, bottom + 6 * mm)
        self.setFont("Helvetica", 7)
        self.setFillColor(_MUTED)
        self.drawString(
            MARGIN, bottom + 2 * mm, "CONFIDENTIAL: contains patient health information."
        )
        self.drawCentredString(_PAGE_WIDTH / 2, bottom + 2 * mm, self._footer)
        self.drawRightString(
            _PAGE_WIDTH - MARGIN, bottom + 2 * mm, f"Page {self._pageNumber} of {total}"
        )


def swatch(label: int) -> str:
    """Filled square in a region's colour (ZapfDingbats "n"; Helvetica has no square glyph)."""
    return f'<font name="ZapfDingbats" color="{_REGION_HEX[label]}">n</font>'


def figure(image: Image, caption: str, width: float) -> Table:
    table = Table([[image], [paragraph(caption, "caption")]], colWidths=[width])
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (0, 0), 0.5, _RULE),
                ("BACKGROUND", (0, 0), (0, 0), colors.black),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (0, 0), 0),
                ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                ("TOPPADDING", (0, 1), (0, 1), 3),
            ]
        )
    )
    return table


def signature_block() -> Table:
    labels = ["REVIEWING RADIOLOGIST", "SIGNATURE", "DATE"]
    gap = 8 * mm
    widths = [62 * mm, gap, 62 * mm, gap, CONTENT_WIDTH - 124 * mm - 2 * gap]
    table = Table(
        [
            ["", "", "", "", ""],
            [
                paragraph(labels[0], "label"),
                "",
                paragraph(labels[1], "label"),
                "",
                paragraph(labels[2], "label"),
            ],
        ],
        colWidths=widths,
        rowHeights=[12 * mm, None],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                *(("LINEBELOW", (col, 0), (col, 0), 0.6, _INK) for col in (0, 2, 4)),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 1), (-1, 1), 3),
            ]
        )
    )
    return table
