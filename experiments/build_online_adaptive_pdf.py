from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reports" / "online_rho" / "assets"
OUTPUT = ROOT / "output" / "pdf" / "online_adaptive_scalar_vs_grouped_rho_revised.pdf"
TEAL = colors.HexColor("#007C83")
DARK = colors.HexColor("#17202A")
MID = colors.HexColor("#566573")
LIGHT = colors.HexColor("#ECF0F1")
PALE = colors.HexColor("#E8F6F6")


def decorate(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(colors.HexColor("#D5D8DC"))
    canvas.line(44, height - 35, width - 44, height - 35)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MID)
    canvas.drawString(44, height - 27, "Online Adaptive Scalar vs. Grouped Rho")
    canvas.drawRightString(width - 44, 25, f"Page {doc.page}")
    canvas.restoreState()


def make_table(data, widths, font_size=8.3) -> Table:
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D5D8DC")),
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]
    for row in range(2, len(data), 2):
        commands.append(("BACKGROUND", (0, row), (-1, row), LIGHT))
    result.setStyle(TableStyle(commands))
    return result


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=48,
        bottomMargin=40,
        title="Online Adaptive Scalar vs. Grouped Rho",
        author="Experiment report",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates(PageTemplate(id="report", frames=frame, onPage=decorate))
    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "Title",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=27,
        textColor=DARK,
        spaceAfter=7,
    )
    subtitle = ParagraphStyle(
        "Subtitle", parent=base["Normal"], fontSize=11, leading=15, textColor=MID, spaceAfter=12
    )
    h1 = ParagraphStyle(
        "H1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=TEAL,
        spaceBefore=7,
        spaceAfter=6,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=DARK,
        spaceBefore=6,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "Body", parent=base["BodyText"], fontSize=9.2, leading=12.7, textColor=DARK, spaceAfter=6
    )
    bullet = ParagraphStyle(
        "Bullet", parent=body, leftIndent=13, firstLineIndent=-8, bulletIndent=0, spaceAfter=5
    )
    caption = ParagraphStyle(
        "Caption",
        parent=body,
        fontSize=7.8,
        leading=10,
        textColor=MID,
        alignment=1,
        spaceBefore=3,
        spaceAfter=7,
    )
    callout = ParagraphStyle(
        "Callout",
        parent=body,
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        borderColor=TEAL,
        borderWidth=1,
        borderPadding=9,
        backColor=PALE,
        spaceBefore=5,
        spaceAfter=9,
    )

    story = []
    story.append(Spacer(1, 8))
    story.append(Paragraph("Online Adaptive Scalar vs. Grouped Rho", title))
    story.append(Paragraph("Extreme-heterogeneity iteration sweep on 20 unseen seeds", subtitle))
    story.append(Paragraph("Concise Takeaway", h1))
    story.append(Paragraph("1. <b>Grouped adaptation improves strongly with budget.</b> Convergence rises from 0/20 at cap 300 to 10/20 at cap 2,000.", bullet))
    story.append(Paragraph("2. <b>Scalar adaptation remains ineffective.</b> It converges on only 1/20 seeds at cap 2,000.", bullet))
    story.append(Paragraph("3. <b>Grouped adaptation is still slow.</b> Its median gap is 1.49e-6, nearly at tolerance, but half the seeds remain unconverged.", bullet))
    story.append(Image(str(ASSETS / "online_cap_sweep.png"), width=7.0 * inch, height=3.27 * inch))
    story.append(Paragraph("Only online adaptive methods are included; no rho grid search or fixed-rho tuning is used.", caption))
    story.append(
        make_table(
            [
                ["Cap", "Scalar conv.", "Grouped conv.", "Median gap scalar", "Median gap grouped"],
                ["300", "0/20", "0/20", "28.56", "0.737"],
                ["500", "0/20", "1/20", "9.54", "0.0941"],
                ["1,000", "0/20", "5/20", "1.98", "1.74e-3"],
                ["2,000", "1/20", "10/20", "0.287", "1.49e-6"],
            ],
            [0.65 * inch, 1.0 * inch, 1.08 * inch, 1.35 * inch, 1.45 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Experiment and Per-Seed Outcomes", h1))
    story.append(Paragraph("Both methods solve ball-constrained least squares on the same extreme synthetic problems, seeds 100-119. Scalar starts from rho 1; grouped starts from [1, 1, 1]. Both use eta 0.05, bounds [1e-4, 1e4], and the same rho-independent relative objective-gap tolerance of 1e-6.", body))
    story.append(Paragraph("The residual-balancing update is applied globally for scalar rho and independently per group for grouped rho. Every cap experiment restarts from the same initial rho and uses identical data.", body))
    story.append(Image(str(ASSETS / "online_2000_per_seed.png"), width=7.0 * inch, height=4.26 * inch))
    story.append(Paragraph("At 2,000 iterations, grouped rho converges on ten seeds; scalar converges only on seed 102.", caption))
    story.append(Paragraph("Grouped Successes", h2))
    story.append(
        make_table(
            [
                ["Seeds", "Grouped convergence iterations"],
                ["102, 103, 104, 106, 107", "456, 1183, 1132, 1191, 800"],
                ["108, 110, 111, 118, 119", "793, 1960, 1361, 787, 944"],
            ],
            [2.6 * inch, 3.5 * inch],
        )
    )
    story.append(Paragraph("The grouped median gap improves by roughly 495,000x from cap 300 to cap 2,000. Several remaining failures are close: seeds 112 and 116 finish at 1.98e-6 and 3.30e-6.", callout))

    story.append(PageBreak())
    story.append(Paragraph("Adapted Penalties and Interpretation", h1))
    story.append(Image(str(ASSETS / "online_2000_final_rhos.png"), width=7.0 * inch, height=2.92 * inch))
    story.append(Paragraph("Final adapted penalties vary substantially across unseen seeds.", caption))
    story.append(
        make_table(
            [
                ["Method", "Median final rho"],
                ["Online scalar", "25.83"],
                ["Online grouped", "[0.60, 1.07, 278.64]"],
            ],
            [2.0 * inch, 3.2 * inch],
        )
    )
    story.append(Paragraph("The grouped method consistently learns the correct ordering: a sub-unit low-scale penalty, a middle penalty near one, and a much larger high-scale penalty. The high-scale penalty ranges from about 45 to 1,023, producing uneven adaptation speeds.", body))
    story.append(Paragraph("Defensible Interpretation", h1))
    story.append(Paragraph("Under extreme blockwise heterogeneity, online grouped rho adapts substantially more effectively than online scalar rho and approaches the target accuracy as the iteration budget increases.", callout))
    story.append(Paragraph("The experiment does not yet show reliable convergence within a practical budget. Half the grouped runs still fail by 2,000 iterations, and most successful runs require hundreds to nearly two thousand iterations.", body))
    story.append(Paragraph("Source Results", h2))
    for source in [
        "quadratic_rho_heldout/20260621_equal_budget_final/ (cap 300)",
        "quadratic_rho_online/20260621_extreme_online_500/",
        "quadratic_rho_online/20260621_extreme_online_1000/",
        "quadratic_rho_online/20260621_extreme_online_2000/",
    ]:
        story.append(Paragraph(source, body))

    doc.build(story)


if __name__ == "__main__":
    build()
