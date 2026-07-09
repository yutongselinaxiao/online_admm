from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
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
ASSETS = ROOT / "reports" / "vector_rho" / "assets"
OUTPUT = ROOT / "output" / "pdf" / "vector_rho_quadratic_admm_report.pdf"

TEAL = colors.HexColor("#007C83")
ORANGE = colors.HexColor("#D55E00")
DARK = colors.HexColor("#17202A")
MID = colors.HexColor("#566573")
LIGHT = colors.HexColor("#ECF0F1")
PALE_TEAL = colors.HexColor("#E8F6F6")


def header_footer(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(colors.HexColor("#D5D8DC"))
    canvas.line(44, height - 35, width - 44, height - 35)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MID)
    canvas.drawString(44, height - 27, "Scalar vs. Grouped Vector Rho in Quadratic ADMM")
    canvas.drawRightString(width - 44, 25, f"Page {doc.page}")
    canvas.restoreState()


def table(data, widths, *, header=True, font_size=8.2) -> Table:
    item = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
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
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
        for row in range(1, len(data)):
            if row % 2 == 0:
                commands.append(("BACKGROUND", (0, row), (-1, row), LIGHT))
    item.setStyle(TableStyle(commands))
    return item


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=48,
        bottomMargin=40,
        title="Scalar vs. Grouped Vector Rho in Quadratic ADMM",
        author="Experiment report",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates(PageTemplate(id="report", frames=frame, onPage=header_footer))

    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCustom",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=27,
        textColor=DARK,
        alignment=TA_LEFT,
        spaceAfter=8,
    )
    subtitle = ParagraphStyle(
        "Subtitle",
        parent=base["Normal"],
        fontSize=11,
        leading=15,
        textColor=MID,
        spaceAfter=14,
    )
    h1 = ParagraphStyle(
        "H1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=TEAL,
        spaceBefore=8,
        spaceAfter=7,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=DARK,
        spaceBefore=7,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "Body",
        parent=base["BodyText"],
        fontSize=9.2,
        leading=12.8,
        textColor=DARK,
        spaceAfter=6,
    )
    bullet = ParagraphStyle(
        "Bullet",
        parent=body,
        leftIndent=13,
        firstLineIndent=-8,
        bulletIndent=0,
        spaceAfter=5,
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
        backColor=PALE_TEAL,
        spaceBefore=5,
        spaceAfter=10,
    )
    caption = ParagraphStyle(
        "Caption",
        parent=body,
        fontSize=7.8,
        leading=10,
        textColor=MID,
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=7,
    )

    story = []
    story.append(Spacer(1, 10))
    story.append(Paragraph("Scalar vs. Grouped Vector Rho", title))
    story.append(Paragraph("Quadratic ADMM: oracle capacity, held-out generalization, and online adaptation", subtitle))
    story.append(Paragraph("Concise Takeaway", h1))
    story.append(Paragraph("1. <b>Grouped rho helps when known groups have sharply different curvature.</b> A frozen grouped tuple converged on 17/20 unseen extreme seeds; the frozen scalar rho converged on 0/20.", bullet))
    story.append(Paragraph("2. <b>The advantage is conditional.</b> The methods tie on homogeneous data. On moderate data, grouped uses fewer iterations but is slower in wall time with the current weighted projection.", bullet))
    story.append(Paragraph("3. <b>Capacity does not guarantee adaptation.</b> Simple online grouped residual balancing improves moderate problems but fails on the extreme regime.", bullet))
    story.append(Image(str(ASSETS / "heldout_fixed_summary.png"), width=7.0 * inch, height=2.58 * inch))
    story.append(Paragraph("Primary result: one configuration selected on 10 training seeds and evaluated unchanged on 20 unseen seeds per regime.", caption))
    story.append(
        table(
            [
                ["Held-out case", "Scalar conv.", "Grouped conv.", "Mean iters S / G", "Median ms S / G"],
                ["Homogeneous", "20/20", "20/20", "15.35 / 15.35", "7.37 / 7.61"],
                ["Moderate", "20/20", "20/20", "43.75 / 36.30", "16.79 / 27.84"],
                ["Extreme", "0/20", "17/20", "300.00 / 107.25", "116.44 / 25.18"],
            ],
            [1.18 * inch, 0.92 * inch, 0.98 * inch, 1.38 * inch, 1.36 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Experimental Design", h1))
    story.append(Paragraph("The problem is ball-constrained least squares: minimize 0.5 ||A x - b||^2 subject to ||x|| <= 1. Scalar rho uses R = rho I; grouped rho assigns one diagonal penalty to each of three known coordinate groups.", body))
    story.append(Paragraph("All corrected experiments stop using the same rho-independent certificate at the feasible y iterate: relative objective gap to an independent SVD trust-region solution <= 1e-6. The support-generation bug was repaired; every recorded problem has support counts [3, 0, 3].", body))
    story.append(Paragraph("Held-Out Equal-Budget Protocol", h2))
    story.append(Paragraph("Training seeds 0-9 and test seeds 100-119 are disjoint. Scalar and grouped methods each receive 17 fixed candidates, each evaluated on all 10 training seeds. One configuration per regime is selected, frozen, and tested on 20 unseen seeds.", body))
    story.append(
        table(
            [
                ["Case", "Selected scalar", "Selected grouped"],
                ["Homogeneous", "1", "[1, 1, 1]"],
                ["Moderate", "3", "[0.01, 1, 100]"],
                ["Extreme", "30", "[0.01, 1, 10000]"],
            ],
            [1.6 * inch, 1.45 * inch, 2.35 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(Image(str(ASSETS / "extreme_heldout_iterations.png"), width=7.0 * inch, height=2.62 * inch))
    story.append(Paragraph("On unseen extreme seeds, fixed grouped rho converges on 17/20; fixed scalar rho reaches the 300-iteration cap on all 20.", caption))
    story.append(Paragraph("Interpretation", h2))
    story.append(Spacer(1, 4))
    story.append(Paragraph("The homogeneous tie is the negative control. Moderate grouped rho saves 17% of iterations but not wall time. Extreme grouped rho reduces mean iterations by 64% and median solve time by 4.6x, so the iteration gain dominates projection overhead.", callout))

    story.append(PageBreak())
    story.append(Paragraph("Oracle Capacity and Cap Sensitivity", h1))
    story.append(Paragraph("The per-instance oracle asks whether the grouped penalty class contains configurations that outperform every scalar penalty. It explicitly includes diagonal tuples (rho, rho, rho), which reproduce scalar ADMM exactly. Therefore, strict nonuniform improvements show added expressivity; the inability to lose is not evidence by itself.", body))
    story.append(Image(str(ASSETS / "oracle_cap_sensitivity.png"), width=7.0 * inch, height=2.72 * inch))
    story.append(Paragraph("Extreme-case oracle results as the maximum iteration budget increases.", caption))
    story.append(
        table(
            [
                ["Cap", "Scalar conv.", "Grouped conv.", "Mean iters scalar", "Mean iters grouped"],
                ["150", "0/10", "9/10", "150.0", "60.0"],
                ["300", "3/10", "9/10", "275.9", "75.0"],
                ["500", "9/10", "10/10", "350.8", "77.9"],
            ],
            [0.65 * inch, 1.0 * inch, 1.05 * inch, 1.35 * inch, 1.42 * inch],
        )
    )
    story.append(Paragraph("The 500-iteration check shows eventual convergence for every grouped seed and most scalar seeds. The central benefit is time-to-accuracy, not a claim that scalar rho can never converge.", body))
    story.append(Paragraph("Online Adaptation Baseline", h1))
    story.append(
        table(
            [
                ["Case", "Online scalar conv.", "Online grouped conv.", "Mean iters S / G"],
                ["Homogeneous", "20/20", "20/20", "12.35 / 12.30"],
                ["Moderate", "20/20", "20/20", "58.30 / 33.75"],
                ["Extreme", "0/20", "0/20", "300.00 / 300.00"],
            ],
            [1.25 * inch, 1.45 * inch, 1.55 * inch, 1.45 * inch],
        )
    )
    story.append(Paragraph("Simple grouped residual balancing improves moderate performance and reduces the extreme final gap, but does not find the successful extreme tuple. This is the main unresolved algorithmic problem.", body))

    story.append(PageBreak())
    story.append(Paragraph("Fairness, Claim, and Next Step", h1))
    story.append(Paragraph("What the held-out study fixes", h2))
    for text in [
        "Disjoint training and test instances.",
        "Equal candidate-evaluation counts for scalar and grouped tuning.",
        "One frozen configuration per regime before unseen-seed evaluation.",
        "Identical reference-objective stopping and reporting of wall-clock time.",
        "Matched online initialization and update form.",
    ]:
        story.append(Paragraph(f"- {text}", bullet))
    story.append(Paragraph("Remaining scope limitations", h2))
    for text in [
        "Grouped rho has three parameters and receives correct, consistently ordered group labels.",
        "The grouped candidate list contains patterns aligned with low/medium/high group ordering.",
        "Equal evaluation count does not imply equal tuning time.",
        "The extreme synthetic case deliberately emphasizes blockwise scale separation.",
        "The current online update is only a baseline and is not competitive in the extreme regime.",
    ]:
        story.append(Paragraph(f"- {text}", bullet))
    story.append(Paragraph("Defensible Claim", h1))
    story.append(Spacer(1, 4))
    story.append(Paragraph("With known and consistently ordered feature groups, a grouped ADMM penalty selected on training problems can generalize substantially better than a scalar penalty on unseen block-heterogeneous quadratic problems, while reducing to scalar behavior on homogeneous problems.", callout))
    story.append(Paragraph("Do not claim universal superiority, guaranteed wall-clock gains, operation without group knowledge, or solved online adaptation.", body))
    story.append(Paragraph("Recommended Next Step", h1))
    story.append(Paragraph("Develop a stronger online grouped update that targets the rho-independent objective/KKT certificate. Tune its hyperparameters only on training seeds, freeze them, and evaluate on unseen seeds against the held-out fixed tuple [0.01, 1, 10000].", body))
    story.append(Paragraph("Source Results", h2))
    for source in [
        "quadratic_rho_heldout/20260621_equal_budget_final/",
        "quadratic_rho_experiments/20260621_reference_oracle_final/",
        "quadratic_rho_experiments/20260621_reference_oracle_300/",
        "quadratic_rho_experiments/20260621_extreme_oracle_500/",
    ]:
        story.append(Paragraph(source, body))

    doc.build(story)


if __name__ == "__main__":
    build()
