from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from io import BytesIO


def generate_pdf_report(data):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("AI Data Quality Report", styles["Title"]))
    elements.append(Spacer(1, 20))

    scores = data["quality_scores"]

    elements.append(Paragraph("Overall Quality Score", styles["Heading2"]))
    elements.append(
        Paragraph(
            f"Score: {scores['overall_score']}% | Grade: {scores['grade']}",
            styles["Normal"],
        )
    )

    elements.append(Spacer(1, 20))

    summary = data["results_summary"]

    table_data = [
        ["Metric", "Value"],
        ["Total Rules", summary["total_rules"]],
        ["Passed", summary["passed"]],
        ["Failed", summary["failed"]],
        ["Pass Rate", f"{summary['pass_rate']}%"],
    ]

    table = Table(table_data)

    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )

    elements.append(table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Validation Results", styles["Heading2"]))

    results_table = [["Column", "Rule", "Status", "Pass Rate"]]

    for r in data["validation_results"]:
        results_table.append(
            [
                r["column"],
                r["rule_type"],
                "PASS" if r["passed"] else "FAIL",
                f"{r['pass_rate']}%",
            ]
        )

    table2 = Table(results_table)

    table2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
            ]
        )
    )

    elements.append(table2)

    doc.build(elements)

    buffer.seek(0)

    return buffer