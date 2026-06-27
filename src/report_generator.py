"""Professional PDF report generator for the RAN-OPS dashboard.

The generator is intentionally self-contained and offline-ready. It converts the
current dashboard dataframe, model evaluation results, RF problem labels, and
optimization recommendations into a formal drive-test report PDF.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.recommendation_engine import recommend_optimization, summarize_area


@dataclass
class PredictiveInsight:
    title: str
    predicted_risk: str
    way_forward: str
    expected_improvement: str
    verification: str


def _clean(value: Any) -> str:
    """Return a PDF-safe string without troublesome glyphs."""
    if pd.isna(value):
        return "-"
    text = str(value)
    return (
        text.replace("→", "->")
        .replace("–", "-")
        .replace("—", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def _fmt(value: Any, decimals: int = 2) -> str:
    if pd.isna(value):
        return "-"
    if isinstance(value, (float, int)):
        return f"{value:.{decimals}f}"
    return _clean(value)


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_clean(text), style)


def _make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "RANOPS_Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=28,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=14,
        ),
        "subtitle": ParagraphStyle(
            "RANOPS_Subtitle",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334155"),
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "RANOPS_H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            textColor=colors.HexColor("#075985"),
            spaceBefore=10,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "RANOPS_H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#1e293b"),
            spaceBefore=8,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "RANOPS_Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.4,
            leading=13,
            textColor=colors.HexColor("#0f172a"),
            alignment=TA_LEFT,
        ),
        "small": ParagraphStyle(
            "RANOPS_Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.5,
            textColor=colors.HexColor("#334155"),
        ),
        "table_header": ParagraphStyle(
            "RANOPS_Table_Header",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.1,
            leading=8.6,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "RANOPS_Table_Cell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=6.6,
            leading=8,
            textColor=colors.HexColor("#111827"),
        ),
    }
    return styles


def _header_footer(canvas, doc):
    canvas.saveState()
    width, height = doc.pagesize
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(doc.leftMargin, 0.35 * inch, "RAN-OPS AI Assurance - Professional Drive Test Report")
    canvas.drawRightString(width - doc.rightMargin, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _table_from_df(
    df: pd.DataFrame,
    styles: dict[str, ParagraphStyle],
    max_rows: int | None = None,
    col_widths: list[float] | None = None,
) -> Table:
    if max_rows is not None:
        df = df.head(max_rows)

    table_data: list[list[Any]] = [
        [_paragraph(str(col), styles["table_header"]) for col in df.columns]
    ]
    for _, row in df.iterrows():
        table_data.append([_paragraph(_fmt(v), styles["table_cell"]) for v in row.tolist()])

    if col_widths is None:
        usable_width = landscape(A4)[0] - (0.55 * inch * 2)
        width_each = usable_width / max(len(df.columns), 1)
        col_widths = [width_each] * len(df.columns)

    tbl = Table(table_data, repeatRows=1, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def _summary_box(rows: list[tuple[str, str]], styles: dict[str, ParagraphStyle]) -> Table:
    data = [[_paragraph(label, styles["table_cell"]), _paragraph(value, styles["table_cell"])] for label, value in rows]
    tbl = Table(data, colWidths=[2.3 * inch, 4.7 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0f2fe")),
                ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bae6fd")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _operator_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Operator").agg(
        Samples=("Operator", "count"),
        Avg_RSRP=("RSRP", "mean"),
        Avg_RSRQ=("RSRQ", "mean"),
        Avg_SINR=("SINR", "mean"),
        Avg_DL_Mbps=("DL_Throughput", "mean"),
        Avg_UL_Mbps=("UL_Throughput", "mean"),
        Avg_Latency_ms=("Latency", "mean"),
        Avg_QoE_Score=("QoE_Score", "mean"),
        Poor_Samples=("Quality_Class", lambda s: int((s == "Poor").sum())),
    ).round(2).reset_index()


def _distribution_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    tab = df.groupby(["Operator", column]).size().reset_index(name="Samples")
    total = tab.groupby("Operator")["Samples"].transform("sum")
    tab["Percent"] = (tab["Samples"] / total * 100).round(1)
    return tab.sort_values(["Operator", "Samples"], ascending=[True, False])


def _top_recommendations(df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    data = df.copy()
    data["Priority_Order"] = data["Priority"].map(priority_order).fillna(3)
    cols = [
        "Operator", "Latitude", "Longitude", "Network_Mode", "Band", "PCI",
        "RSRP", "RSRQ", "SINR", "DL_Throughput", "UL_Throughput", "Latency",
        "QoE_Score", "Quality_Class", "Problem_Type", "Priority", "Optimization_Recommendation",
    ]
    return data.sort_values(["Priority_Order", "QoE_Score"], ascending=[True, True])[cols].head(limit)


def _chart_to_image(fig, width: float = 6.8 * inch, height: float = 3.2 * inch) -> Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf, width=width, height=height)
    return img


def _qoe_chart(df: pd.DataFrame) -> Image:
    comp = _operator_comparison(df).set_index("Operator")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    comp["Avg_QoE_Score"].plot(kind="bar", ax=ax)
    ax.set_title("Average QoE Score by Operator")
    ax.set_xlabel("")
    ax.set_ylabel("QoE Score")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return _chart_to_image(fig)


def _problem_chart(df: pd.DataFrame) -> Image:
    problem_counts = df["Problem_Type"].value_counts().head(8)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    problem_counts.plot(kind="barh", ax=ax)
    ax.set_title("Top RF Problem Types")
    ax.set_xlabel("Samples")
    ax.set_ylabel("")
    fig.tight_layout()
    return _chart_to_image(fig)


def _confusion_image(result: Any) -> Image:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    cm = result.confusion
    labels = result.labels
    im = ax.imshow(cm)
    ax.set_title(f"{result.model_name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return _chart_to_image(fig, width=6.4 * inch, height=3.7 * inch)


def build_predictive_insights(df: pd.DataFrame, limit: int = 6) -> list[PredictiveInsight]:
    """Create an interpretable predictive/forward-looking section.

    This is not a future guarantee. It is a planning forecast derived from the
    current drive-test KPIs, quality labels, priorities, and problem categories.
    """
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    data = df.copy()
    data["Priority_Order"] = data["Priority"].map(priority_order).fillna(3)
    candidates = data[data["Priority"].isin(["High", "Medium"])].sort_values(
        ["Priority_Order", "QoE_Score"], ascending=[True, True]
    )
    if candidates.empty:
        candidates = data.sort_values("QoE_Score", ascending=True)

    profiles = {
        "Coverage Issue": ("Coverage hole or weak dominance may continue along this route section.", "+10 to +20 QoE points after coverage/tilt/site action", "Repeat the same route and compare RSRP, SINR, LTE fallback count, and poor-sample percentage."),
        "Interference / Poor Quality Issue": ("Quality degradation may persist due to overlap, interference, PCI/beam issue, or overshooting.", "+10 to +18 QoE points after interference/overlap tuning", "Repeat the drive test and verify SINR, RSRQ, serving-cell dominance, and PCI stability."),
        "Congestion / Capacity Issue": ("Busy-hour throughput degradation may continue although RF appears acceptable.", "+8 to +15 QoE points after load balancing/capacity action", "Retest at busy hour and compare DL/UL throughput, latency, and cell load counters."),
        "Mobility / 5G Fallback Issue": ("5G continuity risk may remain at coverage borders or neighbor relation gaps.", "+8 to +16 QoE points after mobility/neighbor tuning", "Perform mobility retest and verify LTE fallback, handover stability, and ping-pong events."),
        "Latency / Transport Issue": ("User experience may remain unstable even if RF looks normal.", "+5 to +12 QoE points after transport/core/QoS review", "Retest ping/jitter to the same server and compare latency, packet loss, and route/backhaul counters."),
        "Composite RF/QoE Degradation": ("Multiple degraded KPIs indicate risk of continued poor user experience.", "+8 to +18 QoE points after combined RF, capacity, and mobility review", "Repeat the same route and compare QoE score, RSRP, SINR, throughput floor, latency, and fallback behavior."),
        "General QoE Degradation": ("QoE may remain below target even though no single KPI dominates the fault.", "+5 to +12 QoE points after KPI correlation and targeted tuning", "Retest with the same service profile and correlate with OSS counters before/after action."),
        "Normal": ("No major near-term RF risk detected from this sample.", "Maintain baseline quality", "Continue routine monitoring and compare against busy-hour KPI trend."),
    }

    insights: list[PredictiveInsight] = []
    for _, row in candidates.head(limit).iterrows():
        problem = _clean(row.get("Problem_Type", "Normal"))
        predicted_risk, expected_improvement, verification = profiles.get(problem, profiles["Normal"])
        title = (
            f"{row.get('Operator', 'Operator')} - PCI {row.get('PCI', '-')} - "
            f"QoE {row.get('QoE_Score', 0):.1f} - {row.get('Quality_Class', '-') }"
        )
        way_forward = recommend_optimization(problem)
        insights.append(
            PredictiveInsight(
                title=title,
                predicted_risk=predicted_risk,
                way_forward=way_forward,
                expected_improvement=expected_improvement,
                verification=verification,
            )
        )
    return insights


def _model_summary_table(model_results: dict[str, Any], styles: dict[str, ParagraphStyle]) -> Table:
    rows = []
    for result in model_results.values():
        rows.append({"Model": result.model_name, "Accuracy": round(result.accuracy, 4)})
    return _table_from_df(pd.DataFrame(rows), styles)


def generate_pdf_report(
    df: pd.DataFrame,
    model_results: dict[str, Any] | None = None,
    report_title: str = "RAN-OPS 5G Drive Test AI Optimization Report",
    engineer_name: str = "RAN Engineering Team",
    route_name: str = "Drive Test Route",
    report_notes: str = "Two-operator TEMS Pocket style RF benchmark and optimization analysis.",
    include_full_data: bool = True,
    max_detail_rows: int = 500,
) -> bytes:
    """Generate a professional PDF report and return it as bytes."""
    styles = _make_styles()
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    story: list[Any] = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    operator_count = df["Operator"].nunique()
    poor_pct = df["Quality_Class"].eq("Poor").mean() * 100
    high_pct = df["Priority"].eq("High").mean() * 100
    best_operator = df.groupby("Operator")["QoE_Score"].mean().idxmax()
    worst_operator = df.groupby("Operator")["QoE_Score"].mean().idxmin()
    top_problem = df["Problem_Type"].value_counts().idxmax()

    # Title page / executive summary.
    story.append(_paragraph(report_title, styles["title"]))
    story.append(_paragraph("Computational Intelligence, Random Forest, Neural Network, SVM, Offline AI Chatbot and RAN Optimization Way Forward", styles["subtitle"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        _summary_box(
            [
                ("Prepared By", engineer_name),
                ("Route / Market", route_name),
                ("Generated At", generated_at),
                ("Operators Compared", str(operator_count)),
                ("Total Drive-Test Samples", f"{len(df):,}"),
                ("Best Average QoE Operator", best_operator),
                ("Lowest Average QoE Operator", worst_operator),
                ("Dominant Issue", top_problem),
                ("Poor Samples", f"{poor_pct:.1f}%"),
                ("High Priority Samples", f"{high_pct:.1f}%"),
            ],
            styles,
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    story.append(_paragraph("Executive Notes", styles["h1"]))
    story.append(_paragraph(report_notes, styles["body"]))
    story.append(Spacer(1, 0.10 * inch))
    story.append(_paragraph("Executive Summary", styles["h1"]))
    story.append(_paragraph(summarize_area(df), styles["body"]))
    story.append(PageBreak())

    # KPI benchmark and charts.
    story.append(_paragraph("1. Operator Benchmark Results", styles["h1"]))
    story.append(_paragraph("The table below compares the two operators using RF and QoS KPIs collected from the same dashboard dataset.", styles["body"]))
    comp = _operator_comparison(df)
    story.append(_table_from_df(comp, styles))
    story.append(Spacer(1, 0.12 * inch))
    chart_table = Table([[ _qoe_chart(df), _problem_chart(df) ]], colWidths=[5.2 * inch, 5.2 * inch])
    chart_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(chart_table)
    story.append(PageBreak())

    # Quality and problem distributions.
    story.append(_paragraph("2. RF Quality and Problem Distribution", styles["h1"]))
    story.append(_paragraph("Quality classes are generated from RSRP, SINR, throughput, and latency. Problem types are generated by the RF expert rule engine.", styles["body"]))
    qdist = _distribution_table(df, "Quality_Class")
    pdist = _distribution_table(df, "Problem_Type")
    two_tables = Table(
        [[_table_from_df(qdist, styles), _table_from_df(pdist.head(20), styles)]],
        colWidths=[5.15 * inch, 5.15 * inch],
    )
    two_tables.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(two_tables)
    story.append(PageBreak())

    # Model results.
    story.append(_paragraph("3. Implemented AI / Computational Intelligence Results", styles["h1"]))
    story.append(_paragraph("The system implements three computational intelligence models: a Random Forest classifier, a Neural Network / Multi-Layer Perceptron classifier, and a Support Vector Machine classifier. All models classify each drive-test sample into Excellent, Good, Fair, or Poor using the same RF/KPI feature set.", styles["body"]))
    if model_results:
        story.append(_model_summary_table(model_results, styles))
        story.append(Spacer(1, 0.1 * inch))
        for result in model_results.values():
            story.append(KeepTogether([
                _paragraph(result.model_name, styles["h2"]),
                _paragraph(f"Accuracy: {result.accuracy:.3f}", styles["body"]),
                _confusion_image(result),
            ]))
            story.append(Spacer(1, 0.12 * inch))
    else:
        story.append(_paragraph("Model results were not supplied to the report generator. Run the AI Models tab before exporting for full model evaluation details.", styles["body"]))
    story.append(PageBreak())

    # Optimization actions.
    story.append(_paragraph("4. Optimization Recommendations", styles["h1"]))
    story.append(_paragraph("The table below lists the highest priority samples first, including RF condition, problem type, and engineering recommendation.", styles["body"]))
    rec = _top_recommendations(df, limit=25)
    rec_widths = [0.7*inch, 0.65*inch, 0.65*inch, 0.55*inch, 0.45*inch, 0.45*inch, 0.43*inch, 0.43*inch, 0.43*inch, 0.55*inch, 0.55*inch, 0.45*inch, 0.45*inch, 0.55*inch, 1.0*inch, 0.55*inch, 2.45*inch]
    story.append(_table_from_df(rec, styles, col_widths=rec_widths))
    story.append(PageBreak())

    # Predictive / professional way-forward section at end.
    story.append(_paragraph("5. Predictive Optimization Outlook and Way Forward", styles["h1"]))
    story.append(_paragraph("This final section is a forward-looking engineering outlook. It is based on current drive-test measurements, rule-based RF diagnosis, QoE scoring, and AI classification results. It should be validated by a repeat drive test and network-side OSS/KPI counters before final production changes.", styles["body"]))
    story.append(Spacer(1, 0.1 * inch))

    insights = build_predictive_insights(df, limit=6)
    for idx, insight in enumerate(insights, start=1):
        insight_block = [
            _paragraph(f"5.{idx} {insight.title}", styles["h2"]),
            _summary_box(
                [
                    ("Predicted Risk", insight.predicted_risk),
                    ("Optimization Way Forward", insight.way_forward),
                    ("Expected Improvement", insight.expected_improvement),
                    ("Verification Method", insight.verification),
                ],
                styles,
            ),
            Spacer(1, 0.08 * inch),
        ]
        story.append(KeepTogether(insight_block))

    story.append(_paragraph("Professional Reporting Recommendation", styles["h2"]))
    story.append(_paragraph("For the final operator optimization report, combine this dashboard result with site configuration, antenna data, PRB utilization, handover counters, traffic counters, alarms, and busy-hour KPI trends. After each optimization action, perform a before/after drive test using the same route, same device profile, same server, and similar time window.", styles["body"]))

    if include_full_data:
        story.append(PageBreak())
        story.append(_paragraph("Appendix A. Detailed Processed Drive-Test Data", styles["h1"]))
        appendix_cols = [
            "Timestamp", "Operator", "Latitude", "Longitude", "Network_Mode", "Band", "PCI", "Cell_ID",
            "RSRP", "RSRQ", "SINR", "RSSI", "DL_Throughput", "UL_Throughput", "Latency", "Jitter",
            "QoE_Score", "Quality_Class", "Problem_Type", "Priority",
        ]
        available_cols = [col for col in appendix_cols if col in df.columns]
        appendix_df = df[available_cols].copy()
        story.append(_paragraph(f"Showing {min(len(appendix_df), max_detail_rows):,} of {len(appendix_df):,} processed samples. Increase the maximum row setting in the dashboard if a larger appendix is required.", styles["body"]))
        appendix_widths = [0.82*inch, 0.63*inch, 0.54*inch, 0.54*inch, 0.58*inch, 0.36*inch, 0.35*inch, 0.45*inch, 0.39*inch, 0.39*inch, 0.39*inch, 0.39*inch, 0.47*inch, 0.47*inch, 0.38*inch, 0.38*inch, 0.45*inch, 0.52*inch, 1.05*inch, 0.46*inch]
        story.append(_table_from_df(appendix_df, styles, max_rows=max_detail_rows, col_widths=appendix_widths[:len(available_cols)]))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    buffer.seek(0)
    return buffer.getvalue()


def save_pdf_report(path: str | Path, *args, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = generate_pdf_report(*args, **kwargs)
    path.write_bytes(pdf_bytes)
    return path
