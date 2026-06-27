"""Offline AI chatbot for RAN-OPS dashboard.

This module implements a local, deterministic RAN optimization assistant. It does
not require an external LLM API. It uses the processed TEMS/drive-test data,
rule-based problem labels, QoE scoring, and recommendation engine outputs to
answer engineering questions inside the Streamlit dashboard.
"""
from __future__ import annotations

from textwrap import dedent

import pandas as pd

from src.recommendation_engine import recommend_optimization, summarize_area


KEYWORD_GROUPS = {
    "coverage": ["coverage", "rsrp", "weak signal", "signal", "hole"],
    "quality": ["sinr", "rsrq", "interference", "quality", "overlap", "pci"],
    "capacity": ["capacity", "congestion", "throughput", "dl", "ul", "speed", "prb"],
    "latency": ["latency", "jitter", "ping", "delay", "transport"],
    "mobility": ["handover", "fallback", "lte", "mobility", "neighbor", "reselection"],
    "compare": ["compare", "benchmark", "better", "best", "operator", "winner"],
    "summary": ["summary", "summarize", "overall", "status", "report"],
    "recommend": ["recommend", "optimization", "optimize", "action", "improve", "guide", "way forward"],
}


def _contains_any(question: str, keywords: list[str]) -> bool:
    q = question.lower()
    return any(k in q for k in keywords)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def operator_benchmark_text(df: pd.DataFrame) -> str:
    if df.empty:
        return "No drive-test samples are available for comparison."

    comparison = df.groupby("Operator").agg(
        Samples=("Operator", "count"),
        Avg_RSRP=("RSRP", "mean"),
        Avg_SINR=("SINR", "mean"),
        Avg_DL_Mbps=("DL_Throughput", "mean"),
        Avg_UL_Mbps=("UL_Throughput", "mean"),
        Avg_Latency_ms=("Latency", "mean"),
        Avg_QoE=("QoE_Score", "mean"),
        Poor_Samples=("Quality_Class", lambda s: int((s == "Poor").sum())),
    ).round(2)

    best_qoe = comparison["Avg_QoE"].idxmax()
    best_dl = comparison["Avg_DL_Mbps"].idxmax()
    best_latency = comparison["Avg_Latency_ms"].idxmin()

    lines = [
        "### Operator benchmark insight",
        f"- Best average QoE: **{best_qoe}** ({comparison.loc[best_qoe, 'Avg_QoE']:.2f}).",
        f"- Best downlink throughput: **{best_dl}** ({comparison.loc[best_dl, 'Avg_DL_Mbps']:.2f} Mbps).",
        f"- Lowest average latency: **{best_latency}** ({comparison.loc[best_latency, 'Avg_Latency_ms']:.2f} ms).",
        "",
        "| Operator | Samples | Avg RSRP | Avg SINR | Avg DL | Avg Latency | Poor Samples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for op, row in comparison.iterrows():
        lines.append(
            f"| {op} | {int(row['Samples'])} | {row['Avg_RSRP']:.2f} dBm | "
            f"{row['Avg_SINR']:.2f} dB | {row['Avg_DL_Mbps']:.2f} Mbps | "
            f"{row['Avg_Latency_ms']:.2f} ms | {int(row['Poor_Samples'])} |"
        )
    return "\n".join(lines)


def selected_sample_diagnosis(row: pd.Series) -> str:
    rsrp = _safe_float(row.get("RSRP"))
    rsrq = _safe_float(row.get("RSRQ"))
    sinr = _safe_float(row.get("SINR"))
    dl = _safe_float(row.get("DL_Throughput"))
    ul = _safe_float(row.get("UL_Throughput"))
    latency = _safe_float(row.get("Latency"))
    jitter = _safe_float(row.get("Jitter"))
    quality = row.get("Quality_Class", "Unknown")
    problem = row.get("Problem_Type", "Unknown")
    priority = row.get("Priority", "Unknown")
    recommendation = row.get("Optimization_Recommendation", recommend_optimization(problem))

    rf_comment = []
    if rsrp < -110:
        rf_comment.append("RSRP is very weak, so coverage is the first suspect.")
    elif rsrp < -100:
        rf_comment.append("RSRP is moderate/weak, so cell dominance and coverage overlap should be checked.")
    else:
        rf_comment.append("RSRP is acceptable, so the issue may be quality, load, mobility, or transport-related.")

    if sinr < 5:
        rf_comment.append("SINR is poor, indicating interference, bad overlap, or weak dominance.")
    elif sinr < 13:
        rf_comment.append("SINR is fair, so throughput may be unstable under load.")
    else:
        rf_comment.append("SINR is acceptable/good for 5G service continuity.")

    if dl < 50 and rsrp >= -100 and sinr >= 10:
        rf_comment.append("RF looks acceptable but DL throughput is low, so congestion/capacity or scheduler/backhaul checks are needed.")
    if latency > 70:
        rf_comment.append("Latency is high, so transport/core path or test-server distance should be verified.")
    if jitter > 15:
        rf_comment.append("Jitter is high, which may affect real-time services such as VoNR, video calls, or gaming.")

    return dedent(f"""
    ### Selected sample diagnosis
    - **Operator:** {row.get('Operator', 'Unknown')}
    - **Location:** {row.get('Latitude', 'Unknown')}, {row.get('Longitude', 'Unknown')}
    - **Network:** {row.get('Network_Mode', 'Unknown')} / {row.get('Band', 'Unknown')} / PCI {row.get('PCI', 'Unknown')}
    - **RF KPIs:** RSRP {rsrp:.1f} dBm, RSRQ {rsrq:.1f} dB, SINR {sinr:.1f} dB
    - **QoS KPIs:** DL {dl:.1f} Mbps, UL {ul:.1f} Mbps, latency {latency:.1f} ms, jitter {jitter:.1f} ms
    - **Predicted quality:** **{quality}**
    - **Detected problem:** **{problem}**
    - **Priority:** **{priority}**

    **Engineering interpretation:** {' '.join(rf_comment)}

    **Optimization way forward:** {recommendation}
    """).strip()


def _problem_specific_answer(question: str, df: pd.DataFrame) -> str | None:
    q = question.lower()

    mapping = [
        ("coverage", "Coverage Issue"),
        ("quality", "Interference / Poor Quality Issue"),
        ("capacity", "Congestion / Capacity Issue"),
        ("latency", "Latency / Transport Issue"),
        ("mobility", "Mobility / 5G Fallback Issue"),
    ]

    for keyword_group, problem_type in mapping:
        if _contains_any(q, KEYWORD_GROUPS[keyword_group]):
            subset = df[df["Problem_Type"].eq(problem_type)] if "Problem_Type" in df.columns else pd.DataFrame()
            count = len(subset)
            if count:
                worst = subset.sort_values("QoE_Score", ascending=True).iloc[0]
                return dedent(f"""
                ### {problem_type} analysis
                I found **{count} samples** matching this issue.

                Worst example:
                - Operator: **{worst.get('Operator', 'Unknown')}**
                - RSRP: {worst.get('RSRP', 'Unknown')} dBm
                - RSRQ: {worst.get('RSRQ', 'Unknown')} dB
                - SINR: {worst.get('SINR', 'Unknown')} dB
                - DL throughput: {worst.get('DL_Throughput', 'Unknown')} Mbps
                - Latency: {worst.get('Latency', 'Unknown')} ms
                - QoE score: {worst.get('QoE_Score', 'Unknown')}

                Recommended action: {recommend_optimization(problem_type)}
                """).strip()
            return f"I did not find samples currently classified as **{problem_type}**. For this topic, the general guide is: {recommend_optimization(problem_type)}"

    return None


def generate_chatbot_answer(question: str, df: pd.DataFrame, selected_row: pd.Series | None = None) -> str:
    """Generate an automatic dashboard chatbot answer from current RAN-OPS data."""
    question = (question or "").strip()
    if not question:
        return "Ask me about coverage, SINR/interference, congestion, latency, mobility, operator comparison, or optimization way forward."

    if df is None or df.empty:
        return "No processed drive-test data is loaded yet. Upload TEMS Pocket CSV data or enable the sample dataset first."

    q = question.lower()

    if _contains_any(q, KEYWORD_GROUPS["compare"]):
        return operator_benchmark_text(df)

    if _contains_any(q, KEYWORD_GROUPS["summary"]):
        top_problem = df["Problem_Type"].value_counts().idxmax()
        poor_count = int(df["Quality_Class"].eq("Poor").sum())
        return dedent(f"""
        ### Overall RAN-OPS summary
        {summarize_area(df)}

        - Total samples: **{len(df)}**
        - Poor samples: **{poor_count}**
        - Dominant issue: **{top_problem}**
        - Main way forward: {recommend_optimization(top_problem)}
        """).strip()

    problem_answer = _problem_specific_answer(question, df)
    if problem_answer:
        return problem_answer

    if _contains_any(q, KEYWORD_GROUPS["recommend"]):
        if selected_row is not None:
            return selected_sample_diagnosis(selected_row)
        top_problem = df["Problem_Type"].value_counts().idxmax()
        return f"The dominant optimization area is **{top_problem}**. Suggested action: {recommend_optimization(top_problem)}"

    if any(word in q for word in ["selected", "sample", "row", "this point", "this location"]):
        if selected_row is not None:
            return selected_sample_diagnosis(selected_row)
        return "Please select a sample row in the chatbot panel first, then ask about this sample/location."

    if any(word in q for word in ["threshold", "excellent", "good", "fair", "poor"]):
        return dedent("""
        ### Quality-class threshold logic used in this prototype
        - **Excellent:** RSRP ≥ -90 dBm, SINR ≥ 20 dB, DL ≥ 300 Mbps, latency ≤ 20 ms
        - **Good:** RSRP ≥ -100 dBm, SINR ≥ 13 dB, DL ≥ 100 Mbps, latency ≤ 35 ms
        - **Fair:** RSRP ≥ -110 dBm, SINR ≥ 5 dB, DL ≥ 30 Mbps, latency ≤ 60 ms
        - **Poor:** Anything below the Fair condition or with severe degradation

        These are academic/demo thresholds. In a real operator network, they should be tuned by band, device, market, indoor/outdoor condition, and busy-hour traffic.
        """).strip()

    # Default: give selected sample answer when possible.
    if selected_row is not None:
        return selected_sample_diagnosis(selected_row)

    return dedent("""
    I can help with RAN optimization analysis from the loaded drive-test data. Try asking:
    - Which operator is better?
    - Summarize the network status.
    - What should we do for coverage issue?
    - Explain the selected sample.
    - How to improve throughput?
    - What are the quality thresholds?
    """).strip()
