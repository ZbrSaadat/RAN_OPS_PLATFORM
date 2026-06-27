"""Rule-based labels for 5G RF/drive-test samples.

These rules are intentionally transparent for an academic computational
intelligence prototype. In a production RAN environment, thresholds should be
calibrated with operator engineering standards, bands, devices, and market KPIs.
"""
from __future__ import annotations

import pandas as pd


def quality_class(row: pd.Series) -> str:
    """Classify each sample into Excellent, Good, Fair, or Poor."""
    rsrp = row.get("RSRP", float("nan"))
    sinr = row.get("SINR", float("nan"))
    dl = row.get("DL_Throughput", float("nan"))
    latency = row.get("Latency", float("nan"))

    if pd.isna(rsrp) or pd.isna(sinr) or pd.isna(dl) or pd.isna(latency):
        return "Unknown"

    if rsrp >= -90 and sinr >= 20 and dl >= 300 and latency <= 20:
        return "Excellent"
    if rsrp >= -100 and sinr >= 13 and dl >= 100 and latency <= 35:
        return "Good"
    if rsrp >= -110 and sinr >= 5 and dl >= 30 and latency <= 60:
        return "Fair"
    return "Poor"


def problem_type(row: pd.Series) -> str:
    """Infer a likely problem category from RF and QoS indicators."""
    rsrp = row.get("RSRP", float("nan"))
    rsrq = row.get("RSRQ", float("nan"))
    sinr = row.get("SINR", float("nan"))
    dl = row.get("DL_Throughput", float("nan"))
    latency = row.get("Latency", float("nan"))
    network_mode = str(row.get("Network_Mode", "5G")).upper()

    if "LTE" in network_mode or "4G" in network_mode:
        return "Mobility / 5G Fallback Issue"
    if pd.notna(rsrp) and rsrp < -110:
        return "Coverage Issue"
    if pd.notna(sinr) and pd.notna(rsrp) and rsrp >= -105 and sinr < 5:
        return "Interference / Poor Quality Issue"
    if pd.notna(rsrq) and rsrq < -15 and pd.notna(rsrp) and rsrp >= -105:
        return "Interference / Poor Quality Issue"
    if pd.notna(dl) and pd.notna(sinr) and pd.notna(rsrp) and rsrp >= -100 and sinr >= 10 and dl < 50:
        return "Congestion / Capacity Issue"
    if pd.notna(latency) and latency > 70:
        return "Latency / Transport Issue"
    if (pd.notna(rsrp) and pd.notna(sinr) and rsrp < -105 and sinr < 0) or (pd.notna(dl) and dl < 30):
        return "Composite RF/QoE Degradation"
    if (pd.notna(sinr) and sinr < 0) or (pd.notna(latency) and latency > 60):
        return "General QoE Degradation"
    return "Normal"


def priority_level(row: pd.Series) -> str:
    quality = row.get("Quality_Class", "Unknown")
    problem = row.get("Problem_Type", "Normal")

    if quality == "Poor" or problem in {"Coverage Issue", "Mobility / 5G Fallback Issue"}:
        return "High"
    if quality == "Fair" or problem != "Normal":
        return "Medium"
    return "Low"


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add Quality_Class, Problem_Type, Priority, and combined RF scores."""
    df = df.copy()
    df["Quality_Class"] = df.apply(quality_class, axis=1)
    df["Problem_Type"] = df.apply(problem_type, axis=1)
    df["Priority"] = df.apply(priority_level, axis=1)

    # Simple interpretable score. Higher is better, clipped to 0-100.
    rsrp_score = ((df["RSRP"] + 120) / 40 * 100).clip(0, 100)
    sinr_score = ((df["SINR"] + 5) / 35 * 100).clip(0, 100)
    dl_score = (df["DL_Throughput"] / 500 * 100).clip(0, 100)
    latency_score = (100 - (df["Latency"] / 100 * 100)).clip(0, 100)
    df["QoE_Score"] = (0.30 * rsrp_score + 0.30 * sinr_score + 0.25 * dl_score + 0.15 * latency_score).round(2)
    return df
