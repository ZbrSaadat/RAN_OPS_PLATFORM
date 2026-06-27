"""Optimization recommendation logic for RAN-OPS."""
from __future__ import annotations

import pandas as pd


def recommend_optimization(problem_type: str) -> str:
    problem_type = str(problem_type)

    if problem_type == "Coverage Issue":
        return (
            "Check serving-cell coverage, antenna azimuth, mechanical/electrical tilt, "
            "shadowing/blockage, and weak dominance. Consider tilt/azimuth correction, "
            "coverage balancing, small cell, repeater, or new site if the hole is persistent."
        )
    if problem_type == "Interference / Poor Quality Issue":
        return (
            "RSRP is acceptable but quality is poor. Review PCI planning, overshooting cells, "
            "beam/SSB configuration, neighboring cell overlap, and interference sources. "
            "Tune tilt, azimuth, neighbor relation, and interference coordination."
        )
    if problem_type == "Congestion / Capacity Issue":
        return (
            "RF is acceptable but throughput is low. Check PRB utilization, active users, "
            "scheduler behavior, QoS policy, backhaul capacity, carrier aggregation, and load balancing. "
            "Consider sector split, additional carrier, or small cell if busy-hour load is high."
        )
    if problem_type == "Mobility / 5G Fallback Issue":
        return (
            "5G continuity is unstable or fallback is observed. Check neighbor list, missing neighbors, "
            "handover thresholds, time-to-trigger, PCI confusion, 5G-LTE interworking, and coverage boundary."
        )
    if problem_type == "Latency / Transport Issue":
        return (
            "RF may be acceptable but latency is high. Check transport/backhaul delay, core path, "
            "routing, QoS profile, test server distance, packet loss, and UPF/edge configuration."
        )
    if problem_type == "Composite RF/QoE Degradation":
        return (
            "Multiple KPIs are degraded together. Check serving-cell dominance, SINR trend, throughput floor, "
            "latency, antenna footprint, neighbor overlap, and busy-hour capacity. Prioritize this area for "
            "field verification and before/after optimization testing."
        )
    if problem_type == "General QoE Degradation":
        return (
            "QoE is degraded although one single root cause is not dominant. Review RF quality, throughput, "
            "latency, jitter, test server, and location-specific user experience. Correlate with OSS counters "
            "before final optimization action."
        )
    return "Network condition is acceptable. Continue monitoring and compare busy-hour trend."


def add_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Optimization_Recommendation"] = df["Problem_Type"].apply(recommend_optimization)
    return df


def summarize_area(df: pd.DataFrame, operator: str | None = None) -> str:
    """Create a readable engineering summary for a selected group of rows."""
    if operator:
        df = df[df["Operator"] == operator]
    if df.empty:
        return "No samples found for the selected condition."

    poor_pct = (df["Quality_Class"].eq("Poor").mean() * 100)
    avg_rsrp = df["RSRP"].mean()
    avg_sinr = df["SINR"].mean()
    avg_dl = df["DL_Throughput"].mean()
    avg_latency = df["Latency"].mean()
    top_problem = df["Problem_Type"].value_counts().idxmax()

    return (
        f"Operator {operator or 'All'} summary: average RSRP={avg_rsrp:.1f} dBm, "
        f"average SINR={avg_sinr:.1f} dB, average DL throughput={avg_dl:.1f} Mbps, "
        f"average latency={avg_latency:.1f} ms, poor samples={poor_pct:.1f}%. "
        f"Dominant issue: {top_problem}. Recommendation: {recommend_optimization(top_problem)}"
    )
