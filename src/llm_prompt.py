"""LLM prompt builder for the RAN optimization assistant."""
from __future__ import annotations

import pandas as pd


def create_llm_prompt(row: pd.Series) -> str:
    """Return a prompt that can be pasted into ChatGPT or a local LLM."""
    return f"""
You are a 5G RAN optimization assistant. Analyze the following TEMS Pocket drive-test sample and produce an optimization guide for a RAN engineer.

Operator: {row.get('Operator', 'Unknown')}
Timestamp: {row.get('Timestamp', 'Unknown')}
Latitude: {row.get('Latitude', 'Unknown')}
Longitude: {row.get('Longitude', 'Unknown')}
Network Mode: {row.get('Network_Mode', 'Unknown')}
Band: {row.get('Band', 'Unknown')}
PCI: {row.get('PCI', 'Unknown')}
RSRP: {row.get('RSRP', 'Unknown')} dBm
RSRQ: {row.get('RSRQ', 'Unknown')} dB
SINR: {row.get('SINR', 'Unknown')} dB
DL Throughput: {row.get('DL_Throughput', 'Unknown')} Mbps
UL Throughput: {row.get('UL_Throughput', 'Unknown')} Mbps
Latency: {row.get('Latency', 'Unknown')} ms
Predicted Quality: {row.get('Quality_Class', 'Unknown')}
Problem Type: {row.get('Problem_Type', 'Unknown')}
Priority: {row.get('Priority', 'Unknown')}
Current Recommendation: {row.get('Optimization_Recommendation', 'Unknown')}

Please provide:
1. Problem explanation in simple RF engineering language.
2. Likely root cause.
3. Optimization way forward.
4. Verification steps for the next drive test.
5. Priority and expected improvement.
""".strip()
