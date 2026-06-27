"""Data loading and cleaning utilities for TEMS Pocket-style 5G logs."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "Timestamp", "Operator", "Latitude", "Longitude", "Network_Mode", "Band", "PCI",
    "Cell_ID", "RSRP", "RSRQ", "SINR", "RSSI", "DL_Throughput", "UL_Throughput",
    "Latency", "Jitter"
]

COLUMN_ALIASES = {
    "time": "Timestamp",
    "datetime": "Timestamp",
    "date_time": "Timestamp",
    "operator_name": "Operator",
    "mno": "Operator",
    "lat": "Latitude",
    "latitude": "Latitude",
    "lon": "Longitude",
    "lng": "Longitude",
    "longitude": "Longitude",
    "network": "Network_Mode",
    "networkmode": "Network_Mode",
    "nr_band": "Band",
    "band": "Band",
    "pci": "PCI",
    "physical_cell_id": "PCI",
    "cellid": "Cell_ID",
    "cell_id": "Cell_ID",
    "gnb_id": "Cell_ID",
    "nr_rsrp": "RSRP",
    "ss_rsrp": "RSRP",
    "rsrp": "RSRP",
    "nr_rsrq": "RSRQ",
    "ss_rsrq": "RSRQ",
    "rsrq": "RSRQ",
    "nr_sinr": "SINR",
    "ss_sinr": "SINR",
    "sinr": "SINR",
    "rssi": "RSSI",
    "dl_throughput_mbps": "DL_Throughput",
    "download_throughput": "DL_Throughput",
    "dl_throughput": "DL_Throughput",
    "downlink_throughput": "DL_Throughput",
    "ul_throughput_mbps": "UL_Throughput",
    "upload_throughput": "UL_Throughput",
    "ul_throughput": "UL_Throughput",
    "uplink_throughput": "UL_Throughput",
    "ping_ms": "Latency",
    "latency_ms": "Latency",
    "latency": "Latency",
    "jitter_ms": "Jitter",
    "jitter": "Jitter",
}


def normalize_column_name(col: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
    return COLUMN_ALIASES.get(key, col.strip())


def clean_numeric(value) -> float:
    """Extract a numeric value from strings like '-95 dBm', '120 Mbps', or '35 ms'."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    return float(match.group(0))


def convert_throughput_to_mbps(value) -> float:
    """Convert a throughput string to Mbps. Supports Kbps, Mbps, Gbps."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().lower().replace(",", "")
    number = clean_numeric(text)
    if pd.isna(number):
        return np.nan
    if "gbps" in text or "gbit" in text:
        return number * 1000
    if "kbps" in text or "kbit" in text:
        return number / 1000
    return number


def read_tems_csv(path_or_buffer, default_operator: str | None = None) -> pd.DataFrame:
    """Read a TEMS-style CSV/Excel-exported CSV and normalize key fields."""
    df = pd.read_csv(path_or_buffer)
    df = df.rename(columns={col: normalize_column_name(col) for col in df.columns})

    if "Operator" not in df.columns:
        df["Operator"] = default_operator or "Unknown"
    elif default_operator:
        df["Operator"] = df["Operator"].fillna(default_operator)

    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    numeric_cols = ["Latitude", "Longitude", "PCI", "Cell_ID", "RSRP", "RSRQ", "SINR", "RSSI", "Latency", "Jitter"]
    for col in numeric_cols:
        df[col] = df[col].apply(clean_numeric)

    for col in ["DL_Throughput", "UL_Throughput"]:
        df[col] = df[col].apply(convert_throughput_to_mbps)

    # Keep only rows with the minimum fields needed for RF/QoS analysis.
    required = ["Latitude", "Longitude", "RSRP", "RSRQ", "SINR", "DL_Throughput", "UL_Throughput", "Latency"]
    df = df.dropna(subset=required, how="any").copy()
    df["Operator"] = df["Operator"].astype(str).str.strip()
    df["Network_Mode"] = df["Network_Mode"].fillna("5G").astype(str)
    df["Band"] = df["Band"].fillna("n78").astype(str)
    return df[EXPECTED_COLUMNS]


def load_multiple_csvs(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        p = Path(path)
        # Try to infer operator from filename if column is absent.
        default_operator = "Operator A" if "operator_a" in p.stem.lower() else "Operator B" if "operator_b" in p.stem.lower() else None
        frames.append(read_tems_csv(p, default_operator=default_operator))
    if not frames:
        raise ValueError("No files supplied.")
    return pd.concat(frames, ignore_index=True)
