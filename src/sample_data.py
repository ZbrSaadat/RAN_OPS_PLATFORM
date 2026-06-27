"""Generate synthetic TEMS Pocket-style samples for two 5G operators.

This is only for demonstration when real TEMS Pocket CSV exports are not ready.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_operator_samples(operator: str, n: int, seed: int, center_lat=3.1390, center_lon=101.6869) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    route = np.linspace(0, 1, n)

    # Simulated route around Kuala Lumpur with small GPS variations.
    lat = center_lat + 0.025 * np.sin(route * 2 * np.pi) + rng.normal(0, 0.0015, n)
    lon = center_lon + 0.035 * np.cos(route * 2 * np.pi) + rng.normal(0, 0.0015, n)

    # Operator A slightly stronger in this synthetic sample; Operator B has more weak spots.
    base = -91 if operator == "Operator A" else -96
    rsrp = rng.normal(base, 8, n)
    weak_zone = (route > 0.35) & (route < 0.52)
    rsrp[weak_zone] -= 14 if operator == "Operator B" else 8

    sinr = rng.normal(18 if operator == "Operator A" else 15, 6, n)
    interference_zone = (route > 0.65) & (route < 0.78)
    sinr[interference_zone] -= 13

    rsrq = rng.normal(-10, 3, n)
    rsrq[interference_zone] -= 5

    dl = np.clip((sinr + 5) * 16 + rng.normal(0, 45, n), 5, 900)
    congestion_zone = (route > 0.10) & (route < 0.20)
    dl[congestion_zone] *= 0.35

    ul = np.clip((sinr + 5) * 3 + rng.normal(0, 12, n), 1, 160)
    latency = np.clip(18 + (100 - dl / 8) / 3 + rng.normal(0, 10, n), 8, 140)
    jitter = np.clip(latency / 6 + rng.normal(0, 3, n), 1, 35)

    network_mode = np.where(rsrp < -114, "LTE Fallback", "5G NSA")
    pci = rng.integers(1, 503, n)
    cell_id = rng.integers(100001, 100999, n)

    df = pd.DataFrame({
        "Timestamp": pd.date_range("2026-06-25 10:00:00", periods=n, freq="5s"),
        "Operator": operator,
        "Latitude": lat.round(6),
        "Longitude": lon.round(6),
        "Network_Mode": network_mode,
        "Band": "n78",
        "PCI": pci,
        "Cell_ID": cell_id,
        "RSRP": rsrp.round(1),
        "RSRQ": rsrq.round(1),
        "SINR": sinr.round(1),
        "RSSI": (rsrp + rng.normal(22, 4, n)).round(1),
        "DL_Throughput": dl.round(1),
        "UL_Throughput": ul.round(1),
        "Latency": latency.round(1),
        "Jitter": jitter.round(1),
    })
    return df


def write_sample_files(output_dir: str | Path = "data", n: int = 300) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    a = generate_operator_samples("Operator A", n=n, seed=42)
    b = generate_operator_samples("Operator B", n=n, seed=99)
    path_a = out / "sample_operator_a_tems.csv"
    path_b = out / "sample_operator_b_tems.csv"
    a.to_csv(path_a, index=False)
    b.to_csv(path_b, index=False)
    return path_a, path_b


if __name__ == "__main__":
    p1, p2 = write_sample_files(Path(__file__).resolve().parents[1] / "data")
    print(f"Created {p1}")
    print(f"Created {p2}")
