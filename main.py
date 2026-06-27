"""RAN-OPS command-line runner.

Usage:
    python main.py

This uses the sample Operator A/B TEMS-style CSVs, cleans the data, creates
quality/problem labels, trains a Random Forest classifier, Neural
Network/MLP classifier, and Support Vector Machine classifier, evaluates them,
and exports result files to outputs/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.labeling import add_labels
from src.model import train_all_models, save_model
from src.preprocessing import load_multiple_csvs
from src.recommendation_engine import add_recommendations, summarize_area
from src.report_generator import save_pdf_report
from src.sample_data import write_sample_files

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def plot_confusion_matrix(cm, labels, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    print("=" * 70)
    print("RAN-OPS PLATFORM: 5G DRIVE TEST AI + OPTIMIZATION GUIDE")
    print("Implemented AI: Random Forest + Neural Network/MLP + SVM + Offline AI Chatbot")
    print("=" * 70)

    sample_a = DATA_DIR / "sample_operator_a_tems.csv"
    sample_b = DATA_DIR / "sample_operator_b_tems.csv"
    if not sample_a.exists() or not sample_b.exists():
        print("Sample data not found. Generating demo TEMS-style CSV files...")
        write_sample_files(DATA_DIR)

    print("\nSTEP 1: Loading Operator A and Operator B TEMS-style CSV files")
    df = load_multiple_csvs([sample_a, sample_b])
    print(f"Loaded rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\nSTEP 2: Creating RF quality labels and problem categories")
    df = add_labels(df)
    df = add_recommendations(df)

    cleaned_path = OUTPUT_DIR / "cleaned_drive_test_data.csv"
    df.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned data: {cleaned_path}")

    print("\nSTEP 3: Operator comparison")
    comparison = df.groupby("Operator").agg(
        Samples=("Operator", "count"),
        Avg_RSRP=("RSRP", "mean"),
        Avg_RSRQ=("RSRQ", "mean"),
        Avg_SINR=("SINR", "mean"),
        Avg_DL_Mbps=("DL_Throughput", "mean"),
        Avg_UL_Mbps=("UL_Throughput", "mean"),
        Avg_Latency_ms=("Latency", "mean"),
        Avg_QoE_Score=("QoE_Score", "mean"),
        Poor_Samples=("Quality_Class", lambda s: int((s == "Poor").sum())),
    ).round(2)
    comparison_path = OUTPUT_DIR / "operator_comparison.csv"
    comparison.to_csv(comparison_path)
    print(comparison)
    print(f"Saved comparison: {comparison_path}")

    print("\nSTEP 4: Training AI/ML classifiers")
    results = train_all_models(df)
    summary_rows = []
    for model_type, result in results.items():
        print(f"\n{result.model_name}")
        print(f"Accuracy: {result.accuracy:.3f}")
        print(result.report)
        summary_rows.append({"Model": result.model_name, "Accuracy": round(result.accuracy, 4)})

        report_path = OUTPUT_DIR / f"classification_report_{model_type}.txt"
        report_path.write_text(
            f"Model: {result.model_name}\nAccuracy: {result.accuracy:.3f}\n\n{result.report}",
            encoding="utf-8",
        )
        save_model(result.pipeline, OUTPUT_DIR / f"ran_ops_quality_model_{model_type}.joblib")
        plot_confusion_matrix(
            result.confusion,
            result.labels,
            OUTPUT_DIR / f"confusion_matrix_{model_type}.png",
            f"{result.model_name} Confusion Matrix",
        )

    # Keep backward-compatible filenames for earlier report/dashboard references.
    rf_result = results["random_forest"]
    (OUTPUT_DIR / "classification_report.txt").write_text(
        f"Model: {rf_result.model_name}\nAccuracy: {rf_result.accuracy:.3f}\n\n{rf_result.report}",
        encoding="utf-8",
    )
    save_model(rf_result.pipeline, OUTPUT_DIR / "ran_ops_quality_model.joblib")
    plot_confusion_matrix(
        rf_result.confusion,
        rf_result.labels,
        OUTPUT_DIR / "confusion_matrix.png",
        "Random Forest Classifier Confusion Matrix",
    )

    model_summary = pd.DataFrame(summary_rows)
    model_summary.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nSaved model comparison:")
    print(model_summary.to_string(index=False))

    print("\nSTEP 5: Top optimization recommendations")
    rec_cols = [
        "Operator", "Latitude", "Longitude", "RSRP", "RSRQ", "SINR",
        "DL_Throughput", "Latency", "Quality_Class", "Problem_Type",
        "Priority", "Optimization_Recommendation"
    ]
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recommendations = (
        df.assign(Priority_Order=df["Priority"].map(priority_order).fillna(3))
        .sort_values(["Priority_Order", "QoE_Score"], ascending=[True, True])[rec_cols]
    )
    rec_path = OUTPUT_DIR / "optimization_recommendations.csv"
    recommendations.to_csv(rec_path, index=False)
    print(recommendations.head(10).to_string(index=False))
    print(f"Saved recommendations: {rec_path}")

    print("\nSTEP 6: Engineering summaries")
    print(summarize_area(df, "Operator A"))
    print(summarize_area(df, "Operator B"))

    print("\nSTEP 7: Generating professional PDF report")
    pdf_path = save_pdf_report(
        OUTPUT_DIR / "RAN_OPS_5G_AI_Optimization_Report.pdf",
        df=df,
        model_results=results,
        report_title="RAN-OPS 5G Drive Test AI Optimization Report",
        engineer_name="RAN Engineering Team",
        route_name="Sample Two-Operator 5G Benchmark Route",
        report_notes="Auto-generated report from the RAN-OPS platform including AI model results, optimization recommendations, and predictive way-forward planning.",
        include_full_data=True,
        max_detail_rows=500,
    )
    print(f"Saved professional PDF report: {pdf_path}")

    print("\nDONE. Run the dashboard with:")
    print("streamlit run app.py")


if __name__ == "__main__":
    main()
